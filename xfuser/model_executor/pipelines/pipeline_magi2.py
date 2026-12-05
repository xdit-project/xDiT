"""A library bridge to MAGI-2's native file-producing pipeline, not a Diffusers pipeline."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Magi2RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    refiner_width: int | None = Field(default=None, gt=0)
    refiner_height: int | None = Field(default=None, gt=0)
    output_width: int | None = Field(default=None, gt=0)
    output_height: int | None = Field(default=None, gt=0)
    magi2_refiner_num_inference_steps: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> Magi2RunOptions:
        for width, height in ((self.refiner_width, self.refiner_height), (self.output_width, self.output_height)):
            if (width is None) != (height is None):
                raise ValueError("MAGI-2 width and height overrides must be supplied together.")
        for size in (self.refiner_width, self.refiner_height):
            if size is not None and size % 16:
                raise ValueError("MAGI-2 refiner dimensions must be divisible by 16.")
        return self


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate MAGI-2 run option: {name}")
        result[name] = value
    return result


def load_run_options(path: str | Path | None = None) -> Magi2RunOptions:
    path = path or os.environ.get("MAGI2_RUN_OPTIONS")
    if path is None:
        return Magi2RunOptions()
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    return Magi2RunOptions.model_validate(data)


def import_native(module_name: str) -> Any:
    """Check the explicit native source origin, without transforming or reloading modules."""
    source = os.environ.get("MAGI2_NATIVE_ROOT")
    if not source:
        raise ValueError("Set MAGI2_NATIVE_ROOT to the trusted MAGI-2 source checkout.")
    root = Path(source).resolve()
    if not (root / "inference").is_dir():
        raise ValueError(f"MAGI2_NATIVE_ROOT has no inference package: {root}")
    spec = importlib.util.find_spec("inference")
    if spec is None or spec.origin is None or not Path(spec.origin).resolve().is_relative_to(root):
        raise RuntimeError("MAGI-2 inference package origin does not match MAGI2_NATIVE_ROOT; check PYTHONPATH.")
    for name, loaded in tuple(sys.modules.items()):
        if name == "inference" or name.startswith("inference."):
            origin = getattr(loaded, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(root):
                raise RuntimeError("A different MAGI-2 source is already imported; use a fresh process.")
    module = importlib.import_module(module_name)
    origin = getattr(module, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(root):
        raise RuntimeError(f"MAGI-2 module {module_name} origin does not match MAGI2_NATIVE_ROOT.")
    return module


def load_native_config(path: str | Path, world_size: int) -> Any:
    """Retain the original reader's relative extends semantics and disable Settings CLI parsing."""
    config_module = import_native("inference.common.magi2_config")
    try:
        raw = config_module._read_config_json(Path(path))
        config = config_module.Magi2Config(**raw, _cli_parse_args=False)
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(
            "MAGI-2 requires the pinned native _read_config_json and Magi2Config Settings API; "
            "no upstream load_config CLI extension is needed."
        ) from exc
    if world_size not in (1, 2, 3, 4, 6, 8, 12, 24):
        raise ValueError("MAGI-2 Ulysses world size must divide its 24 attention heads.")
    if config.engine_config.dp_size != 1:
        raise ValueError("MAGI-2 bridge supports one native DP replica only.")
    if config.arch_config.num_heads_q != 24 or config.arch_config.num_heads_kv != 24:
        raise ValueError("MAGI-2-Preview bridge expects the public checkpoint's 24 Q/KV heads.")
    if config.arch_config.head_dim != 128:
        raise ValueError("MAGI-2-Preview bridge expects head dimension 128.")
    if config.arch_config.attn_softcap > 0:
        raise NotImplementedError("MAGI-2 positive attention softcap is not supported by the exact bridge backend.")
    if config.evaluation_config.use_magi2_refiner:
        refiner = config.magi2_refiner_arch_config
        if refiner is None or refiner.num_heads_q % world_size or refiner.num_heads_kv % world_size:
            raise ValueError("MAGI-2 Refiner Q and KV heads must both divide the Ulysses world size.")
        if set(refiner.local_attn_layers) != set(range(refiner.num_layers)):
            raise NotImplementedError(
                "xDiT MAGI-2 Refiner supports local FULL-union attention only, not native dense layers."
            )
    config.engine_config.cp_size = world_size
    config.engine_config.ep_size = world_size
    config.engine_config.cp_strategy = "cp_ulysses"
    return config


def preflight_native_checkpoint(config: Any) -> None:
    if os.environ.get("SKIP_LOAD_MODEL", "0").lower() in ("1", "true", "yes"):
        raise ValueError("MAGI-2 bridge does not accept synthetic SKIP_LOAD_MODEL weights.")
    paths = {
        "preview": config.engine_config.load,
        "video VAE": config.evaluation_config.vae_model_path,
        "text encoder": config.evaluation_config.txt_model_path,
        "audio VAE": config.evaluation_config.audio_model_path,
    }
    if config.evaluation_config.use_magi2_refiner:
        paths["refiner"] = config.evaluation_config.magi2_refiner_model_path
    for component, value in paths.items():
        if not value or not Path(value).is_dir():
            raise FileNotFoundError(f"MAGI-2 {component} checkpoint directory is missing: {value}")
    reader = import_native("inference.infra.checkpoint.magi2_checkpointing").read_safetensors_weight_map
    for component in ("preview", "refiner"):
        if component not in paths:
            continue
        root = Path(paths[component]).resolve()
        weight_map = reader(str(root))
        if not weight_map:
            raise ValueError(f"MAGI-2 {component} checkpoint has an empty weight map: {root}")
        for value in set(weight_map.values()):
            shard = Path(value)
            if not shard.is_relative_to(root) or ".." in shard.relative_to(root).parts:
                raise ValueError(f"MAGI-2 checkpoint shard escapes its component directory: {value}")
            if not shard.is_file() or shard.stat().st_size == 0:
                raise FileNotFoundError(f"MAGI-2 {component} checkpoint shard is missing or empty: {shard}")
    if config.evaluation_config.use_turbo_vae:
        for name in ("student_config", "student_ckpt"):
            value = getattr(config.evaluation_config, name)
            if not value or not Path(value).is_file():
                raise FileNotFoundError(f"MAGI-2 turbo VAE {name} is missing: {value}")


def initialize_native_parallel(world_size: int, timeout_minutes: int) -> Any:
    """Native CP and EP have the same ordered ranks, not a Cartesian product."""
    native = import_native("inference.infra.distributed")
    if not native.psm.is_initialized():
        native.initialize_model_parallel(cp_size=world_size, distributed_timeout_minutes=timeout_minutes)
        native.initialize_expert_parallel(ep_size=world_size)
    expected = list(range(world_size))
    if native.psm.get_global_ranks("cp") != expected or native.psm.get_global_ranks("ep") != expected:
        raise ValueError("MAGI-2 native CP/EP ranks must both match xDiT's ordered world ranks.")
    import torch

    for dimension in ("cp", "ep") if world_size > 1 else ("cp",):
        try:
            ranks = torch.distributed.get_process_group_ranks(native.psm.get_parallel_group(dimension))
        except (KeyError, ValueError) as exc:
            raise RuntimeError(
                "MAGI-2 native parallel state is stale; use a fresh process after runner cleanup."
            ) from exc
        if ranks != expected:
            raise ValueError(f"MAGI-2 {dimension} communicator rank order does not match the world.")
    return native.psm


def decode_native_video(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError(f"MAGI-2 produced a video with no decodable frames: {path}")
    return np.stack(frames)


class Magi2PipelineBridge:
    """Own the native facade and preserve its audio/video muxed artifacts."""

    def __init__(self, config: Any, preview_factory: Any, refiner_factory: Any):
        requested_mode = os.environ.get("MAGI_COMPILE_COMPILE_MODE")
        if requested_mode is not None and requested_mode.upper() != "NONE":
            raise ValueError("MAGI-2 bridge is eager-only; native MAGI_COMPILE_COMPILE_MODE must be NONE.")
        if any(name in sys.modules for name in ("inference.model.magi2_preview", "inference.model.magi2_refiner")):
            raise RuntimeError("Construct the MAGI-2 bridge in a fresh process before importing native model modules.")
        compiler = importlib.import_module("magi_compiler.config")
        compiler_config = compiler.get_compile_config()
        previous_mode = compiler_config.compile_mode
        self.config = config
        try:
            # Real MagiCompile captures its mode at decorator/import time, not at model call time.
            # NONE returns the original classes, which stay eager after restoring the global default.
            compiler_config.compile_mode = compiler.CompileMode.NONE
            try:
                factories = import_native("inference.infra.attention_backends").attention_factories
                inspect.signature(factories).bind(preview=preview_factory, refiner=refiner_factory)
                native_pipeline = import_native("inference.pipeline.pipeline").Magi2Pipeline
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "MAGI-2 requires the minimal native attention_factories(preview=None, refiner=None) API patch."
                ) from exc
            with factories(preview=preview_factory, refiner=refiner_factory):
                self.native = native_pipeline(config)
        finally:
            compiler_config.compile_mode = previous_mode

    def run_offline(self, *, seed: int, save_path_prefix: Path, **kwargs: Any) -> None:
        import torch

        # The native sampler draws from the global generators; it has no generator parameter.
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.native.run_offline(save_path_prefix=str(save_path_prefix), **kwargs)

    @staticmethod
    def read_output(prefix: Path) -> tuple[Path, np.ndarray]:
        video_path = prefix.with_suffix(".mp4")
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise FileNotFoundError(f"MAGI-2 native pipeline did not write a video: {video_path}")
        # The native facade logs mux failures and retains the WAV. Do not claim audiovisual success.
        if Path(f"{prefix}_audio.wav").exists():
            raise RuntimeError(f"MAGI-2 audio mux failed; native audio file remains beside {video_path}")
        return video_path, decode_native_video(video_path)
