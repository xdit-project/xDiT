"""MAGI-2-Preview runner preserving the official sampler, loaders, and expert parallelism."""

from __future__ import annotations

import copy
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from xfuser import xFuserArgs
from xfuser.core.distributed import (
    get_world_group,
    get_ring_parallel_world_size,
    get_ulysses_parallel_world_size,
    get_yunchang_process_group,
    init_distributed_environment,
    initialize_model_parallel,
    initialize_runtime_state,
    model_parallel_is_initialized,
)
from xfuser.logger import init_logger
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)
from xfuser.model_executor.pipelines.pipeline_magi2 import (
    Magi2PipelineBridge,
    initialize_native_parallel,
    load_native_config,
    load_run_options,
    preflight_native_checkpoint,
)


logger = init_logger(__name__)


@register_model("sand-ai/MAGI-2-preview")
@register_model("MAGI-2-Preview")
class xFuserMagi2PreviewModel(xFuserModel):
    attention_heads = 24
    attention_head_dims = frozenset({128})
    supported_attn_backends = frozenset()
    unsupported_attn_backend_reason = "MAGI-2 uses exact native sink/varlen and FULL-union attention hooks."
    capabilities = ModelCapabilities(
        ulysses_degree=True, ring_degree=False, data_parallel_degree=False, use_vae_channels_last_format=False
    )
    default_input_values = DefaultInputValues(width=896, height=512, num_frames=250)
    settings = ModelSettings(
        model_name="sand-ai/MAGI-2-preview",
        output_name="magi2_preview",
        model_output_type="video",
        fps=25,
        valid_tasks=["t2v", "i2v"],
        resolution_divisor=16,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        self._implicit_task = config.task is None
        if self._implicit_task:
            config.task = "i2v" if config.input_images else "t2v"

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        for name in (
            "use_torch_compile",
            "use_onediff",
            "memory_efficient_sharding",
            "memory_efficient_replicated_load",
            "enable_model_cpu_offload",
            "enable_group_cpu_offload",
            "enable_sequential_cpu_offload",
            "use_sparseattn_head_balance",
            "shard_dit",
            "shard_t5_encoder",
            "use_fp8_t5_encoder",
        ):
            if getattr(config, name, False):
                raise ValueError(f"MAGI-2 native bridge does not support --{name}.")
        if config.attention_backend is not None:
            raise ValueError(
                "MAGI-2 uses its exact native sink/varlen and FULL-union backends, not --attention_backend."
            )
        if config.batch_size not in (None, 1):
            raise ValueError("MAGI-2 native bridge supports one prompt per run.")
        if config.determinism_check:
            raise ValueError("MAGI-2 generic determinism_check is not integrated; compare native artifacts explicitly.")

    def preprocess_args(self, input_args: dict) -> dict:
        args = copy.deepcopy(input_args)
        for name in ("width", "height", "num_frames"):
            if args.get(name) is None:
                args[name] = getattr(self.default_input_values, name)
        self._validate_args(args)
        return args

    def _validate_args(self, input_args: dict) -> None:
        frames = input_args.get("num_frames")
        if not isinstance(frames, int) or frames != 250:
            raise ValueError(
                "MAGI-2 supports num_frames=250 as the 10-second input duration, not arbitrary frame counts."
            )
        seed = input_args.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("MAGI-2 seed must be an integer.")
        prompt = input_args.get("prompt")
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MAGI-2 native bridge supports exactly one prompt.")
            prompt = prompt[0]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("MAGI-2 requires a nonempty prompt.")
        for name in ("width", "height"):
            value = input_args.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % 16:
                raise ValueError(f"MAGI-2 Preview {name} must be a positive multiple of 16.")
        if input_args.get("dataset_path"):
            raise ValueError("MAGI-2 native bridge does not support dataset batching.")
        for name in ("negative_prompt", "guidance_scale", "guidance_scale_2", "flow_shift"):
            if input_args.get(name) is not None:
                raise ValueError(f"MAGI-2 {name} is owned by MAGI2_CONFIG, not the generic runner input.")
        images = input_args.get("input_images") or []
        if len(images) > 1 or any(not isinstance(image, (str, Path)) for image in images):
            raise ValueError("MAGI-2 accepts at most one local image path, not predecoded images.")
        if images:
            if not Path(images[0]).is_file():
                raise FileNotFoundError(f"MAGI-2 input image does not exist: {images[0]}")
            try:
                with Image.open(images[0]) as image:
                    image.verify()
            except OSError as exc:
                raise ValueError(f"MAGI-2 input image is not a valid image: {images[0]}") from exc
        task = ("i2v" if images else "t2v") if self._implicit_task else self.config.task
        if task == "i2v" and len(images) != 1:
            raise ValueError("MAGI-2 i2v requires one local input image.")
        if task == "t2v" and images:
            raise ValueError("MAGI-2 t2v does not accept an input image; select task=i2v.")
        for name in ("generator", "latents", "callback_on_step_end"):
            if input_args.get(name) is not None:
                raise ValueError(f"MAGI-2 native facade does not accept {name}.")
        steps = input_args.get("num_inference_steps")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0):
            raise ValueError("MAGI-2 num_inference_steps must be a positive integer.")

    @torch.inference_mode()
    def initialize(self, input_args: dict) -> None:
        self._validate_args(input_args)
        if self.pipe is not None:
            return
        if not torch.distributed.is_initialized():
            init_distributed_environment()
        world = torch.distributed.get_world_size()
        if (self.config.ulysses_degree or 1) != world:
            raise ValueError("MAGI-2 requires Ulysses degree = native CP degree = EP degree = world size.")
        config_path = os.environ.get("MAGI2_CONFIG")
        if not config_path:
            raise ValueError("Set MAGI2_CONFIG to the compatible official runtime's configuration JSON.")
        self.native_config = load_native_config(config_path, world)
        self.run_options = load_run_options()
        if not self.native_config.evaluation_config.use_magi2_refiner and self.run_options.model_fields_set & {
            "refiner_width",
            "refiner_height",
            "magi2_refiner_num_inference_steps",
        }:
            raise ValueError("MAGI-2 refiner options require use_magi2_refiner in MAGI2_CONFIG.")
        preflight_native_checkpoint(self.native_config)
        self.engine_config, _ = self.config.create_config()
        if not model_parallel_is_initialized():
            initialize_model_parallel(ulysses_degree=world, ring_degree=1)
        if get_ulysses_parallel_world_size() != world or get_ring_parallel_world_size() != 1:
            raise ValueError("Existing xDiT parallel state does not match MAGI-2's Ulysses-only world.")
        if world > 1 and torch.distributed.get_process_group_ranks(get_yunchang_process_group().ULYSSES_PG) != list(
            range(world)
        ):
            raise ValueError("xDiT Ulysses rank order must match the native MAGI-2 CP/EP world.")
        initialize_runtime_state(engine_config=self.engine_config)
        initialize_native_parallel(world, self.native_config.engine_config.distributed_timeout_minutes)
        self.pipe = self._load_model()

    def _load_model(self) -> Magi2PipelineBridge:
        from xfuser.model_executor.models.transformers.transformer_magi2 import magi2_attention_factories

        preview, refiner = magi2_attention_factories()
        return Magi2PipelineBridge(self.native_config, preview, refiner)

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        self._validate_args(input_args)
        if self.pipe is None:
            raise RuntimeError("Initialize the MAGI-2 runner before inference.")
        prompt = input_args["prompt"]
        if isinstance(prompt, list):
            prompt = prompt[0]
        group = get_world_group()
        identifier = group.broadcast_object(uuid.uuid4().hex if group.rank == 0 else None)
        prefix = Path(self.config.output_directory) / f"magi2_{identifier}"
        options = self.run_options.model_dump(exclude_none=True)
        if self.native_config.evaluation_config.use_magi2_refiner:
            options.setdefault("refiner_width", 1920)
            options.setdefault("refiner_height", 1088)
        images = input_args.get("input_images") or []
        seed = input_args.get("seed")
        if seed is None:
            seed = self.native_config.engine_config.seed
        self.pipe.run_offline(
            prompt=prompt,
            image_path=str(images[0]) if images else None,
            seed=seed,
            save_path_prefix=prefix,
            seconds=10.0,
            preview_width=input_args["width"],
            preview_height=input_args["height"],
            num_inference_steps=input_args.get("num_inference_steps"),
            **options,
        )
        group.barrier()
        error = None
        video = None
        if group.rank == 0:
            try:
                path, video = self.pipe.read_output(prefix)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = group.broadcast_object(error)
        if error is not None:
            raise RuntimeError(f"MAGI-2 native output validation failed: {error}")
        output = DiffusionOutput(videos=[video] if video is not None else [], pipe_args=input_args)
        output.native_video_path = path if group.rank == 0 else None
        return output

    @torch.inference_mode()
    def run(self, input_args: dict) -> tuple[DiffusionOutput, list[float]]:
        repetitions = self.config.num_iterations
        if repetitions < 1:
            raise ValueError("MAGI-2 num_iterations must be positive.")
        for _ in range(self.config.warmup_calls):
            self._run_pipe(input_args)
        timings = []
        for _ in range(repetitions):
            get_world_group().barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = self._run_pipe(input_args)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
        return output, timings

    def save_output(self, output: DiffusionOutput) -> None:
        path = getattr(output, "native_video_path", None)
        if path is not None:
            if not Path(path).is_file():
                raise FileNotFoundError(f"MAGI-2 native output no longer exists: {path}")
            logger.info("MAGI-2 native audiovisual output preserved at %s", path)

    def profile(self, input_args: dict) -> Any:
        raise NotImplementedError("MAGI-2 native profiling is not integrated; profile the official runtime explicitly.")
