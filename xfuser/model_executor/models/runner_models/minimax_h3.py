from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import os
from dataclasses import dataclass
from types import MethodType, SimpleNamespace

import numpy as np
import torch

from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import (
    DENSE_BACKENDS as AITER_MHA_V4_ONLY_BACKEND_SET,
)
from xfuser.core.attention.spec import AttentionBackendType, Sparsity
from xfuser.core.distributed import (
    get_runtime_state,
    get_vae_parallel_group,
    get_world_group,
)
from xfuser.core.utils.aiter_imports import import_failure_reason, load_aiter
from xfuser.core.utils.runner_utils import log
from xfuser.core.utils.video_utils import encode_video_with_audio
from xfuser.envs import PACKAGES_CHECKER, _is_npu, _npu_is_effective, get_device, get_device_name
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    _parse_attention_backend,
    _selected_attention_backends,
    prefer_mha_v4,
    register_model,
    xFuserModel,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    LoadRoute,
    STANDARD_LOAD_ROUTES,
)


# Both VSA-H3 backends declare the same sparsity strategy, so the set follows
# from the specs rather than being listed here.
VSA_H3_BACKENDS = attention_registry.types_where(sparsity=Sparsity.H3)

# f4f4 is commented out of AITER's kernel manifest -- mxfp4 covers that row and claims the
# same v_pack=1 FP6-P V order -- so selecting it lands on mxfp4 rather than a row of its own.
_UNSERVED_MHA_V4_BACKENDS = frozenset(
    {
        AttentionBackendType.AITER_F4F4,
    }
)
# The remaining dense MHA v4 rows are in: MiniMax-H3 pads its packed sequence to
# 64 rows and declares the pad through valid_kv_len, which those kernels serve by
# slicing K/V instead of masking.
_SUPPORTED_ATTN_BACKENDS = frozenset(
    {
        AttentionBackendType.AITER,
        AttentionBackendType.AITER_FP8,
        AttentionBackendType.CUDNN,
        AttentionBackendType.SDPA,
        AttentionBackendType.NVTE_FP8,
    }
) | (AITER_MHA_V4_ONLY_BACKEND_SET - _UNSERVED_MHA_V4_BACKENDS)
_FASTH3_ATTN_BACKENDS = VSA_H3_BACKENDS
# MiniMax-H3 attends text, video and audio as one long packed sequence, the shape Sol-Attn's
# routing is for. Its alignment pad is declared through valid_kv_len and valid_q_len, and the
# text and audio rows are forced exact; see the transformer wrapper.
_SOL_ATTN_BACKENDS = attention_registry.types_where(sparsity=Sparsity.SOL)
_LOCAL_TOKEN_ORDER_BACKENDS = attention_registry.types_where(prefers_local_token_order=True)
_H3_ATTN_BACKENDS = _SUPPORTED_ATTN_BACKENDS | _SOL_ATTN_BACKENDS
# VDN-H3's window varlen executor only implements these three; it does not use
# the CUDNN / NVTE_FP8 / MHA-v4 paths the base H3 advertises.
_VDN_SUPPORTED_ATTN_BACKENDS = frozenset(
    {
        AttentionBackendType.SDPA,
        AttentionBackendType.AITER,
        AttentionBackendType.AITER_FP8,
    }
)
# --attention_backend -> VDN window kernel. AITER maps to the CK/ASM varlen; the
# Triton varlen ("aiter") is reachable only via --vdn_window_backend.
_VDN_WINDOW_BACKEND_FOR_ATTENTION = {
    AttentionBackendType.SDPA: "sdpa",
    AttentionBackendType.AITER: "aiter_ck",
    AttentionBackendType.AITER_FP8: "aiter_fp8",
}
_SUPPORTED_ULYSSES_DEGREES = frozenset({1, 2, 4, 8})
_SUPPORTED_TASKS = frozenset({"t2va", "i2va", "l2va", "fl2va", "ref2va"})
# Transformer blocks that FP4 runs keep whole at FP8. MXFP4 error is spread over all
# 50 blocks rather than concentrated in a few, so no small set fixes it; blocks 0 and 1
# and the back half of the stack carry the most of it. Holding those at FP8 brings the
# FP4 output close to the FP8 profile's while the rest keeps most of the FP4 speedup.
# Written for the 50-block transformer and transformer_ref (num_layers in their configs);
# a deeper variant would leave its extra blocks at FP4, since prefixes match by index.
_FP4_FP8_BLOCKS = tuple(f"{i}." for i in [0, 1] + list(range(25, 50)))
FASTH3_V1_DATAFREE_MODEL_ID = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree"
# Dense-attention ablation of the same 4-step preview: distilled without VSA
FASTH3_V1_DENSE_DATAFREE_MODEL_ID = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree"
FASTH3_V2_MODEL_ID = "FastVideo/FastVideo-FastH3-8-Step-V2"
FASTH3_MODEL_IDS = (
    FASTH3_V1_DATAFREE_MODEL_ID,
    FASTH3_V1_DENSE_DATAFREE_MODEL_ID,
    FASTH3_V2_MODEL_ID,
)
# Full set of FastH3 V1-VSA IDs. Used in _customize_settings to route the
# correct checkpoint into from_pretrained when a weight variant is requested.
FASTH3_V1_MODEL_IDS = frozenset(
    {
        FASTH3_V1_DATAFREE_MODEL_ID,
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-Synthetic-Step1300",
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-Synthetic-Step1900",
    }
)

TURBO_LORA_REPO = "lightx2v/Minimax-h3-Turbo"
# The adapter LightX2V Studio serves, at the base model's 768x1344 default resolution.
TURBO_DEFAULT_WEIGHT_NAME = "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"


@dataclass(frozen=True)
class TurboAdapterSpec:
    """Published sampling contract of one lightx2v FL2VA Turbo adapter."""

    steps: tuple[int, ...]  # supported transformer forwards; the first is the default
    video_shift: float  # the audio shift is 3.0, the checkpoint default, for every adapter


# From the Minimax-H3-Turbo model specs (github.com/ModelTC/Minimax-H3-Turbo).
TURBO_ADAPTERS = {
    "minimax_h3_fl2v_turbo_4step_v0.1.safetensors": TurboAdapterSpec(steps=(4,), video_shift=12.0),
    "minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors": TurboAdapterSpec(steps=(8, 4), video_shift=12.0),
    "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors": TurboAdapterSpec(steps=(4,), video_shift=6.0),
    "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors": TurboAdapterSpec(steps=(8,), video_shift=6.0),
}


def _load_minimax_h3_components(pipe, model_name: str = "MiniMax-H3") -> None:
    """Load H3 components without requiring online metadata or a processor model config."""
    from huggingface_hub.constants import HF_HUB_OFFLINE

    specs = {
        name: pipe.get_component_spec(name)
        for name in pipe.pretrained_component_names
        if getattr(pipe, name, None) is None
    }
    specs = {name: spec for name, spec in specs.items() if spec.pretrained_model_name_or_path is not None}
    pipe.load_components(
        dtype=torch.bfloat16,
        # Diffusers' sharded loader checks this argument before model_info;
        # HF_HUB_OFFLINE alone does not set it on ComponentSpec.load().
        local_files_only=HF_HUB_OFFLINE,
        # H3's processor/ has tokenizer_config.json but no model config.json.
        # Select its tokenizer explicitly so Transformers does not require
        # AutoConfig before reading H3's vocabulary and added special tokens.
        tokenizer_type={"processor": "qwen2"},
    )
    missing = [name for name in specs if getattr(pipe, name, None) is None]
    if missing:
        # ModularPipeline logs component errors and continues with None. Stop
        # here rather than failing later in prompt encoding or VAE decoding.
        raise RuntimeError(
            f"{model_name} failed to load required components: {', '.join(missing)}. "
            "See the component loading errors above."
        )


def _minimax_h3_parallel_decode_clip(self, z: torch.Tensor) -> torch.Tensor:
    vae_group = get_vae_parallel_group()
    if vae_group.world_size == 1 or not self.use_tiling:
        return self._xfuser_original_decode_clip(z)

    height = z.shape[-2] * self.spatial_compression_ratio
    width = z.shape[-1] * self.spatial_compression_ratio
    y_indices, y_lengths, y_overlaps = self._split_tiles(
        height,
        self.tile_sample_min_height,
        self.tile_sample_min_overlap_height,
    )
    x_indices, x_lengths, x_overlaps = self._split_tiles(
        width,
        self.tile_sample_min_width,
        self.tile_sample_min_overlap_width,
    )

    ratio = self.spatial_compression_ratio
    tile_specs = [
        (y, tile_height, x, tile_width)
        for y, tile_height in zip(y_indices, y_lengths)
        for x, tile_width in zip(x_indices, x_lengths)
    ]
    local_tiles = {}
    for tile_index, (y, tile_height, x, tile_width) in enumerate(tile_specs):
        if tile_index % vae_group.world_size != vae_group.rank_in_group:
            continue
        tile = z[
            ...,
            y // ratio : y // ratio + tile_height // ratio,
            x // ratio : x // ratio + tile_width // ratio,
        ]
        local_tiles[tile_index] = self.decoder(self.post_quant_conv(tile)).contiguous()

    # Decode runs under the pipeline's float16 autocast, while the VAE
    # weights remain float32. Empty receive buffers must match that output
    # dtype. Cache it so we do not broadcast_object_list on every clip.
    output_dtype = getattr(self, "_xfuser_tile_decode_dtype", None)
    if output_dtype is None:
        if len(tile_specs) >= vae_group.world_size:
            output_dtype = next(iter(local_tiles.values())).dtype
        else:
            dtype_holder = [None]
            if vae_group.rank_in_group == 0:
                dtype_holder[0] = local_tiles[0].dtype
            vae_group.broadcast_object_list(dtype_holder, src=0)
            output_dtype = dtype_holder[0]
        self._xfuser_tile_decode_dtype = output_dtype

    rows = []
    tile_index = 0
    for tile_height in y_lengths:
        row = []
        for tile_width in x_lengths:
            owner = tile_index % vae_group.world_size
            if vae_group.rank_in_group == owner:
                decoded_tile = local_tiles[tile_index]
            else:
                decoded_tile = torch.empty(
                    (
                        z.shape[0],
                        self.decoder.out_channels,
                        z.shape[2] * self.decoder.patch_size_t,
                        tile_height,
                        tile_width,
                    ),
                    device=z.device,
                    dtype=output_dtype,
                )
            row.append(vae_group.broadcast(decoded_tile, src=owner))
            tile_index += 1
        rows.append(row)

    return self._stitch_tiles(rows, y_overlaps, x_overlaps)


def _minimax_h3_parallel_encode_clip(self, x: torch.Tensor) -> torch.Tensor:
    vae_group = get_vae_parallel_group()
    if vae_group.world_size == 1 or not self.use_tiling:
        return self._xfuser_original_encode_clip(x)

    y_indices, y_lengths, y_overlaps = self._split_tiles(
        x.shape[-2],
        self.tile_sample_min_height,
        self.tile_sample_min_overlap_height,
    )
    x_indices, x_lengths, x_overlaps = self._split_tiles(
        x.shape[-1],
        self.tile_sample_min_width,
        self.tile_sample_min_overlap_width,
    )
    tile_specs = [
        (y, tile_height, x_start, tile_width)
        for y, tile_height in zip(y_indices, y_lengths)
        for x_start, tile_width in zip(x_indices, x_lengths)
    ]
    # A rank without a tile of its own would not know the encoded tile shape.
    if len(tile_specs) < vae_group.world_size:
        return self._xfuser_original_encode_clip(x)

    world_size, rank = vae_group.world_size, vae_group.rank_in_group
    local_tiles = {
        index: self.quant_conv(self.encoder(x[..., y : y + height, x_start : x_start + width])).contiguous()
        for index, (y, height, x_start, width) in enumerate(tile_specs)
        if index % world_size == rank
    }
    # _split_tiles gives every tile along an axis the same length, so every
    # encoded tile has the shape of this rank's own.
    template = next(iter(local_tiles.values()))
    encoded = [
        vae_group.broadcast(
            local_tiles[index] if index % world_size == rank else torch.empty_like(template), src=index % world_size
        )
        for index in range(len(tile_specs))
    ]
    columns = len(x_lengths)
    rows = [encoded[start : start + columns] for start in range(0, len(encoded), columns)]

    ratio = self.spatial_compression_ratio
    return self._stitch_tiles(
        rows,
        [overlap // ratio for overlap in y_overlaps],
        [overlap // ratio for overlap in x_overlaps],
    )


def _record_cudagraph_on_first_call(compiled_forward):
    """Replay a once-per-request compiled forward as a CUDA graph from its first call on."""
    recorded = False

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        nonlocal recorded
        if not recorded:
            # A graph records on its second call. Make both happen in the first
            # call, which is the compile warmup, rather than in a timed run.
            torch.compiler.cudagraph_mark_step_begin()
            compiled_forward(hidden_states)
            recorded = True
        torch.compiler.cudagraph_mark_step_begin()
        # The result outlives the call, and the next replay reuses its buffer.
        return compiled_forward(hidden_states).clone()

    return forward


def install_minimax_h3_vae_tile_parallel(vae) -> None:
    """Distribute MiniMax-H3 spatial VAE tiles across the existing VAE ranks.

    DistVAE does not reimplement MiniMax-H3's clip/tile/stitch loops, so this
    keeps those native loops and only shards complete spatial tiles, for both
    encoding and decoding.
    """
    if getattr(vae, "_xfuser_tile_parallel", False):
        return

    vae._xfuser_original_decode_clip = vae._decode_clip
    vae._decode_clip = MethodType(_minimax_h3_parallel_decode_clip, vae)
    vae._xfuser_original_encode_clip = vae._encode_clip
    vae._encode_clip = MethodType(_minimax_h3_parallel_encode_clip, vae)
    vae._xfuser_tile_parallel = True
    log(
        "MiniMax-H3 parallel VAE enabled: distributing spatial encode and decode tiles "
        f"across {get_vae_parallel_group().world_size} ranks."
    )


def _patch_minimax_h3_text_encoder_broadcast(encoders=None) -> None:
    """Encode prompts on the first rank only and broadcast the embeddings.

    ``encoders`` is the modular pipeline's encoders module, whose
    ``get_qwen3vl_prompt_embeds`` gets patched; MiniMax-H3's by default.
    """
    if encoders is None:
        from diffusers.modular_pipelines.minimax_h3 import encoders

    if getattr(encoders, "_xfuser_broadcast_patched", False):
        return

    original_get_prompt_embeds = encoders.get_qwen3vl_prompt_embeds

    def distributed_get_prompt_embeds(
        text_encoder,
        processor,
        token_ids,
        vision_inputs=None,
        text_encoder_layer=50,
        device=None,
        dtype=None,
    ):
        world_group = get_world_group()
        if world_group.world_size == 1:
            return original_get_prompt_embeds(
                text_encoder,
                processor,
                token_ids,
                vision_inputs,
                text_encoder_layer=text_encoder_layer,
                device=device,
                dtype=dtype,
            )

        device = device or text_encoder.device
        dtype = dtype or text_encoder.dtype
        source_rank = world_group.first_rank
        metadata = [None]

        if world_group.rank == source_rank:
            prompt_embeds = original_get_prompt_embeds(
                text_encoder,
                processor,
                token_ids,
                vision_inputs,
                text_encoder_layer=text_encoder_layer,
                device=device,
                dtype=dtype,
            )
            metadata[0] = tuple(prompt_embeds.shape)

        torch.distributed.broadcast_object_list(
            metadata,
            src=source_rank,
            group=world_group.cpu_group,
        )
        if world_group.rank != source_rank:
            prompt_embeds = torch.empty(
                metadata[0],
                dtype=dtype,
                device=device,
            )

        torch.distributed.broadcast(
            prompt_embeds,
            src=source_rank,
            group=world_group.device_group,
        )
        return prompt_embeds

    encoders.get_qwen3vl_prompt_embeds = distributed_get_prompt_embeds
    encoders._xfuser_broadcast_patched = True


# build_row_timesteps gives every packed row one of four timesteps (generated
# video, generated audio, conditioning video, reference audio) and hands the
# transformer the distinct ones, so a step carries between one and four.
_MAX_DISTINCT_TIMESTEPS = 4


def _pad_timestep(timestep):
    """Give the timestep the same length on every denoising step.

    Its length is the number of distinct timesteps in the step, which varies
    along the denoising steps, and dynamo would recompile when it does. Padding
    to the most a step can carry keeps the shape static. The padding repeats
    the last timestep: ``timestep_indices`` never address the extra rows, and a
    repeated row cannot change the per-tensor activation scale of the FP8
    AdaLN projection that FP4 runs keep, so the real rows come out the same.

    A longer timestep, which build_row_timesteps cannot produce today, passes
    through unchanged: dynamo then recompiles once and treats the length as a
    dynamic size it can still guard on.
    """
    missing = _MAX_DISTINCT_TIMESTEPS - timestep.shape[0]
    if missing <= 0:
        return timestep
    return torch.cat((timestep, timestep[-1:].expand(missing)))


def _wrap_compiled_forward(transformer, original_forward, compiled_forward):
    """Do everything that has to happen outside the compiled region.

    Two jobs, both of which would otherwise force a recompile or a graph break:

    * give the timestep a fixed length, since a shape the graph sees must be
      settled before it;
    * prime VSA-H3's tile geometry, which is recovered from ``position_ids``
      *values*. That forces device syncs and cannot be traced, so
      ``fullgraph=True`` would reject it. It is constant for a run, so priming
      the cache here leaves the lookup inside ``forward`` as a branch that folds
      against the shape guards. Skipped for non-VSA-H3 backends.

    One ``signature.bind`` serves both, which is also what lets the timestep be
    found by name whether it arrived positionally or not.
    """
    signature = inspect.signature(original_forward)
    prime_vsa_h3 = getattr(transformer, "use_vsa_h3", False)

    def forward_outside_the_graph(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        timestep = bound.arguments.get("timestep")
        if isinstance(timestep, torch.Tensor) and timestep.dim() > 0:
            bound.arguments["timestep"] = _pad_timestep(timestep)
        if prime_vsa_h3:
            transformer.prepare_vsa_h3_metadata(
                bound.arguments["position_ids"],
                bound.arguments["video_indices"],
                bound.arguments["audio_indices"],
                bound.arguments["text_indices"],
            )
        return compiled_forward(*bound.args, **bound.kwargs)

    # The denoise block picks which layout fields to pass by inspecting
    # signature(transformer.forward), so the wrapper has to expose the real
    # parameter list rather than (*args, **kwargs).
    functools.update_wrapper(forward_outside_the_graph, original_forward)
    return forward_outside_the_graph


_LORA_A_SUFFIX = ".lora_A.default.weight"
_LORA_B_SUFFIX = ".lora_B.default.weight"
# Alpha the lightx2v adapters were trained with when the file does not record it (v0.1).
_DEFAULT_LORA_ALPHA = 8.0


def _resolve_lora_file(lora_path: str, weight_name: str | None) -> str:
    """Return a local safetensors file for ``--lora_path``/``--lora_weight_name``.

    ``lora_path`` is a file, a directory holding ``weight_name``, or a Hugging
    Face repository id that ``weight_name`` is downloaded from.
    """
    if os.path.isfile(lora_path):
        return lora_path
    if not weight_name:
        raise ValueError(f"--lora_weight_name is required when --lora_path ({lora_path}) is not a file.")
    if os.path.isdir(lora_path):
        return os.path.join(lora_path, weight_name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=lora_path, filename=weight_name)


def _merge_lora_into_transformer(transformer, lora_path: str, scale: float) -> None:
    """Fold a PEFT LoRA checkpoint into the transformer's Linear weights in place.

    Must run before ``fuse_qkv_projections`` (which replaces the ``to_q/k/v`` the
    adapter targets with a single ``to_qkv``) and before FP8 conversion, so the
    merged weights are what gets quantized. Each target gets
    ``W += (alpha / rank) * scale * (B @ A)``, matching PEFT's scaling, with
    ``alpha`` read from the file's metadata.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(lora_path, framework="pt") as handle:
        alpha = float((handle.metadata() or {}).get("alpha", _DEFAULT_LORA_ALPHA))
    state_dict = load_file(lora_path)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        if key.endswith(_LORA_A_SUFFIX):
            pairs.setdefault(key[: -len(_LORA_A_SUFFIX)], {})["A"] = tensor
        elif key.endswith(_LORA_B_SUFFIX):
            pairs.setdefault(key[: -len(_LORA_B_SUFFIX)], {})["B"] = tensor
        else:
            raise ValueError(f"Unexpected LoRA tensor {key!r} in {lora_path}.")

    merged = 0
    missing_modules, incomplete = [], []
    for name, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            incomplete.append(name)
            continue
        try:
            module = transformer.get_submodule(name)
        except AttributeError:
            missing_modules.append(name)
            continue
        lora_a, lora_b = ab["A"], ab["B"]
        rank = lora_a.shape[0]
        weight = module.weight
        delta = (lora_b.to(torch.float32) @ lora_a.to(torch.float32)) * (alpha / rank * scale)
        if delta.shape != tuple(weight.shape):
            raise ValueError(f"LoRA delta {tuple(delta.shape)} does not match {name} weight {tuple(weight.shape)}.")
        with torch.no_grad():
            weight.add_(delta.to(weight.dtype).to(weight.device))
        merged += 1
    if incomplete or missing_modules:
        raise ValueError(
            f"LoRA {lora_path} did not merge cleanly: "
            f"incomplete A/B pairs={incomplete[:3]}, unresolved modules={missing_modules[:3]} "
            f"({len(missing_modules)} total)."
        )
    log(f"Merged LoRA {os.path.basename(lora_path)} into {merged} modules (alpha={alpha}, scale={scale}).")


def _set_video_shift(scheduler, flow_shift: float | None) -> None:
    """Sample the video schedule with ``flow_shift``, or the checkpoint's shift when None."""
    scheduler.set_shift(scheduler.config.shift if flow_shift is None else flow_shift)


def _count_steps_as_forwards(scheduler) -> None:
    set_grid_points = scheduler.set_timesteps

    def set_timesteps(num_inference_steps, device=None):
        # MiniMaxH3Scheduler runs one step fewer than requested, so ask for one extra.
        set_grid_points(num_inference_steps + 1, device=device)
        scheduler.set_begin_index(0)

    scheduler.set_timesteps = set_timesteps


class MiniMaxH3DiffusionOutput(DiffusionOutput):
    def __init__(
        self,
        videos,
        audio,
        audio_sample_rate: int,
        pipe_args,
    ) -> None:
        super().__init__(videos=videos, pipe_args=pipe_args)
        self.audio = audio
        self.audio_sample_rate = audio_sample_rate


class MiniMaxH3TextEncoderMixin:
    """Qwen3-VL text encoder handling shared by the MiniMax-H3 family of runners:
    TP sharding over every rank, and streaming it from host memory under
    --enable_model_cpu_offload."""

    def _offload_resident_components(self) -> tuple[str, ...]:
        # Model offload moves only the text encoder: the transformer runs every step and is
        # quantized on the device, and the VAEs are small.
        names = (self._transformer_component_name, "vae", "audio_vae")
        return tuple(name for name in names if getattr(self.pipe, name, None) is not None)

    def _enable_cpu_offload(self) -> None:
        """Stream the text encoder from host memory under --enable_model_cpu_offload.

        ModularPipeline has no enable_model_cpu_offload, and the 63 GB Qwen3-VL encoder is the one
        component that runs once per request, so it is the one worth leaving on the host. Leaf-level
        group offload keeps its weights there and streams them in layer by layer, so nothing
        is copied back after encoding. _validate_config refuses the other offload modes.
        """
        if not self.config.enable_model_cpu_offload:
            return
        from diffusers.hooks import apply_group_offloading

        log(
            f"Enabling {self.settings.model_name} CPU offload: text encoder streamed from host, "
            "transformer and VAEs on device."
        )
        kwargs = self._group_offload_kwargs("leaf_level")
        if _npu_is_effective():
            # NPU: skip pin_memory for the 66G text encoder. pin_memory() stages a full
            # pinned copy through the CANN host allocator (aclrtMallocHost), which can
            # exhaust the driver's host-memory pool on a shared machine and is a CUDA H2D
            # optimization the NPU transfer path does not need. Unpinned group offload
            # streams the same layers on demand.
            kwargs["low_cpu_mem_usage"] = True
        apply_group_offloading(module=self.pipe.text_encoder, **kwargs)

    @staticmethod
    def _build_text_encoder_tp_plan(num_layers: int):
        from torch.distributed.tensor.parallel import (
            ColwiseParallel,
            RowwiseParallel,
        )

        plan = {}
        for layer_index in range(num_layers):
            prefix = f"layers.{layer_index}"
            plan.update(
                {
                    f"{prefix}.self_attn.q_proj": ColwiseParallel(),
                    f"{prefix}.self_attn.k_proj": ColwiseParallel(),
                    f"{prefix}.self_attn.v_proj": ColwiseParallel(),
                    f"{prefix}.self_attn.o_proj": RowwiseParallel(),
                    f"{prefix}.mlp.gate_proj": ColwiseParallel(),
                    f"{prefix}.mlp.up_proj": ColwiseParallel(),
                    f"{prefix}.mlp.down_proj": RowwiseParallel(),
                }
            )
        return plan

    def _parallelize_text_encoder(self, text_encoder) -> None:
        degree = self.config.text_encoder_tp_degree or 1
        if degree <= 1:
            return

        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor.parallel import parallelize_module

        world_group = get_world_group()
        if degree != world_group.world_size:
            raise ValueError(
                f"{self.settings.model_name} text encoder TP degree {degree} must match world size {world_group.world_size}."
            )

        device = get_device(world_group.local_rank)
        language_model = text_encoder.model.language_model
        if _npu_is_effective():
            # NPU: shard on the host before the device move. The CUDA branch below moves
            # the whole ~66 GB bf16 encoder to the device first and only then shards it,
            # which needs ~66 GB/rank of device memory during loading and OOMs once the
            # int8 transformer and the VAEs are already resident. Sharding on the host
            # keeps only the local 1/degree slice on the device (16.5 GB/rank at TP4).
            self._shard_text_encoder_on_host(text_encoder, degree)
            return
        text_encoder.to(device)
        mesh = DeviceMesh.from_group(world_group.device_group, device.type)
        parallelize_module(
            language_model,
            device_mesh=mesh,
            parallelize_plan=self._build_text_encoder_tp_plan(len(language_model.layers)),
            src_data_rank=None,
        )
        text_encoder._xfuser_tp_mesh = mesh
        log(f"Sharded {self.settings.model_name} Qwen3-VL text encoder with TP{degree}.")

    def _shard_text_encoder_on_host(self, text_encoder, degree) -> None:
        """NPU-only host-side TP sharding of the Qwen3-VL text encoder.

        The CUDA path moves the whole ~66 GB bf16 encoder to the device and only
        then shards it (``parallelize_module``), so loading needs ~66 GB/rank of
        device memory. On NPU the int8 transformer and the VAEs are already
        resident at that point and the move OOMs. Instead of moving the encoder
        first, every plan Linear is narrowed to its local 1/degree slice on the
        host and wrapped in a DTensor with exactly the mesh/placements
        ``parallelize_module`` would produce, so only the local shard is ever
        copied to the device and the full host copy is dropped as the parameter
        is replaced. ``parallelize_module`` is then re-applied to install the
        same prepare-input/to-local forward hooks the CUDA path gets (the
        parameters are already DTensors with matching placements, so the
        re-distribution is a no-op). Forward semantics are therefore identical:
        the TP all-reduce for the row-wise projections is carried by the DTensor
        collective communication, exactly as on the CUDA path.
        """
        from torch import nn
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.tensor import DTensor, Replicate, Shard
        from torch.distributed.tensor.parallel import (
            ColwiseParallel,
            RowwiseParallel,
            parallelize_module,
        )

        world_group = get_world_group()
        language_model = text_encoder.model.language_model
        mesh = DeviceMesh.from_group(world_group.device_group, "npu")
        plan = self._build_text_encoder_tp_plan(len(language_model.layers))
        rank_in_group = world_group.rank_in_group
        world_size = world_group.world_size

        def _local_dtensor(tensor, placement):
            # from_local copies only this local shard to the device (its device
            # move uses the mesh's device type); nn.Parameter resets the DTensor
            # to a leaf so parallelize_module's re-distribution is a no-op.
            return nn.Parameter(DTensor.from_local(tensor, mesh, [placement], run_check=False))

        for module_path, style in plan.items():
            try:
                submodule = language_model.get_submodule(module_path)
            except AttributeError:
                # Same skip behaviour as parallelize_module's fnmatch resolution:
                # a plan key that does not resolve is not sharded.
                continue
            weight = submodule.weight
            if isinstance(style, ColwiseParallel):
                # ColwiseParallel: weight [out, in] -> Shard(0); bias [out] -> Shard(0).
                shard_size = weight.shape[0] // world_size
                local_weight = weight.narrow(0, rank_in_group * shard_size, shard_size).contiguous()
                submodule.register_parameter("weight", _local_dtensor(local_weight, Shard(0)))
                if submodule.bias is not None:
                    local_bias = submodule.bias.narrow(0, rank_in_group * shard_size, shard_size).contiguous()
                    submodule.register_parameter("bias", _local_dtensor(local_bias, Shard(0)))
            elif isinstance(style, RowwiseParallel):
                # RowwiseParallel: weight [out, in] -> Shard(1); bias [out] -> Replicate.
                shard_size = weight.shape[1] // world_size
                local_weight = weight.narrow(1, rank_in_group * shard_size, shard_size).contiguous()
                submodule.register_parameter("weight", _local_dtensor(local_weight, Shard(1)))
                if submodule.bias is not None:
                    submodule.register_parameter("bias", _local_dtensor(submodule.bias, Replicate()))
            else:
                raise RuntimeError(f"Unsupported text encoder TP style {style!r}")

        parallelize_module(
            language_model,
            device_mesh=mesh,
            parallelize_plan=plan,
            src_data_rank=None,
        )
        # Move the non-plan parameters (embed_tokens, norms, ...) to the device; the
        # DTensor shards above are already there (from_local placed them).
        text_encoder.to(torch.device(f"npu:{world_group.local_rank}"))
        text_encoder._xfuser_tp_mesh = mesh
        log(f"Sharded {self.settings.model_name} Qwen3-VL text encoder with TP{degree}.")


@register_model("MiniMaxAI/MiniMax-H3")
@register_model("MiniMax-H3")
class xFuserMiniMaxH3Model(MiniMaxH3TextEncoderMixin, xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 56
    # Measured on the base checkpoint only; the variants keep the runner's compile mode.
    transformer_cudagraphs = True

    # diffusers 0.40.0 is the first release with native MiniMax-H3.
    min_diffusers_version = "0.40.0"

    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=124,
        num_inference_steps=50,
        num_hybrid_attn_high_precision_steps=5,
    )

    settings = ModelSettings(
        model_name="MiniMaxAI/MiniMax-H3",
        output_name="minimax_h3",
        model_output_type="video",
        fps=24,
        resolution_divisor=32,
        fp8_gemm_module_list=["transformer.transformer_blocks"],
        fp8_gemm_include_suffixes=("attn.to_qkv", "ff.net.0.proj"),
        fp4_gemm_module_list=["transformer.transformer_blocks"],
        int8_gemm_module_list=["transformer.transformer_blocks"],
        int8_gemm_include_suffixes=("attn.to_qkv", "ff.net.0.proj"),
        # Family-level NPU int8 (npu_quant_matmul) declaration. The whole
        # MiniMax-H3 transformer-block family (base + FastH3/Dense/V2/Turbo/VDN, via
        # deepcopy inheritance) shares the same int8 layer coverage; VDN-H3 is the
        # E2E-validated representative and the base-path registration is covered by
        # the int8 model-policy unit test. Ref2VA overrides this off (separate
        # transformer_ref pipeline, no int8_gemm_module_list). Models outside the
        # family (e.g. Wan) keep the flag off so their ROCm AITER-INT8 intent is
        # never routed to an untested NPU path.
        int8_npu_validated=True,
        fp8_precision_overrides=_FP4_FP8_BLOCKS,
        fp8_precision_override_suffixes=(
            "attn.to_out.0",
            "ff.net.2",
            "adaln_proj.linear",
        ),
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks"],
                "dtype": torch.bfloat16,
            },
        },
        valid_tasks=["t2va", "i2va", "l2va", "fl2va"],
    )

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        data_parallel_degree=False,
        text_encoder_tp_degree=True,
        use_cfg_parallel=False,
        use_parallel_vae=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        use_fp4_gemms=True,
        # NPU int8 w8a8 via npu_quant_matmul. Both flags are required — the
        # load contract needs (INT8, AITER) for the NPU backend and the config
        # validation gates on use_int8_gemms (base_model._validate_config). Gated on
        # _is_npu(): this int8 path is validated on NPU only, so GPU/ROCm must not
        # claim MiniMax-H3 int8 (the AITER 4-wave shape gate is ROCm-gfx950-only and
        # the torchao INT8 path was never validated for this model).
        use_int8_gemms=_is_npu(),
        use_aiter_int8_gemms=_is_npu(),
        use_hybrid_attn_schedule=True,
        supports_sol_attention_backends=True,
        enable_slicing=False,
        enable_tiling=False,
    )
    _transformer_component_name = "transformer"
    _warmup_num_inference_steps = 3
    _enable_fasth3_vsa = False
    supported_attn_backends = _H3_ATTN_BACKENDS

    def _customize_settings(self, config) -> None:
        super()._customize_settings(config)
        # Measured on the base checkpoint only; the hybrid schedule refuses a set --attention_backend.
        if type(self) is xFuserMiniMaxH3Model and not config.use_hybrid_attn_schedule:
            prefer_mha_v4(self.settings, "auto", gfx942=True)

    def _get_runtime_state_pipeline(self):
        if self._transformer_component_name == "transformer":
            return self.pipe
        return SimpleNamespace(transformer=getattr(self.pipe, self._transformer_component_name))

    def _deferred_device_components(self) -> tuple[str, ...]:
        # H3 4-card NPU load-time peak: the int8 transformer plus the TP-sharded text
        # encoder and the multi-rank comm state already fill a 910B3 card (measured:
        # transformer int8 ~40G + text encoder ~16.5G at TP4 ~= 59.4 GiB after placement).
        # The VAEs are only consumed at decode time, so keep them on the host during
        # placement and move them lazily just before the first decode. Guard config
        # for object.__new__-built test doubles that have no config.
        config = getattr(self, "config", None)
        if _npu_is_effective() and config is not None and (config.text_encoder_tp_degree or 1) > 1:
            return ("vae", "audio_vae")
        return ()

    def _onload_deferred_device_components(self) -> None:
        """Move the components placement left on the host onto this rank's device.

        Idempotent: the deferred VAEs land on the device for decode. Empty on every
        platform where _deferred_device_components returns (), so non-NPU runners never
        touch an NPU device string here.
        """
        for name in self._deferred_device_components():
            component = getattr(self.pipe, name, None)
            if component is not None:
                component.to(torch.device(f"npu:{get_world_group().local_rank}"))

    def _restore_deferred_steady_state(self) -> None:
        """Swap the deferred components back to the pre-decode placement.

        ``_decode_onload`` leaves the transformer on the host and the deferred VAEs
        on the device (it offloads the former to make room for the latter). A second
        denoise would then run the transformer on CPU and fail a device mismatch, so
        before each run swap them back: offload the VAEs first (freeing the card),
        then move the transformer back — restoring the placement the load step
        produced. No-op on the first run and on every platform where nothing is
        deferred.
        """
        if not self._deferred_device_components():
            return
        for name in self._deferred_device_components():
            component = getattr(self.pipe, name, None)
            if component is not None:
                component.to("cpu")
        transformer = getattr(self.pipe, self._transformer_component_name, None)
        if transformer is not None:
            transformer.to(torch.device(f"npu:{get_world_group().local_rank}"))
        if _npu_is_effective():
            # Release the cached blocks the offload left reserved so the
            # transformer's fresh device allocation cannot starve HCCL.
            torch.npu.empty_cache()

    def _install_deferred_decode_onload(self) -> None:
        """Onload the deferred VAEs at the first decode, after freeing the transformer.

        The int8 transformer plus the TP-sharded text encoder already fill a 910B3 card,
        so the VAEs cannot be resident alongside them. They stay on the host through
        encode+denoise and are moved just before the first VAE decode; the transformer,
        unused after the denoise loop ends, is offloaded first so the VAE fits. The text
        encoder stays resident: ModularPipeline.device returns the first component's
        device, so offloading it would flip _execution_device to CPU and break the later
        audio decode. Idempotent: a component's ``decode`` is wrapped at most once.
        """
        for name in self._deferred_device_components():
            component = getattr(self.pipe, name, None)
            if component is None or getattr(component, "_xfuser_deferred_decode", False):
                continue
            decode = getattr(component, "decode", None)
            if decode is None:
                continue

            def _decode_onload(*args, _decode=decode, **kwargs):
                transformer = getattr(self.pipe, self._transformer_component_name, None)
                if transformer is not None:
                    transformer.to("cpu")
                self._onload_deferred_device_components()
                if _npu_is_effective():
                    # The transformer offload drops ~40G of active memory but the caching
                    # allocator keeps it reserved, starving direct HCCL allocations (e.g.
                    # the output-owner all-reduce at save needs a fresh buffer). Release
                    # the cached blocks back to the device.
                    torch.npu.empty_cache()
                return _decode(*args, **kwargs)

            component.decode = _decode_onload
            component._xfuser_deferred_decode = True

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        if self.loader.replicated_broadcast_load():
            self.pipe.transformer.fuse_qkv_projections()
        # Under a Sol backend the token refiner runs on dense AITER (see the transformer wrapper).
        # Select it here, outside the compiled forward, which cannot import its kernel.
        runtime = get_runtime_state()
        if set(runtime.selected_attention_backends()) & _SOL_ATTN_BACKENDS:
            from xfuser.model_executor.models.transformers.transformer_minimax_h3 import REFINER_DENSE_BACKEND

            runtime._check_if_backend_compatible_with_current_configuration(REFINER_DENSE_BACKEND)
        # A backend that pools runs of consecutive tokens gets the video in curve order.
        if set(runtime.selected_attention_backends()) & _LOCAL_TOKEN_ORDER_BACKENDS:
            getattr(self.pipe, self._transformer_component_name).curve_order_video = True

    def _validate_config(self, config) -> None:
        if getattr(config, "memory_efficient_sharding", False) and config.fully_shard_degree > 1:
            raise ValueError("MiniMax-H3 does not support memory-efficient FSDP loading.")
        if config.task is None:
            if self.settings.valid_tasks == ["ref2va"]:
                config.task = "ref2va"
            elif len(config.input_images) == 0:
                config.task = "t2va"
            elif len(config.input_images) == 1:
                config.task = "i2va"
            else:
                config.task = "fl2va"
        super()._validate_config(config)
        if config.use_parallel_vae and config.vae_parallel_size > 0:
            raise ValueError(
                "MiniMax-H3 parallel VAE distributes spatial tiles across the "
                "existing model ranks and does not support dedicated VAE-only "
                "ranks; leave --vae_parallel_size at 0."
            )
        for backend in _selected_attention_backends(config):
            if backend == AttentionBackendType.AITER_FP8:
                if getattr(load_aiter(), "flash_attn_varlen_fp8_pertensor_func", None) is None:
                    reason = import_failure_reason("aiter") or "aiter has no flash_attn_varlen_fp8_pertensor_func"
                    raise RuntimeError(f"MiniMax-H3 FP8 attention requires AITER varlen FP8 flash attention: {reason}")

        ulysses_degree = config.ulysses_degree or 1
        if ulysses_degree not in _SUPPORTED_ULYSSES_DEGREES:
            raise ValueError(
                "MiniMax-H3 Ulysses degree must divide both 56 attention heads "
                "and the 64-row packed-sequence alignment. Supported values: "
                f"{sorted(_SUPPORTED_ULYSSES_DEGREES)}."
            )
        text_encoder_tp_degree = config.text_encoder_tp_degree or 1
        if text_encoder_tp_degree not in (1, ulysses_degree):
            raise ValueError(
                "MiniMax-H3 text encoder TP reuses the Ulysses ranks, so "
                "--text_encoder_tp_degree must be 1 or match --ulysses_degree."
            )
        if config.enable_sequential_cpu_offload or config.enable_group_cpu_offload:
            raise ValueError(
                "MiniMax-H3 supports CPU offload only through --enable_model_cpu_offload, "
                "which keeps the transformer and VAEs on the device and streams the text "
                "encoder from host memory."
            )
        # Every rank would pin its own host copy of the text encoder, which only the first rank
        # runs, and FSDP places the encoder on the device before offload is applied.
        if config.enable_model_cpu_offload and (ulysses_degree > 1 or config.fully_shard_degree > 1):
            raise ValueError(
                "MiniMax-H3 --enable_model_cpu_offload is for single-GPU runs. Multi-GPU runs "
                "shard the text encoder with --text_encoder_tp_degree instead."
            )
        if config.batch_size is not None or config.dataset_path is not None:
            raise ValueError(
                "MiniMax-H3 packs one request into one audiovisual sequence and "
                "does not support runner batching or dataset batching."
            )
        if config.task is not None and config.task not in _SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported MiniMax-H3 task {config.task!r}. Supported tasks: {sorted(_SUPPORTED_TASKS)}."
            )

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        if isinstance(args.get("prompt"), list) and len(args["prompt"]) == 1:
            args["prompt"] = args["prompt"][0]
        return args

    def _load_model(self):
        if (self.config.use_fp8_gemms or self.config.use_fp4_gemms) and self.loader.replicated_broadcast_load():
            raise ValueError(
                "MiniMax-H3 --memory_efficient_replicated_load does not support FP8/FP4 GEMMs: "
                "checkpoint materialization must finish before QKV fusion."
            )
        from diffusers import ModularPipeline
        from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
            xFuserMiniMaxH3Transformer3DWrapper,
        )

        workflow = "t2va" if self.config.task == "t2va" else "fl2va"
        log(f"Loading {self.settings.model_name} {workflow.upper()} components")
        if self.config.text_encoder_tp_degree <= 1:
            _patch_minimax_h3_text_encoder_broadcast()
        pipe = ModularPipeline.from_pretrained(
            self.settings.model_name,
            workflow=workflow,
        )
        init_kwargs = {
            "enable_fasth3_vsa": self._enable_fasth3_vsa,
            "attention_backend": _parse_attention_backend(
                getattr(self.config, "attention_backend", None),
                "attention backend",
            ),
        }
        if self.loader.replicated_broadcast_load():
            transformer = self.loader.load_transformer(
                xFuserMiniMaxH3Transformer3DWrapper,
                init_kwargs=init_kwargs,
            )
        else:
            transformer = xFuserMiniMaxH3Transformer3DWrapper.from_pretrained(
                self.settings.model_name,
                dtype=torch.bfloat16,
                **self.loader.checkpoint_request("transformer").from_pretrained_kwargs(),
                **init_kwargs,
            )
        pipe.update_components(transformer=transformer)
        _load_minimax_h3_components(pipe)
        if self.config.lora_path:
            _merge_lora_into_transformer(
                pipe.transformer,
                _resolve_lora_file(self.config.lora_path, self.config.lora_weight_name),
                scale=self.config.lora_scale,
            )
        # Keep checkpoint projections unfused until replicated weights are materialized.
        # _post_load_and_state_initialization performs fusion on that path.
        if not self.loader.replicated_broadcast_load():
            pipe.transformer.fuse_qkv_projections()
        pipe.text_encoder.lm_head = None
        self._parallelize_text_encoder(pipe.text_encoder)
        _count_steps_as_forwards(pipe.scheduler)
        _count_steps_as_forwards(pipe.audio_scheduler)
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompt = input_args["prompt"]
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MiniMax-H3 currently supports one prompt per request.")
            prompt = prompt[0]

        pipe_args = {
            "prompt": prompt,
            "height": input_args["height"],
            "width": input_args["width"],
            "num_frames": input_args["num_frames"],
            "num_inference_steps": input_args["num_inference_steps"],
            "generator": torch.Generator(device=get_device_name()).manual_seed(input_args["seed"]),
            "output_type": "pt",
        }
        _set_video_shift(self.pipe.scheduler, input_args.get("flow_shift"))
        images = input_args.get("input_images") or []
        task = input_args.get("task")
        if task is None:
            task = "t2va" if not images else ("i2va" if len(images) == 1 else "fl2va")
        if task == "t2va":
            if images:
                raise ValueError("T2VA does not accept input images.")
        elif task == "i2va":
            if len(images) != 1:
                raise ValueError("I2VA requires exactly one first-frame image.")
            pipe_args["image"] = images[0]
        elif task == "l2va":
            if len(images) != 1:
                raise ValueError("L2VA requires exactly one last-frame image.")
            pipe_args["last_image"] = images[0]
        else:
            if len(images) != 2:
                raise ValueError("FL2VA requires two input images: first frame followed by last frame.")
            pipe_args["image"] = images[0]
            pipe_args["last_image"] = images[1]

        self._restore_deferred_steady_state()
        self._install_deferred_decode_onload()
        state = self.pipe(
            **pipe_args,
        )
        videos = self._decoded_videos_to_frames(state.get("videos"))
        audio = state.get("audio")
        sampling_rate = int(state.get("sampling_rate"))
        return MiniMaxH3DiffusionOutput(
            videos=videos,
            audio=audio,
            audio_sample_rate=sampling_rate,
            pipe_args=input_args,
        )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        prompt = input_args["prompt"]
        if isinstance(prompt, list) and len(prompt) != 1:
            raise ValueError("MiniMax-H3 currently supports one prompt per request.")
        if input_args.get("negative_prompt") is not None:
            raise ValueError("MiniMax-H3 is guidance-distilled and does not accept a negative prompt.")

    def _get_vae_compile_mode(self) -> str:
        if PACKAGES_CHECKER._on_rdna4():
            return "default"
        return "reduce-overhead"

    def _compile_vae_decoder_blocks(self, vae) -> None:
        mode = self._get_vae_compile_mode()
        vae.compile_repeated_blocks(mode=mode, fullgraph=False)
        if mode in self.CUDAGRAPH_COMPILE_MODES:
            self._mark_cudagraph_steps(vae.decoder)
        log("MiniMax-H3 torch.compile enabled for repeated video VAE decoder blocks.")

    def _compile_audio_vae_decoder(self, audio_vae) -> None:
        mode = self._get_vae_compile_mode()
        decoder = audio_vae.decoder
        for module in decoder.modules():
            if hasattr(module, "weight_g"):
                torch.nn.utils.remove_weight_norm(module)
        compiled_forward = torch.compile(decoder.forward, mode=mode, fullgraph=False)
        if mode in self.CUDAGRAPH_COMPILE_MODES:
            decoder.forward = _record_cudagraph_on_first_call(compiled_forward)
        else:
            decoder.forward = compiled_forward
        log("MiniMax-H3 torch.compile enabled for the audio VAE decoder.")

    def _compile_model(self, input_args: dict) -> None:
        mode = self._get_compile_mode()
        vae = getattr(self.pipe, "vae", None)
        if vae is not None:
            self._compile_vae_decoder_blocks(vae)
        audio_vae = getattr(self.pipe, "audio_vae", None)
        if audio_vae is not None:
            self._compile_audio_vae_decoder(audio_vae)

        if self.config.fully_shard_degree > 1:
            super()._compile_model(input_args)
            return
        self._enable_compute_comm_overlap()
        transformer = getattr(self.pipe, self._transformer_component_name)
        use_hybrid = get_runtime_state().has_attention_schedule()
        original_forward = transformer.forward
        compiled_forward = torch.compile(
            original_forward,
            **usp_sdma.compile_kwargs(self._transformer_compile_mode(mode, use_hybrid), transformer),
            fullgraph=not use_hybrid,
        )

        # Padding the timestep to a fixed length fixes a recompile: it avoids
        # more than one graph realizing after compile-warmup.
        transformer.forward = _wrap_compiled_forward(transformer, original_forward, compiled_forward)
        compile_args = copy.deepcopy(input_args)
        if not get_runtime_state().has_attention_schedule():
            compile_args["num_inference_steps"] = self._warmup_num_inference_steps
        self._run_timed_pipe(compile_args)

    def _transformer_compile_mode(self, mode: str, use_hybrid: bool) -> str:
        """CUDA graphs for the transformer; the video VAE decoder's mode comes from _get_vae_compile_mode."""
        if not self.transformer_cudagraphs or use_hybrid or PACKAGES_CHECKER._on_rdna4():
            return mode
        return usp_sdma.compile_mode("reduce-overhead")

    def _records_cudagraphs(self) -> bool:
        if self.config.fully_shard_degree > 1:
            return super()._records_cudagraphs()
        mode = self._transformer_compile_mode(self._get_compile_mode(), get_runtime_state().has_attention_schedule())
        return mode in self.CUDAGRAPH_COMPILE_MODES

    def _run_warmup_calls(self, input_args: dict) -> None:
        if not self.config.warmup_calls:
            return
        log(f"Warming up MiniMax-H3 with {self.config.warmup_calls} {self._warmup_num_inference_steps}-step calls...")
        warmup_args = copy.deepcopy(input_args)
        warmup_args["num_inference_steps"] = self._warmup_num_inference_steps
        for iteration in range(self.config.warmup_calls):
            log(f"Warmup iteration {iteration + 1}/{self.config.warmup_calls}")
            self._run_timed_pipe(warmup_args)
        log("Warmup complete.")

    @staticmethod
    def _decoded_videos_to_frames(videos) -> list[torch.Tensor]:
        # postprocess_video(output_type="np") copies the float video to the host
        # and transposes it there. At 768x1344x124 that is a 1.43 GiB transfer
        # plus a single-threaded 1.43 GiB NumPy transpose with the GPU idle.
        # Quantizing and transposing on the device makes it a 366 MiB transfer
        # already in the [F, H, W, C] layout encode_video_with_audio wants.
        frames = []
        for video in videos:
            if video.dtype != torch.uint8:
                video = video.float().mul(255).round_().clamp_(0, 255)
                video = video.to(torch.uint8)
            frames.append(video.permute(0, 2, 3, 1).contiguous().cpu())
        return frames

    @staticmethod
    def _video_to_uint8(video) -> torch.Tensor:
        if isinstance(video, torch.Tensor):
            if video.dtype == torch.uint8:
                return video.cpu()
            video = video.detach().float().cpu().numpy()
        if isinstance(video, list):
            video = np.stack([np.asarray(frame) for frame in video])
        if video.dtype != np.uint8:
            video = (video * 255.0).round().clip(0, 255).astype("uint8")
        return torch.from_numpy(video)

    def save_output(self, output: DiffusionOutput) -> None:
        audio = output.audio
        if isinstance(audio, list):
            audio_items = audio
        elif isinstance(audio, torch.Tensor) and audio.ndim >= 3:
            audio_items = list(audio)
        else:
            audio_items = [audio]

        for index, (video, pipe_args) in enumerate(output.get_outputs()):
            video = self._video_to_uint8(video)
            audio_item = audio_items[min(index, len(audio_items) - 1)]
            if not isinstance(audio_item, torch.Tensor):
                audio_item = torch.as_tensor(audio_item)
            output_name = self.get_output_name(pipe_args)
            output_path = f"{self.config.output_directory}/{output_name}_{index}.mp4"
            encode_video_with_audio(
                video,
                audio=audio_item.float().cpu(),
                audio_sample_rate=output.audio_sample_rate,
                fps=self.settings.fps,
                output_path=output_path,
            )
            log(f"Output video with audio saved to {output_path}")


@register_model(FASTH3_V1_DATAFREE_MODEL_ID)
@register_model("FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-Synthetic-Step1300")
@register_model("FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-Synthetic-Step1900")
@register_model("FastH3")
class xFuserFastH3Model(xFuserMiniMaxH3Model):
    """FastH3 Preview v1 runner.

    Transformer attention goes through USP's backend selector.
    ``TRITON_VSA_H3`` is the default and runs the sparse-distilled VSA-H3
    kernel; ``FLEX_VSA_H3`` runs the same selection through FlexAttention;
    other MiniMax-H3 backends stay dense when selected explicitly.
    """

    load_support = LoadSupport()

    transformer_cudagraphs = False

    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=124,
        num_inference_steps=4,
    )

    settings = copy.deepcopy(xFuserMiniMaxH3Model.settings)
    settings.model_name = FASTH3_V1_DATAFREE_MODEL_ID
    settings.output_name = "fasth3"
    settings.valid_tasks = ["t2va"]
    settings.default_attention_backend = AttentionBackendType.TRITON_VSA_H3.name

    _warmup_num_inference_steps = 4
    _enable_fasth3_vsa = True
    supported_attn_backends = _H3_ATTN_BACKENDS | _FASTH3_ATTN_BACKENDS

    def _customize_settings(self, config) -> None:
        super()._customize_settings(config)
        # Use the caller-supplied HF ID so variant weights load correctly.
        # Fall back to the primary DataFree checkpoint for short aliases ("FastH3").
        if config.model in FASTH3_V1_MODEL_IDS:
            self.settings.model_name = config.model

    def _validate_config(self, config) -> None:
        backend = _parse_attention_backend(config.attention_backend, "attention backend")
        if backend in VSA_H3_BACKENDS:
            if config.use_hybrid_attn_schedule:
                raise ValueError(
                    "VSA-H3 runs on every transformer step and does not support xDiT's hybrid attention schedule."
                )
        super()._validate_config(config)

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if input_args["num_inference_steps"] != 4:
            raise ValueError(
                f"FastH3 Preview v1 requires 4 transformer forwards, got {input_args['num_inference_steps']}."
            )


@register_model(FASTH3_V1_DENSE_DATAFREE_MODEL_ID)
@register_model("FastH3-Dense")
class xFuserFastH3DenseModel(xFuserFastH3Model):
    """FastH3 Preview v1 Dense-DataFree runner.

    The dense ablation was distilled without VSA, so its checkpoint carries no
    ``to_gate_compress`` weights and attention stays dense on whichever
    MiniMax-H3 backend is selected. Like MiniMax-H3 it declares no default
    backend.
    """

    settings = copy.deepcopy(xFuserFastH3Model.settings)
    settings.model_name = FASTH3_V1_DENSE_DATAFREE_MODEL_ID
    settings.output_name = "fasth3_dense"
    settings.default_attention_backend = None

    _enable_fasth3_vsa = False
    supported_attn_backends = _H3_ATTN_BACKENDS

    def _validate_config(self, config) -> None:
        # Skip V1's VSA/hybrid-schedule check: no VSA backend is supported here,
        # and dense attention works with the hybrid schedule.
        xFuserMiniMaxH3Model._validate_config(self, config)


@register_model(FASTH3_V2_MODEL_ID)
class xFuserFastH3V2Model(xFuserFastH3Model):
    """FastH3 V2 runner. Same VSA-H3 attention backend as V1 but trained for 8
    transformer forwards."""

    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=124,
        num_inference_steps=8,
    )

    settings = copy.deepcopy(xFuserFastH3Model.settings)
    settings.model_name = FASTH3_V2_MODEL_ID
    settings.output_name = "fasth3_v2"

    _warmup_num_inference_steps = 8

    def _validate_args(self, input_args: dict) -> None:
        # Skip the V1 step-count check; delegate to xFuserMiniMaxH3Model.
        xFuserMiniMaxH3Model._validate_args(self, input_args)
        if input_args["num_inference_steps"] != 8:
            raise ValueError(f"FastH3 V2 requires 8 transformer forwards, got {input_args['num_inference_steps']}.")


@register_model("MiniMax-H3-Turbo")
class xFuserMiniMaxH3TurboModel(xFuserMiniMaxH3Model):
    """MiniMax-H3 with a lightx2v Turbo LoRA fused into the base transformer.

    The adapter comes from ``--lora_path``/``--lora_weight_name`` and defaults to
    the 8-step 768p FL2VA adapter. For the adapters in ``TURBO_ADAPTERS`` the step
    count and video shift default to their published values and other step counts
    are refused; any other adapter needs ``--num_inference_steps`` and ``--flow_shift``.
    """

    load_support = LoadSupport()

    transformer_cudagraphs = False

    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=124,
        num_inference_steps=8,
        flow_shift=6.0,
    )

    settings = copy.deepcopy(xFuserMiniMaxH3Model.settings)
    settings.output_name = "minimax_h3_turbo"
    capabilities = dataclasses.replace(
        xFuserMiniMaxH3Model.capabilities,
        supports_lora=True,
        supports_lora_with_quantized_gemms=True,
    )

    def _customize_settings(self, config) -> None:
        super()._customize_settings(config)
        if not config.lora_path:
            config.lora_path = TURBO_LORA_REPO
            config.lora_weight_name = TURBO_DEFAULT_WEIGHT_NAME
        self._adapter_name = config.lora_weight_name or os.path.basename(config.lora_path)
        self._adapter_spec = TURBO_ADAPTERS.get(self._adapter_name)
        spec = self._adapter_spec
        self.default_input_values = dataclasses.replace(
            self.default_input_values,
            num_inference_steps=spec.steps[0] if spec else None,
            flow_shift=spec.video_shift if spec else None,
        )

    def _validate_config(self, config) -> None:
        if not config.lora_weight_name and not os.path.isfile(config.lora_path):
            raise ValueError(f"--lora_weight_name is required when --lora_path ({config.lora_path}) is not a file.")
        if self._adapter_name.startswith("minimax_h3_ref2v"):
            raise ValueError(f"{self._adapter_name} is a Ref2VA adapter; MiniMax-H3-Turbo runs the FL2VA transformer.")
        super()._validate_config(config)

    def _validate_args(self, input_args: dict) -> None:
        steps = input_args["num_inference_steps"]
        if self._adapter_spec is None:
            if steps is None or input_args.get("flow_shift") is None:
                raise ValueError(
                    f"{self._adapter_name} has no published Turbo settings; "
                    "pass --num_inference_steps and --flow_shift for it."
                )
        elif steps not in self._adapter_spec.steps:
            raise ValueError(
                f"{self._adapter_name} is distilled for {' or '.join(map(str, self._adapter_spec.steps))} "
                f"transformer forwards, got {steps}."
            )
        super()._validate_args(input_args)


VDN_H3_MODEL_ID = "OpenVDN/vdn-minimax-h3"
# The materialized VDN transformer (base H3 + folded LoRA + linear branch) in
# diffusers layout. Produced by scripts/vdn/materialize_transformer.py.
VDN_H3_TRANSFORMER_DIR_ENV = "VDN_H3_TRANSFORMER_DIR"


@register_model(VDN_H3_MODEL_ID)
@register_model("VDN-H3")
class xFuserVDNMiniMaxH3Model(xFuserMiniMaxH3Model):
    """VDN-H3 (Video DeltaNet MiniMax-H3) runner.

    Reuses the base MiniMax-H3 modular pipeline (scheduler, VAEs, Qwen3-VL text
    encoder), but swaps the transformer for the VDN hybrid-attention wrapper
    loaded from a materialized VDN transformer dir. Supports Ulysses sequence
    parallelism (head-sharded attention) and torch.compile of each repeated
    transformer block (fullgraph=True); the packed-layout geometry is primed from
    position_ids in an eager forward pre-hook outside the compiled blocks.
    """

    load_support = LoadSupport()

    # Compiles its blocks in _compile_model below, outside _transformer_compile_mode.
    transformer_cudagraphs = False

    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=124,
        # stage-dmd-step-250 is the 8-NFE distill. num_inference_steps counts
        # transformer forwards (_count_steps_as_forwards), so 8 forwards use the
        # 9-point sigma grid that the model card's num_inference_steps=9 means.
        num_inference_steps=8,
    )

    settings = copy.deepcopy(xFuserMiniMaxH3Model.settings)
    # Pipeline components (scheduler / VAEs / text encoder) come from the base
    # H3 repo; only the transformer is VDN-specific.
    settings.model_name = "MiniMaxAI/MiniMax-H3"
    settings.output_name = "vdn_minimax_h3"
    settings.valid_tasks = ["t2va"]
    # VDN-H3 runs FP8 on all five transformer-block linear types, not the base
    # H3 two-layer allowlist. The extra three (window/linear-branch outputs and
    # the FFN down projection) measured -0.44 s on example_2 (345f, 8x MI355X)
    # with same-seed PSNR/SSIM against bf16 inside the two-layer band.
    settings.fp8_gemm_include_suffixes = (
        "attn.to_qkv",  # fused Q/K/V projection
        "ff.net.0.proj",  # SwiGLU up/gate projection
        "attn.to_out.0",  # window-attention output projection
        "attn.to_out_linear",  # linear-attention (Video-Delta) output projection
        "ff.net.2",  # FFN down projection
    )
    # INT8 converts every transformer-block linear (including the huge adaln_proj.linear,
    # QKV and FFN projections) EXCEPT the VDN linear_branch's custom gate subtrees, whose
    # forward reads ``self.down.weight`` / ``self.up.weight`` directly (they must stay
    # nn.Linear). Converting adaln_proj matters: it is the single largest weight (~24 GiB
    # bf16) and leaving it bf16 makes the model exceed one 64G card.
    settings.int8_gemm_include_suffixes = None
    settings.int8_gemm_exclude_substrings = (
        "attn.linear_attention",  # VDNFrameAlpha (alpha.down/up read .weight) + siblings
        "attn.softmax_gate",  # VDNSoftmaxGate (small, custom)
    )

    # FSDP / fp4 / hybrid-attn schedule off. Ulysses is supported via the VDN
    # processor's head-sharded all-to-all path (per-head FLOP split, correct on
    # N GPUs). FP8 GEMMs are opt-in via --gemm_quantization fp8.
    # ModelCapabilities is frozen, so build one via replace().
    capabilities = dataclasses.replace(
        xFuserMiniMaxH3Model.capabilities,
        ulysses_degree=True,
        fully_shard_degree=False,
        use_fp8_gemms=True,
        use_fp4_gemms=False,
        use_hybrid_attn_schedule=False,
        # The window executor serves none of the Sol rows; see _VDN_SUPPORTED_ATTN_BACKENDS.
        supports_sol_attention_backends=False,
    )

    supported_attn_backends = _VDN_SUPPORTED_ATTN_BACKENDS

    def _resolve_window_backend(self) -> str:
        """Pick the window varlen kernel: --vdn_window_backend wins, else derive
        it from --attention_backend (SDPA/AITER/AITER_FP8), defaulting to SDPA."""
        override = getattr(self.config, "vdn_window_backend", None)
        if override:
            return override
        backend = _parse_attention_backend(getattr(self.config, "attention_backend", None), "attention backend")
        return _VDN_WINDOW_BACKEND_FOR_ATTENTION.get(backend, "sdpa")

    def _vdn_transformer_dir(self) -> str:
        import os

        # Prefer the explicit CLI/config argument, then fall back to the env var
        # for backward compatibility.
        directory = getattr(self.config, "vdn_transformer_dir", None) or os.environ.get(VDN_H3_TRANSFORMER_DIR_ENV)
        if not directory:
            raise RuntimeError(
                "VDN-H3 needs the materialized transformer dir. Run "
                "scripts/vdn/materialize_transformer.py, then pass "
                "--vdn_transformer_dir <dir> (or set "
                f"${VDN_H3_TRANSFORMER_DIR_ENV})."
            )
        if not os.path.isdir(os.path.join(directory, "transformer")):
            raise RuntimeError(
                f"${VDN_H3_TRANSFORMER_DIR_ENV}={directory!r} has no transformer/ "
                "subfolder; point it at the materializer output directory."
            )
        return directory

    def _validate_args(self, input_args: dict) -> None:
        xFuserMiniMaxH3Model._validate_args(self, input_args)
        if input_args["num_inference_steps"] != 8:
            raise ValueError(
                "VDN-H3 stage-dmd-step-250 requires 8 transformer forwards (9 sigma grid "
                "points; the model card's diffusers num_inference_steps=9 is "
                f"num_inference_steps=8 here). Got num_inference_steps={input_args['num_inference_steps']}."
            )

    def _load_model(self):
        from diffusers import ModularPipeline
        from xfuser.model_executor.models.transformers.vdn_minimax_h3.transformer import (
            xFuserMiniMaxH3VDNTransformer3DWrapper,
        )
        from xfuser.model_executor.models.transformers.vdn_minimax_h3.window_softmax import (
            set_window_backend,
        )

        vdn_dir = self._vdn_transformer_dir()
        set_window_backend(self._resolve_window_backend())
        workflow = "t2va" if self.config.task == "t2va" else "fl2va"
        log(f"Loading VDN-H3 {workflow.upper()} components (transformer: {vdn_dir})")
        if self.config.text_encoder_tp_degree <= 1:
            _patch_minimax_h3_text_encoder_broadcast()
        pipe = ModularPipeline.from_pretrained(
            self.settings.model_name,
            workflow=workflow,
        )
        transformer = xFuserMiniMaxH3VDNTransformer3DWrapper.from_pretrained(
            vdn_dir,
            subfolder="transformer",
            dtype=torch.bfloat16,
            attention_backend=_parse_attention_backend(
                getattr(self.config, "attention_backend", None),
                "attention backend",
            ),
        )
        pipe.update_components(transformer=transformer)
        _load_minimax_h3_components(pipe)
        pipe.transformer.fuse_qkv_projections()
        # The fused to_qkv projections are new modules, created in training mode.
        pipe.transformer.eval()
        pipe.text_encoder.lm_head = None
        self._parallelize_text_encoder(pipe.text_encoder)
        # MiniMaxH3Scheduler runs one step fewer than requested, so count
        # scheduler steps as transformer forwards -- same as the base H3 and
        # Ref2VA runners.
        _count_steps_as_forwards(pipe.scheduler)
        _count_steps_as_forwards(pipe.audio_scheduler)
        return pipe

    def _compile_model(self, input_args: dict) -> None:
        # The VDN attention primes its packed-layout geometry from position_ids
        # *values* in an eager forward pre-hook (device reads), so it stays eager.
        # The blocks do no device-value reads, so each repeated block compiles as
        # one full graph. Compiling transformer.forward instead puts all blocks in
        # one graph, which compiled 2.3x slower and ran slower on 8x MI355X.
        mode = self._get_compile_mode()
        vae = getattr(self.pipe, "vae", None)
        if vae is not None:
            vae.compile_repeated_blocks(mode=mode, fullgraph=False)
            log("VDN-H3: compiled video VAE decoder blocks.")

        if self.config.fully_shard_degree > 1:
            # Sharded compile path not validated for VDN yet; keep transformer
            # eager rather than risk an FSDP + hybrid-attention interaction.
            log("VDN-H3: fully_shard_degree>1, keeping transformer eager (sharded compile not validated).")
            return

        self._enable_compute_comm_overlap()
        transformer = getattr(self.pipe, self._transformer_component_name)
        transformer.compile_repeated_blocks(mode=mode, fullgraph=True)
        compile_args = copy.deepcopy(input_args)
        compile_args["num_inference_steps"] = self._warmup_num_inference_steps
        self._run_timed_pipe(compile_args)
        log("VDN-H3: compiled repeated transformer blocks (fullgraph=True).")


@register_model("MiniMax-H3-Ref2VA")
class xFuserMiniMaxH3Ref2VAModel(xFuserMiniMaxH3Model):
    transformer_cudagraphs = False
    # The reference workflow shares the modular loading and QKV-fusion limitation.
    load_support = LoadSupport(
        meta_transformers=(),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.NONE,
    )

    _transformer_component_name = "transformer_ref"
    settings = ModelSettings(
        model_name="MiniMaxAI/MiniMax-H3",
        output_name="minimax_h3_ref2va",
        model_output_type="video",
        fps=24,
        resolution_divisor=32,
        fp8_gemm_module_list=["transformer_ref.transformer_blocks"],
        fp8_gemm_include_suffixes=("attn.to_qkv", "ff.net.0.proj"),
        fp4_gemm_module_list=["transformer_ref.transformer_blocks"],
        int8_gemm_include_suffixes=("attn.to_qkv", "ff.net.0.proj"),
        fp8_precision_overrides=_FP4_FP8_BLOCKS,
        fp8_precision_override_suffixes=(
            "attn.to_out.0",
            "ff.net.2",
            "adaln_proj.linear",
        ),
        fsdp_strategy={
            "transformer_ref": {
                "wrap_attrs": ["transformer_blocks"],
                "dtype": torch.bfloat16,
            },
        },
        valid_tasks=["ref2va"],
    )

    # Ref2VA runs a separate transformer_ref pipeline whose int8 conversion is not
    # implemented (no int8_gemm_module_list) and never validated on NPU, so its int8
    # capability is off on every platform. Keeping the base capability would let
    # --gemm_quantization int8 pass config validation and fail only later at load
    # (the selection layer's int8_npu_validated filter), a two-level mismatch.
    capabilities = dataclasses.replace(
        xFuserMiniMaxH3Model.capabilities,
        use_int8_gemms=False,
        use_aiter_int8_gemms=False,
    )

    def _load_model(self):
        from diffusers import ModularPipeline
        from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
            xFuserMiniMaxH3Transformer3DWrapper,
        )

        log(f"Loading {self.settings.model_name} Ref2VA components")
        if self.config.text_encoder_tp_degree <= 1:
            _patch_minimax_h3_text_encoder_broadcast()
        pipe = ModularPipeline.from_pretrained(
            self.settings.model_name,
            workflow="ref2va",
        )
        transformer = xFuserMiniMaxH3Transformer3DWrapper.from_pretrained(
            self.settings.model_name,
            dtype=torch.bfloat16,
            **self.loader.checkpoint_request("transformer_ref").from_pretrained_kwargs(),
            attention_backend=_parse_attention_backend(
                getattr(self.config, "attention_backend", None),
                "attention backend",
            ),
        )
        pipe.update_components(transformer_ref=transformer)
        _load_minimax_h3_components(pipe)
        pipe.transformer_ref.fuse_qkv_projections()
        pipe.text_encoder.lm_head = None
        self._parallelize_text_encoder(pipe.text_encoder)
        _count_steps_as_forwards(pipe.scheduler)
        _count_steps_as_forwards(pipe.audio_scheduler)
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

        prompt = input_args["prompt"]
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MiniMax-H3 Ref2VA supports one prompt per request.")
            prompt = prompt[0]

        images = input_args.get("input_images") or []
        if not images:
            raise ValueError("MiniMax-H3 Ref2VA currently requires at least one image reference.")
        references = [MiniMaxH3ImageReference(image=image) for image in images]
        self._restore_deferred_steady_state()
        self._install_deferred_decode_onload()
        state = self.pipe(
            prompt=prompt,
            references=references,
            height=input_args["height"],
            width=input_args["width"],
            num_frames=input_args["num_frames"],
            num_inference_steps=input_args["num_inference_steps"],
            generator=torch.Generator(device=get_device_name()).manual_seed(input_args["seed"]),
            output_type="pt",
        )
        return MiniMaxH3DiffusionOutput(
            videos=self._decoded_videos_to_frames(state.get("videos")),
            audio=state.get("audio"),
            audio_sample_rate=int(state.get("sampling_rate")),
            pipe_args=input_args,
        )

    def _validate_args(self, input_args: dict) -> None:
        xFuserModel._validate_args(self, input_args)
        if input_args.get("negative_prompt") is not None:
            raise ValueError("MiniMax-H3 is guidance-distilled and does not accept a negative prompt.")
        if not input_args.get("input_images"):
            raise ValueError("MiniMax-H3 Ref2VA currently requires image references through --input_images.")
