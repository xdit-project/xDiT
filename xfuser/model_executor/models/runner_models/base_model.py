import abc
import torch
import copy
import json
import os
from math import gcd
from PIL.Image import Image
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Generator, Union
from dataclasses import dataclass, field, replace
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils._pytree import tree_map_only
import diffusers
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import load_image
import numpy as np
from xfuser.compat import is_diffusers_import_error
from xfuser.config import xFuserArgs
from xfuser.config.ulysses_a2a import UlyssesA2AConfig
from xfuser.envs import (
    PACKAGES_CHECKER,
    _is_hip,
    _is_cuda,
    _is_npu,
    bind_group_norm,
    get_device,
    get_timing_module,
)
from xfuser.core.utils.outputs_equal import outputs_equal
from xfuser.core.utils.video_utils import encode_video
from xfuser.logger import warn_once
from xfuser.core.utils.runner_utils import (
    log,
    log_error,
    logger,
    load_dataset_prompts,
    rgetattr,
)
from xfuser.model_executor.models.runner_models.image_postprocess import enable_fast_pil_postprocess
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.layers.transposed_linear import prefers_untransposed_weights, transpose_plain_linears
from xfuser.model_executor.pipelines.base_pipeline import xFuserPipelineBaseWrapper
from xfuser.model_executor.models.runner_models.vae_manager import (
    VAEManager,
    validate_vae_config,
)

from xfuser.model_executor.cache.presets import (
    DBCachePreset,
    DBCacheSettings,
    ModelCacheConfig,
)
from xfuser.core.cache_manager.cache_manager import get_cache_manager
from xfuser.core.spectral_progressive_diffusion import StagePlanner, StageSettings
from xfuser.core.spectral_progressive_diffusion.hooks import spd_request
from xfuser.core.distributed import (
    get_world_group,
    get_model_replica_group,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_classifier_free_guidance_rank,
    get_pipeline_parallel_world_size,
    get_pp_group,
    is_pipeline_first_stage,
    initialize_runtime_state,
    get_runtime_state,
    runtime_state_is_initialized,
    init_distributed_environment,
)
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import GFX950, GFX950_OR_GFX942
from xfuser.core.attention.requirements import PARAM, device_arch
from xfuser.core.attention.spec import AttentionBackendType, Sparsity
from xfuser.core.distributed.fp8_comms import setup_fp8_comms, validate_fp8_comms_config
from xfuser.core.distributed.attention_schedule import (
    AttentionSchedule,
    GemmPrecisionSchedule,
    create_hybrid_attn_schedule,
    create_hybrid_gemm_schedule,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    LoadRoute,
)
from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
    apply_fp8_override_cli_to_settings,
)
from xfuser.model_executor.pipefusion import (
    pipefusion_recompile_limit,
    record_pipefusion_stage_calls,
    replay_pipefusion_stage_calls,
)

packages_info = PACKAGES_CHECKER.get_packages_info()


def _profiler_device_activities() -> list:
    """The profiler activity pair for the effective device (NPU or CUDA)."""
    if _is_npu():
        try:
            import torch_npu.profiler as _npu_profiler

            return [ProfilerActivity.CPU, _npu_profiler.ProfilerActivity.NPU]
        except Exception:
            pass
    return [ProfilerActivity.CPU, ProfilerActivity.CUDA]


if TYPE_CHECKING:
    from xfuser.interface.outputs import ModelOutput

MODEL_REGISTRY = {}

# Value for min_diffusers_version when a model needs diffusers symbols that no release
# ships yet, so the only way to run it is a source install of diffusers. Distinct from
# None, which means no particular floor is known.
DIFFUSERS_FROM_SOURCE = "source"


# Per-platform overrides of registered names: (platform, name) -> runner class. The registry above stays the same on
# every host (docs, registry-wide tests); platform_model_registry applies the overrides of the platform the run is on.
PLATFORM_MODEL_REGISTRY: Dict[Tuple[str, str], type] = {}


def register_model(name: str, *, platform: Optional[str] = None) -> Callable:
    """Decorator to register a model in the registry; with `platform` ("rocm"), as that platform's runner for a name
    another runner registers."""

    def decorator(cls):
        if platform is None:
            MODEL_REGISTRY[name] = cls
        else:
            PLATFORM_MODEL_REGISTRY[(platform, name)] = cls
        return cls

    return decorator


def platform_model_registry() -> dict:
    """MODEL_REGISTRY with the overrides of the platform the run is on (checked on each call, not at import): what the
    runner, the engine and the CLI select models from."""
    if not _is_hip():
        return MODEL_REGISTRY
    return {
        **MODEL_REGISTRY,
        **{name: cls for (platform, name), cls in PLATFORM_MODEL_REGISTRY.items() if platform == "rocm"},
    }


# Derived from the backend specs rather than listed here: each backend declares
# its sparsity strategy, so adding one cannot miss these sets.
_SPARSE_ATTENTION_BACKENDS = attention_registry.types_where(sparsity=Sparsity.SSTA)
_NEEDS_DENSE_CROSS_ATTENTION = attention_registry.types_where(needs_dense_cross_attention=True)
# Prism's block-sparse attention needs a token grid that only models declaring the
# capability publish; anywhere else it would quietly run dense.
_BSA_ATTENTION_BACKENDS = attention_registry.types_where(sparsity=Sparsity.BSA)


def _parse_attention_backend(name: Optional[str], kind: str) -> Optional[AttentionBackendType]:
    if name is None:
        return None
    try:
        return AttentionBackendType[name.upper()]
    except KeyError:
        raise ValueError(f"Invalid {kind}: {name}")


def _refuse_block_selecting_cross_attention(config: xFuserArgs) -> None:
    """--cross_attention_backend must not select blocks itself: a short text KV has too few."""
    cross = _parse_attention_backend(config.cross_attention_backend, "cross attention backend")
    if cross in _NEEDS_DENSE_CROSS_ATTENTION:
        raise ValueError(
            f"--cross_attention_backend cannot be {cross.name}, a {attention_registry.get(cross).sparsity.value} "
            f"backend: a short text KV has too few blocks to select from. Pick a dense cross attention backend."
        )


def _selected_attention_backends(config: xFuserArgs, include_cross: bool = True) -> list[AttentionBackendType]:
    """Every backend the run would actually dispatch to, named as the user named them."""
    scheduled: list[AttentionBackendType] = []
    if config.use_hybrid_attn_schedule and config.hybrid_attn_schedule:
        scheduled = AttentionSchedule.from_comma_delimited_string(config.hybrid_attn_schedule).backends
        specs = []
    elif config.use_hybrid_attn_schedule:
        specs = [
            (config.hybrid_attn_high_precision_backend, "hybrid attention high precision backend"),
            (config.hybrid_attn_low_precision_backend, "hybrid attention low precision backend"),
        ]
    else:
        specs = [(config.attention_backend, "attention backend")]
    if include_cross:
        specs.append((config.cross_attention_backend, "cross attention backend"))
    return scheduled + [
        backend for value, kind in specs if (backend := _parse_attention_backend(value, kind)) is not None
    ]


def _validate_attention_head_dims(model: "xFuserModel", config: xFuserArgs) -> None:
    """Validate backend head widths and the Ulysses Q/KV head layout.

    Ulysses must divide the declared head counts unless the model pads heads.
    Refuse a backend that cannot serve any head dimension the model runs.

    Disjoint rather than subset on purpose: LTX-2 pairs 128-wide video blocks with 64-wide
    audio ones and the odd size falls back per call, so a model keeps a backend as long as
    one of its dimensions is served.

    The widths come from the backend's own `accepts`, so a backend that declares no
    HEAD_DIM makes no claim and is never refused here: silence means unknown rather than
    unrestricted, and guessing would trade a silent bypass for a wrong refusal.
    """
    required = getattr(model, "attention_head_dims", None)
    if required:
        for backend in _selected_attention_backends(config):
            spec = attention_registry.find(backend)
            supported = spec.accepts.head_dims() if spec is not None else None
            if supported is None or not set(supported).isdisjoint(required):
                continue
            # What a rejected call does differs by backend, and the difference is the
            # whole reason to refuse here: one wastes the selection, the other stops
            # the run at the first layer.
            outcome = (
                f"every layer would fall through to {spec.fallback.name} and the selection would have no effect"
                if spec.fallback is not None
                else "every layer would be refused"
            )
            raise ValueError(
                f"{model.settings.model_name} does not support --attention_backend "
                f"{backend.name}: it runs head dimension "
                f"{', '.join(str(d) for d in sorted(required))} and that backend serves only "
                f"{', '.join(str(d) for d in sorted(supported))}, so {outcome}."
            )

    heads = model.attention_heads
    kv_heads = model.attention_kv_heads
    ulysses_degree = config.ulysses_degree or 1
    head_divisor = gcd(heads, kv_heads) if heads and kv_heads else heads
    if (
        model.capabilities.ulysses_degree
        and not model.supports_ulysses_head_padding
        and head_divisor
        and head_divisor % ulysses_degree != 0
    ):
        divisors = ", ".join(str(d) for d in range(1, head_divisor + 1) if head_divisor % d == 0)
        layout = f"{heads} attention heads" + (f" and {kv_heads} KV heads" if kv_heads else "")
        required = "both head counts" if kv_heads else str(heads)
        hint = " Use --ring_degree to scale sequence parallelism further." if model.capabilities.ring_degree else ""
        raise ValueError(
            f"{model.settings.model_name} has {layout}, so "
            f"--ulysses_degree must divide {required} ({divisors}); got {ulysses_degree}.{hint}"
        )


@dataclass(frozen=True)
class ModelCapabilities:
    """Class to define model capabilities"""

    # Parallelization
    ulysses_degree: bool = True  # All xDiT models support these
    ring_degree: bool = True
    attn2d_row_degree: bool = False
    attn2d_col_degree: bool = False
    pipefusion_parallel_degree: bool = False
    data_parallel_degree: bool = True
    tensor_parallel_degree: bool = False
    text_encoder_tp_degree: bool = False
    use_cfg_parallel: bool = False
    use_parallel_vae: bool = False
    use_parallel_vae_encoder: bool = False
    fully_shard_degree: bool = False
    # Memory optimizations
    enable_slicing: bool = False
    enable_tiling: bool = False
    use_vae_channels_last_format: bool = True
    vae_dtype: bool = False
    # Other features
    use_int8_gemms: bool = False
    use_aiter_int8_gemms: bool = False
    use_fp8_gemms: bool = False
    use_fp8_text_encoder: bool = False
    use_fp4_gemms: bool = False
    use_fp6_gemms: bool = False
    use_a6w4_gemms: bool = False
    supports_step_caching: bool = False
    supports_spd: bool = False
    supports_lora: bool = False
    # --prompt_upsampling: the runner can rewrite prompts with the model's own upsampler.
    prompt_upsampling: bool = False
    # The runner fuses the LoRA into bf16 weights before quantized GEMMs are materialized.
    supports_lora_with_quantized_gemms: bool = False
    use_fp8_comms: bool = False
    supports_attention_a2a: bool = False
    supports_attention_a2a_output: bool = False
    pre_attention_monokernel: bool = False
    post_attention_monokernel: bool = False
    text_kv_cache: bool = False
    use_hybrid_attn_schedule: bool = False
    use_hybrid_gemm_schedule: bool = False
    cross_attention_backend: bool = False
    supports_sparse_attention_backends: bool = False
    supports_sparge_attention_backends: bool = False
    supports_sol_attention_backends: bool = False
    supports_bsa_attention_backends: bool = False
    supports_distilled_weights: bool = False
    profile_capture_phase: bool = False


@dataclass(frozen=True)
class ModelFeatures:
    """What a model always runs with where it applies, unlike a capability, which a user asks for."""

    # The transformer wrapper has `shard_modulation()` and gains from it (see `_shard_modulation`).
    shards_modulation: bool = False
    # The transformer gains from linear weights stored transposed where the GEMM prefers it (see `_transpose_linears`).
    transposes_linears: bool = False


@dataclass(frozen=True)
class DefaultInputValues:
    """Class to define model specific default input values"""

    height: Optional[int] = None
    width: Optional[int] = None
    num_frames: Optional[int] = None
    negative_prompt: Optional[str] = None
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    guidance_scale_2: Optional[float] = None
    flow_shift: Optional[float] = None
    max_sequence_length: Optional[int] = None
    num_hybrid_attn_high_precision_steps: Optional[int] = None
    num_hybrid_gemm_high_precision_steps: Optional[int] = None
    ssta_tile_thw: Optional[Tuple[int, int, int]] = None


@dataclass
class ModelSettings:
    """Class to define model options"""

    model_name: Optional[str] = None
    output_name: Optional[str] = None
    model_output_type: Optional[str] = None
    mod_value: Optional[int] = None
    fps: Optional[int] = None
    int8_gemm_module_list: List[str] = None
    fp8_gemm_module_list: List[str] = None
    fp8_text_encoder_module_list: List[str] = None
    fp8_gemm_include_suffixes: Optional[Tuple[str, ...]] = None
    fp4_gemm_module_list: List[str] = None
    fp8_precision_overrides: Tuple[str] = None
    fp8_precision_override_suffixes: Tuple[str] = None
    fbcache_thresh: float = 0.12
    step_cache_config: Optional[ModelCacheConfig] = None
    # FSDP strategy is just for the components to be sharded - other components will be moved to correct device automatically
    fsdp_strategy: dict = field(
        default_factory=lambda: {
            "": {  # name, e.g. transformer
                "shard_submodule_key": None,  # submodule to shard, e.g encoder -> transformer.encoder will be sharded
                "block_attr": None,  # attribute name of blocks to shard, e.g. blocks
                "dtype": None,  # Target dtype to convert the model to before sharding
                "children_to_device": [
                    {  # Move other children to device
                        "submodule_key": None,  # e.g "encoder" -> children of transformer.encoder
                        "exclude_keys": [],  # exclude these children from being moved
                    }
                ],
            }
        }
    )
    valid_tasks: List[str] = field(default_factory=list)
    # Attention backend used when --attention_backend is omitted. Leave None to
    # keep the global default.
    default_attention_backend: Optional[str] = None
    # --mha_v4_kv_splits that comes with default_attention_backend, unless the CLI sets a split count.
    default_mha_v4_kv_splits: Optional[Union[str, int]] = None
    resolution_divisor: Optional[int] = None
    transformer_attr_names: List[str] = field(default_factory=lambda: ["transformer"])


_MHA_V4_KV_SPLITS = PARAM("aiter.ops.mha_v4:mha_v4", "kv_splits")


def prefer_mha_v4(settings: ModelSettings, kv_splits: Union[str, int], *, gfx942: bool = False) -> None:
    """Default to AITER MHA v4 BF16 with split KV where the installed AITER can run it.

    gfx942 is opt-in per model: there the default replaces AITER v3, which is as fast for some models.
    """
    # AITER refuses kv_splits > 1 where it does not export the MHA v4 LSE, which is everywhere but gfx950 and gfx942.
    if (
        (GFX950_OR_GFX942 if gfx942 else GFX950).satisfied()
        and attention_registry.available(AttentionBackendType.AITER_BF16) is None
        and _MHA_V4_KV_SPLITS.satisfied()
    ):
        settings.default_attention_backend = AttentionBackendType.AITER_BF16.name
        settings.default_mha_v4_kv_splits = kv_splits


def _keep_host_copies_out_of_cuda_graphs() -> None:
    """Make Inductor run host-to-device copies it has no kernel for outside its CUDA graphs.

    A copy of a complex CPU tensor, such as the RoPE tables diffusers keeps on the CPU for Qwen-Image
    and Z-Image, runs as a fallback ``prims.device_put``. PyTorch 2.13 runs it outside the graphs;
    2.14 records it into one, where capture refuses the pageable copy, or where a result the module
    caches lives in graph memory that the next step overwrites.
    """
    ops = getattr(torch._inductor.config, "custom_should_partition_ops", None)
    if ops is not None and "prims::device_put" not in ops:
        torch._inductor.config.custom_should_partition_ops = [*ops, "prims::device_put"]


class DiffusionOutput:
    """Class to encapsulate diffusion model outputs"""

    def __init__(
        self,
        images: List[Image] = None,
        videos: List[np.ndarray] | np.ndarray = None,
        pipe_args: List[dict] | dict = [],
    ) -> None:
        self.images = images
        if isinstance(videos, np.ndarray) and videos.ndim == 5:
            videos = list(videos)
        elif videos is not None and not isinstance(videos, list):
            videos = [videos]
        self.videos = videos
        if not isinstance(pipe_args, list):
            pipe_args = [pipe_args]
        output_count = len(self.images or self.videos or [])
        if len(pipe_args) == 1 and output_count > 1:
            pipe_args = pipe_args * output_count
        self.pipe_args = pipe_args

    @classmethod
    def from_outputs(cls, outputs: List["DiffusionOutput"], output_type: str) -> "DiffusionOutput":
        fields = {"image": "images", "video": "videos"}
        if output_type not in fields:
            raise NotImplementedError(f"DiffusionOutput does not support output type: {output_type}")
        items, args_list = [], []
        for out in outputs:
            batch = getattr(out, fields[output_type])
            if batch is None or len(batch) == 0:
                continue  # a rank or a batch without output: its arguments would go to a later item
            items.extend(batch)
            args_list.extend(out.pipe_args)
        return DiffusionOutput(**{fields[output_type]: items}, pipe_args=args_list)

    def to_model_output(self, fps: Optional[float] = None) -> "ModelOutput":
        """The same outputs as typed items, for the v2 interface.

        Items are named ``image``/``video`` when there is one, else ``image_<i>``/``video_<i>``.
        An output that carries ``audio`` (one waveform per video) and ``audio_sample_rate``
        also gets ``audio``/``audio_<i>`` items. Videos need ``fps``.
        """
        from xfuser.interface.outputs import AudioOutput, ImageOutput, ModelOutput, VideoOutput

        def name(kind: str, index: int, count: int) -> str:
            return kind if count == 1 else f"{kind}_{index}"

        items = []
        images = list(self.images or [])
        for index, image in enumerate(images):
            items.append(ImageOutput(name("image", index, len(images)), image))
        videos = list(self.videos or [])
        if videos and not fps:
            raise ValueError("A video output needs its frame rate (fps)")
        for index, video in enumerate(videos):
            if hasattr(video, "detach"):
                # uint8 frames stay uint8; floating frames (values in [0, 1]) become float32.
                video = video.detach().cpu()
                video = (video if video.dtype == torch.uint8 else video.float()).numpy()
            items.append(VideoOutput(name("video", index, len(videos)), np.asarray(video), fps=fps))
        audio = getattr(self, "audio", None)
        if audio is not None:
            # One waveform [channels, samples] per video: a list, a batch tensor, or one tensor.
            if hasattr(audio, "ndim") and audio.ndim < 3:
                audio = [audio]
            sample_rate = getattr(self, "audio_sample_rate", None)
            if sample_rate is not None:
                sample_rate = int(sample_rate)
            for index, waveform in enumerate(audio):
                if hasattr(waveform, "detach"):
                    waveform = waveform.detach().float().cpu().numpy()
                items.append(AudioOutput(name("audio", index, len(audio)), np.asarray(waveform), sample_rate))
        return ModelOutput(items=items)

    def get_outputs(self) -> Generator[Tuple[Image | np.ndarray, dict], None, None]:
        """Returns a generator that yields output items along with their used input arguments"""
        if self.images:
            for image, single_pipe_args in zip(self.images, self.pipe_args):
                yield (image, single_pipe_args)
        elif self.videos:
            for video, single_pipe_args in zip(self.videos, self.pipe_args):
                yield (video, single_pipe_args)


class xFuserModel(abc.ABC):
    """Base class for xFuser models"""

    # torch.compile modes that run the graph under CUDA Graphs, whose outputs live in a fixed
    # buffer pool and are therefore only valid until the next replay.
    CUDAGRAPH_COMPILE_MODES = frozenset({"reduce-overhead", "max-autotune"})

    # Measured to replay one CUDA-graph recording at every step when the transformer compiles whole;
    # such a runner records its graphs in a call of the compile warmup's steps (_cudagraph_capture_steps).
    SHORT_CUDAGRAPH_CAPTURE = False

    # Head dimensions this model's attention runs at, checked against what a backend serves.
    # Left empty where the value is only known from the loaded checkpoint; empty means no claim.
    attention_head_dims: frozenset[int] = frozenset()

    # Shared loading is opt-in; subclasses must declare verified routes explicitly.
    load_support: LoadSupport = LoadSupport(
        meta_transformers=(),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.NONE,
    )
    # Backends this model is known to produce correct output with. None means
    # no numerical restriction. Distinct from ModelCapabilities, which is
    # structural ("does this model supply what sparse backends need"): this is
    # empirical, measured per model, and cannot be derived from a spec.
    # Default-deny on purpose -- a backend nobody has run against this model
    # should be refused, not assumed correct.
    supported_attn_backends: Optional[frozenset] = None
    unsupported_attn_backend_reason: str = ""

    # Config formats this model runs with: 1 is the runner flags, 2 is a v2 config with a
    # typed request (see xfuser.config.v2 and xfuser.interface).
    config_versions: frozenset = frozenset({1})
    # The declared request and output types; set by models that run v2 configs.
    interface = None

    capabilities: ModelCapabilities = ModelCapabilities()
    features: ModelFeatures = ModelFeatures()
    default_input_values: DefaultInputValues = DefaultInputValues()
    settings: ModelSettings = ModelSettings()
    checkpoint_request_defaults: dict = {}

    # SPD: what differs between native pipelines (spd_request), and when the grid changes.
    spd_integration: Optional[dict] = None
    spd_planner: Optional[StagePlanner] = None

    # Attention heads of the model's transformer(s). When set, a --ulysses_degree that
    # does not divide it is refused while validating the config, before any weights are
    # downloaded or loaded; runtime_state re-checks it against the loaded model. A runner
    # whose registered names differ in head count sets it per instance in
    # _customize_settings.
    attention_heads: Optional[int] = None
    # Set only when GQA keeps KV heads compact through the Ulysses exchange.
    attention_kv_heads: Optional[int] = None
    # Z-Image pads Q/K/V heads, so divisibility of its real heads is not required.
    supports_ulysses_head_padding: bool = False

    # The frame rates --frame_rate can select. Empty: the model generates at settings.fps only.
    frame_rates: Tuple[float, ...] = ()

    # Lowest diffusers release this model is expected to run on, used only to name an
    # upgrade target when a load fails. It never gates a load, so a value above the
    # true minimum costs an over-stated recommendation and blocks nothing. A value
    # below the release that ships the symbols still fails in _load_model, and
    # _load_model_checked reports this floor. Use DIFFUSERS_FROM_SOURCE when the
    # model's support has not been released yet, and leave None when no floor is known.
    min_diffusers_version: Optional[str] = None

    # The pipeline when it is a legacy xFuserPipelineBaseWrapper, set by initialize().
    _legacy_pipe: Optional[xFuserPipelineBaseWrapper] = None

    def __init__(self, config: xFuserArgs) -> None:
        self.settings = copy.deepcopy(self.__class__.settings)
        self._customize_settings(config)
        self._vae_manager = VAEManager(config, self.capabilities, self.settings)
        self._apply_default_attention_backend(config)
        self._validate_config(config)
        self._update_model_settings(config)
        self.config = config
        # Every saver below writes into this directory; create it now rather
        # than lose the outputs to a missing directory after the whole run.
        os.makedirs(config.output_directory, exist_ok=True)
        self.pipe = None
        from .loading.meta_load import ModelLoader

        self.loader = ModelLoader(self)

    def _customize_settings(self, config: xFuserArgs) -> None:
        """Hook for subclasses to mutate self.settings before validation and CLI overrides.

        Runs on the instance-local deepcopy, before _validate_config and
        _update_model_settings, so subclass model_name/valid_tasks/overrides are in
        place when those consumers run. Subclasses must use the `config` parameter;
        self.config is not assigned until __init__ completes.
        """
        pass

    def _update_model_settings(self, config: xFuserArgs) -> None:
        if config.use_fp4_gemms:
            apply_fp8_override_cli_to_settings(config, self.settings)
        te_targets = self.settings.fp8_text_encoder_module_list
        if te_targets and config.use_fp8_gemms and not config.use_fp8_text_encoder:
            # Said out loud because text-encoder FP8 is opt-in: an encoder left bf16 is otherwise
            # indistinguishable from --use_fp8_gemms failing to take effect.
            log(
                f"--use_fp8_gemms covers the transformer; {type(self).__name__}'s "
                f"{len(te_targets)} text-encoder target(s) stay bf16. Add --use_fp8_text_encoder "
                f"to quantize them too, for less memory at some risk to text conditioning."
            )

    def _load_model_checked(self) -> DiffusionPipeline:
        """Load the pipeline, reporting a missing diffusers symbol as a version problem.

        Runner modules import their pipelines and transformer wrappers inside
        _load_model, so a model too new for the installed diffusers still registers,
        and fails here instead. The error names the model and the symbol that is
        missing; min_diffusers_version, when set, adds where to get a diffusers
        that has it.
        """
        try:
            return self._load_model()
        except ImportError as e:
            if not is_diffusers_import_error(e):
                raise
            if self.min_diffusers_version == DIFFUSERS_FROM_SOURCE:
                remedy = (
                    "Support for this model has not landed in a diffusers release yet; "
                    "it needs diffusers installed from source."
                )
            elif self.min_diffusers_version:
                remedy = f"Requires diffusers>={self.min_diffusers_version}."
            else:
                remedy = "A newer diffusers is required."
            raise ImportError(
                f"{self.settings.model_name} is unavailable with diffusers {diffusers.__version__}: {e}. {remedy}"
            ) from e

    @torch.inference_mode()
    def initialize(self, input_args: dict) -> None:
        """Load the model pipeline"""

        if not torch.distributed.is_initialized():
            log("Initializing distributed environment...")
            init_distributed_environment()

        _keep_host_copies_out_of_cuda_graphs()
        # Before the loader chooses the FP8 backend: who issues the SDMA sends decides whether the
        # transformer keeps its CUDA graphs (_transformer_records_cudagraphs).
        usp_sdma.resolve_kernel_issue(
            UlyssesA2AConfig(mode=self.config.ulysses_a2a, kernel_issue=self.config.ulysses_sdma_kernel_issue),
            self.config.ulysses_degree or 1,
        )
        self.loader.preflight(world_size=get_world_group().world_size)
        self.engine_config, _ = self.config.create_config()
        # The runner applies these optimizations after loading, when its
        # model-specific managers can select the correct implementation.
        # Deferring prevents legacy pipeline wrappers from wrapping the same
        # VAE decoder or transformer forward a second time.
        self.engine_config.runtime_config.runner_managed_parallel_vae = True
        self.engine_config.runtime_config.runner_managed_torch_compile = (
            getattr(self.config, "pipefusion_parallel_degree", 1) > 1
        )
        bind_group_norm(use_aiter=self._uses_aiter_group_norm())
        log("Loading model pipeline...")
        self.pipe = self._load_model_checked()
        enable_fast_pil_postprocess([self.pipe, getattr(self, "second_pipe", None)])
        self._legacy_pipe = self.pipe if isinstance(self.pipe, xFuserPipelineBaseWrapper) else None
        if self._legacy_pipe is not None:
            self._legacy_pipe.prompts_split_by_caller = True

        log("Initializing runtime state...")
        initialize_runtime_state(self._get_runtime_state_pipeline(), self.engine_config)

        self._post_load_and_state_initialization(input_args)
        if self.config.use_parallel_vae and self.config.vae_parallel_size == 0:
            self._vae_manager.setup_parallel_vae(self._decoding_vaes())
        elif not self.config.use_parallel_vae and self._decodes_vae_sharded_on_one_rank():
            self._vae_manager.setup_single_rank_decode(self._decoding_vaes())
        self._enable_options()
        # Before anything below runs the pipe: FP8 comms calibrates on it, and compile
        # guards on `training`, so a later switch would recompile.
        self._set_eval_mode()
        fp8_comms = get_runtime_state().fp8_comms if runtime_state_is_initialized() else None
        if fp8_comms is not None:
            setup_fp8_comms(
                fp8_comms,
                self.pipe,
                input_args,
                run_pipe_fn=self._run_timed_pipe,
                split_prompts_fn=self._split_prompts_for_dp,
                batch_size=self.config.batch_size,
            )

        pp_degree = getattr(self.config, "pipefusion_parallel_degree", 1)
        if pp_degree > 1 and self.config.use_torch_compile:
            # Materialize both directional P2P communicators before rank-local
            # compilation can make the stages reach their first receive at
            # different times.
            group = get_pp_group()
            token = torch.zeros(
                1,
                device=self._local_onload_device(),
                dtype=self.engine_config.runtime_config.dtype,
            )
            if is_pipeline_first_stage():
                group.pipeline_send(token, name="_xfuser_compile_prime", segment_idx=0)
                group.pipeline_recv(idx=0, name="_xfuser_compile_prime")
            else:
                group.pipeline_recv(idx=0, name="_xfuser_compile_prime")
                group.pipeline_send(token, name="_xfuser_compile_prime", segment_idx=0)

        # Before compilation sees the modules.
        if usp_sdma.overlap_qkv():
            config = self.config
            offload = config.enable_group_cpu_offload or config.enable_sequential_cpu_offload
            usp_sdma.prepare(
                self.pipe,
                self._get_compiled_pipe_components(),
                cpu_offload=offload or config.enable_model_cpu_offload,
            )

        # Compile and warm the original blocks before cache adapters replace or
        # patch them, keeping stateful cross-step cache logic out of traced graphs.
        # Adapters use declared forward patterns because compiled block signatures
        # are no longer introspectable.
        if self.config.use_torch_compile:
            log("Torch.compile enabled. Warming up torch compiler ...")
            compile_input_args = copy.deepcopy(input_args)
            compile_input_args = self._split_prompts_for_dp(compile_input_args)
            if self.config.batch_size and isinstance(compile_input_args.get("prompt"), list):
                compile_input_args["prompt"] = compile_input_args["prompt"][: self.config.batch_size]
            self._compile_model(compile_input_args)

        if self.config.cache_method:
            self._apply_step_cache()

    def _set_eval_mode(self) -> None:
        """Switch every module the runner holds to eval mode, warning about those that were not.

        inference_mode only disables autograd; Dropout and BatchNorm follow `training`, which
        from_pretrained clears but manual construction (from_config + load_state_dict) does not.
        Runners keep pipelines beside self.pipe (e.g. LTX upsample/decode, LingBot refiner), and a
        pipeline may hold modules it never registered, so attributes are walked two levels deep
        rather than through `components`. Submodules are inspected too, as a block swapped in
        after loading leaves an eval-mode parent with a training-mode child.
        """
        candidates = []
        for name, value in vars(self).items():
            if isinstance(value, torch.nn.Module):
                candidates.append((name, value))
            elif isinstance(getattr(value, "__dict__", None), dict):
                candidates.extend(
                    (f"{name}.{sub_name}", sub_value)
                    for sub_name, sub_value in vars(value).items()
                    if isinstance(sub_value, torch.nn.Module)
                )

        seen = set()
        in_training = []
        for name, module in candidates:
            # Pipelines share components (e.g. LTX upsample_pipe reuses pipe.vae).
            if id(module) in seen:
                continue
            seen.add(id(module))
            if any(submodule.training for submodule in module.modules()):
                in_training.append(name)
            module.eval()

        if in_training:
            warn_once(
                logger,
                f"Switched {', '.join(in_training)} from training to eval mode. "
                f"{type(self).__name__} should load them with .eval().",
            )

    def _local_onload_device(self) -> torch.device:
        """The device this rank offloads to and from, which is never implicitly cuda:0."""
        return get_device(get_world_group().local_rank)

    def _enable_options(self) -> None:
        """Enable model options based on config"""
        if getattr(self.config, "use_sparseattn_head_balance", False):
            log("Enabling block-sparse head balancing...")

        self._vae_manager.enable_options(self._decoding_vaes())
        self._enable_cpu_offload()

    def _offload_resident_components(self) -> tuple[str, ...]:
        """Pipeline components placed on the device even when CPU offload is requested.

        Offload placement otherwise leaves every component on the host for the offload hooks to
        move. A runner whose offload mode moves only some components names the rest here, and
        they are placed before quantization like an unoffloaded pipeline's.
        """
        return ()

    def _group_offload_kwargs(self, offload_type: str) -> dict:
        kwargs = dict(
            onload_device=self._local_onload_device(),
            offload_type=offload_type,
            use_stream=True,
            record_stream=True,
            # Pin each tensor as it is offloaded instead of pre-pinning the whole component:
            # host RAM stays flat where it is the binding constraint, at some of the
            # streaming win. Opt-in because it costs latency where host RAM is plentiful.
            low_cpu_mem_usage=self.config.group_offload_low_cpu_mem,
            non_blocking=True,
        )
        if offload_type == "block_level":
            kwargs["num_blocks_per_group"] = 1
        return kwargs

    def _enable_cpu_offload(self) -> None:
        """Apply the CPU offload mode the config selects, if any."""
        if (
            (self.config.enable_group_cpu_offload or self.config.enable_sequential_cpu_offload)
            and getattr(self.config, "use_torch_compile", False)
            and self._compiles_vae_decoder()
        ):
            options = self._vae_decoder_compile_options()
            if options.get("nhwc_convs"):
                self._vae_manager.prepare_nhwc_decoder_weights(
                    self._vae_manager.decoding_vaes([self.pipe]),
                    distvae=options.get("distvae", False),
                    tile_parallel=options.get("tile_parallel", False),
                )

        if self.config.enable_group_cpu_offload:
            # block_level groups only top-level ModuleLists, which also avoids the
            # per-block-compile recompile storm that leaf-level hooks trigger. Components
            # that nest their layers (e.g. Mistral-3 at model.language_model.layers) are out
            # of its reach and would offload as one group, so they use leaf_level, which
            # recurses. _block_level_offload_components names the ones it fits.
            from diffusers.hooks import apply_group_offloading

            log("Enabling group CPU offload (declared components block-level, others leaf-level)...")
            block_level_names = set(self._block_level_offload_components())
            for name, component in self.pipe.components.items():
                if not isinstance(component, torch.nn.Module):
                    continue
                offload_type = "block_level" if name in block_level_names else "leaf_level"
                kwargs = self._group_offload_kwargs(offload_type)
                untraced = False
                if offload_type == "leaf_level" and (name == "vae" or name.endswith("_vae")):
                    from diffusers.models.autoencoders.vae import Decoder, Encoder

                    # encode/decode bypass the VAE's forward, where Diffusers finalizes prefetch tracing.
                    # Trace the standard 2D encoder/decoder separately. Temporal decoders can skip leaves
                    # on their first call, leaving Diffusers' trackers attached to those leaves.
                    if (
                        isinstance(getattr(component, "encoder", None), Encoder)
                        and isinstance(getattr(component, "decoder", None), Decoder)
                        and getattr(component, "_supports_group_offloading", True)
                        and next(component.parameters(recurse=False), None) is None
                        and next(component.buffers(recurse=False), None) is None
                    ):
                        leaf_kwargs = dict(kwargs, use_stream=False, record_stream=False)
                        for child_name, child in component.named_children():
                            # Keep quant convolutions and FLUX.2's BatchNorm covered without tracing them.
                            child_kwargs = kwargs if child_name in ("encoder", "decoder") else leaf_kwargs
                            apply_group_offloading(module=child, **child_kwargs)
                        continue
                    untraced = True
                if hasattr(component, "enable_group_offload"):
                    component.enable_group_offload(**kwargs)
                else:
                    apply_group_offloading(module=component, **kwargs)
                if untraced and hasattr(component, "_diffusers_hook"):
                    # No forward() of this VAE ends the trace: each leaf loads itself, still from pinned memory.
                    component._diffusers_hook.remove_hook("lazy_prefetch_group_offloading", recurse=False)
                    component._diffusers_hook.remove_hook("layer_execution_tracker", recurse=True)
        elif self.config.enable_sequential_cpu_offload:
            log("Enabling sequential CPU offload...")
            # Diffusers defaults the onload device to cuda:0, which every rank would
            # then share, so the first collective fails with a duplicate GPU. The
            # group offload above already names the local device; these must too.
            self.pipe.enable_sequential_cpu_offload(device=self._local_onload_device())
        elif self.config.enable_model_cpu_offload:
            log("Enabling model CPU offload...")
            self.pipe.enable_model_cpu_offload(device=self._local_onload_device())

    def _get_runtime_state_pipeline(self):
        return self.pipe

    def _spd_cache_transition_hook(self):
        from xfuser.model_executor.cache.adapters.cache_dit.spd import spd_cache_transition_hook

        transformers = [getattr(self.pipe, name, None) for name in self.settings.transformer_attr_names]
        return spd_cache_transition_hook(*transformers)

    def _apply_step_cache(self) -> None:
        from xfuser.core.distributed import get_tensor_model_parallel_world_size
        from xfuser.model_executor.cache.adapters import apply_cache

        cache_method = self.config.cache_method
        supported_methods = self.settings.step_cache_config or {}
        method_cfg = supported_methods.get(cache_method)
        if cache_method == "pipefusion" and method_cfg is None:
            method_cfg = supported_methods.get("dbcache")
        if (
            cache_method == "pipefusion"
            and isinstance(method_cfg, DBCacheSettings)
            and isinstance(method_cfg.adapter, list)
        ):
            raise ValueError("--cache_method pipefusion does not yet support multi-transformer cache adapters.")
        # A configured FBCache entry uses cache-dit's DBCache engine with an
        # Fn=1 preset. None marks an in-tree FBCache adapter.
        engine_method = (
            "dbcache"
            if (cache_method == "pipefusion" or (cache_method == "fbcache" and isinstance(method_cfg, DBCacheSettings)))
            else cache_method
        )
        pp_size = get_pipeline_parallel_world_size()
        if cache_method == "pipefusion" and pp_size <= 1:
            raise ValueError("--cache_method pipefusion requires --pipefusion_parallel_degree greater than 1.")
        if engine_method == "dbcache" and cache_method != "pipefusion" and pp_size > 1:
            raise ValueError(
                f"dbcache is incompatible with PipeFusion (PP={pp_size}): "
                "the residual-diff skip decision is computed via a collective that only runs on the "
                "stage holding the cached block, so the world collective deadlocks. Disable dbcache "
                "or set --pipefusion_parallel_degree 1."
            )
        if engine_method == "dbcache" and get_data_parallel_world_size() > 1:
            raise ValueError(
                "dbcache is incompatible with data parallelism because its cache "
                "decision is synchronized across the world group. Set "
                "--data_parallel_degree 1."
            )
        if engine_method in ("teacache", "fbcache") and pp_size > 1:
            raise ValueError(
                f"{engine_method} is incompatible with PipeFusion (PP={pp_size}). Set --pipefusion_parallel_degree 1."
            )
        if cache_method == "teacache" and get_tensor_model_parallel_world_size() > 1:
            raise RuntimeError("teacache requires TP=1")
        preset = method_cfg.preset if method_cfg else None
        if cache_method == "pipefusion":
            if isinstance(preset, list):
                preset = [
                    replace(item, share_pipefusion_decisions=True) if isinstance(item, DBCachePreset) else item
                    for item in preset
                ]
            elif isinstance(preset, DBCachePreset):
                preset = replace(
                    preset,
                    share_pipefusion_decisions=True,
                )
        apply_cache(
            cache_method=engine_method,
            num_steps=self.config.num_inference_steps,
            pipe=self.pipe,
            preset_kwargs=preset,
            adapter_config=method_cfg.adapter if method_cfg else None,
            cache_config=self.config.cache_config,
            transformer_attr=self.settings.transformer_attr_names[0],
        )
        if self._spd_settings(self.config) is not None:
            if self._spd_cache_transition_hook() is None:
                raise RuntimeError("SPD found no Cache-DiT context to reset after applying the step cache.")
        log(
            f"Step cache applied: method={cache_method}"
            + (f" (engine={engine_method})" if engine_method != cache_method else "")
        )

    def _decoding_vaes(self) -> List:
        """Forward staged VAE discovery to the VAE manager."""
        return self._vae_manager.decoding_vaes([self.pipe, getattr(self, "second_pipe", None)])

    def _apply_default_attention_backend(self, config: xFuserArgs) -> None:
        """Fill in the model's preferred attention backend when the CLI left it unset."""
        default = self.settings.default_attention_backend
        # A hybrid schedule names its backends, and requires --attention_backend to stay unset.
        if default is None or config.attention_backend is not None or config.use_hybrid_attn_schedule:
            return
        backend = _parse_attention_backend(default, f"default attention backend for {self.settings.model_name}")
        if (config.ring_degree or 1) > 1:
            no_ring = attention_registry.get(backend).ring.unmet()
            if no_ring is not None:
                log(
                    f"{self.settings.model_name} default {default} cannot run ring attention here ({no_ring}); keeping the global default"
                )
                return
        config.attention_backend = default
        log(f"--attention_backend not set, using {self.settings.model_name} default: {default}")
        splits = self.settings.default_mha_v4_kv_splits
        if splits is not None and config.mha_v4_kv_splits is None:
            config.mha_v4_kv_splits = splits
            log(f"--mha_v4_kv_splits not set, using {self.settings.model_name} default: {splits}")

    def _validate_sparse_attention_families(self, config: xFuserArgs) -> None:
        """Refuse a sparse backend the model has not opted into, wherever the run selects it --
        including an explicit hybrid schedule -- and require a dense cross-attention backend
        beside one that selects blocks, on a model that has cross-attention. Which capability a
        family needs, and whether it needs a dense cross-attention backend, the specs say."""
        _refuse_block_selecting_cross_attention(config)
        needs_dense_cross = None
        for backend in _selected_attention_backends(config, include_cross=False):
            spec = attention_registry.find(backend)
            capability = spec.model_capability if spec is not None else None
            if capability is not None and not getattr(self.capabilities, capability):
                raise ValueError(
                    f"Model {config.model} does not support {backend.name}: it has not opted into "
                    f"{spec.sparsity.value} attention backends."
                )
            if needs_dense_cross is None and spec is not None and spec.needs_dense_cross_attention:
                needs_dense_cross = backend
        if needs_dense_cross is not None and self.capabilities.cross_attention_backend:
            if config.cross_attention_backend is None:
                raise ValueError(f"{needs_dense_cross.name} needs --cross_attention_backend set to a dense backend.")

    def _validate_supported_attn_backends(self, config: xFuserArgs) -> None:
        """Refuse backends this model is not known to be correct with.

        Checks every backend the run could reach: the explicit one and, under a
        hybrid schedule, each scheduled backend.
        """
        allowed = self.supported_attn_backends
        if allowed is None:
            return

        if config.use_hybrid_attn_schedule and config.hybrid_attn_schedule:
            candidates = list(AttentionSchedule.from_comma_delimited_string(config.hybrid_attn_schedule).backends)
        else:
            candidates = [
                _parse_attention_backend(value, label)
                for value, label in (
                    (config.attention_backend, "attention backend"),
                    (config.cross_attention_backend, "cross attention backend"),
                    (config.hybrid_attn_low_precision_backend, "hybrid low-precision attention backend"),
                    (config.hybrid_attn_high_precision_backend, "hybrid high-precision attention backend"),
                )
            ]

        for backend in candidates:
            if backend is None or backend in allowed:
                continue
            supported = ", ".join(sorted(b.name for b in allowed))
            reason = f" {self.unsupported_attn_backend_reason}" if self.unsupported_attn_backend_reason else ""
            raise ValueError(
                f"{self.settings.model_name} does not support attention backend "
                f"{backend.name}.{reason} Supported backends: {supported}."
            )

    @staticmethod
    def _spd_settings(config) -> Optional[StageSettings]:
        """The reduced stages that ``config`` asks for, or None without SPD and with ``--spd_scales 1``."""
        if not getattr(config, "use_spd", False):
            return None
        settings = StageSettings(config.spd_scales, config.spd_tolerance, config.spd_full_steps)
        return settings if settings.reduced else None

    def _validate_config(self, config: xFuserArgs) -> None:
        """Validate if the model supports requested config"""
        if config.use_spd:
            if not self.capabilities.supports_spd:
                raise ValueError(f"Model {self.settings.model_name} does not support --use_spd yet.")
            if self.spd_planner is None:
                raise ValueError(f"Model {self.settings.model_name} has no SPD transition planner.")
            if (config.ring_degree or 1) > 1:
                raise ValueError("--use_spd does not support Ring attention yet; set --ring_degree 1.")
            if config.pipefusion_parallel_degree > 1:
                raise ValueError("--use_spd does not support PipeFusion; set --pipefusion_parallel_degree 1.")
            if config.cache_method not in (None, "dbcache"):
                raise ValueError(f"--use_spd supports --cache_method dbcache only, got {config.cache_method}.")
            if config.profile_capture_phase:
                raise ValueError("--use_spd does not support --profile_capture_phase; disable capture-phase profiling.")
            stages = self._spd_settings(config)
            if stages is not None:
                self.spd_planner.check(stages)
                for name in self.spd_planner.ignored_settings:
                    if getattr(config, f"spd_{name}") != getattr(xFuserArgs, f"spd_{name}"):
                        warn_once(
                            logger,
                            "%s ignores --spd_%s=%s because the native schedule determines the SPD transition.",
                            self.settings.model_name,
                            name,
                            getattr(config, f"spd_{name}"),
                        )
        config._validate_gemm_quantization_flags()
        if config.lora_path:
            if not self.capabilities.supports_lora:
                raise ValueError(f"Model {self.settings.model_name} does not support startup LoRA fusion.")
            if (
                config.pipefusion_parallel_degree > 1
                or config.fully_shard_degree > 1
                or config.memory_efficient_sharding
                or config.memory_efficient_replicated_load
            ):
                raise ValueError("Startup LoRA fusion requires eager, unquantized loading without FSDP or PipeFusion.")
            if (
                not config.gemm_quantization_spec.is_pure("none")
                and not self.capabilities.supports_lora_with_quantized_gemms
            ):
                raise ValueError(
                    f"Model {self.settings.model_name} requires eager, unquantized loading for startup LoRA fusion."
                )
        _validate_attention_head_dims(self, config)
        if config.attention_a2a != "none" and not self.capabilities.supports_attention_a2a:
            raise ValueError(f"Model {self.settings.model_name} does not support --attention_a2a.")
        if config.attention_a2a_output != "none" and not self.capabilities.supports_attention_a2a_output:
            raise ValueError(f"Model {self.settings.model_name} does not support --attention_a2a_output.")
        for key in ModelCapabilities.__annotations__.keys():
            config_value = getattr(
                config, key, None
            )  # Some config options might not be set in the CLI, such as support for specific attention backends.
            supported = getattr(self.capabilities, key)
            if key == "use_int8_gemms":
                # Each INT8 backend has its own flag; the load contract refuses the one a model lacks.
                supported = supported or self.capabilities.use_aiter_int8_gemms
            if isinstance(config_value, int) and not isinstance(config_value, bool):
                if not supported and config_value > 1:
                    raise ValueError(f"Model {self.settings.model_name} does not support {key}.")
            else:
                if config_value and not supported:
                    raise ValueError(f"Model {self.settings.model_name} does not support {key}.")

        if config.cache_method:
            if not self.capabilities.supports_step_caching:
                raise ValueError(f"Model {self.settings.model_name} does not support step caching.")
            supported_methods = self.settings.step_cache_config or {}
            pipefusion_supported = (
                config.cache_method == "pipefusion"
                and isinstance(supported_methods.get("dbcache"), DBCacheSettings)
                and not isinstance(
                    supported_methods["dbcache"].adapter,
                    list,
                )
            )
            if config.cache_method not in supported_methods and not pipefusion_supported:
                raise ValueError(
                    f"Model {self.settings.model_name} does not support --cache_method {config.cache_method}. "
                    f"Supported: {', '.join(supported_methods)}"
                )
            if (
                config.cache_method == "teacache"
                and config.enable_group_cpu_offload
                and "transformer" in self._block_level_offload_components()
            ):
                raise ValueError(
                    "TeaCache cannot be combined with block-level group CPU offload on the transformer. "
                    "Disable --cache_method teacache or --enable_group_cpu_offload."
                )

        self._validate_supported_attn_backends(config)
        attention_registry.refuse_unread_options(config, _selected_attention_backends(config))
        self._validate_sparse_attention_families(config)

        if not self.capabilities.supports_bsa_attention_backends:
            for value, label in (
                (config.attention_backend, "attention backend"),
                (config.cross_attention_backend, "cross attention backend"),
                (config.hybrid_attn_low_precision_backend, "hybrid low-precision attention backend"),
                (config.hybrid_attn_high_precision_backend, "hybrid high-precision attention backend"),
            ):
                bsa = _parse_attention_backend(value, label)
                if bsa in _BSA_ATTENTION_BACKENDS:
                    raise ValueError(
                        f"Model {config.model} does not support {bsa.name}: it publishes no token grid "
                        f"for block-sparse attention, so every call would run dense."
                    )

        backend = _parse_attention_backend(config.attention_backend, "attention backend")
        supports_sparse = self.capabilities.supports_sparse_attention_backends

        if backend is None:
            if supports_sparse:
                raise ValueError(
                    f"Model {config.model} supports sparse attention backends, "
                    f"but no attention backend was specified. Please specify a "
                    f"sparse attention backend to take advantage of the model's "
                    f"capabilities. If you want to use a dense attention backend, "
                    f"use the dense model equivalent."
                )
        else:
            if backend in _SPARSE_ATTENTION_BACKENDS and not supports_sparse:
                raise ValueError(f"Model {config.model} does not support sparse attention backends.")
            if supports_sparse and backend not in _SPARSE_ATTENTION_BACKENDS:
                raise ValueError(
                    f"Model {config.model} supports sparse attention backends, but "
                    f"attention backend '{config.attention_backend}' was specified. "
                    f"This is not an error per se, but you should use a sparse "
                    f"attention backend to take advantage of the model's capabilities. "
                    f"If you want to use a dense attention backend, use the dense "
                    f"model equivalent."
                )

        possible_task = getattr(config, "task", None)
        if possible_task and self.settings.valid_tasks:
            if possible_task not in self.settings.valid_tasks:
                raise ValueError(
                    f"Model {self.settings.model_name} does not support task '{possible_task}'. Supported tasks: {self.settings.valid_tasks}"
                )
        if possible_task and not self.settings.valid_tasks:
            raise ValueError(
                f"Model {self.settings.model_name} does not support multiple tasks, but task '{possible_task}' was specified."
            )
        if not possible_task and self.settings.valid_tasks:
            raise ValueError(
                f"Model {self.settings.model_name} requires a task to be specified. Supported tasks: {self.settings.valid_tasks}"
            )
        if config.dataset_path and not config.batch_size:
            raise ValueError(
                "Dataset path specified without batch size. Please specify batch size for dataset inference."
            )

        validate_fp8_comms_config(config, self.capabilities, self.settings)

        if self.settings.model_output_type == "video" and not self.settings.fps:
            raise ValueError(f"Model {self.settings.model_name} produces video output but fps is not set.")

        if config.use_fp6_gemms and _is_cuda():
            raise ValueError(
                "--use_fp6_gemms requires the AITER MXFP6 ASM backend on ROCm gfx950; CUDA is not supported."
            )
        if config.use_fp6_gemms and _is_hip() and not packages_info.get("has_aiter", False):
            raise ValueError("MXFP6 GEMMs on ROCm gfx950 require AITER with the A6W6 ASM backend.")
        if config.use_a6w4_gemms and _is_cuda():
            raise ValueError("A6W4 requires the AITER mixed-MXFP ASM backend on ROCm gfx950; CUDA is not supported.")
        if config.use_a6w4_gemms and _is_hip() and not packages_info.get("has_aiter", False):
            raise ValueError("A6W4 on ROCm gfx950 requires AITER mixed-MXFP ASM.")

        if config.use_fp4_gemms:
            if _is_hip() and not packages_info.get("has_aiter", False):
                raise ValueError("FP4 GEMMs on ROCm require AITER.")
            if _is_cuda():
                major, _ = torch.cuda.get_device_capability()
                if major < 10:
                    raise ValueError(
                        f"NVFP4 GEMMs require CUDA capability >= 10.0 (Blackwell). "
                        f"Detected: {torch.cuda.get_device_capability()}"
                    )
        validate_vae_config(config, self.capabilities, self.settings)

        if config.distilled_transformer_path or config.distilled_transformer_2_path:
            if not self.capabilities.supports_distilled_weights:
                raise ValueError(
                    f"Model {self.settings.model_name} does not support distilled_transformer_path or distilled_transformer_2_path params."
                )

    def _get_compile_mode(self) -> str:
        # Overrides should return "default" when PACKAGES_CHECKER._on_rdna4():
        # CUDA graphs are slow on RDNA4.
        return "default"  # TODO: Configurable

    def _get_compile_dynamic(self, input_args=None) -> Optional[bool]:
        return None  # torch default (auto)

    def _prefer_blockwise_compile(self) -> bool:
        """Compile per block even without FSDP or caching, for forwards that sync to host outside the block loop.

        XDIT_BLOCKWISE_COMPILE=1 (debug) compiles every model per block."""
        return os.environ.get("XDIT_BLOCKWISE_COMPILE", "0") == "1"

    def _mark_cudagraph_steps(self, component: torch.nn.Module) -> None:
        """Tell CUDA Graphs where one inference step ends, so the next may reuse its buffers.

        Compiling a component blockwise makes every block its own graph segment, and a segment
        recorded on a later step copies its inputs from the previous block's output buffer. Without a
        step boundary the graph system still considers the earlier step's outputs live and refuses
        the read with "accessing tensor output of CUDAGraphs that has been overwritten by a
        subsequent run". Reaching it takes both halves: a runner that asks for reduce-overhead, and
        sharding, which is what turns one compiled transformer into a graph per block. A pre-hook
        rather than a wrapper because pre-hooks run before the compiled forward is entered.
        """
        if _is_npu():
            # CUDA-graph replay is unmeasured on NPU; keep the marker off.
            return
        if getattr(component, "_xfuser_marks_cudagraph_steps", False):
            return
        if not hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            return

        def _mark(module, args, kwargs):
            torch.compiler.cudagraph_mark_step_begin()

        component.register_forward_pre_hook(_mark, with_kwargs=True, prepend=True)
        component._xfuser_marks_cudagraph_steps = True

    def _compiles_vae_decoder(self) -> bool:
        """Whether ``--use_torch_compile`` covers this model's VAE decoder too.

        Off by default.  A decoder is compiled where a runner has measured it,
        because this also builds the VAE with torch GroupNorm instead of AITER's,
        which is the faster of the two for a decoder that stays eager.
        """
        return False

    def _vae_decoder_compile_options(self) -> dict:
        """Keyword arguments this runner adds to ``VAEManager.compile_decoders``, such as ``nhwc_convs``."""
        return {}

    def _decodes_vae_sharded_on_one_rank(self) -> bool:
        """Whether this runner's VAE decodes with the sharded decode's kernels on each rank alone.

        Off by default: a runner opts in where it has been measured
        (`VAEManager.setup_single_rank_decode`).
        """
        return False

    def _uses_aiter_group_norm(self) -> bool:
        """Whether this run builds its model with AITER's GroupNorm.

        AITER's kernel is the faster of the two run eagerly, so a run takes it
        unless something needs the torch class: DistVAE identifies the layers to
        shard by that type, and Inductor cannot fuse across AITER's custom op.
        """
        if self.config.use_parallel_vae:
            return False
        return not (self.config.use_torch_compile and self._compiles_vae_decoder())

    def _compile_vae_decoder(self, mode: str = "default") -> None:
        """Forward decoder compilation to the VAE manager, which owns the policy."""
        self._vae_manager.compile_decoders(self._decoding_vaes(), mode=mode, **self._vae_decoder_compile_options())

    def _compile_whole(self, module: torch.nn.Module, kwargs: dict) -> torch.nn.Module:
        """Compile a whole component; under CUDA graphs, copy its outputs out of the graph's pool.

        The next replay overwrites the pool, and sequential true CFG reads one call's output after the next call.
        """
        compiled = torch.compile(module, **kwargs)
        if self._compiles_with_cudagraphs(kwargs):
            compiled.register_forward_hook(
                lambda _module, _args, output: tree_map_only(torch.Tensor, torch.clone, output)
            )
        return compiled

    def _compiles_with_cudagraphs(self, kwargs: dict) -> bool:
        """Whether torch.compile `kwargs` record CUDA graphs: by mode, or by the options given in its place."""
        if kwargs.get("mode") in self.CUDAGRAPH_COMPILE_MODES:
            return True
        return bool((kwargs.get("options") or {}).get("triton.cudagraphs"))

    def _get_compiled_pipe_components(self) -> List[str]:
        return ["transformer"]

    def _weights_whole_and_resident(self) -> bool:
        """Whether each rank holds whole weights on its device: not sharded (FSDP, memory-efficient sharding) or offloaded."""
        config = self.config
        return not (
            config.fully_shard_degree > 1
            or config.memory_efficient_sharding
            or config.enable_group_cpu_offload
            or config.enable_sequential_cpu_offload
            or config.enable_model_cpu_offload
        )

    def _shard_modulation(self) -> None:
        """Share the transformer's timestep modulation out over the sequence-parallel ranks.

        For runners that set `shards_modulation` in their features, once the weights are placed. Each rank
        then projects one share of the modulation instead of all of it, and its device holds
        that share of the modulation weights instead of all of them. Stays off where a rank does
        not run the whole transformer on whole weights (PipeFusion, sharded or offloaded
        weights), and with step caching and on RDNA4, where it is not tested.
        """
        config = self.config
        size = get_sequence_parallel_world_size()
        if (
            size <= 1
            or config.pipefusion_parallel_degree > 1
            or not self._weights_whole_and_resident()
            or config.cache_method
            or PACKAGES_CHECKER._on_rdna4()
        ):
            return
        count = self.pipe.transformer.shard_modulation()
        if count:
            # Hand the device memory of the released weights back.
            torch.cuda.empty_cache()
            share = self.pipe.transformer.sharded_modulation.weight.nbytes / 2**30
            log(
                f"Shared the timestep modulation of {count} projections out over {size} sequence-parallel ranks: "
                f"each holds {share:.2f} GiB of its weights."
            )

    def _transpose_linears(self) -> None:
        """Store the transformer's plain linear weights transposed, where the GEMM prefers it.

        For runners that set `transposes_linears` in their features, once the weights are placed
        and fused. On some GPUs (`prefers_untransposed_weights`) the GEMM behind a linear is slower
        when its weight is a transposed operand, which is what `F.linear` hands it. Stays off where
        the weights are sharded or offloaded. A LoRA is fused into the weights at load, and a
        module that still wraps one is not a plain linear, so it keeps its layout.
        """
        if not prefers_untransposed_weights() or not self._weights_whole_and_resident():
            return
        count = transpose_plain_linears(self.pipe.transformer)
        if count:
            # Hand the weights' old copies back to the device.
            torch.cuda.empty_cache()
            arch = device_arch().split(":")[0]
            log(f"{type(self).__name__}: stored the weights of {count} linears transposed for {arch}.")

    def _fuses_projections(self) -> bool:
        """Whether the compiled components compute the projections of one input with one fused GEMM.

        One wide GEMM replaces several, which is faster where a rank holds few tokens and GEMMs
        that small run far below the GPU's throughput. A runner opts in once its attention
        processors read the fused Q/K/V and its components' `fuse_projections_for_inference()`
        fuses only plain linears and shares their weights (`fuse_projections`), so that fusing
        costs no memory.
        """
        return False

    def _fuse_projections(self) -> None:
        """Fuse the same-input projections of the compiled components, unless their weights are sharded or offloaded."""
        if not self._weights_whole_and_resident():
            return
        fused: dict[str, int] = {}
        for name in self._get_compiled_pipe_components():
            # A compiled component with nothing to fuse (a text encoder) has no such method.
            fuse = getattr(getattr(self.pipe, name), "fuse_projections_for_inference", None)
            for kind, count in (fuse() if fuse is not None else {}).items():
                fused[kind] = fused.get(kind, 0) + count
        if any(fused.values()):
            # Hand the separate projections' own copies back to the device.
            torch.cuda.empty_cache()
            # Zero counts stay: a pass that fused nothing (FP8, LoRA) otherwise shows only as a smaller speedup.
            log("Fused projections: " + ", ".join(f"{count} {kind}" for kind, count in fused.items()))

    def _block_level_offload_components(self) -> List[str]:
        """Components that group CPU offload splits block by block.

        ``block_level`` groups the ModuleLists that are direct children of a
        component, which suits a transformer that holds its blocks there. A
        component that nests its blocks deeper matches nothing, and group
        offload then holds all of it on the device at once, so such a component
        belongs on ``leaf_level``, which recurses.
        """
        return self._get_compiled_pipe_components()

    def _get_compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        return 2  # None = skip step reduction, run full warmup cycle

    def _compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        """``_get_compile_warmup_steps``, or None (the full cycle) under a per-step schedule.

        An attention or GEMM schedule advances once per transformer call and restarts only
        after its last step, so a shortened warmup would leave every later call starting
        partway through the schedule, and some of its backend paths uncompiled.
        """
        if self._spd_settings(self.config) is not None:
            return None  # Reach every SPD grid and expert before timed requests.
        if runtime_state_is_initialized():
            runtime_state = get_runtime_state()
            if runtime_state.has_attention_schedule() or runtime_state.has_gemm_schedule():
                return None
        return self._get_compile_warmup_steps(input_args)

    def _enable_compute_comm_overlap(self) -> None:
        """Enables compute-communication overlap for the model while caring for
        pipeline-parallel models that don't respect the SPMD assumption and could
        deadlock in torch's compiler spmd_check()."""
        torch._inductor.config.reorder_for_compute_comm_overlap = True
        # Restore the list of compute-communication overlap passes that was
        # default in torch<2.10
        torch._inductor.config.reorder_for_compute_comm_overlap_passes = [
            "reorder_compute_for_overlap",
            "sink_waits",
            "raise_comms",
        ]

        # torch >= ~2.13: enabling the overlap machinery activates an SPMD
        # graph-consistency check that issues a WORLD-group all_gather_object at
        # compile time. Pipeline parallelism is non-SPMD (stages compile different
        # graphs at data-dependent times), so that collective deadlocks. For SPMD
        # runs the check is a cheap, useful guard, so only disable it under PP.
        if get_pipeline_parallel_world_size() > 1:
            # KV cache updates specialize on full/patch mode and the Python patch
            # index. The default limit of eight variants is too small for larger
            # patch counts and silently falls back to eager execution.
            # Use the normalized engine config: the runner's CLI config keeps
            # ``None`` when --num_pipeline_patch was omitted, while
            # PipeFusionParallelConfig resolves it to the pipeline degree.
            num_pipeline_patch = self.engine_config.parallel_config.pp_config.num_pipeline_patch
            required_recompile_limit = 2 * num_pipeline_patch + 4
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit,
                required_recompile_limit,
            )
            _ado = getattr(torch._inductor.config, "aten_distributed_optimizations", None)
            if _ado is not None and hasattr(_ado, "spmd_check"):
                _ado.spmd_check = False

    def _reset_pipefusion_compile_state(self, components) -> None:
        """Remove state mutated by eager capture or rank-local compile replay."""
        get_cache_manager().clear()
        state = get_runtime_state()
        state.set_patched_mode(False)
        get_pp_group().reset_buffer()
        for component in components.values():
            reset = getattr(component, "reset_pipefusion_state", None)
            if reset is not None:
                reset()

    def _disable_reduction_autotuning(self) -> None:
        """Give each Inductor reduction one heuristic config, unless ``--inductor_autotune_reductions`` is set."""
        if getattr(self.config, "inductor_autotune_reductions", False):
            return
        # Inductor benchmarks the RBLOCK candidates of a reduction at its first launch, and does
        # not cache the choice when dynamic RBLOCK scaling added the candidate. Each process can
        # then pick a different RBLOCK, so LayerNorms sum in a different order and videos differ
        # from run to run. One heuristic config per reduction keeps runs bit-identical.
        test_configs = getattr(torch._inductor.config, "test_configs", None)
        if test_configs is not None and hasattr(test_configs, "force_filter_reduction_configs"):
            test_configs.force_filter_reduction_configs = True
        if hasattr(torch._inductor.config, "dynamic_scale_rblock"):
            torch._inductor.config.dynamic_scale_rblock = False

    def _compile_model(self, input_args: dict) -> None:
        """Apply the runner's ``torch.compile`` policy and warm every graph.

        Compilation is runner-managed because pipeline wrapping, FSDP, and
        step-cache adapters all change the safe graph boundary. "Declared
        blocks" are the ``fsdp_strategy[name]["wrap_attrs"]`` lists that resolve
        on a component.

        * A PipeFusion stage (any component FSDP does not shard) stays eager,
          because it owns the P2P boundaries and mutable patch/KV state. Its
          declared blocks are compiled, or its bound ``forward`` when the lists
          hold no block. Its real calls are recorded eagerly before wrapping and
          replayed on every rank together afterwards, so no rank traces a graph
          while another waits in ``pipeline_recv``.
        * FSDP components and step-cache targets compile their declared blocks
          and keep the component object, so FSDP hooks and the cache's
          ``forward`` patch stay outside the graphs. So do components of a runner
          that prefers blockwise compilation. A list that resolves counts even
          when empty. With none, a step-cache target is an error and any other
          component falls back to a whole-component wrapper.
        * Other components are replaced by a whole-component compiled wrapper.

        PipeFusion raises Dynamo's recompile limit and leaves it raised: the
        step-cache adapters, applied after this method, trace their own graphs
        when ``run`` or ``profile`` executes. The final warmup runs
        ``_get_compile_warmup_steps`` steps, or the caller's count when that
        returns ``None``.

        A runner that opts in through ``_compiles_vae_decoder`` also has its VAE
        decoder compiled here, in the mode the VAE manager selects for it.
        """
        if self._compiles_vae_decoder():
            self._compile_vae_decoder()
        self._enable_compute_comm_overlap()
        compile_kwargs = {"mode": self._get_compile_mode()}
        pp_degree = getattr(self.config, "pipefusion_parallel_degree", 1)
        compile_kwargs["dynamic"] = (
            self._get_compile_dynamic(input_args) if pp_degree > 1 else self._get_compile_dynamic()
        )
        cache_targets = set(self.settings.transformer_attr_names if self.config.cache_method else ())
        spd_stages = self._spd_settings(self.config) is not None
        requested_shards = getattr(self.config, "fully_shard_components", None)
        compile_args = copy.deepcopy(input_args)
        warmup_steps = self._compile_warmup_steps(input_args)
        if warmup_steps is not None:
            compile_args["num_inference_steps"] = warmup_steps

        components = {}
        for name in self._get_compiled_pipe_components():
            if getattr(self.pipe, name, None) is not None:
                components[name] = getattr(self.pipe, name)
        sharded = {
            name
            for name in components
            if self.config.fully_shard_degree > 1
            and name in self.settings.fsdp_strategy
            and (requested_shards is None or name in requested_shards)
        }
        stages = {name: module for name, module in components.items() if name not in sharded} if pp_degree > 1 else {}

        if pp_degree > 1:
            num_patches = self.engine_config.parallel_config.pp_config.num_pipeline_patch
            local_blocks = sum(
                len(block_list)
                for name, module in components.items()
                for block_list in self._declared_blocks(name, module)
            )
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit,
                pipefusion_recompile_limit(pp_degree, num_patches, local_blocks),
            )

        capture = None
        if stages and runtime_state_is_initialized():
            log("Capturing eager PipeFusion stage inputs for concurrent compile replay...", log_from_all_processes=True)

            def run_pipe(num_inference_steps):
                self._run_timed_pipe({**copy.deepcopy(compile_args), "num_inference_steps": num_inference_steps})

            capture = record_pipefusion_stage_calls(stages, get_runtime_state(), run_pipe)
            if capture.calls:
                log(f"Captured {len(capture.calls)} PipeFusion stage signature(s).", log_from_all_processes=True)
                self._reset_pipefusion_compile_state(stages)

        self._disable_reduction_autotuning()
        for name, module in components.items():
            kwargs = compile_kwargs
            if (spd_stages or usp_sdma.uses_sdma()) and name in self.settings.transformer_attr_names:
                if spd_stages:
                    # One graph per grid; recording CUDA graphs for every grid saves no time.
                    kwargs = {"mode": "default", "dynamic": False}
                if usp_sdma.uses_sdma():
                    kwargs = {**kwargs, **usp_sdma.compile_kwargs(kwargs["mode"], module)}
            blockwise = name in stages or name in sharded or name in cache_targets or self._prefer_blockwise_compile()
            if not blockwise:
                setattr(self.pipe, name, self._compile_whole(module, kwargs))
                continue
            block_lists = self._declared_blocks(name, module)
            for block_list in block_lists:
                for index in range(len(block_list)):
                    block_list[index] = torch.compile(block_list[index], **kwargs)
            if name in stages and not any(len(block_list) for block_list in block_lists):
                module.forward = torch.compile(module.forward, **kwargs)
                continue
            if not block_lists:
                if name in cache_targets:
                    # Compiling the whole component would put the step cache's
                    # transformer.forward patch behind (or inside) the compiled graph.
                    raise ValueError(
                        f"--cache_method {self.config.cache_method} with --use_torch_compile compiles "
                        f"{name} block by block, but none of its block lists "
                        f"{self.settings.fsdp_strategy.get(name, {}).get('wrap_attrs', [])} exist. Name them in "
                        f"fsdp_strategy[{name!r}]['wrap_attrs'] of {type(self).__name__}."
                    )
                setattr(self.pipe, name, self._compile_whole(module, kwargs))
                continue
            if self._compiles_with_cudagraphs(kwargs):
                self._mark_cudagraph_steps(module)

        if capture is not None and capture.calls:
            log(
                f"Compiling {len(capture.calls)} captured PipeFusion stage signature(s) locally...",
                log_from_all_processes=True,
            )
            try:
                replay_pipefusion_stage_calls(capture, self._local_onload_device(), get_model_replica_group())
            finally:
                self._reset_pipefusion_compile_state(stages)
            log("Concurrent PipeFusion compile replay completed.", log_from_all_processes=True)
        self._run_compile_warmup(compile_args)

    def _declared_blocks(self, name: str, module: torch.nn.Module) -> list:
        """Return the block lists named by ``fsdp_strategy[name]["wrap_attrs"]`` that exist on ``module``."""
        block_lists = []
        for attr in self.settings.fsdp_strategy.get(name, {}).get("wrap_attrs", []):
            try:
                block_list = rgetattr(module, attr)
            except AttributeError:
                continue
            if block_list is not None:
                block_lists.append(block_list)
        return block_lists

    def _save_determinism_check_failed_outputs(
        self,
        output: DiffusionOutput,
        iteration: int,
        rank: int,
    ) -> None:
        if not output or (not output.images and not output.videos):
            return  # otherwise save_output() will throw or die

        orig_get_output_name = self.get_output_name

        def _get_output_name(*args, **kwargs):
            return (
                orig_get_output_name(*args, **kwargs) + f"_rank_{rank:02d}_iteration_{iteration:03d}"
                # WARNING: xfuser/core/utils/determinism_check_results.py depends on the
                # specific format of the filename, keep it in sync.
            )

        self.get_output_name = _get_output_name
        try:
            self.save_output(output)
        finally:
            self.get_output_name = orig_get_output_name

    def _determinism_check(
        self,
        iteration: int,
        expected_output: DiffusionOutput,
        output: DiffusionOutput,
        determinism_failures: int,
    ) -> tuple[int, DiffusionOutput]:
        """Determinism check implementation."""
        if iteration == 0:
            expected_output = copy.deepcopy(output)
        elif not outputs_equal(expected_output, output):
            rank = get_world_group().rank
            # WARNING: xfuser/core/utils/determinism_check_results.py depends on this log
            # message format, keep it in sync.
            log_error(
                f"determinism_check[rank {rank}]: iteration {iteration + 1} diverged!",
                log_from_all_processes=True,
            )
            determinism_failures += 1

            if (
                determinism_failures <= self.config.determinism_check
                and rank in self.config.determinism_check_report_ranks
            ):
                if determinism_failures == 1:
                    self._save_determinism_check_failed_outputs(expected_output, 0, rank)
                self._save_determinism_check_failed_outputs(output, iteration, rank)
            # else: do nothing, above is enough

        return determinism_failures, expected_output

    @torch.inference_mode()
    def run(self, input_args: dict) -> Tuple[DiffusionOutput, list]:
        """Run the model and optionally check repeated outputs for determinism.

        A positive ``determinism_check`` value enables exact comparisons against
        the first timed output and sets the failure count at which the failure
        handler starts being called.
        """
        self._validate_frame_rate(input_args)
        self._validate_args(input_args)
        input_args = self._split_prompts_for_dp(input_args)
        timings = []
        output: DiffusionOutput = None
        expected_output = None
        determinism_failures = 0

        if self.config.warmup_calls:
            warmup_args = copy.deepcopy(input_args)
            if self.config.batch_size and isinstance(warmup_args.get("prompt"), list):
                warmup_args["prompt"] = warmup_args["prompt"][: self.config.batch_size]
            self._run_warmup_calls(warmup_args)

        # Compile warmup traces the graphs, then frees its outputs, so the next
        # call re-records. Absorb that here unless an explicit warmup already did.
        captured_cudagraph = self._warmup_cudagraph_capture(input_args)

        if self.config.determinism_check > 0:
            log(
                f"Since determinism check is enabled ({self.config.determinism_check}), "
                "'Total time spent' reported at the end of all iterations will be "
                "inflated and include the time spent on the check. "
                "Individual iteration timings will not be affected."
            )

        timing_module = get_timing_module()
        inference_start = timing_module.Event(enable_timing=True)
        inference_end = timing_module.Event(enable_timing=True)
        timing_module.synchronize()

        inference_start.record()
        for iteration in range(self.config.num_iterations):
            log(f"Running iteration {iteration + 1}/{self.config.num_iterations}")

            if self.config.batch_size:  # Run in batched mode
                output, batch_timings = self._run_pipe_batched(input_args)
                timings += batch_timings
            else:  # Run all in one go
                output, timing = self._run_timed_pipe(input_args)
                timings.append(timing)
                log(f"Iteration {iteration + 1} completed in {timing:.2f}s")

            if self.config.determinism_check > 0:
                determinism_failures, expected_output = self._determinism_check(
                    iteration,
                    expected_output,
                    output,
                    determinism_failures,
                )

        inference_end.record()
        timing_module.synchronize()

        output = self._gather_dp_outputs(output)

        if not self.config.warmup_calls and not captured_cudagraph and len(timings) > 1:
            # Without a warmup, the first timed run absorbs one-time costs such as compilation.
            timings.pop(0)
        log(f"Average time over {len(timings)} runs: {sum(timings) / len(timings):.2f}s")
        log(f"Total time spent: {inference_start.elapsed_time(inference_end) / 1000:.2f}s")

        return output, timings

    def _run_pipe_batched(self, input_args: dict) -> Tuple[List[DiffusionOutput], list]:
        """Run the pipeline in batches"""
        batch_size = self.config.batch_size
        all_prompts = input_args["prompt"]
        timings = []
        all_outputs = []
        batch_count = len(all_prompts) // batch_size + (1 if len(all_prompts) % batch_size != 0 else 0)

        for batch_index in range(0, batch_count):
            batch_args = copy.deepcopy(input_args)
            prompts = batch_args["prompt"][batch_index * batch_size : (batch_index + 1) * batch_size]
            batch_args["prompt"] = prompts

            log(
                f"Processing batch {batch_index} with prompts {batch_index * batch_size} to {(batch_index + 1) * batch_size}"
            )
            output, timing = self._run_timed_pipe(batch_args)
            timings.append(timing)
            all_outputs.append(output)
            log(f"Batch {batch_index} completed in {timing:.2f}s")

        return DiffusionOutput.from_outputs(all_outputs, self.settings.model_output_type), timings

    def _records_cudagraphs(self) -> bool:
        """Whether a compiled component records CUDA graphs; override when one component's mode differs."""
        return self._get_compile_mode() in self.CUDAGRAPH_COMPILE_MODES

    def _transformer_records_cudagraphs(self) -> bool:
        """Whether the compiled transformer replays CUDA graphs, as _compile_model will compile it.

        Asked from the config, with --ulysses_sdma_kernel_issue auto as initialize resolved it: the
        loader asks it to choose the FP8 backend before the runtime state, which usp_sdma.compile_mode
        reads, exists. No graphs without --use_torch_compile, in a mode that records none, with SPD's
        reduced stages, or where the transport issues its SDMA copies from the host. Override where _compile_model compiles the
        transformer in a mode other than _get_compile_mode's. Two runners do and keep this answer, so
        TorchAO FP8 when compiled: MiniMax-H3, whose transformer takes graphs from
        _transformer_compile_mode, and LTX, which keeps them under host-issued SDMA copies.
        """
        config = self.config
        if not config.use_torch_compile or self._get_compile_mode() not in self.CUDAGRAPH_COMPILE_MODES:
            return False
        if self._spd_settings(config) is not None:
            return False
        a2a = UlyssesA2AConfig(mode=config.ulysses_a2a, kernel_issue=config.ulysses_sdma_kernel_issue)
        return not usp_sdma.issues_from_host(a2a, config.ulysses_degree or 1)

    def _cudagraph_capture_steps(self, input_args: dict) -> Optional[int]:
        """Steps of the untimed call that records CUDA graphs, or None for the full call.

        Fewer steps suffice when every denoising step replays the same graphs: a step boundary
        per transformer call (``torch.compiler.cudagraph_mark_step_begin``) gives that, and so do
        outputs that are dead before the next call, as ``_compile_whole`` clones them. Otherwise
        each step of a call records graphs of its own. Compiled block by block (sharding,
        PipeFusion), the short call is unmeasured and stays off.
        """
        config = self.config
        if (
            not self.SHORT_CUDAGRAPH_CAPTURE
            or config.fully_shard_degree > 1
            or config.pipefusion_parallel_degree > 1
            or self._prefer_blockwise_compile()
        ):
            return None
        return self._compile_warmup_steps(input_args)

    def _warmup_cudagraph_capture(self, input_args: dict) -> bool:
        """Record CUDA graphs once, before timings, and report whether that happened.

        This is not the compile-time capture. ``_run_compile_warmup`` still traces
        the graphs (and, with ``--profile_capture_phase``, profiles that recording).
        ``--warmup_calls`` is also left to do its own full pipe calls. Both of those
        already give the measured loop a warmed allocator, so this adds a call only
        when neither has, and only for modes that actually record CUDA graphs.
        """
        if not getattr(self.config, "use_torch_compile", False):
            return False
        if self.config.warmup_calls:
            return False
        if not self._records_cudagraphs():
            return False

        capture_args = copy.deepcopy(input_args)
        if self.config.batch_size and isinstance(capture_args.get("prompt"), list):
            capture_args["prompt"] = capture_args["prompt"][: self.config.batch_size]
        steps = self._cudagraph_capture_steps(input_args)
        if steps is not None:
            capture_args["num_inference_steps"] = steps
        log("CUDA graph capture warmup (untimed, excluded from timings)...")
        _output, timing = self._run_timed_pipe(capture_args)
        del _output
        log(f"CUDA graph capture warmup completed in {timing:.2f}s")
        return True

    def _run_warmup_calls(self, input_args: dict) -> None:
        """Run initial warmup calls if specified"""
        if self.config.warmup_calls:
            log(f"Warming up model with {self.config.warmup_calls} calls...")
            for iteration in range(self.config.warmup_calls):
                log(f"Warmup iteration {iteration + 1}/{self.config.warmup_calls}")
                self._run_timed_pipe(input_args)
            log("Warmup complete.")

    @torch.inference_mode()
    def profile(self, input_args: dict) -> Tuple[DiffusionOutput, list, torch.profiler.profiler.profile]:
        """Profile the model execution"""
        self._validate_frame_rate(input_args)
        self._validate_args(input_args)
        input_args = self._split_prompts_for_dp(input_args)

        schedule = torch.profiler.schedule(
            wait=self.config.profile_wait,
            warmup=self.config.profile_warmup,
            active=self.config.profile_active,
            repeat=1,
        )
        num_repetitions = self.config.profile_wait + self.config.profile_warmup + self.config.profile_active
        with_stack = self.config.profile_with_stack
        batch_size = self.config.batch_size or 1
        height = input_args.get("height", 0)
        width = input_args.get("width", 0)
        annotation = f"execute_diffusion_{batch_size}_{height}x{width}"

        with profile(
            activities=_profiler_device_activities(),
            schedule=schedule,
            record_shapes=True,
            with_stack=with_stack,
        ) as profile_object:
            for iteration in range(num_repetitions):
                log(f"Profiling iteration {iteration + 1}/{num_repetitions}")
                with record_function(annotation):
                    if self.config.batch_size:  # Run in batched mode
                        output, batch_timings = self._run_pipe_batched(input_args)
                        timing = sum(batch_timings)
                    else:  # Run all in one go
                        output, timing = self._run_timed_pipe(input_args)
                profile_object.step()
                log(f"Profiling iteration {iteration + 1} completed in {timing:.2f}s")

        output = self._gather_dp_outputs(output)

        return output, [], profile_object

    def preprocess_args(self, input_args: dict) -> dict:
        """Preprocess input arguments before passing them to the model"""
        args = copy.deepcopy(input_args)

        # Apply model specific default input values
        for default_key, _ in DefaultInputValues.__annotations__.items():
            if args.get(default_key, None) is None:
                default_value = getattr(self.default_input_values, default_key)
                if default_value is not None:
                    args[default_key] = default_value
                    log(f"Parameter '{default_key}' not specified. Using model-specific default value: {default_value}")

        # Dataset to prompts
        if input_args.get("dataset_path", None):
            args["prompt"] = load_dataset_prompts(input_args["dataset_path"])

        negative_prompt = args.get("negative_prompt")
        if negative_prompt and isinstance(negative_prompt, list) and len(negative_prompt) == 1:
            args["negative_prompt"] = negative_prompt[0]

        self._validate_frame_rate(args)
        args = self._preprocess_args_images(args)
        return args

    def _preprocess_args_images(self, input_args: dict) -> dict:
        """Preprocess image inputs if necessary"""
        self._validate_args(input_args)
        images = [load_image(path) for path in input_args.get("input_images", [])]
        input_args["input_images"] = images
        return input_args

    def save_output(self, output: DiffusionOutput) -> None:
        """Saves the output based on its type"""
        # Assumes output only has images or videos, not both
        if output.images:
            for image_index, (image, pipe_args) in enumerate(output.get_outputs()):
                output_name = self.get_output_name(pipe_args)
                output_path = f"{self.config.output_directory}/{output_name}_{image_index}.png"
                image.save(output_path)
                log(f"Output image saved to {output_path}")
        elif output.videos:
            for video_index, (video, pipe_args) in enumerate(output.get_outputs()):
                output_name = self.get_output_name(pipe_args)
                output_path = f"{self.config.output_directory}/{output_name}_{video_index}.mp4"
                encode_video(video, fps=self.settings.fps, output_path=output_path)
                log(f"Output video saved to {output_path}")
        else:
            raise NotImplementedError("No output to save.")

    def save_timings(self, timings: list) -> None:
        timing_file_name = f"{self.config.output_directory}/timings.json"
        with open(timing_file_name, "w") as timing_file:
            json.dump(timings, timing_file, indent=2)
        log(f"Timings saved to {self.config.output_directory}/timings.json")

    def save_profile(self, profile: torch.profiler.profiler.profile) -> None:
        profile_file = f"{self.config.output_directory}/profile_trace_rank_{get_world_group().rank}.json.gz"
        profile.export_chrome_trace(profile_file)
        log(f"Profile trace saved to {profile_file}", log_from_all_processes=True)

    def prepare_run(self, input_args: dict) -> None:
        """Prepare model state before a pipeline invocation."""
        self._vae_manager.prepare_run(self._decoding_vaes(), input_args)
        # Warmups advance the step counter too, so each invocation starts the schedules at step 0.
        if runtime_state_is_initialized():
            get_runtime_state().reset_step_counter()

    def _run_timed_pipe(self, input_args: dict) -> Tuple[DiffusionOutput, float]:
        """Run the pipeline and time its latency from the synchronized across all ranks beginning
        of the model execution, till the moment the current rank finishes.

        Later, we typically discard timings of all ranks except the last one, which is assumed to
        be the rank providing model's output.
        """

        self.prepare_run(input_args)
        replica = get_model_replica_group()

        timing_module = get_timing_module()
        start = timing_module.Event(enable_timing=True)
        end = timing_module.Event(enable_timing=True)

        timing_module.synchronize()
        replica.barrier()  # aligns all ranks in the replica as closely as possible

        start.record()
        out = self._run_pipe(input_args)
        end.record()
        end.synchronize()  # we don't care about other streams if there are any

        elapsed_time = start.elapsed_time(end) / 1000  # Convert to seconds
        return out, elapsed_time

    def _run_compile_warmup(self, compile_args: dict) -> None:
        """Run compilation warmup, optionally profiling the CUDA graph recording phase."""
        enable_capture = (
            self.config.profile_capture_phase
            and self._get_compile_mode() == "reduce-overhead"
            and not self.pipe.scheduler.config.shift_terminal
        )
        if not enable_capture:
            self._run_timed_pipe(compile_args)
            return

        # Phase 1: Dynamo trace + Inductor compile + eager warmup (1 step). A compiled function that runs more
        # than once in a call, such as a text encoder or a block-wise compiled transformer, would record its graph
        # here, outside the profiler. Keeping every function in warmup leaves each recording to phase 2.
        compile_args["num_inference_steps"] = 1
        with torch._inductor.config.patch({"triton.force_cudagraphs_warmup": True}):
            self._run_timed_pipe(compile_args)

        # Phase 2: CUDA graph recording under profiler (1 step).
        log("Profiling CUDA graph recording phase for shape trace...")
        capture_dir = f"{self.config.output_directory}/capture_traces"
        os.makedirs(capture_dir, exist_ok=True)
        rank = get_world_group().rank
        capture_path = f"{capture_dir}/capture_trace_rank_{rank}.json.gz"
        with profile(
            activities=_profiler_device_activities(),
            record_shapes=True,
            with_stack=True,
            on_trace_ready=lambda prof: prof.export_chrome_trace(capture_path),
        ):
            self._run_timed_pipe(compile_args)
        log(f"Capture trace saved to {capture_path}")

    def get_output_name(self, input_args) -> str:
        """Generate a unique output name based on model and config"""
        use_compile = self.config.use_torch_compile
        ulysses_degree = self.config.ulysses_degree or 1
        ring_degree = self.config.ring_degree or 1
        height = input_args["height"]
        width = input_args["width"]
        name = f"{self.settings.output_name}_u{ulysses_degree}r{ring_degree}_tc_{use_compile}_{height}x{width}"
        if self.config.task:
            name += f"_{self.config.task}"
        return name

    def _post_load_and_state_initialization(self, input_args: dict) -> None:  ##TODO: should this be renamed?
        """Hook for any post model-load and state initialization"""

        self.loader.materialize_pipeline()
        if self._fuses_projections():
            self._fuse_projections()

        if self.config.use_hybrid_attn_schedule:
            self._setup_hybrid_attn_schedule(input_args)

        if self.config.use_hybrid_gemm_schedule:
            self._setup_hybrid_gemm_schedule(input_args)

        if runtime_state_is_initialized():
            get_runtime_state().configure_attention_backends(
                input_args.get("num_inference_steps"), self._calculate_hybrid_attention_step_multiplier(input_args)
            )

        if self.config.use_vae_channels_last_format:
            self._convert_vae_to_channels_last()

        if self.features.shards_modulation:
            self._shard_modulation()

        if self.features.transposes_linears:
            self._transpose_linears()

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        return 1

    def _setup_hybrid_attn_schedule(self, input_args: dict) -> None:
        """
        Setup hybrid attention schedule: high precision backend at start/end, low precision backend in the middle,
        or a custom schedule provided by the user.
        """
        if not self.config.hybrid_attn_schedule and input_args["num_hybrid_attn_high_precision_steps"] is None:
            raise ValueError(
                "You must provide 'num_hybrid_attn_high_precision_steps' to use the hybrid attention schedule."
            )
        multiplier = self._calculate_hybrid_attention_step_multiplier(input_args)
        total_steps = input_args["num_inference_steps"] * multiplier
        if (
            self.config.hybrid_attn_low_precision_backend is None
            or self.config.hybrid_attn_high_precision_backend is None
        ):
            attention_schedule = AttentionSchedule.from_comma_delimited_string(self.config.hybrid_attn_schedule)
            if attention_schedule.total_steps != total_steps:
                raise ValueError(
                    f"Hybrid attention schedule total steps {attention_schedule.total_steps} does not match input steps {total_steps} (input_args['num_inference_steps']={input_args['num_inference_steps']}, multiplier={multiplier})."
                )
        else:
            num_high_precision_steps = input_args["num_hybrid_attn_high_precision_steps"] * multiplier
            low_precision_backend = AttentionBackendType[self.config.hybrid_attn_low_precision_backend.upper()]
            high_precision_backend = AttentionBackendType[self.config.hybrid_attn_high_precision_backend.upper()]
            attention_schedule = create_hybrid_attn_schedule(
                num_high_precision_steps=num_high_precision_steps,
                low_precision_backend=low_precision_backend,
                high_precision_backend=high_precision_backend,
                total_steps=total_steps,
                check_compat=get_runtime_state()._check_if_backend_compatible_with_current_configuration,
            )

        log("Enabling hybrid attention schedule")
        log(f"Hybrid attention schedule: {attention_schedule.backends}", debug=True)
        get_runtime_state().set_attention_schedule(attention_schedule, total_steps=total_steps)

    def _setup_hybrid_gemm_schedule(self, input_args: dict) -> None:
        """
        Use the selected profile's high GEMM format at denoising endpoints.
        """
        multiplier = self._calculate_hybrid_attention_step_multiplier(input_args)
        total_steps = input_args["num_inference_steps"] * multiplier

        if self.config.hybrid_gemm_schedule is not None:
            denoising_schedule = GemmPrecisionSchedule.from_comma_delimited_string(
                self.config.hybrid_gemm_schedule,
                low_format=self.config.gemm_quantization_spec.low,
                high_format=self.config.gemm_quantization_spec.high,
            )
            if denoising_schedule.total_steps != input_args["num_inference_steps"]:
                raise ValueError(
                    f"GEMM schedule has {denoising_schedule.total_steps} entries, "
                    f"expected {input_args['num_inference_steps']} denoising steps."
                )
            gemm_schedule = GemmPrecisionSchedule(
                [precision for precision in denoising_schedule.use_high_precision_schedule for _ in range(multiplier)]
            )
        else:
            count = input_args["num_hybrid_gemm_high_precision_steps"]
            if count is None:
                raise ValueError("Hybrid GEMM scheduling requires num_hybrid_gemm_high_precision_steps.")
            gemm_schedule = create_hybrid_gemm_schedule(
                num_high_precision_steps=count * multiplier,
                total_steps=total_steps,
            )

        log("Enabling hybrid GEMM schedule")
        log(f"Hybrid GEMM schedule (high precision=True): {gemm_schedule.use_high_precision_schedule}", debug=True)
        get_runtime_state().set_gemm_schedule(gemm_schedule, total_steps=total_steps)

    def _convert_vae_to_channels_last(self) -> None:
        """Forward channels-last conversion for subclass compatibility."""
        self._vae_manager.convert_to_channels_last(self._decoding_vaes())

    def _make_generator(self, seed: int) -> torch.Generator:
        """Generator on the pipe's execution device (cuda normally, cpu under offload).

        randn_tensor requires the generator device to match the tensor's; hardcoding cuda
        breaks when CPU offload runs the pipeline on cpu.
        """
        return torch.Generator(device=self.pipe._execution_device).manual_seed(seed)

    def _install_spd_hooks(self, pipe_kwargs):
        settings = self._spd_settings(self.config)
        on_transition = None
        if self.config.cache_method and settings is not None:
            # Compile warmup can run before the cache is attached.
            on_transition = self._spd_cache_transition_hook()

        return spd_request(
            self.pipe,
            **self.spd_integration,
            spd_planner=self.spd_planner,
            spd_settings=settings,
            spd_on_transition=on_transition,
            **pipe_kwargs,
        )

    @abc.abstractmethod
    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        """Execute the pipeline. Must be implemented by subclasses."""
        pass

    @abc.abstractmethod
    def _load_model(self) -> DiffusionPipeline:
        """Load the model. Must be implemented by subclasses."""
        pass

    def _split_prompts_for_dp(self, input_args: dict) -> dict:
        """Shard prompts across data-parallel groups so each group processes a subset."""
        if self.config.data_parallel_degree == 1:
            return input_args

        dp_world_size = get_data_parallel_world_size()
        dp_rank = get_data_parallel_rank()
        prompts = input_args.get("prompt")
        negative_prompts = input_args.get("negative_prompt")

        # --prompt takes nargs="*", so one prompt on the command line arrives
        # as a one-element list.
        if isinstance(prompts, str) or len(prompts) == 1:
            log(f"Single prompt with dp_world_size={dp_world_size}: all DP groups will process the same prompt.")
            return input_args

        if len(prompts) < dp_world_size:
            raise ValueError(
                f"Number of prompts ({len(prompts)}) is less than data_parallel_world_size ({dp_world_size}). "
            )

        if self._wrapper_parallelizes_vae() and len(prompts) % dp_world_size:
            raise ValueError(
                f"--use_parallel_vae gathers the latents of every DP group, so the {len(prompts)} prompts "
                f"must divide evenly across --data_parallel_degree {dp_world_size}."
            )

        local_prompts = prompts[dp_rank::dp_world_size]
        if isinstance(negative_prompts, list) and len(negative_prompts) != 1:
            local_negative_prompts = negative_prompts[dp_rank::dp_world_size]
        else:
            local_negative_prompts = negative_prompts
        log(f"Each DP group will process {len(local_prompts)} prompts out of {len(prompts)} total prompts.")

        split_args = copy.copy(input_args)
        split_args["prompt"] = local_prompts
        split_args["negative_prompt"] = local_negative_prompts
        return split_args

    def _wrapper_parallelizes_vae(self) -> bool:
        """Return whether a legacy wrapper runs its parallel VAE decode path.

        The runner shards the decoder, but such a wrapper gathers every DP group's
        latents for the decode and returns the output on rank 0.
        """
        return self._legacy_pipe is not None and self._legacy_pipe.parallelizes_vae()

    def _gather_dp_outputs(self, output: DiffusionOutput) -> Optional[DiffusionOutput]:
        """
        Gathers DiffusionOutput objects from all DP groups onto the last rank.

        Within each SP group every rank holds an identical copy of the output
        Only the first rank in the SP group sends the real payload,
        the other ranks send None to keep the collective valid.

        A legacy pipeline wrapper returns images only on the ranks its own
        ``is_dp_last_group()`` selects, so those ranks send instead.
        """
        # Without DP the output is already on the saving rank, unless a legacy
        # wrapper decodes with a parallel VAE and so returns it on rank 0.
        if self.config.data_parallel_degree == 1 and not self._wrapper_parallelizes_vae():
            return output

        world_group = get_world_group()
        last_rank = world_group.world_size - 1

        if self._legacy_pipe is not None:
            is_representative = self._legacy_pipe.is_dp_last_group()
        else:
            is_representative = get_sequence_parallel_rank() == 0 and get_classifier_free_guidance_rank() == 0
        send_obj = output if is_representative else None

        gather_list = [None] * world_group.world_size if world_group.rank == last_rank else None

        torch.distributed.gather_object(send_obj, gather_list, dst=last_rank)

        if world_group.rank == last_rank:
            real_outputs = [o for o in gather_list if o is not None]
            return DiffusionOutput.from_outputs(real_outputs, self.settings.model_output_type)
        return None

    def _validate_frame_rate(self, input_args: dict) -> None:
        """Refuse a --frame_rate the model does not generate at. Not part of `_validate_args`, which a runner can replace:
        one that ignored the option would save the clip at its own rate."""
        frame_rate = input_args.get("frame_rate")
        if frame_rate is not None and frame_rate not in self.frame_rates:
            rates = " or ".join(f"{rate:g}" for rate in self.frame_rates)
            raise ValueError(
                f"Model {self.settings.model_name} does not support --frame_rate {frame_rate:g}"
                + (f"; it generates at {rates} fps." if rates else ".")
            )

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments. Can be overridden by subclasses."""
        if input_args["prompt"] is None and input_args["dataset_path"] is None:
            raise ValueError("Either 'prompt' or 'dataset_path' must be provided in input arguments.")

        spd_stages = self._spd_settings(self.config)
        if spd_stages is not None:
            self.spd_planner.check(spd_stages, input_args["num_inference_steps"])

        if self.settings.resolution_divisor:
            if (
                input_args["height"] % self.settings.resolution_divisor != 0
                or input_args["width"] % self.settings.resolution_divisor != 0
            ):
                raise ValueError(
                    f"Model {self.settings.model_name} requires height and width to be divisible by {self.settings.resolution_divisor}."
                )
