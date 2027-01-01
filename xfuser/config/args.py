import argparse
import dataclasses
import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, List, Tuple, Union

from xfuser.logger import init_logger
from xfuser.config.attention_a2a_codecs import GEMM_FORMAT_OUTPUT_CODECS
from xfuser.config.attention_a2a import (
    ATTENTION_A2A_HADAMARD_PLACEMENTS,
    ATTENTION_A2A_OUTPUT_HOPS,
    ATTENTION_A2A_PROFILES,
    AttentionA2AConfig,
    sol_input_is_packed_mx,
    sol_input_recipe,
)
from xfuser.config.defaults import DEFAULT_FP8_COMMS_SAFETY_FACTOR
from xfuser.config.ulysses_a2a import KERNEL_ISSUE_SETTINGS, UlyssesA2AConfig, kernel_issue_setting
from xfuser.config.gemm import (
    GemmQuantizationSpec,
    load_gemm_config,
    parse_gemm_quantization,
)

# Do not import torch or the runtime (xfuser.config.config, xfuser.core) at
# module level. The argument parser must load without them, for example to
# show --help.
if TYPE_CHECKING:
    import torch

    from xfuser.config.config import (
        EngineConfig,
        FastAttnConfig,
        InputConfig,
        ModelConfig,
        ParallelConfig,
        RuntimeConfig,
    )

logger = init_logger(__name__)


class FlexibleArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that allows both underscore and dash in names."""

    def _normalize_name(self, name: str) -> str:
        # First, try the standard normalization (all hyphens to underscores)
        fully_normalized = "--" + name[len("--") :].replace("-", "_")
        if fully_normalized in self._option_string_actions:
            return fully_normalized

        # If not found, check if it's a BooleanOptionalAction (starts with --no-)
        if name.startswith("--no-"):
            no_dash_normalized = "--no-" + name[len("--no-") :].replace("-", "_")
            if no_dash_normalized in self._option_string_actions:
                return no_dash_normalized

        return fully_normalized

    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]

        processed_args = []
        for arg in args:
            if arg.startswith("--"):
                if "=" in arg:
                    key, value = arg.split("=", 1)
                    processed_args.append(f"{self._normalize_name(key)}={value}")
                else:
                    processed_args.append(self._normalize_name(arg))
            else:
                processed_args.append(arg)

        return super().parse_args(processed_args, namespace)


def nullable_str(val: str):
    if not val or val == "None":
        return None
    return val


def block_size(val: str) -> Tuple[int, int]:
    """Parse a block-sparse tile written as ``QxKV``, e.g. ``64x64``."""
    parts = val.lower().split("x")
    try:
        q_tile, kv_tile = (int(part) for part in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"block size must be QxKV, e.g. 64x64; got {val!r}") from None
    if q_tile <= 0 or kv_tile <= 0:
        raise argparse.ArgumentTypeError(f"block size tiles must be positive; got {val!r}")
    return q_tile, kv_tile


# --vae_dtype choices -> torch dtype attribute names.
VAE_DTYPES = {"bf16": "bfloat16", "fp32": "float32"}


_DETERMINISM_CHECK_HELP = (
    "Set to a positive failure threshold to compare every timed iteration with "
    "the first using exact equality, not a tolerance. The failure handler is "
    "called for each rank enabled by --determinism_check_report_ranks on each "
    "divergence until the threshold is reached. "
    "Disabled at 0 or below. Enabling retains and compares full output payloads, "
    "which adds memory, synchronization, and transfer overhead."
)

_DETERMINISM_CHECK_REPORT_RANKS_DEFAULT = "last"

_DETERMINISM_CHECK_REPORT_RANKS_HELP = (
    "Ranks on which determinism failures save serialized outputs. Accepts a "
    "comma-separated list of integers, an empty value, or one of: all, first, "
    "last, none. Empty and none select no ranks. "
    f"Defaults to {_DETERMINISM_CHECK_REPORT_RANKS_DEFAULT}. Many failures "
    "may produce many large output files; restrict output to selected ranks "
    "based on model specifics. The none value is useful with a positive "
    "--determinism_check when only log messages, but no files, are needed."
)


def _normalize_determinism_check_report_ranks(value: str) -> frozenset[int]:
    """Resolve a rank string; ``none`` and empty values select no ranks."""
    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError as exc:
        raise ValueError("WORLD_SIZE must be a positive integer") from exc
    if world_size <= 0:
        raise ValueError("WORLD_SIZE must be a positive integer")
    if not isinstance(value, str):
        raise TypeError("determinism_check_report_ranks must be a string")

    value = value.strip()
    if value == "all":
        ranks = frozenset(range(world_size))
    elif value == "first":
        ranks = frozenset({0})
    elif value == "last":
        ranks = frozenset({world_size - 1})
    elif value in ("none", ""):
        ranks = frozenset()
    else:
        parts = [p.strip() for p in value.split(",")]
        if any(not part for part in parts):
            raise ValueError(
                "determinism_check_report_ranks must be a comma-separated list "
                "of integers, empty, or one of: all, first, last, none"
            )
        try:
            ranks = frozenset(int(part) for part in parts)
        except ValueError as exc:
            raise ValueError(
                "determinism_check_report_ranks must be a comma-separated list "
                "of integers, empty, or one of: all, first, last, none"
            ) from exc

    invalid_ranks = sorted(rank for rank in ranks if rank < 0 or rank >= world_size)
    if invalid_ranks:
        raise ValueError(f"determinism_check_report_ranks contains ranks outside 0..{world_size - 1}: {invalid_ranks}")
    return ranks


def _normalize_mha_v4_kv_splits(value: Union[str, int]) -> Union[str, int]:
    """Resolve ``auto`` or a positive split count, given as text or an int."""
    if value == "auto":
        return value
    if isinstance(value, str) and value.isdecimal():
        splits = int(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        splits = value
    else:
        splits = 0
    if splits < 1:
        raise ValueError(f"--mha_v4_kv_splits must be 'auto' or a positive integer, got {value!r}")
    return splits


def _add_gemm_profile_args(parser) -> None:
    parser.add_argument(
        "--gemm_quantization",
        type=parse_gemm_quantization,
        default=None,
        help=(
            "Transformer GEMM precision: none, fp8, fp4, fp6, a6w4, int8, or a supported low=fp4,high=<format> pair."
        ),
    )
    parser.add_argument(
        "--gemm_config",
        type=nullable_str,
        default=None,
        help="Optional YAML file with advanced GEMM target, schedule, or FP8 backend settings.",
    )


def _add_attention_a2a_args(parser) -> None:
    parser.add_argument(
        "--attention_a2a",
        choices=ATTENTION_A2A_PROFILES,
        default="none",
        help=(
            "AITER Attention A2A input-hop profile. Explicit profiles require "
            "and validate a matching --attention_backend; auto infers the "
            "profile from the active backend, including hybrid schedules. "
            "When Tier-2 async lowering is unavailable, xDiT uses the Tier-1 "
            "ordered path; if neither path is supported, initialization fails "
            "and this option must be disabled."
        ),
    )
    parser.add_argument(
        "--attention_a2a_hadamard",
        choices=ATTENTION_A2A_HADAMARD_PLACEMENTS,
        default="auto",
        help=(
            "Q/K Hadamard placement for Attention A2A. 'auto' uses the recipe "
            "default (none for INT8, preprocess for the MX/FP8 profiles). "
            "--pre_attention_monokernel takes auto or preprocess."
        ),
    )
    parser.add_argument(
        "--attention_a2a_output",
        choices=ATTENTION_A2A_OUTPUT_HOPS,
        default="none",
        help=(
            "Attention A2A output-hop transport. 'mori' quantizes the attention "
            "output to the activation format of the following output-projection "
            "GEMM (TorchAO FP8, MXFP4, MXFP6, or A6W4) and performs the inverse "
            "Ulysses all-to-all through MoRI. Requires a --gemm_quantization "
            "profile built from fp8, fp4, fp6, or a6w4. It serves any attention "
            "backend: with --attention_a2a none, or under --attention_a2a auto "
            "for a backend without an input recipe such as a non-MHA-v4 one, "
            "the input takes the regular all-to-all and only the output hop runs."
        ),
    )
    parser.add_argument(
        "--pre_attention_monokernel",
        action="store_true",
        help=(
            "Run each self-attention's input through AITER's pre-attention "
            "monokernel: one kernel for the fused Q/K/V projection, the Q/K prep, the "
            "quantization into the Attention A2A profile and the Ulysses all-to-all. "
            "Implies --attention_a2a auto unless a profile is given. It needs "
            "--gemm_quantization fp6, or int8 where the model supports it, and a dense MHA v4 "
            "backend with an Attention A2A input recipe; a configuration it cannot serve in "
            "every self-attention is refused. docs/runner/models.md lists the models that take it."
        ),
    )
    parser.add_argument(
        "--post_attention_monokernel",
        action="store_true",
        help=(
            "With --pre_attention_monokernel and --gemm_quantization fp6, also run the rest of each "
            "transformer block on AITER's A6W6 host GEMM: the attention output's exchange "
            "and the output projection as one GEMM that starts once every peer's part has landed, "
            "the FFN as two GEMMs with the GELU in the first one's epilogue, and each "
            "LayerNorm and modulation straight into the next GEMM's MXFP6 input, with "
            "the residuals in the GEMM epilogues. With --use_torch_compile, the transformers compile block by block."
        ),
    )
    parser.add_argument(
        "--text_kv_cache",
        action="store_true",
        help=(
            "With --post_attention_monokernel, keep each block's cross-attention K and V "
            "of the text across the denoising steps of a generation, on the models that "
            "docs/runner/models.md lists for it."
        ),
    )


def _add_spd_args(parser) -> None:
    parser.add_argument(
        "--use_spd",
        action="store_true",
        help="Enable Spectral Progressive Diffusion on a supported checkpoint.",
    )
    parser.add_argument(
        "--spd_scales",
        type=float,
        nargs="+",
        default=xFuserArgs.spd_scales,
        help="Increasing spatial scales ending at 1. The model adapter selects supported stage grids.",
    )
    parser.add_argument(
        "--spd_tolerance",
        type=float,
        default=xFuserArgs.spd_tolerance,
        help=("Error tolerance in (0, 1) for leaving a reduced stage; a larger one stays there longer. Default: 0.01."),
    )
    parser.add_argument(
        "--spd_full_steps",
        type=int,
        default=xFuserArgs.spd_full_steps,
        help=(
            "Denoising steps at full size before the reduced stages. More steps keep the image "
            "closer to the one without SPD, and take longer. Default: 5."
        ),
    )
    parser.add_argument(
        "--spd_window",
        type=float,
        default=xFuserArgs.spd_window,
        help=(
            "Scale of the attention window, which shrinks as the noise falls; 1 is the width that the "
            "model's power law gives. Needs --attention_backend aiter_bf16 or aiter_fp8. "
            "Default: 0, the backend's own attention."
        ),
    )


@dataclass
class xFuserArgs:
    """Arguments for xFuser engine."""

    # Model arguments
    model: str = ""
    download_dir: Optional[str] = None
    vdn_transformer_dir: Optional[str] = None
    vdn_window_backend: Optional[str] = None
    trust_remote_code: bool = False
    lora_path: Optional[str] = None
    lora_weight_name: Optional[str] = None
    lora_scale: float = 1.0
    # Runtime arguments
    warmup_steps: int = 1
    # use_cuda_graph: bool = True
    use_parallel_vae: bool = False
    # with use_parallel_vae: "distvae" (DistVAE adapters) or "sharded" (row-sharded decode of the Wan,
    # Qwen-Image, Qwen-Image-2.1, HunyuanVideo-1.5, AutoencoderKL and FLUX.2 VAEs on fused channels-last kernels,
    # xfuser/model_executor/layers/vae_sharded; falls back to DistVAE for other VAEs)
    parallel_vae_impl: str = "distvae"
    # halo rows of the sharded decode: "auto", "nccl", "sdma" or "sdma_kernel" (copies issued by a GPU kernel)
    parallel_vae_halo: str = "auto"
    # use_profiler: bool = False
    use_torch_compile: bool = False
    inductor_autotune_reductions: bool = False
    use_onediff: bool = False
    use_spd: bool = False
    spd_scales: Tuple[float, ...] = (0.75, 1.0)
    spd_tolerance: float = 0.01
    spd_full_steps: int = 5
    spd_window: float = 0.0
    # Parallel arguments
    # data parallel
    data_parallel_degree: int = 1
    use_cfg_parallel: bool = False
    # sequence parallel
    shard_dit: Optional[bool] = False
    ulysses_degree: Optional[int] = 1
    ring_degree: Optional[int] = 1
    attn2d_row_degree: int = 1
    attn2d_col_degree: int = 1
    # tensor parallel
    tensor_parallel_degree: int = 1
    text_encoder_tp_degree: int = 1
    split_scheme: Optional[str] = "row"
    vae_parallel_size: int = 0
    dit_parallel_size: int = 0
    # pipefusion parallel
    pipefusion_parallel_degree: int = 1
    num_pipeline_patch: Optional[int] = None
    attn_layer_num_for_pp: Optional[List[int]] = None
    # Input arguments
    height: int = 1024
    width: int = 1024
    num_frames: int = 49
    num_inference_steps: int = 20
    max_sequence_length: int = 256
    img_file_path: Optional[str] = None
    prompt: Union[str, List[str]] = ""
    negative_prompt: Union[str, List[str]] = ""
    no_use_resolution_binning: bool = False
    seed: int = 42
    output_type: str = "pil"
    guidance_scale: float = 3.5
    guidance_scale_2: Optional[float] = None
    flow_shift: Optional[float] = None
    enable_model_cpu_offload: bool = False
    enable_sequential_cpu_offload: bool = False
    enable_group_cpu_offload: bool = False
    group_offload_low_cpu_mem: bool = False
    enable_tiling: bool = False
    enable_slicing: bool = False
    vae_tile_size_height: Optional[int] = None
    vae_tile_size_width: Optional[int] = None
    vae_tile_overlap_height: Optional[int] = None
    vae_tile_overlap_width: Optional[int] = None
    # DiTFastAttn arguments
    use_fast_attn: bool = False
    n_calib: int = 8
    threshold: float = 0.5
    window_size: int = 64
    coco_path: Optional[str] = None
    use_cache: bool = False
    use_teacache: bool = False
    use_fbcache: bool = False
    cache_method: Optional[str] = None
    cache_config: Optional[str] = None
    # Other arguments
    use_fp8_t5_encoder: bool = False
    shard_t5_encoder: bool = False
    attention_backend: Optional[str] = None
    cross_attention_backend: Optional[str] = None
    mha_v4_kv_splits: Union[str, int, None] = None
    gemm_quantization: Union[GemmQuantizationSpec, str, None] = None
    gemm_config: Optional[str] = None
    use_int8_gemms: bool = False
    use_fp8_gemms: bool = False
    use_fp8_text_encoder: bool = False
    use_fp4_gemms: bool = False
    # Internal compatibility bridge derived from gemm_quantization.
    use_fp6_gemms: bool = False
    use_a6w4_gemms: bool = False
    fp8_precision_override_prefix_patterns: Optional[str] = None
    fp8_precision_override_suffix_patterns: Optional[str] = None
    use_fp8_comms: bool = False
    fp8_comms_scale: Optional[float] = None
    fp8_comms_safety_factor: float = DEFAULT_FP8_COMMS_SAFETY_FACTOR
    attention_a2a: str = "none"
    attention_a2a_hadamard: str = "auto"
    attention_a2a_output: str = "none"
    pre_attention_monokernel: bool = False
    post_attention_monokernel: bool = False
    text_kv_cache: bool = False
    # Ulysses all-to-all transport (xfuser/model_executor/layers/usp_sdma.py). The head-group
    # count is None when not given (2 with --ulysses_a2a sdma), so an explicit one is checked.
    # kernel_issue is auto, on or off; a bool, its type before auto, is on or off.
    ulysses_a2a: str = "default"
    ulysses_sdma_head_groups: Optional[int] = None
    ulysses_sdma_overlap_qkv: bool = False
    ulysses_sdma_kernel_issue: str = "auto"
    gemm_high_precision_targets: str = "model"
    gemm_high_precision_module_patterns: Optional[str] = None
    gemm_high_precision_prefix_patterns: Optional[str] = None
    gemm_high_precision_suffix_patterns: Optional[str] = None
    # --gemm_config only: "torchao" keeps TorchAO FP8 where AITER FP8 is the default (RDNA 4, gfx950).
    fp8_gemm_backend: str = "auto"
    # --gemm_config only: "per_token" quantizes FP8 text encoders with AITER's per-token GEMM where the transformer
    # runs it (gfx950); "auto" gives them TorchAO's FP8 there.
    fp8_text_encoder_backend: str = "auto"
    # Model runner specific
    num_iterations: int = 1
    determinism_check: int = 0
    determinism_check_report_ranks: str | frozenset[int] = "all"
    profile: bool = False
    profile_capture_phase: bool = False
    profile_with_stack: bool = False
    profile_wait: int = 1
    profile_warmup: int = 1
    profile_active: int = 1
    warmup_calls: int = 0
    output_directory: str = "."
    input_images: Optional[List[str]] = None
    input_audio: Optional[str] = None
    resize_input_images: bool = False
    prompt_upsampling: bool = False
    task: Optional[str] = None
    batch_size: Optional[int] = None
    dataset_path: Optional[str] = None
    use_fsdp: bool = False
    fully_shard_degree: int = 1
    fully_shard_components: Optional[List[str]] = None
    reshard_after_forward: bool = True
    memory_efficient_sharding: bool = False
    memory_efficient_replicated_load: bool = False
    use_vae_channels_last_format: bool = False
    vae_dtype: Optional["torch.dtype"] = None
    # Hybrid attention schedule
    use_hybrid_attn_schedule: bool = False
    hybrid_attn_low_precision_backend: Optional[str] = None
    hybrid_attn_high_precision_backend: Optional[str] = None
    num_hybrid_attn_high_precision_steps: Optional[int] = None
    hybrid_attn_schedule: Optional[str] = None
    # Hybrid GEMM schedule (FP8 high precision + FP4 low precision)
    use_hybrid_gemm_schedule: bool = False
    num_hybrid_gemm_high_precision_steps: Optional[int] = None
    hybrid_gemm_schedule: Optional[str] = None
    # SSTA arguments
    use_ssta_sparse_text_to_image: Optional[bool] = False
    # Sparge attention
    spargeattn_reorder_sequence: bool = True
    use_spargeattn_static_block_mask: bool = True
    spargeattn_simthreshold: float = 0.3
    spargeattn_cdfthreshold: float = 0.92
    # Deprecated alias of use_sparseattn_head_balance.
    use_spargeattn_head_balance: bool = False
    # Block-sparse Ulysses head balancing, for any backend that publishes a per-head cost.
    use_sparseattn_head_balance: bool = False
    # Block-sparse tile as (q_tile, kv_tile). None takes each recipe's default.
    sparseattn_block_size: Optional[Tuple[int, int]] = None
    # AITER MHA v4 Sol-Attn (the AITER_*_SOL backends)
    solattn_beta: float = 0.5
    solattn_beta_schedule: Optional[str] = None
    solattn_tilt_rank: int = 0
    # NVIDIA Sol-Attn (the SOL_ATTN backend)
    sol_attn_tau: float = 0.2
    sol_attn_thresh_type: str = "exact"
    sol_attn_kv_splits: str = "auto"
    sol_attn_sink_tokens: int = 0
    sol_attn_sink_start: Optional[int] = None
    # AITER CK-Tile VSA attention
    vsa_block_size: int = 128
    vsa_top_k: int = 1
    vsa_top_k_ratio: float = 0.0
    vsa_drop_rates: Optional[List[float]] = None
    vsa_prob_threshold: float = 0.9
    vsa_reorder_sequence: bool = True
    use_vsa_static_block_mask: bool = True
    use_vsa_first_frame_mask: bool = True
    vsa_collect_density: bool = False
    # Prism block-sparse attention (TRITON_BSA)
    bsa_sparsity: float = 0.75
    bsa_cdf_threshold: float = 0.2
    # Distilled model weight paths
    distilled_transformer_path: Optional[str] = None
    distilled_transformer_2_path: Optional[str] = None
    # Separate prompt for the audio stream of joint video-audio models
    audio_prompt: Optional[str] = None

    def __post_init__(self):
        if not math.isfinite(self.spd_tolerance) or not 0 < self.spd_tolerance < 1:
            raise ValueError("--spd_tolerance must be finite and in (0, 1)")
        if self.spd_full_steps < 0:
            raise ValueError("--spd_full_steps must be at least 0")
        if not math.isfinite(self.spd_window) or self.spd_window < 0:
            raise ValueError("--spd_window must be finite and at least 0")
        if not self.spd_scales or any(
            isinstance(scale, bool) or not math.isfinite(scale) or not 0 < scale <= 1 for scale in self.spd_scales
        ):
            raise ValueError("--spd_scales must contain finite spatial scales in (0, 1]")
        if self.spd_scales[-1] != 1 or any(left >= right for left, right in zip(self.spd_scales, self.spd_scales[1:])):
            raise ValueError("--spd_scales must increase strictly and end at 1")
        self.spd_scales = tuple(self.spd_scales)
        if isinstance(self.sparseattn_block_size, str):
            self.sparseattn_block_size = block_size(self.sparseattn_block_size)
        if isinstance(self.vae_dtype, str):
            if self.vae_dtype not in VAE_DTYPES:
                raise ValueError(f"--vae_dtype must be one of {', '.join(VAE_DTYPES)}; got {self.vae_dtype!r}")
            import torch

            self.vae_dtype = getattr(torch, VAE_DTYPES[self.vae_dtype])
        if not math.isfinite(self.lora_scale):
            raise ValueError("lora_scale must be finite")
        if not self.lora_path and (self.lora_weight_name or self.lora_scale != 1.0):
            raise ValueError("lora_weight_name and lora_scale require lora_path")
        self.determinism_check_report_ranks = _normalize_determinism_check_report_ranks(
            self.determinism_check_report_ranks
        )
        if self.use_spargeattn_head_balance:
            warnings.warn(
                "--use_spargeattn_head_balance is deprecated, use --use_sparseattn_head_balance",
                FutureWarning,
                stacklevel=2,
            )
            self.use_sparseattn_head_balance = True
        self._resolve_attention_a2a()
        if self.mha_v4_kv_splits is not None:
            self.mha_v4_kv_splits = _normalize_mha_v4_kv_splits(self.mha_v4_kv_splits)
        self._validate_ulysses_a2a()
        self._validate_compile_flags()
        if self.warmup_steps < 0:
            raise ValueError("--warmup_steps must be greater than or equal to 0")
        if self.pipefusion_parallel_degree > 1 and self.warmup_steps < 1:
            raise ValueError(
                "--warmup_steps must be at least 1 with PipeFusion so KV caches "
                "are initialized before asynchronous patch updates"
            )
        if self.num_pipeline_patch is not None and self.num_pipeline_patch < 1:
            raise ValueError("--num_pipeline_patch must be greater than 0")
        if self.attn_layer_num_for_pp is not None:
            if len(self.attn_layer_num_for_pp) != self.pipefusion_parallel_degree:
                raise ValueError("--attn_layer_num_for_pp must contain one entry per PipeFusion stage")
            if any(layer_count < 1 for layer_count in self.attn_layer_num_for_pp):
                raise ValueError("--attn_layer_num_for_pp entries must be greater than 0")
        if self.profile_with_stack and not self.profile:
            logger.warning("--profile_with_stack has no effect without --profile; no profiles will be outputted.")
        if self.fully_shard_components is not None:
            self.fully_shard_components = list(dict.fromkeys(self.fully_shard_components))
            if not self.fully_shard_components:
                raise ValueError("--fully_shard_components requires at least one component")
            if self.fully_shard_degree <= 1:
                raise ValueError("--fully_shard_components requires --fully_shard_degree greater than 1")
        if self.pipefusion_parallel_degree > 1 and self.fully_shard_degree > 1 and self.fully_shard_components is None:
            raise ValueError(
                "Full-transformer FSDP cannot be combined with PipeFusion because pipeline stages "
                "own different transformer blocks. Select replicated components explicitly with "
                "--fully_shard_components."
            )
        self._resolve_gemm_quantization()
        self._validate_attention_a2a_output()
        self._npu_sparse_attention_value_domain()
        self._npu_fast_attn_value_domain()
        self._validate_pre_attention_monokernel()
        self._validate_post_attention_monokernel()
        if self.cache_method is None:
            if self.use_fbcache:
                warnings.warn(
                    "--use_fbcache is deprecated, use --cache_method fbcache",
                    FutureWarning,
                    stacklevel=2,
                )
                self.cache_method = "fbcache"
            elif self.use_teacache:
                warnings.warn(
                    "--use_teacache is deprecated, use --cache_method teacache",
                    FutureWarning,
                    stacklevel=2,
                )
                self.cache_method = "teacache"
        if self.pipefusion_parallel_degree > 1 and self.cache_method is not None and self.cache_method != "pipefusion":
            raise ValueError(f"PipeFusion step caching requires --cache_method pipefusion; got {self.cache_method!r}.")
        if self.cache_method == "pipefusion":
            # NPU pins pipeline_parallel_degree to 1, so PipeFusion's step cache
            # cannot run there (NPU cache set: teacache/fbcache/dbcache).
            from xfuser.envs import _is_npu

            if _is_npu():
                raise ValueError(
                    "--cache_method pipefusion is not available on NPU (PipeFusion requires "
                    "pipeline_parallel_degree > 1, which NPU pins to 1); use teacache, "
                    "fbcache, or dbcache."
                )
            if self.pipefusion_parallel_degree <= 1:
                raise ValueError("--cache_method pipefusion requires --pipefusion_parallel_degree greater than 1.")

    def _validate_compile_flags(self) -> None:
        # onediff compiles with nexfort (O3), which has no NPU backend.
        if self.use_onediff:
            from xfuser.envs import _is_npu

            if _is_npu():
                raise ValueError(
                    "--use_onediff (onediff/nexfort compile) is not supported on NPU; use --use_torch_compile instead."
                )

    def _npu_sparse_attention_value_domain(self) -> None:
        """NPU value-domain narrowing for the sparse-attention options.

        The Sparge / VSA / SSTA sparse kernels are Triton/AITER ROCm-CUDA-only
        and their semantics have not been aligned on NPU, so an explicitly
        requested sparse option is refused. The default-True tuning options
        (``spargeattn_reorder_sequence`` / ``use_spargeattn_static_block_mask``)
        are not requests to enable sparsity and stay accepted (inert without a
        sparse backend). CUDA/ROCm/CPU are unchanged.
        """
        from xfuser.envs import _is_npu

        if not _is_npu():
            return
        if self.use_ssta_sparse_text_to_image or self.use_sparseattn_head_balance or self.use_spargeattn_head_balance:
            raise ValueError(
                "Sparse-attention options (--use_ssta_sparse_text_to_image, "
                "--use_sparseattn_head_balance / --use_spargeattn_head_balance) "
                "are not enabled on NPU: the Sparge/VSA/SSTA kernels are "
                "ROCm/CUDA-only and the sparse-semantics alignment is not "
                "available on NPU."
            )

    def _npu_fast_attn_value_domain(self) -> None:
        """NPU value-domain narrowing for ``--use_fast_attn`` (DiTFastAttn).

        DiTFastAttn's inner ``flash_attn`` kernels are CUDA-only. On NPU the
        compression path cannot run, so the option is refused explicitly rather
        than silently falling back to standard attention (which would drop the
        window/compression semantics the flag asks for). CUDA/ROCm unchanged.
        """
        from xfuser.envs import _is_npu

        if self.use_fast_attn and _is_npu():
            raise ValueError(
                "--use_fast_attn (DiTFastAttn) is not supported on NPU: its inner "
                "flash_attn kernels are CUDA-only. Use the standard attention path."
            )

    def _validate_ulysses_a2a(self) -> None:
        if self.ulysses_a2a not in ("default", "sdma", "flydsl"):
            raise ValueError(f"--ulysses_a2a must be default, sdma or flydsl; got {self.ulysses_a2a!r}")
        # SDMA copy engines are ROCm-only; the NPU default is the hccl A2A collective.
        from xfuser.envs import _is_npu

        if self.ulysses_a2a == "sdma" and _is_npu():
            raise ValueError(
                "--ulysses_a2a sdma (SDMA copy engines) is ROCm-only and not supported on NPU; "
                "use --ulysses_a2a default (hccl A2A)."
            )
        self.ulysses_sdma_kernel_issue = kernel_issue_setting(self.ulysses_sdma_kernel_issue)
        # auto, the default, asks for nothing: it applies only where SDMA runs.
        if self.ulysses_a2a == "flydsl":
            if self.ulysses_degree not in (2, 4):
                raise ValueError("--ulysses_a2a flydsl requires --ulysses_degree 2 or 4")
            if self.use_fp8_comms:
                raise ValueError("--ulysses_a2a flydsl and --use_fp8_comms are mutually exclusive")
        tuning = (
            self.ulysses_sdma_head_groups is not None
            or self.ulysses_sdma_overlap_qkv
            or self.ulysses_sdma_kernel_issue == "on"
        )
        if tuning and self.ulysses_a2a != "sdma":
            raise ValueError("--ulysses_sdma_* options need --ulysses_a2a sdma")
        if self.ulysses_sdma_head_groups is not None and self.ulysses_sdma_head_groups < 1:
            raise ValueError("--ulysses_sdma_head_groups must be at least 1")
        if self.attn2d_row_degree * self.attn2d_col_degree > 1:
            if self.ulysses_a2a != "default":
                raise ValueError(f"--ulysses_a2a {self.ulysses_a2a} does not support Attention2D")
            if self.use_fp8_comms:
                raise ValueError("--use_fp8_comms does not support Attention2D")

    def _resolve_attention_a2a(self) -> None:
        # The monokernel writes the packed buffers of the active Attention A2A profile.
        if self.pre_attention_monokernel and self.attention_a2a == "none":
            self.attention_a2a = "auto"
        config = AttentionA2AConfig(
            profile=self.attention_a2a,
            hadamard=self.attention_a2a_hadamard,
            output=self.attention_a2a_output,
        )
        # Keep programmatic construction aligned with CLI parsing: the config
        # object strips whitespace and normalizes case before validation.
        self.attention_a2a = config.profile
        self.attention_a2a_hadamard = config.hadamard
        self.attention_a2a_output = config.output
        if self.pre_attention_monokernel and config.hadamard not in ("auto", "preprocess"):
            raise ValueError(
                "--pre_attention_monokernel takes --attention_a2a_hadamard auto (the recipe's placement) or preprocess "
                f"(the Hadamard on every profile); got {config.hadamard}"
            )
        if not config.any_enabled:
            return
        option = "--attention_a2a" if config.enabled else "--attention_a2a_output mori"
        if self.attn2d_row_degree * self.attn2d_col_degree > 1:
            raise ValueError(f"{option} does not support Attention2D")
        # The AITER CUDA/ROCm transport is not enabled on NPU.
        from xfuser.envs import _is_npu

        if _is_npu():
            raise ValueError(
                f"{option} is not enabled on NPU: Attention A2A uses the "
                "AITER CUDA/ROCm quantized-sidestream transport."
            )
        if self.pre_attention_monokernel:
            self._validate_pre_attention_monokernel_backends()
        if config.enabled:
            self._validate_attention_a2a_backends(config)
        if self.use_fp8_comms:
            raise ValueError(f"{option} and --use_fp8_comms are mutually exclusive")
        if self.ulysses_a2a != "default":
            raise ValueError(f"{option} and --ulysses_a2a {self.ulysses_a2a} are mutually exclusive")
        if self.ulysses_degree not in (2, 4, 8):
            raise ValueError(f"{option} requires --ulysses_degree 2, 4, or 8")
        effective_batch = (
            self.batch_size if self.batch_size is not None else len(self.prompt) if isinstance(self.prompt, list) else 1
        )
        if effective_batch != 1:
            raise ValueError(f"{option} currently requires batch size 1")
        if self.ring_degree != 1:
            raise ValueError(f"{option} does not support ring parallelism")
        if self.use_sparseattn_head_balance:
            raise ValueError(f"{option} does not support sparse-attention head balancing")

    def _scheduled_attention_backends(self) -> list:
        """Every self-attention backend the run schedules."""
        if not self.use_hybrid_attn_schedule:
            return [] if self.attention_backend is None else [self.attention_backend]
        if self.hybrid_attn_schedule:
            return self.hybrid_attn_schedule.split(",")
        return [
            backend
            for backend in (self.hybrid_attn_low_precision_backend, self.hybrid_attn_high_precision_backend)
            if backend is not None
        ]

    def _validate_pre_attention_monokernel_backends(self) -> None:
        """The monokernel writes Attention A2A's input hop for a dense MHA v4 recipe, on every step."""
        for backend in self._scheduled_attention_backends():
            if sol_input_recipe(backend) is not None:
                raise ValueError(
                    f"--pre_attention_monokernel does not run attention backend {backend}: Sol-Attn routes on "
                    "Attention A2A's input hop, not the monokernel's dense attention. Attention A2A runs it: "
                    "drop --pre_attention_monokernel and keep --attention_a2a auto"
                )
            if not AttentionA2AConfig(profile="auto", output="mori").resolve_for_backend(backend).enabled:
                raise ValueError(
                    f"--pre_attention_monokernel does not run attention backend {backend}: it has no Attention A2A "
                    "input recipe for the monokernel to write. Attention A2A serves only its output: drop "
                    "--pre_attention_monokernel; --attention_a2a_output mori runs the output hop"
                )

    def _validate_attention_a2a_backends(self, config: AttentionA2AConfig) -> None:
        """Resolve the input-hop profile of every attention backend the run schedules.

        Raises for a backend that no enabled hop serves.
        """
        if self.use_hybrid_attn_schedule:
            if not config.is_auto:
                raise ValueError(
                    "hybrid attention requires --attention_a2a auto so the A2A "
                    "recipe can follow each scheduled attention backend"
                )
            for backend in self._scheduled_attention_backends():
                config.resolve_for_backend(backend)
        elif config.is_auto:
            if self.attention_backend is None:
                raise ValueError(
                    "--attention_a2a auto requires --attention_backend outside a hybrid attention schedule"
                )
            config.resolve_for_backend(self.attention_backend)
        elif self.attention_backend is None:
            raise ValueError(
                f"--attention_a2a {config.profile} requires an explicit --attention_backend {config.attention_backend}"
            )
        else:
            config.resolve_for_backend(self.attention_backend)
        if self.solattn_tilt_rank > 0:
            for backend in self._scheduled_attention_backends():
                if sol_input_is_packed_mx(backend):
                    raise ValueError(
                        f"--solattn_tilt_rank {self.solattn_tilt_rank} does not run on attention backend {backend} "
                        "over Attention A2A's input hop: the tilt needs the BF16 Q and K's block variances, which "
                        "the hop's MXFP4 and MXFP6 operands do not carry. Use --solattn_tilt_rank 0, or "
                        "--attention_a2a none, which --attention_a2a_output mori can accompany"
                    )

    def _validate_attention_a2a_output(self) -> None:
        if self.attention_a2a_output == "none":
            return
        if self.enable_sequential_cpu_offload:
            raise ValueError(
                "--attention_a2a_output mori does not support --enable_sequential_cpu_offload: "
                "the output projection consumes the transported activation outside its offload hook"
            )
        if not self.gemm_quantization_spec.formats <= GEMM_FORMAT_OUTPUT_CODECS.keys():
            raise ValueError(
                "--attention_a2a_output mori requires --gemm_quantization built from "
                f"{', '.join(GEMM_FORMAT_OUTPUT_CODECS)}; got {self.gemm_quantization_spec}"
            )

    def _validate_pre_attention_monokernel(self) -> None:
        if not self.pre_attention_monokernel:
            return
        gemm = self.gemm_quantization_spec
        if not (gemm.is_pure("int8") or gemm.is_pure("fp6")):
            raise ValueError(
                "--pre_attention_monokernel runs on AITER's MXFP6 or INT8 GEMM in every self-attention: use "
                f"--gemm_quantization fp6, or int8 where the model supports it, got {gemm}. Attention A2A runs "
                "other GEMMs: drop --pre_attention_monokernel and keep --attention_a2a auto"
            )
        if self.enable_sequential_cpu_offload:
            raise ValueError(
                "--pre_attention_monokernel does not support --enable_sequential_cpu_offload: "
                "it reads the Q/K/V weights and norm weights outside the layers' offload hooks"
            )
        moved = [
            option
            for option, enabled in (
                ("--enable_model_cpu_offload", self.enable_model_cpu_offload),
                ("--enable_group_cpu_offload", self.enable_group_cpu_offload),
                ("--fully_shard_degree > 1", self.fully_shard_degree > 1),
            )
            if enabled
        ]
        if moved:
            raise ValueError(
                f"--pre_attention_monokernel does not support {', '.join(moved)}: it keeps each layer's "
                "packed column operand by the parameters' addresses, which these free and reuse"
            )

    def _validate_post_attention_monokernel(self) -> None:
        if self.text_kv_cache and not self.post_attention_monokernel:
            raise ValueError("--text_kv_cache requires --post_attention_monokernel")
        if not self.post_attention_monokernel:
            return
        if not self.pre_attention_monokernel:
            raise ValueError("--post_attention_monokernel requires --pre_attention_monokernel")
        if not self.gemm_quantization_spec.is_pure("fp6"):
            raise ValueError(
                f"--post_attention_monokernel requires --gemm_quantization fp6; got {self.gemm_quantization_spec}"
            )
        if self.attention_a2a_output != "none":
            raise ValueError(
                "--post_attention_monokernel exchanges the attention output itself and does not "
                "take --attention_a2a_output"
            )
        if self.enable_sequential_cpu_offload:
            raise ValueError(
                "--post_attention_monokernel does not support --enable_sequential_cpu_offload: "
                "its GEMMs read the packed weights outside the layers' offload hooks"
            )

    @property
    def gemm_quantization_spec(self) -> GemmQuantizationSpec:
        return self.gemm_quantization

    def _warn_deprecated_gemm_options(
        self,
        names: tuple[str, ...],
        *,
        ignored: bool = False,
    ) -> None:
        if not names:
            return
        action = "ignored" if ignored else "used"
        message = (
            f"Deprecated GEMM option(s) {action}: "
            + ", ".join(f"--{name}" for name in names)
            + "; use --gemm_quantization and --gemm_config"
        )
        warnings.warn(message, FutureWarning, stacklevel=2)

    def _resolve_gemm_quantization(self) -> None:
        explicit_spec = self.gemm_quantization is not None
        spec = GemmQuantizationSpec.parse(self.gemm_quantization)
        legacy_formats = tuple(
            name
            for name in (
                "use_fp8_gemms",
                "use_fp4_gemms",
                "use_int8_gemms",
            )
            if getattr(self, name)
        )
        legacy_patterns = tuple(
            name
            for name in (
                "fp8_precision_override_prefix_patterns",
                "fp8_precision_override_suffix_patterns",
            )
            if getattr(self, name) is not None
        )

        if not explicit_spec and (self.use_fp6_gemms or self.use_a6w4_gemms):
            raise ValueError("MXFP6 and mixed-MXFP formats must be selected through gemm_quantization.")

        if explicit_spec:
            self._warn_deprecated_gemm_options(legacy_formats, ignored=True)
            self.use_fp8_gemms = False
            self.use_fp4_gemms = False
            self.use_fp6_gemms = False
            self.use_a6w4_gemms = False
            self.use_int8_gemms = False
            if spec.is_pure("fp8"):
                self.use_fp8_gemms = True
            elif spec.is_pure("fp4"):
                self.use_fp4_gemms = True
            elif spec.is_pure("fp6"):
                self.use_fp6_gemms = True
            elif spec.is_pure("a6w4"):
                self.use_a6w4_gemms = True
            elif spec.is_pure("int8"):
                self.use_int8_gemms = True
            elif spec.is_tiered:
                self.use_fp4_gemms = True
                self.use_fp6_gemms = spec.high == "fp6"
                self.use_a6w4_gemms = spec.high == "a6w4"
        else:
            if self.use_fp4_gemms:
                spec = GemmQuantizationSpec("fp4", "fp8")
            elif self.use_fp8_gemms:
                spec = GemmQuantizationSpec("fp8")
            elif self.use_int8_gemms:
                spec = GemmQuantizationSpec("int8")
            self._warn_deprecated_gemm_options(legacy_formats)

        self._gemm_config_loaded = False
        if self.gemm_config is not None:
            advanced = load_gemm_config(self.gemm_config)
            if advanced.settings.get("hybrid_gemm_schedule") is not None and (
                self.use_hybrid_gemm_schedule or self.num_hybrid_gemm_high_precision_steps is not None
            ):
                raise ValueError(
                    "YAML hybrid_gemm_schedule cannot be combined with the simple hybrid GEMM schedule flags"
                )
            for name, value in advanced.settings.items():
                setattr(self, name, value)
            if self.hybrid_gemm_schedule is not None:
                self.use_hybrid_gemm_schedule = True
            if legacy_patterns:
                self.fp8_precision_override_prefix_patterns = None
                self.fp8_precision_override_suffix_patterns = None
                self._warn_deprecated_gemm_options(legacy_patterns, ignored=True)
            self._gemm_config_loaded = True
            logger.info("Loaded GEMM configuration from %s", advanced.path)
        else:
            self._warn_deprecated_gemm_options(legacy_patterns)

        self.gemm_quantization = spec

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser):
        """Shared CLI arguments for xFuser engine."""
        # Model arguments
        model_group = parser.add_argument_group("Model Options")
        model_group.add_argument(
            "--model",
            type=str,
            default="PixArt-alpha/PixArt-XL-2-1024-MS",
            help="Name or path of the huggingface model to use.",
            required=True,
        )
        model_group.add_argument(
            "--download-dir",
            type=nullable_str,
            default=xFuserArgs.download_dir,
            help="Directory to download and load the weights, default to the default cache dir of huggingface.",
        )
        model_group.add_argument(
            "--vdn_transformer_dir",
            type=nullable_str,
            default=xFuserArgs.vdn_transformer_dir,
            help="Path to the materialized VDN-H3 transformer directory (must contain a "
            "transformer/ subfolder). Overrides the VDN_H3_TRANSFORMER_DIR environment "
            "variable. Required when --model is OpenVDN/vdn-minimax-h3 (or VDN-H3).",
        )
        model_group.add_argument(
            "--vdn_window_backend",
            type=nullable_str,
            default=xFuserArgs.vdn_window_backend,
            choices=["sdpa", "aiter", "aiter_ck", "aiter_fp8"],
            help="VDN-H3 only: override the window-softmax varlen kernel. By default it is "
            "derived from --attention_backend (SDPA->sdpa, AITER->aiter_ck, AITER_FP8->aiter_fp8); "
            "'aiter' selects AITER's Triton varlen bf16 kernel.",
        )
        model_group.add_argument(
            "--trust-remote-code",
            action="store_true",
            help="Trust remote code from huggingface.",
        )
        # Runtime arguments
        runtime_group = parser.add_argument_group("Runtime Options")
        runtime_group.add_argument("--warmup_steps", type=int, default=1, help="Warmup steps in generation.")
        # runtime_group.add_argument("--use_cuda_graph", action="store_true")
        runtime_group.add_argument("--use_parallel_vae", action="store_true")
        runtime_group.add_argument(
            "--parallel_vae_impl",
            choices=("distvae", "sharded"),
            default="distvae",
            help="With --use_parallel_vae: DistVAE adapters, or the row-sharded VAE decode (Wan, Qwen-Image, "
            "Qwen-Image-2.1, HunyuanVideo-1.5, AutoencoderKL and FLUX.2 VAEs only) and Wan encode.",
        )
        runtime_group.add_argument(
            "--parallel_vae_halo",
            choices=("auto", "nccl", "sdma", "sdma_kernel"),
            default="auto",
            help="Halo-row transport of --parallel_vae_impl sharded: SDMA copy engines (ROCm; sdma_kernel issues the "
            "copies from a GPU kernel), NCCL, or auto (sdma_kernel where validated, else sdma, else NCCL). With "
            "--ulysses_a2a sdma at --ulysses_degree 2, SDMA copies are issued as the Ulysses ones "
            "(--ulysses_sdma_kernel_issue).",
        )
        # runtime_group.add_argument("--use_profiler", action="store_true")
        runtime_group.add_argument(
            "--use_torch_compile",
            action="store_true",
            help="Enable torch.compile to accelerate inference in a single card",
        )
        runtime_group.add_argument(
            "--use_onediff",
            action="store_true",
            help="Enable onediff to accelerate inference in a single card",
        )
        runtime_group.add_argument(
            "--use_teacache",
            action="store_true",
            help="[Deprecated] Use --cache_method teacache instead.",
        )
        runtime_group.add_argument(
            "--use_fbcache",
            action="store_true",
            help="[Deprecated] Use --cache_method fbcache instead.",
        )
        runtime_group.add_argument(
            "--cache_method",
            type=str,
            default=None,
            choices=["teacache", "fbcache", "dbcache", "pipefusion"],
            help="Step caching method.",
        )
        runtime_group.add_argument(
            "--cache_config",
            type=str,
            default=None,
            help=(
                "JSON string of advanced config overrides merged on top of preset defaults. "
                "E.g. '{\"residual_diff_threshold\": 0.5}'."
            ),
        )
        _add_spd_args(runtime_group)
        runtime_group.add_argument(
            "--attention_backend",
            type=str,
            default=None,
            help="Attention backend to use. If not specified, the best available backend will be selected automatically.",
        )
        _add_attention_a2a_args(runtime_group)
        # Parallel arguments
        parallel_group = parser.add_argument_group("Parallel Processing Options")
        parallel_group.add_argument(
            "--dit_parallel_size",
            type=int,
            default=0,
            help="The number of processes for DIT parallelization.",
        )
        parallel_group.add_argument(
            "--use_cfg_parallel",
            action="store_true",
            help="Use split batch in classifier_free_guidance. cfg_degree will be 2 if set",
        )
        parallel_group.add_argument("--data_parallel_degree", type=int, default=1, help="Data parallel degree.")
        parallel_group.add_argument(
            "--ulysses_degree",
            type=int,
            default=1,
            help="Ulysses sequence parallel degree. Used in attention layer.",
        )
        parallel_group.add_argument(
            "--ring_degree",
            type=int,
            default=1,
            help="Ring sequence parallel degree. Used in attention layer.",
        )
        parallel_group.add_argument(
            "--attn2d_row_degree",
            type=int,
            default=1,
            help="Attention2D query-sequence partition count. Combines with Ulysses; requires ring_degree=1.",
        )
        parallel_group.add_argument(
            "--attn2d_col_degree",
            type=int,
            default=1,
            help="Attention2D key/value-sequence partition count. Combines with Ulysses; requires ring_degree=1.",
        )
        parallel_group.add_argument(
            "--shard_dit",
            action="store_true",
            help="Enable DiT model sharding. Used together with sequence parallelism.",
        )
        parallel_group.add_argument(
            "--shard_t5_encoder",
            action="store_true",
            help="Enable t5 encoder sharding.",
        )
        parallel_group.add_argument(
            "--pipefusion_parallel_degree",
            type=int,
            default=1,
            help="Pipefusion parallel degree. Indicates the number of pipeline stages.",
        )
        parallel_group.add_argument(
            "--num_pipeline_patch",
            type=int,
            default=None,
            help="Number of patches the feature map should be segmented in pipefusion parallel.",
        )
        parallel_group.add_argument(
            "--attn_layer_num_for_pp",
            default=None,
            nargs="*",
            type=int,
            help="List representing the number of layers per stage of the pipeline in pipefusion parallel",
        )
        parallel_group.add_argument(
            "--tensor_parallel_degree",
            type=int,
            default=1,
            help="Tensor parallel degree.",
        )
        parallel_group.add_argument(
            "--text_encoder_tp_degree",
            type=int,
            default=1,
            help="Tensor parallel degree for supported text encoders, reusing the existing model ranks.",
        )
        parallel_group.add_argument(
            "--split_scheme",
            type=str,
            default="row",
            help="Split scheme for tensor parallel.",
        )

        # Input arguments
        input_group = parser.add_argument_group("Input Options")
        input_group.add_argument("--height", type=int, default=1024, help="The height of image")
        input_group.add_argument("--width", type=int, default=1024, help="The width of image")
        input_group.add_argument("--num_frames", type=int, default=49, help="The frames of video")
        input_group.add_argument("--img_file_path", type=str, default=None, help="Path for the input image.")
        input_group.add_argument("--prompt", type=str, nargs="*", default="", help="Prompt for the model.")
        input_group.add_argument("--no_use_resolution_binning", action="store_true")
        input_group.add_argument(
            "--negative_prompt",
            type=str,
            nargs="*",
            default="",
            help="Negative prompt for the model.",
        )
        input_group.add_argument(
            "--num_inference_steps",
            type=int,
            default=20,
            help="Number of inference steps.",
        )
        input_group.add_argument(
            "--max_sequence_length",
            type=int,
            default=256,
            help="Max sequencen length of prompt",
        )
        runtime_group.add_argument("--seed", type=int, default=42, help="Random seed for operations.")
        runtime_group.add_argument(
            "--output_type",
            type=str,
            default="pil",
            help="Output type of the pipeline.",
        )
        input_group.add_argument(
            "--guidance_scale",
            type=float,
            default=3.5,
            help="Guidance scale for classifier free guidance.",
        )
        runtime_group.add_argument(
            "--enable_sequential_cpu_offload",
            action="store_true",
            help="Offloading the weights to the CPU.",
        )
        runtime_group.add_argument(
            "--enable_model_cpu_offload",
            action="store_true",
            help="Offloading the weights to the CPU.",
        )
        runtime_group.add_argument(
            "--enable_group_cpu_offload",
            action="store_true",
            help="Async leaf-level group CPU offload (streamed, per-group pinned). Overlaps H2D "
            "transfer with compute; upstream diffusers group offloading.",
        )
        runtime_group.add_argument(
            "--enable_tiling",
            action="store_true",
            help="Making VAE decode a tile at a time to save GPU memory.",
        )
        runtime_group.add_argument(
            "--enable_slicing",
            action="store_true",
            help="Decode one batch item at a time to reduce GPU memory use. This has no effect "
            "when the batch size is 1.",
        )
        runtime_group.add_argument(
            "--vae_tile_size_height",
            type=int,
            default=None,
            help="Exact output-pixel height of each VAE tile. Requires --enable_tiling. "
            "Must be used with --vae_tile_size_width.",
        )
        runtime_group.add_argument(
            "--vae_tile_size_width",
            type=int,
            default=None,
            help="Exact output-pixel width of each VAE tile. Requires --enable_tiling. "
            "Must be used with --vae_tile_size_height.",
        )
        runtime_group.add_argument(
            "--vae_tile_overlap_height",
            type=int,
            default=None,
            help="Exact VAE tile overlap along the height axis, in output pixels. Requires "
            "--enable_tiling. Must be used with --vae_tile_overlap_width. Height and width "
            "may differ; use 0 for an inactive strip axis.",
        )
        runtime_group.add_argument(
            "--vae_tile_overlap_width",
            type=int,
            default=None,
            help="Exact VAE tile overlap along the width axis, in output pixels. Requires "
            "--enable_tiling. Must be used with --vae_tile_overlap_height. Height and width "
            "may differ; use 0 for an inactive strip axis.",
        )
        runtime_group.add_argument(
            "--use_fp8_t5_encoder",
            action="store_true",
            help="Quantize the T5 text encoder.",
        )
        _add_gemm_profile_args(runtime_group)
        runtime_group.add_argument(
            "--use_fp8_gemms",
            action="store_true",
            help="Quantize the transformer linear layers (selected models only).",
        )
        runtime_group.add_argument(
            "--use_int8_gemms",
            action="store_true",
            help="Quantize the transformer linear layers (selected models only).",
        )
        runtime_group.add_argument(
            "--ulysses_a2a",
            choices=["default", "sdma", "flydsl"],
            default="default",
            help="Ulysses all-to-all transport: default (the process group's collective, NCCL or RCCL), "
            "sdma (the GPUs' SDMA copy engines; ROCm, one node) or flydsl (AITER's FlyDSL attention "
            "all-to-all in bf16; ROCm, one node, Ulysses degree 2 or 4).",
        )
        runtime_group.add_argument(
            "--ulysses_sdma_head_groups",
            type=int,
            default=None,
            help="With --ulysses_a2a sdma: split each rank's heads into this many groups (default 2, or 1 "
            "with 3 K/V heads per rank); a "
            "group attends while later groups' data is still moving, and its output goes back while "
            "later groups attend.",
        )
        runtime_group.add_argument(
            "--ulysses_sdma_overlap_qkv",
            action="store_true",
            help="With --ulysses_a2a sdma: overlap the Q/K/V projection with the exchange, in models that "
            "support it. Where the QK norm works per head (MiniMax-H3, FLUX.3), Q/K/V are projected one head "
            "group at a time, from a second copy of the Q/K/V weights; where it spans all heads (Wan), Q/K "
            "are sent before V is projected, in one head group. Under CPU offload only the latter applies.",
        )
        runtime_group.add_argument(
            "--ulysses_sdma_kernel_issue",
            nargs="?",
            const="on",
            default="auto",
            choices=KERNEL_ISSUE_SETTINGS,
            help="With --ulysses_a2a sdma: who issues the copies. on: a kernel on the compute stream, so that "
            "CUDA graphs replay them and the transformer keeps its graphs. It needs a transport library built "
            "with the KFD thunk (a ROCm installation that ships libhsakmt.a) and, without "
            "XDIT_SDMA_ALLOW_UNTESTED=1, a gfx942 or gfx950 GPU; it fails without them. off: the host. auto: a "
            "kernel where every rank has such a library and GPU, else the host, with a warning that says why. "
            "The flag alone means on.",
        )
        runtime_group.add_argument(
            "--use_fp8_comms",
            action="store_true",
            help="Quantize Ulysses all-to-all communication to FP8.",
        )
        runtime_group.add_argument(
            "--fp8_comms_scale",
            type=float,
            default=None,
            help="Override the model-specific FP8 communication scale.",
        )
        runtime_group.add_argument(
            "--fp8_comms_safety_factor",
            type=float,
            default=DEFAULT_FP8_COMMS_SAFETY_FACTOR,
            help="Safety factor for the calibrated FP8 comms scale: scale = amax / "
            "(FP8_MAX * safety_factor). LOWER it (e.g. 0.4) to enlarge the scale and "
            "leave more headroom before fp8 saturation. Default 0.85.",
        )

        # DiTFastAttn arguments
        fast_attn_group = parser.add_argument_group("DiTFastAttn Options")
        fast_attn_group.add_argument(
            "--use_fast_attn",
            action="store_true",
            help="Use DiTFastAttn to accelerate single inference. Only data parallelism can be used with DITFastAttn.",
        )
        fast_attn_group.add_argument(
            "--n_calib",
            type=int,
            default=8,
            help="Number of prompts for compression method seletion.",
        )
        fast_attn_group.add_argument(
            "--threshold",
            type=float,
            default=0.5,
            help="Threshold for selecting attention compression method.",
        )
        fast_attn_group.add_argument(
            "--window_size",
            type=int,
            default=64,
            help="Size of window attention.",
        )
        fast_attn_group.add_argument(
            "--coco_path",
            type=str,
            default=None,
            help="Path of MS COCO annotation json file.",
        )
        fast_attn_group.add_argument(
            "--use_cache",
            action="store_true",
            help="Use cache config for attention compression.",
        )
        runtime_group.add_argument(
            "--determinism_check",
            type=int,
            default=0,
            help=_DETERMINISM_CHECK_HELP,
        )
        runtime_group.add_argument(
            "--determinism_check_report_ranks",
            type=str,
            default=_DETERMINISM_CHECK_REPORT_RANKS_DEFAULT,
            help=_DETERMINISM_CHECK_REPORT_RANKS_HELP,
        )

        return parser

    @staticmethod
    def add_runner_args(parser: FlexibleArgumentParser):
        """Register runner options; effective defaults and support depend on the model.

        Registration does not parse arguments, initialize distributed state,
        or load model weights. The checked-in CLI reference uses this parser.
        """
        parser.add_argument(
            "--model",
            type=str,
            help="Registered model alias or Hugging Face repository ID. Local checkpoint loading is model-specific.",
            required=True,
        )
        parser.add_argument(
            "--lora_path",
            type=nullable_str,
            default=None,
            help="LoRA repository or local path to fuse at startup (supported runners only).",
        )
        parser.add_argument(
            "--lora_weight_name",
            type=nullable_str,
            default=None,
            help="LoRA weight filename within --lora_path when it names a repository or directory.",
        )
        parser.add_argument(
            "--lora_scale", type=float, default=1.0, help="Finite scale applied when fusing a startup LoRA adapter."
        )
        parser.add_argument(
            "--vdn_transformer_dir",
            type=nullable_str,
            default=xFuserArgs.vdn_transformer_dir,
            help="Path to the materialized VDN-H3 transformer directory (must contain a "
            "transformer/ subfolder). Overrides the VDN_H3_TRANSFORMER_DIR environment "
            "variable. Required when --model is OpenVDN/vdn-minimax-h3 (or VDN-H3).",
        )
        parser.add_argument(
            "--vdn_window_backend",
            type=nullable_str,
            default=xFuserArgs.vdn_window_backend,
            choices=["sdpa", "aiter", "aiter_ck", "aiter_fp8"],
            help="VDN-H3 only: override the window-softmax varlen kernel. By default it is "
            "derived from --attention_backend (SDPA->sdpa, AITER->aiter_ck, AITER_FP8->aiter_fp8); "
            "'aiter' selects AITER's Triton varlen bf16 kernel.",
        )
        parser.add_argument(
            "--use_parallel_vae",
            help="Distribute supported VAE work across existing ranks. DistVAE uses row sharding by default; tiling can select tile dispatch.",
            action="store_true",
        )
        parser.add_argument(
            "--parallel_vae_impl",
            choices=("distvae", "sharded"),
            default="distvae",
            help="With --use_parallel_vae: DistVAE adapters, or the row-sharded VAE decode (Wan, Qwen-Image, "
            "Qwen-Image-2.1, HunyuanVideo-1.5, AutoencoderKL and FLUX.2 VAEs only) and Wan encode.",
        )
        parser.add_argument(
            "--parallel_vae_halo",
            choices=("auto", "nccl", "sdma", "sdma_kernel"),
            default="auto",
            help="Halo-row transport of the sharded VAE: SDMA copy engines (ROCm; sdma_kernel issues the "
            "copies from a GPU kernel), NCCL, or auto (sdma_kernel where validated, else sdma, else NCCL). With "
            "--ulysses_a2a sdma at --ulysses_degree 2, SDMA copies are issued as the Ulysses ones "
            "(--ulysses_sdma_kernel_issue).",
        )
        parser.add_argument(
            "--use_torch_compile",
            action="store_true",
            help="Compile supported model components with torch.compile, including supported parallel configurations.",
        )
        parser.add_argument(
            "--inductor_autotune_reductions",
            action="store_true",
            help=(
                "Let Inductor benchmark the block sizes of each reduction at its first launch. "
                "By default it takes one heuristic configuration per reduction, so repeated runs "
                "produce identical outputs."
            ),
        )
        parser.add_argument(
            "--attention_backend",
            type=str,
            default=None,
            help="Attention backend name. If omitted, use the model's preferred backend or automatic selection.",
        )
        parser.add_argument(
            "--cross_attention_backend",
            type=str,
            default=None,
            help="Attention backend to use for cross-attention. If not specified, falls back to --attention_backend.",
        )
        parser.add_argument(
            "--mha_v4_kv_splits",
            type=str,
            default=None,
            help=(
                "Dense AITER MHA v4 KV split count: 1 disables splitting; 'auto' delegates to AITER. "
                "Unset means the model's default, else 1. "
                "A larger count requires a compatible AITER kernel and shape. Tune with measured latency; "
                "splitting adds host overhead and does not apply to every attention format."
            ),
        )
        _add_attention_a2a_args(parser)
        parser.add_argument(
            "--use_cfg_parallel",
            action="store_true",
            help="Split conditional and unconditional CFG branches across two ranks on supported models.",
        )
        parser.add_argument("--data_parallel_degree", type=int, default=1, help="Data parallel degree.")
        parser.add_argument(
            "--ulysses_degree",
            type=int,
            default=1,
            help="Ulysses sequence parallel degree. Used in attention layer.",
        )
        parser.add_argument(
            "--ring_degree",
            type=int,
            default=1,
            help="Ring sequence parallel degree. Used in attention layer.",
        )
        parser.add_argument(
            "--attn2d_row_degree",
            type=int,
            default=1,
            help="Attention2D query-sequence partition count. Combines with Ulysses; requires ring_degree=1.",
        )
        parser.add_argument(
            "--attn2d_col_degree",
            type=int,
            default=1,
            help="Attention2D key/value-sequence partition count. Combines with Ulysses; requires ring_degree=1.",
        )
        parser.add_argument(
            "--pipefusion_parallel_degree",
            type=int,
            default=1,
            help="Pipefusion parallel degree. Indicates the number of pipeline stages.",
        )
        parser.add_argument(
            "--num_pipeline_patch",
            type=int,
            default=None,
            help="Number of patches used by the PipeFusion schedule. Defaults to the pipeline degree.",
        )
        parser.add_argument(
            "--attn_layer_num_for_pp",
            default=None,
            nargs="*",
            type=int,
            help="Number of transformer layers assigned to each PipeFusion stage.",
        )
        parser.add_argument(
            "--warmup_steps",
            type=int,
            default=1,
            help="Number of synchronous denoising steps before the asynchronous PipeFusion schedule.",
        )
        parser.add_argument(
            "--tensor_parallel_degree",
            type=int,
            default=1,
            help="Tensor parallel degree.",
        )
        parser.add_argument(
            "--text_encoder_tp_degree",
            type=int,
            default=1,
            help="Tensor parallel degree for supported text encoders, reusing the existing model ranks.",
        )
        parser.add_argument(
            "--fully_shard_degree",
            type=int,
            default=1,
            help="FSDP sharding group size for supported models. Does not add launcher ranks; 1 disables sharding.",
        )
        parser.add_argument(
            "--fully_shard_components",
            nargs="+",
            default=None,
            help=(
                "Only FSDP-wrap these pipeline components (for example "
                "'text_encoder'). By default every component named by the "
                "model's FSDP strategy is sharded."
            ),
        )
        parser.add_argument(
            "--no_reshard_after_forward",
            dest="reshard_after_forward",
            action="store_false",
            help="Keep parameters gathered after each block's forward instead of resharding. "
            "Trades memory for latency by eliminating repeated all-gathers. "
            "Only valid with --fully_shard_degree > 1.",
        )
        parser.add_argument(
            "--memory_efficient_sharding",
            action="store_true",
            default=False,
            help="Reduce peak VRAM during load: shard transformer blocks one at a time on GPU "
            "during init, so the full unsharded component never materializes on device. "
            "Slightly slower to load - use if the model OOMs on GPU during init. Requires "
            "--fully_shard_degree > 1.",
        )
        parser.add_argument(
            "--memory_efficient_replicated_load",
            action="store_true",
            default=False,
            help="Reduce replicated-weight host memory on supported multi-rank layouts by loading "
            "on rank 0 and broadcasting to peers built on meta. With supported PipeFusion runners, "
            "stream only stage-local transformer blocks instead. Conflicts with transformer tensor "
            "parallelism and untargeted FSDP; a single-rank run remains eager.",
        )
        parser.add_argument(
            "--height",
            type=int,
            help="Output height in pixels.",
        )
        parser.add_argument(
            "--width",
            type=int,
            help="Output width in pixels.",
        )
        parser.add_argument(
            "--num_frames",
            type=int,
            help="Number of output video frames.",
        )
        parser.add_argument(
            "--prompt",
            type=str,
            nargs="*",
            help="Prompt for the model.",
        )
        parser.add_argument(
            "--negative_prompt",
            type=str,
            nargs="*",
            help="Negative prompt for the model.",
        )
        parser.add_argument(
            "--num_inference_steps",
            type=int,
            help="Number of inference steps.",
        )
        parser.add_argument(
            "--max_sequence_length",
            type=int,
            help="Maximum prompt token length for supported text encoders.",
        )
        parser.add_argument("--seed", type=int, default=42, help="Random seed for operations.")
        parser.add_argument(
            "--guidance_scale",
            type=float,
            help="Model guidance scale; interpretation and default depend on the selected model.",
        )
        parser.add_argument(
            "--guidance_scale_2",
            type=float,
            help="Second guidance scale for models with a separate denoising stage.",
        )
        parser.add_argument(
            "--flow_shift",
            type=float,
            help="Flow shift for the scheduler.",
        )
        parser.add_argument(
            "--enable_sequential_cpu_offload",
            action="store_true",
            help="Move weights from CPU as individual submodules execute; saves device memory at a latency cost.",
        )
        parser.add_argument(
            "--enable_model_cpu_offload",
            action="store_true",
            help="Move whole pipeline components between CPU and device as needed on supported models.",
        )
        parser.add_argument(
            "--enable_group_cpu_offload",
            action="store_true",
            help="Stream groups of weights from CPU: block-level for compiled components, leaf-level otherwise.",
        )
        parser.add_argument(
            "--group_offload_low_cpu_mem",
            action="store_true",
            help="With --enable_group_cpu_offload, pin tensors on demand instead of pre-pinning whole components. "
            "Reduces pinned host memory at a possible latency cost.",
        )
        parser.add_argument(
            "--enable_tiling",
            action="store_true",
            help="Enable VAE tiling to save GPU memory.",
        )
        parser.add_argument(
            "--enable_slicing",
            action="store_true",
            help="Decode one batch item at a time to reduce GPU memory use. This has no effect "
            "when the batch size is 1.",
        )
        parser.add_argument(
            "--vae_tile_size_height",
            type=int,
            default=None,
            help="Exact output-pixel height of each VAE tile. Requires --enable_tiling. "
            "Must be used with --vae_tile_size_width.",
        )
        parser.add_argument(
            "--vae_tile_size_width",
            type=int,
            default=None,
            help="Exact output-pixel width of each VAE tile. Requires --enable_tiling. "
            "Must be used with --vae_tile_size_height.",
        )
        parser.add_argument(
            "--vae_tile_overlap_height",
            type=int,
            default=None,
            help="Exact VAE tile overlap along the height axis, in output pixels. Requires "
            "--enable_tiling. Must be used with --vae_tile_overlap_width. Height and width "
            "may differ; use 0 for an inactive strip axis.",
        )
        parser.add_argument(
            "--vae_tile_overlap_width",
            type=int,
            default=None,
            help="Exact VAE tile overlap along the width axis, in output pixels. Requires "
            "--enable_tiling. Must be used with --vae_tile_overlap_height. Height and width "
            "may differ; use 0 for an inactive strip axis.",
        )
        _add_gemm_profile_args(parser)
        parser.add_argument(
            "--use_int8_gemms",
            action="store_true",
            help="[Deprecated] Use --gemm_quantization int8 for supported transformer targets.",
        )
        parser.add_argument(
            "--use_fp8_gemms",
            action="store_true",
            help="[Deprecated] Use --gemm_quantization fp8 for supported transformer targets.",
        )
        parser.add_argument(
            "--use_fp8_text_encoder",
            action="store_true",
            help="Quantize supported text-encoder linear layers to FP8. Requires a GEMM profile containing FP8; "
            "reduces weight memory and may change output quality.",
        )
        parser.add_argument(
            "--use_fp4_gemms",
            action="store_true",
            help="[Deprecated] Use --gemm_quantization low=fp4,high=fp8 for supported transformer targets.",
        )
        parser.add_argument(
            "--fp8_precision_override_prefix_patterns",
            type=nullable_str,
            default=None,
            help="[Deprecated] Comma-delimited high-precision target prefixes for a tiered GEMM profile. Prefer --gemm_config.",
        )
        parser.add_argument(
            "--fp8_precision_override_suffix_patterns",
            type=nullable_str,
            default=None,
            help="[Deprecated] Comma-delimited high-precision target suffixes for a tiered GEMM profile. Prefer --gemm_config.",
        )
        parser.add_argument(
            "--ulysses_a2a",
            choices=["default", "sdma", "flydsl"],
            default="default",
            help="Ulysses all-to-all transport: default (the process group's collective, NCCL or RCCL), "
            "sdma (the GPUs' SDMA copy engines; ROCm, one node) or flydsl (AITER's FlyDSL attention "
            "all-to-all in bf16; ROCm, one node, Ulysses degree 2 or 4).",
        )
        parser.add_argument(
            "--ulysses_sdma_head_groups",
            type=int,
            default=None,
            help="With --ulysses_a2a sdma: split each rank's heads into this many groups (default 2, or 1 "
            "with 3 K/V heads per rank); a "
            "group attends while later groups' data is still moving, and its output goes back while "
            "later groups attend.",
        )
        parser.add_argument(
            "--ulysses_sdma_overlap_qkv",
            action="store_true",
            help="With --ulysses_a2a sdma: overlap the Q/K/V projection with the exchange, in models that "
            "support it. Where the QK norm works per head (MiniMax-H3, FLUX.3), Q/K/V are projected one head "
            "group at a time, from a second copy of the Q/K/V weights; where it spans all heads (Wan), Q/K "
            "are sent before V is projected, in one head group. Under CPU offload only the latter applies.",
        )
        parser.add_argument(
            "--ulysses_sdma_kernel_issue",
            nargs="?",
            const="on",
            default="auto",
            choices=KERNEL_ISSUE_SETTINGS,
            help="With --ulysses_a2a sdma: who issues the copies. on: a kernel on the compute stream, so that "
            "CUDA graphs replay them and the transformer keeps its graphs. It needs a transport library built "
            "with the KFD thunk (a ROCm installation that ships libhsakmt.a) and, without "
            "XDIT_SDMA_ALLOW_UNTESTED=1, a gfx942 or gfx950 GPU; it fails without them. off: the host. auto: a "
            "kernel where every rank has such a library and GPU, else the host, with a warning that says why. "
            "The flag alone means on.",
        )
        parser.add_argument(
            "--use_fp8_comms",
            action="store_true",
            help="Quantize Ulysses all-to-all communication to FP8.",
        )
        parser.add_argument(
            "--fp8_comms_scale",
            type=float,
            default=None,
            help="Override the model-specific FP8 communication scale.",
        )
        parser.add_argument(
            "--fp8_comms_safety_factor",
            type=float,
            default=DEFAULT_FP8_COMMS_SAFETY_FACTOR,
            help="Safety factor for the calibrated FP8 comms scale: scale = amax / "
            "(FP8_MAX * safety_factor). LOWER it (e.g. 0.4) to enlarge the scale and "
            "leave more headroom before fp8 saturation. Default 0.85.",
        )
        parser.add_argument("--num_iterations", type=int, default=1, help="Number of iterations to run the model.")
        parser.add_argument(
            "--determinism_check",
            type=int,
            default=0,
            help=_DETERMINISM_CHECK_HELP,
        )
        parser.add_argument(
            "--determinism_check_report_ranks",
            type=str,
            default=_DETERMINISM_CHECK_REPORT_RANKS_DEFAULT,
            help=_DETERMINISM_CHECK_REPORT_RANKS_HELP,
        )
        parser.add_argument(
            "--profile",
            default=False,
            action="store_true",
            help="Whether to run Pytorch profiler. See --profile_wait, --profile_warmup and --profile_active for profiler specific warmup.",
        )
        parser.add_argument(
            "--profile_wait",
            type=int,
            default=1,
            help="wait argument for torch.profiler.schedule. Only used with --profile.",
        )
        parser.add_argument(
            "--profile_warmup",
            type=int,
            default=1,
            help="warmup argument for torch.profiler.schedule. Only used with --profile.",
        )
        parser.add_argument(
            "--profile_active",
            type=int,
            default=1,
            help="active argument for torch.profiler.schedule. Only used with --profile.",
        )
        parser.add_argument(
            "--profile_capture_phase",
            action="store_true",
            help="Profile the CUDA graph recording phase and save the capture trace.",
        )
        parser.add_argument(
            "--profile_with_stack",
            action="store_true",
            help="Record call stack info in the profiler. Only used with --profile.",
        )
        parser.add_argument(
            "--warmup_calls",
            help="Full untimed pipeline calls before measured iterations; separate from PipeFusion --warmup_steps.",
            default=0,
            type=int,
        )
        parser.add_argument(
            "--output_directory",
            type=str,
            default=".",
            help="Directory where to save outputs, profiles and timings.",
        )
        parser.add_argument(
            "--input_images",
            default=[],
            nargs="+",
            help="Path(s)/URL(s) to input image(s).",
        )
        parser.add_argument(
            "--input_audio",
            type=str,
            default=None,
            help="Path to an input audio file for models that accept audio conditioning.",
        )
        parser.add_argument(
            "--resize_input_images",
            default=False,
            action="store_true",
            help="Whether to resize and crop the input image(s) to the specified width and height.",
        )
        parser.add_argument(
            "--prompt_upsampling",
            default=False,
            action="store_true",
            help=(
                "Rewrite each prompt with the model's prompt upsampler before generation, on models that have one. "
                "The upsampler can run code from the Hub; see the model's documentation."
            ),
        )
        parser.add_argument(
            "--task", default=None, help="Task to perform. Only applicable if the model supports multiple tasks."
        )
        parser.add_argument(
            "--batch_size",
            default=None,
            type=int,
            help="Split prompts into batches of this size. Required with --dataset_path; if omitted, run prompts together.",
        )
        parser.add_argument(
            "--dataset_path",
            default=None,
            help="CSV file with a prompt column. Replaces --prompt and requires --batch_size.",
        )
        parser.add_argument(
            "--use_hybrid_attn_schedule",
            action="store_true",
            default=False,
            help="Switch attention backends during denoising on supported models. Performance and quality depend on the schedule.",
        )
        parser.add_argument(
            "--hybrid_attn_low_precision_backend",
            type=nullable_str,
            default=None,
            help="Low-precision attention backend for hybrid schedule. If set, high-precision backend must also be set.",
        )
        parser.add_argument(
            "--hybrid_attn_high_precision_backend",
            type=nullable_str,
            default=None,
            help="High-precision attention backend for hybrid schedule. If set, low-precision backend must also be set.",
        )
        parser.add_argument(
            "--num_hybrid_attn_high_precision_steps",
            type=int,
            default=None,
            help="High-precision denoising steps at both the start and end of the hybrid attention schedule.",
        )
        parser.add_argument(
            "--hybrid_attn_schedule",
            type=str,
            default=None,
            help="Comma-separated per-step attention backend names. Alternative to the low/high-precision backend pair.",
        )
        parser.add_argument(
            "--use_hybrid_gemm_schedule",
            action="store_true",
            default=False,
            help="Use the profile's high format at denoising endpoints and FP4 in the middle.",
        )
        parser.add_argument(
            "--num_hybrid_gemm_high_precision_steps",
            type=int,
            default=None,
            help="Number of high-precision GEMM steps at both the start and end of denoising.",
        )
        parser.add_argument(
            "--use_vae_channels_last_format",
            action="store_true",
            default=False,
            help="Use channels last memory format for the VAE.",
        )
        parser.add_argument(
            "--vae_dtype",
            choices=list(VAE_DTYPES),
            default=None,
            help="Load the VAE in this dtype instead of the model's default. Faster in bf16, "
            "at some image fidelity. Only for models that list it.",
        )
        parser.add_argument(
            "--use_ssta_sparse_text_to_image",
            action="store_true",
            default=False,
            help="Use sparse attention for text-to-image attention path in SSTA.",
        )
        parser.add_argument(
            "--spargeattn_simthreshold",
            type=float,
            default=0.3,
            help="Similarity threshold for sparge attention.",
        )
        parser.add_argument(
            "--spargeattn_cdfthreshold",
            type=float,
            default=0.92,
            help="CDF threshold for sparge attention.",
        )
        parser.add_argument(
            "--spargeattn_reorder_sequence",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Reorder image tokens via the gilbert space-filling curve "
            "before Sparge attention. Use --no-spargeattn_reorder_sequence to disable.",
        )
        parser.add_argument(
            "--use_spargeattn_static_block_mask",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="OR a static gilbert block-neighbor mask into the dynamic "
            "Sparge block mask. Only meaningful when "
            "--spargeattn_reorder_sequence is set. Use --no-use_spargeattn_static_block_mask to disable.",
        )
        parser.add_argument(
            "--use_sparseattn_head_balance",
            action="store_true",
            help="Balance per-rank attention work across Ulysses ranks by "
            "permuting heads (block-sparse load balancing). Only has an "
            "effect with ulysses_degree>1, equal query and KV head counts, "
            "and a block-sparse attention backend that publishes a per-head "
            "cost (the Sparge backends or the AITER Sol backends).",
        )
        parser.add_argument(
            "--use_spargeattn_head_balance",
            action="store_true",
            help="Deprecated, use --use_sparseattn_head_balance.",
        )
        parser.add_argument(
            "--sparseattn_block_size",
            type=block_size,
            default=None,
            metavar="QxKV",
            help="Block-sparse tile as QxKV, e.g. 64x64: the query rows and keys one mask "
            "entry covers. Omit to use each recipe's default tile. Honoured by the AITER MHA v4 "
            "Sparge and AITER Sol backends; the run is refused at startup if this GPU has no "
            "kernel at that tile for the selected recipe.",
        )
        parser.add_argument(
            "--solattn_beta",
            type=float,
            default=0.5,
            help="Routing threshold for the AITER Sol backends. A KV block is "
            "computed exactly when its pooled proxy score exceeds "
            "mean + beta*std over the blocks of that query tile, so larger "
            "beta keeps fewer blocks.",
        )
        parser.add_argument(
            "--solattn_beta_schedule",
            type=nullable_str,
            default=None,
            metavar="SCHEDULE",
            help="Vary --solattn_beta across denoising steps, since steps are not equally "
            "approximable. Either 'first:last' for a linear ramp over the run, e.g. "
            "'1.0:-0.25' to start aggressive and end exact, or one beta per step as "
            "'0.5,0.5,0.25,...' -- per DENOISING STEP, so a 40-step run takes 40 whether or "
            "not guidance is on: a guided step's conditional and unconditional forward share "
            "the step's beta. Overrides --solattn_beta when set. A spec starting with a "
            "negative beta needs the --solattn_beta_schedule=-0.5:0.0 form, or argparse "
            "reads the leading minus as another option.",
        )
        parser.add_argument(
            "--solattn_tilt_rank",
            type=int,
            default=0,
            metavar="RANK",
            help="Correct each pooled block of the AITER Sol backends with its leading RANK "
            "terms of Cov(v, k) q, on top of a second-order term on its logit, so a skipped "
            "block stands in for its keys more closely. 0 (default) keeps the block means. "
            "Not served by aiter_f6f8_sol, or on gfx942.",
        )
        parser.add_argument(
            "--sol_attn_tau",
            type=float,
            default=0.2,
            help="NVIDIA Sol-Attn (SOL_ATTN backend) routing temperature. Higher values keep fewer KV blocks exact.",
        )
        parser.add_argument(
            "--sol_attn_thresh_type",
            type=str,
            default="exact",
            choices=["diag", "exact"],
            help="NVIDIA Sol-Attn routing threshold. 'diag' uses the diagonal covariance; 'exact' uses the full covariance.",
        )
        parser.add_argument(
            "--sol_attn_kv_splits",
            type=str,
            default="auto",
            choices=["auto", "1", "2", "4"],
            help="KV splits for the SM90 Sol-Attn kernel. 'auto' uses 4 on SM90 CuTe when the sequence is at least 65536 tokens.",
        )
        parser.add_argument(
            "--sol_attn_sink_tokens",
            type=int,
            default=0,
            help="NVIDIA Sol-Attn: number of tokens whose KV blocks stay exact for every query. 0 disables the sink.",
        )
        parser.add_argument(
            "--sol_attn_sink_start",
            type=int,
            default=None,
            help="NVIDIA Sol-Attn: first token of the exact KV sink. Omit to place the sink on the token suffix.",
        )
        parser.add_argument(
            "--vsa_block_size",
            type=int,
            default=128,
            help="Query/KV block size for the AITER CK-Tile VSA backend.",
        )
        parser.add_argument(
            "--vsa_top_k",
            type=int,
            default=1,
            help="Minimum KV blocks selected per query block by AITER VSA.",
        )
        parser.add_argument(
            "--vsa_top_k_ratio",
            type=float,
            default=0.0,
            help="Minimum selected KV-block fraction for AITER VSA. For Jenga drop rate r, set this to 1-r.",
        )
        parser.add_argument(
            "--vsa_drop_rates",
            type=float,
            nargs="+",
            default=None,
            help="Enable Jenga's per-step sparse schedule. One value applies "
            "to all steps; two values switch after the midpoint. "
            "Drop rates <=0.25 use dense AITER attention.",
        )
        parser.add_argument(
            "--vsa_prob_threshold",
            type=float,
            default=0.9,
            help="Jenga cumulative probability threshold for AITER VSA.",
        )
        parser.add_argument(
            "--bsa_sparsity",
            type=float,
            default=0.75,
            help="TRITON_BSA: fraction of key blocks each query block skips (top-k).",
        )
        parser.add_argument(
            "--bsa_cdf_threshold",
            type=float,
            default=0.2,
            help="TRITON_BSA: also keep the key blocks holding this much attention weight (top-p); 0 disables.",
        )
        parser.add_argument(
            "--vsa_reorder_sequence",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Reorder Wan video tokens with the sliced Gilbert curve before VSA.",
        )
        parser.add_argument(
            "--use_vsa_static_block_mask",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Union Gilbert physical-neighbor blocks into the dynamic VSA mask.",
        )
        parser.add_argument(
            "--use_vsa_first_frame_mask",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Preserve first-frame block relations in the VSA mask.",
        )
        parser.add_argument(
            "--vsa_collect_density",
            action="store_true",
            help="Record the selected VSA block density for profiling.",
        )
        parser.add_argument(
            "--distilled_transformer_path",
            type=nullable_str,
            default=None,
            help="Path to the high-noise distilled transformer safetensors file.",
        )
        parser.add_argument(
            "--distilled_transformer_2_path",
            type=nullable_str,
            default=None,
            help="Path to the low-noise distilled transformer_2 safetensors file.",
        )
        parser.add_argument(
            "--audio_prompt",
            type=nullable_str,
            default=None,
            help="Prompt for the audio stream of a joint video-audio model (Prism). Defaults to --prompt.",
        )
        parser.add_argument(
            "--use_teacache",
            action="store_true",
            help="[Deprecated] Use --cache_method teacache instead.",
        )
        parser.add_argument(
            "--use_fbcache",
            action="store_true",
            help="[Deprecated] Use --cache_method fbcache instead.",
        )
        parser.add_argument(
            "--cache_method",
            type=str,
            default=None,
            choices=["teacache", "fbcache", "dbcache", "pipefusion"],
            help="Step cache for supported models. pipefusion requires pipeline parallelism; other methods reject it.",
        )
        parser.add_argument(
            "--cache_config",
            type=str,
            default=None,
            help=(
                "JSON string of advanced config overrides merged on top of preset defaults. "
                'E.g. \'{"residual_diff_threshold": 0.5, "max_warmup_steps": 6}\'. '
                "Cache-DiT engines use DBCacheConfig fields; in-tree TeaCache/FBCache accept only residual_diff_threshold."
            ),
        )
        _add_spd_args(parser)
        return parser

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        # Get the list of attributes of this dataclass.
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        # Set the attributes from the parsed arguments.
        engine_args = cls(**{attr: getattr(args, attr) for attr in attrs if hasattr(args, attr)})
        return engine_args

    @classmethod
    def from_runner_args(cls, args: dict):
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        engine_args = cls(**{arg_name: arg_value for arg_name, arg_value in args.items() if arg_name in attrs})
        return engine_args

    def _validate_gemm_quantization_flags(self) -> None:
        """Validate ownership of mutually exclusive generic GEMM quantizers."""
        spec = self.gemm_quantization_spec
        uses_mixed_mxfp = self.use_a6w4_gemms
        if uses_mixed_mxfp and (
            self.enable_model_cpu_offload or self.enable_sequential_cpu_offload or self.enable_group_cpu_offload
        ):
            raise ValueError("A6W4 GEMMs do not support CPU offload.")
        if self.use_fp4_gemms and (self.enable_sequential_cpu_offload or self.enable_group_cpu_offload):
            from xfuser.envs import _is_cuda

            if _is_cuda():
                raise ValueError(
                    "FP4 GEMMs on CUDA support only --enable_model_cpu_offload: sequential and group "
                    "offload move weights in ways torchao's NVFP4 tensors do not implement."
                )
        if uses_mixed_mxfp and (
            self.fully_shard_degree > 1 or self.memory_efficient_sharding or self.memory_efficient_replicated_load
        ):
            raise ValueError("A6W4 GEMMs currently support eager loading only.")
        if not spec.is_tiered and (
            self.fp8_precision_override_prefix_patterns is not None
            or self.fp8_precision_override_suffix_patterns is not None
        ):
            raise ValueError(
                "Precision override patterns require a tiered GEMM quantization profile, "
                "such as --gemm_quantization low=fp4,high=fp8. "
                "Use a tiered profile or drop the patterns."
            )
        if self.use_fp8_text_encoder and "fp8" not in spec.formats:
            raise ValueError("--use_fp8_text_encoder requires a gemm_quantization profile containing FP8.")
        if self.fp8_text_encoder_backend != "auto" and not self.use_fp8_text_encoder:
            raise ValueError("fp8_text_encoder_backend applies only with --use_fp8_text_encoder.")
        has_advanced_targets = (
            self.gemm_high_precision_targets != "model"
            or self.gemm_high_precision_module_patterns is not None
            or self.gemm_high_precision_prefix_patterns is not None
            or self.gemm_high_precision_suffix_patterns is not None
        )
        if has_advanced_targets and not spec.is_tiered:
            raise ValueError("Advanced GEMM target settings require a low/high --gemm_quantization profile.")
        if self.fp8_gemm_backend != "auto" and not spec.is_pure("fp8"):
            raise ValueError("fp8_gemm_backend applies only to --gemm_quantization fp8.")
        if self.use_hybrid_gemm_schedule and not spec.is_tiered:
            raise ValueError("Hybrid GEMM scheduling requires a low/high --gemm_quantization profile.")
        if self.hybrid_gemm_schedule is not None and self.num_hybrid_gemm_high_precision_steps is not None:
            raise ValueError(
                "YAML hybrid_gemm_schedule cannot be combined with --num_hybrid_gemm_high_precision_steps."
            )
        if self.hybrid_gemm_schedule is not None:
            scheduled_formats = {token.strip().lower() for token in self.hybrid_gemm_schedule.split(",")}
            if scheduled_formats - spec.formats:
                raise ValueError(f"YAML hybrid_gemm_schedule entries must match --gemm_quantization {spec}.")
        if self.use_fp6_gemms and self.use_fp8_gemms:
            raise ValueError(
                "--use_fp8_gemms cannot be combined with --use_fp6_gemms; MXFP6 already owns every declared FP8 target."
            )
        if self.use_fp6_gemms and self.use_int8_gemms:
            raise ValueError("--use_int8_gemms cannot be combined with --use_fp6_gemms.")
        if self.use_int8_gemms and (self.use_fp8_gemms or self.use_fp4_gemms):
            raise ValueError(
                "--use_int8_gemms cannot be combined with --use_fp8_gemms or "
                "--use_fp4_gemms, including explicit hybrid FP8/FP4 mode."
            )
        if self.use_fp8_gemms and self.use_fp4_gemms and not self.use_hybrid_gemm_schedule:
            raise ValueError(
                "--use_fp8_gemms and --use_fp4_gemms cannot both be enabled unless "
                "--use_hybrid_gemm_schedule explicitly owns the mixed FP8/FP4 mode."
            )
        if self.use_hybrid_gemm_schedule and not self.use_fp4_gemms:
            raise ValueError("When use_hybrid_gemm_schedule is True, use_fp4_gemms must be set.")

    def _build_model_config(self) -> "ModelConfig":
        from xfuser.config.config import ModelConfig

        return ModelConfig(
            model=self.model,
            download_dir=self.download_dir,
            trust_remote_code=self.trust_remote_code,
        )

    def _build_runtime_config(self) -> "RuntimeConfig":
        from xfuser.config.config import RuntimeConfig

        return RuntimeConfig(
            warmup_steps=self.warmup_steps,
            # use_cuda_graph=self.use_cuda_graph,
            use_hybrid_attn_schedule=self.use_hybrid_attn_schedule,
            use_parallel_vae=self.use_parallel_vae,
            use_torch_compile=self.use_torch_compile,
            use_onediff=self.use_onediff,
            # use_profiler=self.use_profiler,
            use_fp8_t5_encoder=self.use_fp8_t5_encoder,
            attention_backend=self.attention_backend,
            cross_attention_backend=self.cross_attention_backend,
            mha_v4_kv_splits=1 if self.mha_v4_kv_splits is None else self.mha_v4_kv_splits,
            spargeattn_reorder_sequence=self.spargeattn_reorder_sequence,
            use_spargeattn_static_block_mask=self.use_spargeattn_static_block_mask,
            spargeattn_simthreshold=self.spargeattn_simthreshold,
            spargeattn_cdfthreshold=self.spargeattn_cdfthreshold,
            sparseattn_block_size=self.sparseattn_block_size,
            solattn_beta=self.solattn_beta,
            solattn_beta_schedule=self.solattn_beta_schedule,
            solattn_tilt_rank=self.solattn_tilt_rank,
            use_sparseattn_head_balance=self.use_sparseattn_head_balance,
            sol_attn_tau=self.sol_attn_tau,
            sol_attn_thresh_type=self.sol_attn_thresh_type,
            sol_attn_kv_splits=self.sol_attn_kv_splits,
            sol_attn_sink_tokens=self.sol_attn_sink_tokens,
            sol_attn_sink_start=self.sol_attn_sink_start,
            vsa_block_size=self.vsa_block_size,
            vsa_top_k=self.vsa_top_k,
            vsa_top_k_ratio=self.vsa_top_k_ratio,
            vsa_drop_rates=self.vsa_drop_rates,
            vsa_prob_threshold=self.vsa_prob_threshold,
            vsa_reorder_sequence=self.vsa_reorder_sequence,
            use_vsa_static_block_mask=self.use_vsa_static_block_mask,
            use_vsa_first_frame_mask=self.use_vsa_first_frame_mask,
            vsa_collect_density=self.vsa_collect_density,
            use_fp8_comms=self.use_fp8_comms,
            fp8_comms_scale=self.fp8_comms_scale,
            fp8_comms_safety_factor=self.fp8_comms_safety_factor,
            attention_a2a=AttentionA2AConfig(
                profile=self.attention_a2a,
                hadamard=self.attention_a2a_hadamard,
                output=self.attention_a2a_output,
            ),
            pre_attention_monokernel=self.pre_attention_monokernel,
            post_attention_monokernel=self.post_attention_monokernel,
            text_kv_cache=self.text_kv_cache,
            ulysses_a2a=UlyssesA2AConfig(
                mode=self.ulysses_a2a,
                head_groups=self.ulysses_sdma_head_groups,
                overlap_qkv=self.ulysses_sdma_overlap_qkv,
                kernel_issue=self.ulysses_sdma_kernel_issue,
            ),
        )

    def _build_parallel_config(self) -> "ParallelConfig":
        from xfuser.config.config import (
            DataParallelConfig,
            FullyShardConfig,
            ParallelConfig,
            PipeFusionParallelConfig,
            SequenceParallelConfig,
            TensorParallelConfig,
            VaeParallelConfig,
        )

        return ParallelConfig(
            dp_config=DataParallelConfig(
                dp_degree=self.data_parallel_degree,
                use_cfg_parallel=self.use_cfg_parallel,
                dit_parallel_size=self.dit_parallel_size,
            ),
            sp_config=SequenceParallelConfig(
                ulysses_degree=self.ulysses_degree,
                ring_degree=self.ring_degree,
                attn2d_row_degree=self.attn2d_row_degree,
                attn2d_col_degree=self.attn2d_col_degree,
                shard_dit=self.shard_dit,
                dit_parallel_size=self.dit_parallel_size,
            ),
            tp_config=TensorParallelConfig(
                tp_degree=self.tensor_parallel_degree,
                split_scheme=self.split_scheme,
                dit_parallel_size=self.dit_parallel_size,
            ),
            pp_config=PipeFusionParallelConfig(
                pp_degree=self.pipefusion_parallel_degree,
                num_pipeline_patch=self.num_pipeline_patch,
                attn_layer_num_for_pp=self.attn_layer_num_for_pp,
                dit_parallel_size=self.dit_parallel_size,
            ),
            fs_config=FullyShardConfig(
                fs_degree=self.fully_shard_degree,
                dit_parallel_size=self.dit_parallel_size,
            ),
            vae_config=VaeParallelConfig(
                use_parallel_vae=self.use_parallel_vae,
            ),
            world_size=self.world_size,
            dit_parallel_size=self.dit_parallel_size,
            vae_parallel_size=self.vae_parallel_size,
            shard_t5_encoder=self.shard_t5_encoder,
        )

    def _build_fast_attn_config(self) -> "FastAttnConfig":
        from xfuser.config.config import FastAttnConfig

        return FastAttnConfig(
            use_fast_attn=self.use_fast_attn,
            n_step=self.num_inference_steps,
            n_calib=self.n_calib,
            threshold=self.threshold,
            window_size=self.window_size,
            coco_path=self.coco_path,
            use_cache=self.use_cache,
        )

    def _build_engine_config(self) -> "EngineConfig":
        from xfuser.config.config import EngineConfig

        return EngineConfig(
            model_config=self._build_model_config(),
            runtime_config=self._build_runtime_config(),
            parallel_config=self._build_parallel_config(),
            fast_attn_config=self._build_fast_attn_config(),
        )

    def _build_input_config(self) -> "InputConfig":
        from xfuser.config.config import InputConfig

        return InputConfig(
            height=self.height,
            width=self.width,
            num_frames=self.num_frames,
            use_resolution_binning=not self.no_use_resolution_binning,
            batch_size=len(self.prompt) if isinstance(self.prompt, list) else 1,
            img_file_path=self.img_file_path,
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            num_inference_steps=self.num_inference_steps,
            max_sequence_length=self.max_sequence_length,
            seed=self.seed,
            output_type=self.output_type,
            guidance_scale=self.guidance_scale,
        )

    def create_config(
        self,
    ) -> Tuple["EngineConfig", "InputConfig"]:
        self._validate_gemm_quantization_flags()
        if self.vae_parallel_size != 0:
            raise ValueError(
                "Dedicated VAE ranks are no longer supported. Use --use_parallel_vae with the existing model ranks."
            )

        import torch.distributed

        from xfuser.core.distributed import init_distributed_environment

        if not torch.distributed.is_initialized():
            logger.warning("Distributed environment is not initialized. Initializing...")
            init_distributed_environment()
        self.world_size = torch.distributed.get_world_size()

        if self.dit_parallel_size == 0 and (not self.use_parallel_vae or self.vae_parallel_size == 0):
            self.dit_parallel_size = self.world_size
        assert self.dit_parallel_size + self.vae_parallel_size == self.world_size, (
            f"DIT parallel size {self.dit_parallel_size} and VAE parallel size {self.vae_parallel_size} must sum to world size {self.world_size}"
        )

        # Hybrid attention schedule validation
        if self.use_hybrid_attn_schedule:
            if self.attention_backend is not None:
                raise ValueError("When use_hybrid_attn_schedule is True, attention_backend must not be set.")
            if self.hybrid_attn_schedule is not None:
                if (
                    self.hybrid_attn_low_precision_backend is not None
                    or self.hybrid_attn_high_precision_backend is not None
                ):
                    raise ValueError(
                        "When an explicit hybrid attention schedule is provided, neither hybrid_attn_low_precision_backend nor hybrid_attn_high_precision_backend may be set."
                    )
            elif self.hybrid_attn_low_precision_backend is None or self.hybrid_attn_high_precision_backend is None:
                raise ValueError(
                    "When use_hybrid_attn_schedule is True, both hybrid_attn_low_precision_backend and "
                    "hybrid_attn_high_precision_backend must be set."
                )

        if self.solattn_beta_schedule is not None:
            from xfuser.core.distributed.attention_schedule import SolAttnBetaSchedule

            # The step count is only known at model setup; check the syntax before loading.
            SolAttnBetaSchedule.from_spec(
                self.solattn_beta_schedule,
                len(self.solattn_beta_schedule.split(",")) if ":" not in self.solattn_beta_schedule else 2,
            )

        if self.group_offload_low_cpu_mem and not self.enable_group_cpu_offload:
            raise ValueError(
                "--group_offload_low_cpu_mem only affects group CPU offload; pass --enable_group_cpu_offload too."
            )

        return self._build_engine_config(), self._build_input_config()
