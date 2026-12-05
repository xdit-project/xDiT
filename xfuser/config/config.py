from dataclasses import dataclass, field, fields
from typing import List, Optional, Tuple, Union

import torch
from packaging import version

from xfuser.compat import declared_floor, version_at_least
from xfuser.config.attention_a2a import AttentionA2AConfig
from xfuser.config.defaults import DEFAULT_FP8_COMMS_SAFETY_FACTOR
from xfuser.config.ulysses_a2a import UlyssesA2AConfig
from xfuser.envs import CUDA_VERSION, PACKAGES_CHECKER, TORCH_VERSION
from xfuser.logger import init_logger

logger = init_logger(__name__)

env_info = PACKAGES_CHECKER.get_packages_info()


def check_packages():
    import diffusers

    floor = declared_floor("diffusers")
    if floor is not None and not version_at_least(diffusers.__version__, floor):
        raise RuntimeError(f"This project requires diffusers >= {floor}, but {diffusers.__version__} is installed.")


def check_env():
    # https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html
    if CUDA_VERSION < version.parse("11.3"):
        raise RuntimeError("NCCL CUDA Graph support requires CUDA 11.3 or above")
    if TORCH_VERSION < version.parse("2.2.0"):
        # https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
        raise RuntimeError(
            "CUDAGraph with NCCL support requires PyTorch 2.2.0 or above. "
            "If it is not released yet, please install nightly built PyTorch "
            "with `pip3 install --pre torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/nightly/cu121`"
        )


@dataclass
class ModelConfig:
    model: str
    download_dir: Optional[str] = None
    trust_remote_code: bool = False


@dataclass
class RuntimeConfig:
    warmup_steps: int = 1
    dtype: torch.dtype = torch.float16
    use_cuda_graph: bool = False
    use_hybrid_attn_schedule: bool = False
    use_parallel_vae: bool = False
    runner_managed_parallel_vae: bool = False
    runner_managed_torch_compile: bool = False
    use_profiler: bool = False
    use_torch_compile: bool = False
    use_onediff: bool = False
    use_fp8_t5_encoder: bool = False
    use_teacache: bool = False
    use_fbcache: bool = False
    attention_backend: Optional[str] = None
    cross_attention_backend: Optional[str] = None
    mha_v4_kv_splits: Union[str, int] = 1
    spargeattn_reorder_sequence: bool = True
    use_spargeattn_static_block_mask: bool = True
    spargeattn_simthreshold: float = 0.3
    spargeattn_cdfthreshold: float = 0.92
    use_sparseattn_head_balance: bool = False
    # Block-sparse tile as (q_tile, kv_tile). None takes each recipe's default.
    sparseattn_block_size: Optional[Tuple[int, int]] = None
    # AITER MHA v4 Sol-Attn (the AITER_*_SOL backends).
    solattn_beta: float = 0.5
    solattn_beta_schedule: Optional[str] = None
    solattn_tilt_rank: int = 0
    # NVIDIA Sol-Attn (the SOL_ATTN backend). kv_splits "auto" is 4 on SM90
    # CuTe for sequences of at least 65536 tokens, and 1 otherwise. sink_start
    # None keeps a sink on the suffix.
    sol_attn_tau: float = 0.2
    sol_attn_thresh_type: str = "exact"
    sol_attn_kv_splits: str = "auto"
    sol_attn_sink_tokens: int = 0
    sol_attn_sink_start: Optional[int] = None
    vsa_block_size: int = 128
    vsa_top_k: int = 1
    vsa_top_k_ratio: float = 0.0
    vsa_drop_rates: Optional[List[float]] = None
    vsa_prob_threshold: float = 0.9
    vsa_reorder_sequence: bool = True
    use_vsa_static_block_mask: bool = True
    use_vsa_first_frame_mask: bool = True
    vsa_collect_density: bool = False
    use_fp8_comms: bool = False
    fp8_comms_scale: Optional[float] = None
    fp8_comms_safety_factor: float = DEFAULT_FP8_COMMS_SAFETY_FACTOR
    attention_a2a: AttentionA2AConfig = field(default_factory=AttentionA2AConfig)
    ulysses_a2a: UlyssesA2AConfig = field(default_factory=UlyssesA2AConfig)

    def __post_init__(self):
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be greater than or equal to 0")
        check_packages()
        if self.use_cuda_graph:
            check_env()


@dataclass
class FastAttnConfig:
    use_fast_attn: bool = False
    n_step: int = 20
    n_calib: int = 8
    threshold: float = 0.5
    window_size: int = 64
    coco_path: Optional[str] = None
    use_cache: bool = False

    def __post_init__(self):
        assert self.n_calib > 0, "n_calib must be greater than 0"
        assert self.threshold > 0.0, "threshold must be greater than 0"


@dataclass
class DataParallelConfig:
    dp_degree: int = 1
    use_cfg_parallel: bool = False
    dit_parallel_size: int = 1

    def __post_init__(self):
        assert self.dp_degree >= 1, "dp_degree must greater than or equal to 1"

        # set classifier_free_guidance_degree parallel for split batch
        if self.use_cfg_parallel:
            self.cfg_degree = 2
        else:
            self.cfg_degree = 1
        assert self.dp_degree * self.cfg_degree <= self.dit_parallel_size, (
            "dp_degree * cfg_degree must be less than or equal to dit_parallel_size because of classifier free guidance"
        )
        assert self.dit_parallel_size % (self.dp_degree * self.cfg_degree) == 0, (
            "dit_parallel_size must be divisible by dp_degree * cfg_degree"
        )


@dataclass
class SequenceParallelConfig:
    ulysses_degree: Optional[int] = None
    ring_degree: Optional[int] = None
    shard_dit: bool = False
    dit_parallel_size: int = 1
    attn2d_row_degree: int = 1
    attn2d_col_degree: int = 1

    def __post_init__(self):
        if self.ulysses_degree is None:
            self.ulysses_degree = 1
            logger.info(f"Ulysses degree not set, using default value {self.ulysses_degree}")
        if self.ring_degree is None:
            self.ring_degree = 1
            logger.info(f"Ring degree not set, using default value {self.ring_degree}")
        degrees = (self.ulysses_degree, self.ring_degree, self.attn2d_row_degree, self.attn2d_col_degree)
        if any(degree < 1 for degree in degrees):
            raise ValueError("Sequence-parallel degrees must be greater than or equal to 1")
        if self.ring_degree > 1 and self.attn2d_row_degree * self.attn2d_col_degree > 1:
            raise ValueError("Attention2D and Ring parallelism cannot be enabled together")
        self.sp_degree = self.ulysses_degree * self.ring_degree * self.attn2d_row_degree * self.attn2d_col_degree
        if self.sp_degree == 1 and self.shard_dit:
            self.shard_dit = False
            logger.info("Sequence parallelism not set, model sharding disabled")

        # USP runs without yunchang, except the USP for PyTorch before 2.5,
        # which uses the ring attention of yunchang. Check yunchang last,
        # because the check imports it, and yunchang imports AITER.
        if (
            self.ring_degree > 1
            and not version_at_least(torch.__version__, "2.5.0")
            and not env_info["has_long_ctx_attn"]
        ):
            raise ImportError(
                f"ring_degree is {self.ring_degree}, and ring attention with "
                f"PyTorch {torch.__version__} needs yunchang. Install 'yunchang', "
                "install PyTorch 2.5 or later, or set ring_degree to 1."
            )


@dataclass
class TensorParallelConfig:
    tp_degree: int = 1
    split_scheme: Optional[str] = "row"
    dit_parallel_size: int = 1

    def __post_init__(self):
        assert self.tp_degree >= 1, "tp_degree must be greater than or equal to 1"
        assert self.tp_degree <= self.dit_parallel_size, "tp_degree must be less than or equal to dit_parallel_size"


@dataclass
class FullyShardConfig:
    fs_degree: int = 1
    tp_degree: int = 1
    dit_parallel_size: int = 1

    def __post_init__(self):
        assert self.fs_degree >= 1, "fully_shard_degree must be greater than or equal to 1"
        assert self.fs_degree <= self.dit_parallel_size, (
            "fully_shard_degree must be less than or equal to dit_parallel_size"
        )
        assert self.tp_degree == 1 or self.fs_degree == 1, (
            "Tensor parellelism and fully sharding cannot be used together"
        )


@dataclass
class VaeParallelConfig:
    use_parallel_vae: bool = False


@dataclass
class PipeFusionParallelConfig:
    pp_degree: int = 1
    num_pipeline_patch: Optional[int] = None
    attn_layer_num_for_pp: Optional[List[int]] = None
    dit_parallel_size: int = 1

    def __post_init__(self):
        if self.pp_degree is None or self.pp_degree < 1:
            raise ValueError("pipefusion_degree must be greater than or equal to 1")
        if self.pp_degree > self.dit_parallel_size:
            raise ValueError("pipefusion_degree must be less than or equal to dit_parallel_size")
        if self.num_pipeline_patch is None:
            self.num_pipeline_patch = self.pp_degree
            logger.info(f"Pipeline patch number not set, using default value {self.pp_degree}")
        elif self.num_pipeline_patch < 1:
            raise ValueError("num_pipeline_patch must be greater than 0")
        if self.attn_layer_num_for_pp is not None:
            logger.info(f"attn_layer_num_for_pp set, splitting attention layersto {self.attn_layer_num_for_pp}")
            if len(self.attn_layer_num_for_pp) != self.pp_degree:
                raise ValueError("attn_layer_num_for_pp must have the same length as pp_degree")
            if any(layer_count < 1 for layer_count in self.attn_layer_num_for_pp):
                raise ValueError("attn_layer_num_for_pp entries must be greater than 0")
        if self.pp_degree == 1 and self.num_pipeline_patch > 1:
            logger.warning("Pipefusion degree is 1, pipeline will not be used,num_pipeline_patch will be ignored")
            self.num_pipeline_patch = 1


@dataclass
class ParallelConfig:
    dp_config: DataParallelConfig
    sp_config: SequenceParallelConfig
    pp_config: PipeFusionParallelConfig
    tp_config: TensorParallelConfig
    fs_config: FullyShardConfig
    vae_config: VaeParallelConfig
    world_size: int = 1  # FIXME: remove this
    dit_parallel_size: int = 1
    vae_parallel_size: int = 1  # 0 means the vae is in the same process with diffusion
    shard_t5_encoder: bool = False

    def __post_init__(self):
        assert self.tp_config is not None, "tp_config must be set"
        assert self.dp_config is not None, "dp_config must be set"
        assert self.sp_config is not None, "sp_config must be set"
        assert self.pp_config is not None, "pp_config must be set"
        assert self.vae_config is not None, "vae_config must be set"
        parallel_world_size = (
            self.dp_config.dp_degree
            * self.dp_config.cfg_degree
            * self.sp_config.sp_degree
            * self.tp_config.tp_degree
            * self.pp_config.pp_degree
        )
        dit_parallel_size = self.dit_parallel_size
        assert parallel_world_size == dit_parallel_size, (
            f"parallel_world_size {parallel_world_size} must be equal to dit_parallel_size {self.dit_parallel_size}"
        )
        assert dit_parallel_size % (self.dp_config.dp_degree * self.dp_config.cfg_degree) == 0, (
            "dit_parallel_size must be divisible by dp_degree * cfg_degree"
        )
        assert dit_parallel_size % self.pp_config.pp_degree == 0, "dit_parallel_size must be divisible by pp_degree"
        assert dit_parallel_size % self.sp_config.sp_degree == 0, "dit_parallel_size must be divisible by sp_degree"
        assert dit_parallel_size % self.tp_config.tp_degree == 0, "dit_parallel_size must be divisible by tp_degree"

        self.dp_degree = self.dp_config.dp_degree
        self.cfg_degree = self.dp_config.cfg_degree
        self.sp_degree = self.sp_config.sp_degree
        self.pp_degree = self.pp_config.pp_degree
        self.tp_degree = self.tp_config.tp_degree
        self.fs_degree = self.fs_config.fs_degree
        self.ulysses_degree = self.sp_config.ulysses_degree
        self.ring_degree = self.sp_config.ring_degree
        self.attn2d_row_degree = self.sp_config.attn2d_row_degree
        self.attn2d_col_degree = self.sp_config.attn2d_col_degree
        self.use_parallel_vae = self.vae_config.use_parallel_vae


@dataclass(frozen=True)
class EngineConfig:
    model_config: ModelConfig
    runtime_config: RuntimeConfig
    parallel_config: ParallelConfig
    fast_attn_config: FastAttnConfig

    def __post_init__(self):
        if self.fast_attn_config.use_fast_attn:
            assert self.parallel_config.dp_degree == self.parallel_config.dit_parallel_size, (
                "dit_parallel_size must be equal to dp_degree when using DiTFastAttn"
            )

    def to_dict(self):
        """Return the configs as a dictionary, for use in **kwargs."""
        return dict((field.name, getattr(self, field.name)) for field in fields(self))


@dataclass
class InputConfig:
    height: int = 1024
    width: int = 1024
    num_frames: int = 49
    use_resolution_binning: bool = (True,)
    batch_size: Optional[int] = None
    img_file_path: Optional[str] = None
    prompt: Union[str, List[str]] = ""
    negative_prompt: Union[str, List[str]] = ""
    num_inference_steps: int = 20
    max_sequence_length: int = 256
    seed: int = 42
    output_type: str = "pil"
    guidance_scale: float = 3.5

    def __post_init__(self):
        if isinstance(self.prompt, list):
            assert (
                not self.negative_prompt
                or len(self.prompt) == len(self.negative_prompt)
                or len(self.negative_prompt) == 0
                or len(self.negative_prompt) == 1
            ), "prompts and negative_prompts must have the same quantities or negative_prompt must be a single string"
            self.batch_size = self.batch_size or len(self.prompt)
        else:
            self.batch_size = self.batch_size or 1
        assert self.output_type in [
            "pil",
            "latent",
            "pt",
        ], "output_pil must be either 'pil' or 'latent'"
