import copy
import re
import torch
from dataclasses import replace
from typing import List, Optional
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import load_image
from safetensors.torch import load_file

from xfuser import xFuserArgs
from xfuser.model_executor.pipelines.pipeline_wan_i2v import (
    xFuserWanImageToVideoPipeline,
)
from xfuser.model_executor.cache import (
    DBCachePreset,
    CacheDitAdapterConfig,
    DBCacheSettings,
)
from xfuser.model_executor.models.runner_models.base_model import (
    ModelSettings,
    xFuserModel,
    register_model,
    ModelCapabilities,
    DefaultInputValues,
    DiffusionOutput,
)
from xfuser.core.distributed.runtime_state import get_runtime_state
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.utils.video_utils import video_frames_to_numpy
from xfuser.core.spectral_progressive_diffusion.hooks import channel_condition_hooks, check_full_size_noise
from xfuser.core.utils.runner_utils import (
    log,
    resize_and_crop_image,
    resize_image_to_max_area,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    LoadRoute,
    STANDARD_LOAD_ROUTES,
)
from xfuser.model_executor.models.runner_models.loading.checkpoint import (
    resolve_mapped_checkpoint,
)


COMMON_FSDP_STRATEGY = {
    "transformer": {
        "wrap_attrs": ["blocks"],
        "dtype": torch.bfloat16,
    },
    "text_encoder": {
        # CPU offload keeps shards on CPU between uses so the text encoder
        # all_gather buffer doesn't compete with sharded transformer params
        # during encode_prompt.
        "wrap_attrs": ["encoder.block"],
        "offload_policy": "cpu",
    },
}

WAN_VSA_ACCURACY_FIRST_DROP_RATES = (0.25, 0.40)


def _build_attention_kwargs(config: "xFuserArgs") -> dict:
    """Build shared layout and sparse-attention options for Wan."""
    drop_rates = config.vsa_drop_rates
    backend = config.attention_backend
    if isinstance(backend, str):
        backend = AttentionBackendType[backend.upper()]
    if backend == AttentionBackendType.AITER_VSA and not drop_rates:
        drop_rates = list(WAN_VSA_ACCURACY_FIRST_DROP_RATES)
    return {
        "thw": None,
        "spargeattn_simthreshold": config.spargeattn_simthreshold,
        "spargeattn_cdfthreshold": config.spargeattn_cdfthreshold,
        "spargeattn_reorder_sequence": config.spargeattn_reorder_sequence,
        "use_spargeattn_static_block_mask": config.use_spargeattn_static_block_mask,
        "solattn_beta": config.solattn_beta,
        "vsa_block_size": config.vsa_block_size,
        "vsa_top_k": config.vsa_top_k,
        "vsa_top_k_ratio": config.vsa_top_k_ratio,
        "vsa_drop_rates": drop_rates,
        "vsa_prob_threshold": config.vsa_prob_threshold,
        "vsa_reorder_sequence": config.vsa_reorder_sequence,
        "use_vsa_static_block_mask": config.use_vsa_static_block_mask,
        "use_vsa_first_frame_mask": config.use_vsa_first_frame_mask,
        "vsa_collect_density": config.vsa_collect_density,
    }


class xFuserWanModel(xFuserModel):
    """Common lifecycle hooks for Wan runners."""

    # Every 14B and A14B Wan transformer; runners for other sizes override it.
    attention_heads = 40

    def prepare_run(self, input_args: dict) -> None:
        super().prepare_run(input_args)
        get_runtime_state().reset_vsa_schedule_state(int(input_args["num_inference_steps"]))
        if getattr(self.config, "text_kv_cache", False):
            from xfuser.model_executor.layers import cross_kv_cache

            cross_kv_cache.clear()  # a generation never reuses another's text K/V

    def _compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        # Jenga's drop-rate schedule scales with the run length and stays dense through a
        # short run, so only the full cycle reaches AITER VSA's sparse path.
        if _build_attention_kwargs(self.config)["vsa_drop_rates"]:
            return None
        return super()._compile_warmup_steps(input_args)

    def _compiles_vae_decoder(self) -> bool:
        """Compile the Wan VAE decoder alongside the transformers, also as DistVAE shards it."""
        return True

    def _vae_decoder_compile_options(self) -> dict:
        return {"nhwc_convs": True, "distvae": True}

    def _decodes_vae_sharded_on_one_rank(self) -> bool:
        return True


def _remap_lightx2v_to_diffusers(k: str) -> str:
    """Remap a LightX2V-format state dict key to the diffusers WanTransformer3DModel naming."""
    k = re.sub(r"\.self_attn\.q\.", ".attn1.to_q.", k)
    k = re.sub(r"\.self_attn\.k\.", ".attn1.to_k.", k)
    k = re.sub(r"\.self_attn\.v\.", ".attn1.to_v.", k)
    k = re.sub(r"\.self_attn\.o\.", ".attn1.to_out.0.", k)
    k = re.sub(r"\.self_attn\.norm_q\.", ".attn1.norm_q.", k)
    k = re.sub(r"\.self_attn\.norm_k\.", ".attn1.norm_k.", k)
    k = re.sub(r"\.cross_attn\.q\.", ".attn2.to_q.", k)
    k = re.sub(r"\.cross_attn\.k\.", ".attn2.to_k.", k)
    k = re.sub(r"\.cross_attn\.v\.", ".attn2.to_v.", k)
    k = re.sub(r"\.cross_attn\.o\.", ".attn2.to_out.0.", k)
    k = re.sub(r"\.cross_attn\.norm_q\.", ".attn2.norm_q.", k)
    k = re.sub(r"\.cross_attn\.norm_k\.", ".attn2.norm_k.", k)
    k = re.sub(r"\.ffn\.0\.", ".ffn.net.0.proj.", k)
    k = re.sub(r"\.ffn\.2\.", ".ffn.net.2.", k)
    k = re.sub(r"\.norm3\.", ".norm2.", k)
    k = re.sub(r"(blocks\.\d+)\.modulation$", r"\1.scale_shift_table", k)
    k = re.sub(r"^head\.head\.", "proj_out.", k)
    k = re.sub(r"^head\.modulation$", "scale_shift_table", k)
    k = re.sub(r"^text_embedding\.0\.", "condition_embedder.text_embedder.linear_1.", k)
    k = re.sub(r"^text_embedding\.2\.", "condition_embedder.text_embedder.linear_2.", k)
    k = re.sub(r"^time_embedding\.0\.", "condition_embedder.time_embedder.linear_1.", k)
    k = re.sub(r"^time_embedding\.2\.", "condition_embedder.time_embedder.linear_2.", k)
    k = re.sub(r"^time_projection\.1\.", "condition_embedder.time_proj.", k)
    return k


def _load_distilled_weights(model: torch.nn.Module, path: str) -> None:
    """Load a LightX2V distilled safetensors checkpoint into a diffusers WanTransformer3DModel."""
    raw = load_file(path, device="cpu")
    remapped = {_remap_lightx2v_to_diffusers(k): v for k, v in raw.items()}
    model.load_state_dict(remapped, strict=True)


def _distilled_scheduler_sigmas() -> torch.Tensor:
    """Sigmas (including terminal 0) for Wan2.2 I2V 4-step distilled schedule.

    LightX2V distilled Wan2.2 uses sample_shift=5 and denoising_step_list=[1000, 750, 500, 250]:
      σ_linear indices [0, 250, 500, 750] → shifted → [1.0, 0.9375, 0.8333, 0.625]
      timesteps = σ * 1000               →           [1000, 937.5, 833.3, 625.0]
    """
    sample_shift = 5.0
    sigma_linear = torch.linspace(1.0, 0.0, 1001)[:-1]
    sigma_shifted = sample_shift * sigma_linear / (1.0 + (sample_shift - 1.0) * sigma_linear)
    indices = [0, 250, 500, 750]  # 1000 - [1000, 750, 500, 250]
    return torch.cat([sigma_shifted[indices], torch.zeros(1)])


def _steps_reaching_low_noise_expert(pipe, num_inference_steps: int) -> Optional[int]:
    """Fewest steps whose schedule reaches the low-noise expert, or None for the full schedule.

    Each expert is its own compiled graph, so a warmup that stays on the high-noise one
    leaves the other to compile in the middle of the first timed run.
    """
    ratio = pipe.config.boundary_ratio
    if ratio is None or pipe.transformer_2 is None:
        return None
    boundary = ratio * pipe.scheduler.config.num_train_timesteps
    scheduler = copy.deepcopy(pipe.scheduler)  # keeps the runner's flow_shift, set as an attribute
    for steps in range(2, num_inference_steps):
        scheduler.set_timesteps(steps)
        if (scheduler.timesteps < boundary).any():
            return steps
    return None


class _DistilledWanScheduler(FlowMatchEulerDiscreteScheduler):
    """FlowMatchEulerDiscreteScheduler with fixed 4-step sigmas for LightX2V Wan2.2 distilled inference."""

    def set_timesteps(self, num_inference_steps, device=None, **kwargs):
        self.num_inference_steps = num_inference_steps
        dev = torch.device(device) if device else torch.device("cpu")
        sigmas = _distilled_scheduler_sigmas().to(dev)
        self.sigmas = sigmas
        self.timesteps = sigmas[:-1] * self.config.num_train_timesteps
        self._step_index = None
        self._begin_index = None


@register_model("Wan-AI/Wan2.1-I2V-14B-720P-Diffusers")
@register_model("Wan2.1-I2V")
class xFuserWan21I2VModel(xFuserWanModel):
    min_diffusers_version = "0.35.2"

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        do_cfg = input_args["guidance_scale"] > 1.0
        if do_cfg and not self.config.use_cfg_parallel:
            return 2
        return 1

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        use_cfg_parallel=True,
        use_fp4_gemms=True,
        use_fp6_gemms=True,
        use_a6w4_gemms=True,
        use_hybrid_attn_schedule=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        cross_attention_backend=True,
        supports_sparge_attention_backends=True,
        supports_sol_attention_backends=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_step_caching=True,
        supports_attention_a2a=True,
        supports_attention_a2a_output=True,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_inference_steps=40,
        num_frames=81,
        negative_prompt="bright colors, overexposed, static, blurred details, subtitles, style, artwork, painting, picture, still, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, still picture, cluttered background, three legs, many people in the background, walking backwards",
        guidance_scale=3.5,
        guidance_scale_2=None,
        flow_shift=5,
        num_hybrid_attn_high_precision_steps=5,
    )
    settings = ModelSettings(
        model_name="Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
        output_name="wan2.1_i2v",
        tiny_vae="taew2_1",
        model_output_type="video",
        mod_value=16,  # vae_scale_factor_spatial * patch_size[1] = 8
        fps=16,
        fp8_gemm_module_list=["transformer.blocks"],
        fp8_text_encoder_module_list=["text_encoder.encoder.block"],
        fp4_gemm_module_list=["transformer.blocks"],
        fp8_precision_overrides=(
            "0.",
            "1.",
            "2.",
            "3.",
            "4.",
            "5.",
            "6.",
            "7.",
            "8.",
            "9.",
            "30.",
            "31.",
            "32.",
            "33.",
            "34.",
            "35.",
            "36.",
            "37.",
            "38.",
            "39.",
        ),
        fsdp_strategy=COMMON_FSDP_STRATEGY,
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("blocks", "Pattern_2"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        },
    )

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        self.pipe.scheduler.config.flow_shift = input_args["flow_shift"]

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        transformer = self.loader.load_transformer(
            xFuserWanTransformer3DWrapper,
            init_kwargs={"attention_kwargs": _build_attention_kwargs(self.config)},
        )
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = xFuserWanImageToVideoPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        pipe_kwargs = dict(
            image=input_args["image"],
            height=input_args["height"],
            width=input_args["width"],
            prompt=input_args["prompt"],
            negative_prompt=input_args["negative_prompt"],
            num_inference_steps=input_args["num_inference_steps"],
            num_frames=input_args["num_frames"],
            guidance_scale=input_args["guidance_scale"],
            guidance_scale_2=input_args["guidance_scale_2"],
            generator=self._make_generator(input_args["seed"]),
            output_type="pt",
        )
        if self.config.use_spd:
            with self._install_spd_hooks(pipe_kwargs) as spd_kwargs:
                output = self.pipe(**spd_kwargs)
        else:
            output = self.pipe(**pipe_kwargs)
        return DiffusionOutput(videos=video_frames_to_numpy(output.frames), pipe_args=input_args)

    def _preprocess_args_images(self, input_args: dict) -> dict:
        input_args = super()._preprocess_args_images(input_args)
        image = input_args["input_images"][0]
        width, height = input_args["width"], input_args["height"]
        if input_args.get("resize_input_images", False):
            image = resize_and_crop_image(
                image,
                target_height=height,
                target_width=width,
                mod_value=self.settings.mod_value,
            )
        else:
            image = resize_image_to_max_area(image, height, width, self.settings.mod_value)
        input_args["height"] = image.height
        input_args["width"] = image.width
        input_args["image"] = image
        return input_args

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments"""
        super()._validate_args(input_args)
        images = input_args.get("input_images", [])
        if len(images) != 1:
            raise ValueError("Exactly one input image is required for Wan I2V model.")


def _wan_i2v_spd_grid(pipe, arguments):
    if pipe.config.expand_timesteps:
        raise ValueError("Wan2.2 I2V SPD requires the dual-expert pipeline without expanded timesteps")
    patches = pipe.transformer.config.patch_size[1:]
    sizes = arguments["height"], arguments["width"]
    cells = tuple(size // (pipe.vae_scale_factor_spatial * patch) * patch for size, patch in zip(sizes, patches))
    check_full_size_noise("Wan2.2 I2V", arguments["latents"], cells, 5)
    return cells


def _wan_i2v_spd_hooks(pipe, arguments, request, current_grid):
    return channel_condition_hooks(pipe, request, current_grid, "hidden_states", pipe.vae_scale_factor_temporal)


@register_model("Wan-AI/Wan2.2-I2V-A14B-Diffusers")
@register_model("Wan2.2-I2V")
class xFuserWan22I2VModel(xFuserWan21I2VModel):
    load_support = LoadSupport(
        meta_transformers=("transformer", "transformer_2"),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )

    # WAN has no in-tree FBCache adapter (that path is FLUX.2-specific). FBCache is a
    # special case of DBCache (first-block cache), so expose "fbcache" as DBCache with
    # Fn_compute_blocks=1; base_model routes it through the cache-dit (dbcache) engine.
    capabilities = replace(xFuserWan21I2VModel.capabilities, use_fp8_comms=True, supports_spd=True)
    spd_integration = dict(solver="flow_unipc", full_grid=_wan_i2v_spd_grid, hooks=_wan_i2v_spd_hooks)

    @staticmethod
    def spd_transition_step(pipe) -> int:
        ratio = pipe.config.boundary_ratio
        if ratio is None or pipe.transformer_2 is None:
            raise ValueError("Wan2.2 I2V SPD requires both experts and a checkpoint boundary ratio")
        boundary = ratio * pipe.scheduler.config.num_train_timesteps
        timesteps = pipe.scheduler.timesteps.tolist()
        first_low = next((i for i, value in enumerate(timesteps) if value < boundary), len(timesteps))
        if not 2 <= first_low < len(timesteps):
            raise ValueError("Wan2.2 I2V SPD needs at least two high-noise steps and one low-noise step")
        return first_low - 1

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.use_spd and len(config.spd_scales) > 2:
            raise ValueError("Wan2.2 I2V SPD supports one reduced stage followed by full size")

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
        self.settings.output_name = "wan2.2_i2v"
        self.settings.fsdp_strategy["transformer_2"] = {
            "wrap_attrs": ["blocks"],
            "dtype": torch.bfloat16,
        }
        self.settings.fp8_gemm_module_list = ["transformer.blocks", "transformer_2.blocks"]
        self.settings.fp8_text_encoder_module_list = ["text_encoder.encoder.block"]
        self.settings.fp8_precision_overrides = None
        self.settings.transformer_attr_names = ["transformer", "transformer_2"]
        # Dual-transformer: t1=high-noise denoiser, t2=low-noise refiner (shorter warmup).
        self.settings.step_cache_config = {
            "dbcache": DBCacheSettings(
                adapter=[
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer"
                    ),
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer_2"
                    ),
                ],
                preset=[
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=4
                    ),
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=2
                    ),
                ],
            ),
            # "True" FBCache: plain first-block residual cache (Fn_compute_blocks=1) on
            # both experts, with the TaylorSeer calibrator and SCM policy disabled so it
            # matches FLUX.2-style FBCache rather than full DBCache.
            "fbcache": DBCacheSettings(
                adapter=[
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer"
                    ),
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer_2"
                    ),
                ],
                preset=[
                    DBCachePreset(
                        Fn_compute_blocks=1,
                        residual_diff_threshold=0.12,
                        scm_policy=None,
                        enable_taylorseer=False,
                        max_warmup_steps=4,
                    ),
                    DBCachePreset(
                        Fn_compute_blocks=1,
                        residual_diff_threshold=0.12,
                        scm_policy=None,
                        enable_taylorseer=False,
                        max_warmup_steps=2,
                    ),
                ],
            ),
        }

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        attn_kwargs = {"attention_kwargs": _build_attention_kwargs(self.config)}
        transformer = self.loader.load_transformer(xFuserWanTransformer3DWrapper, init_kwargs=attn_kwargs)
        transformer_2 = self.loader.load_transformer(
            xFuserWanTransformer3DWrapper, subfolder="transformer_2", init_kwargs=attn_kwargs
        )
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = xFuserWanImageToVideoPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            transformer_2=transformer_2,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _get_compiled_pipe_components(self):
        return ["transformer", "transformer_2"]

    def _get_compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        return _steps_reaching_low_noise_expert(self.pipe, input_args["num_inference_steps"])


@register_model("Wan2.2-Distilled-I2V")
class xFuserWan22DistilledI2VModel(xFuserWan22I2VModel):
    """Wan2.2 I2V with LightX2V 4-step distilled weights.

    Loads the base diffusers architecture from Wan-AI/Wan2.2-I2V-A14B-Diffusers and
    replaces the transformer weights from LightX2V BF16 distilled checkpoints.

    Required extra args (passed via xFuserArgs or runner config):
        distilled_transformer_path:   path to high-noise .safetensors (transformer)
        distilled_transformer_2_path: path to low-noise .safetensors (transformer_2)
    """

    # LightX2V boundary_step_index=2 (step-index comparison) maps to a timestep threshold
    # between shifted t[1]≈937 and t[2]≈833. 0.9 → threshold 900 correctly splits 2+2.
    _BOUNDARY_RATIO = 0.9
    _BASE_MODEL = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    # Refuse native calibration for the distilled schedule.
    spd_integration = None

    # Mapped LightX2V checkpoints support local blockwise loading, not collectives.
    load_support = LoadSupport(
        meta_transformers=("transformer", "transformer_2"),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.LOCAL_BLOCKWISE,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        use_cfg_parallel=False,
        use_fp4_gemms=True,
        use_fp6_gemms=True,
        use_hybrid_attn_schedule=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        cross_attention_backend=True,
        supports_sparge_attention_backends=True,
        supports_sol_attention_backends=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_distilled_weights=True,
        supports_step_caching=True,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_frames=81,
        num_inference_steps=4,
        guidance_scale=1.0,
        guidance_scale_2=None,
        flow_shift=5,
        num_hybrid_attn_high_precision_steps=1,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = self._BASE_MODEL
        self.settings.output_name = "wan2.2_distilled_i2v"
        self.settings.step_cache_config = {
            "dbcache": DBCacheSettings(
                adapter=[
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=False, transformer_attr="transformer"
                    ),
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=False, transformer_attr="transformer_2"
                    ),
                ],
                preset=[
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=4
                    ),
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=2
                    ),
                ],
            ),
        }

    def _build_distilled_transformer(self, component_name: str, path: str):
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        adapter, _ = self.loader.transformer_quantization_adapter(component_name)
        init_kwargs = {"attention_kwargs": _build_attention_kwargs(self.config)}
        if adapter is None:
            transformer = xFuserWanTransformer3DWrapper.from_pretrained(
                pretrained_model_name_or_path=self._BASE_MODEL,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                **self.loader.checkpoint_request(component_name).from_pretrained_kwargs(),
                **init_kwargs,
            )
            _load_distilled_weights(transformer, path)
            return transformer

        weight_source = resolve_mapped_checkpoint(
            path,
            live_key=_remap_lightx2v_to_diffusers,
        )
        return self.loader.load_transformer(
            xFuserWanTransformer3DWrapper,
            subfolder=component_name,
            init_kwargs=init_kwargs,
            stream_quant=False,
            weight_source=weight_source,
        )

    def _load_model(self) -> DiffusionPipeline:
        transformer = self._build_distilled_transformer(
            "transformer",
            self.config.distilled_transformer_path,
        )
        transformer_2 = self._build_distilled_transformer(
            "transformer_2",
            self.config.distilled_transformer_2_path,
        )
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = xFuserWanImageToVideoPipeline.from_pretrained(
            pretrained_model_name_or_path=self._BASE_MODEL,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            transformer_2=transformer_2,
            boundary_ratio=self._BOUNDARY_RATIO,
            quantization_config=te_quant,
            **te_kwargs,
        )
        pipe.scheduler = _DistilledWanScheduler.from_config(pipe.scheduler.config)
        return pipe

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if not self.config.distilled_transformer_path:
            raise ValueError(
                "--distilled_transformer_path is required for Wan2.2-Distilled-I2V "
                "(path to high-noise safetensors file)."
            )
        if not self.config.distilled_transformer_2_path:
            raise ValueError(
                "--distilled_transformer_2_path is required for Wan2.2-Distilled-I2V "
                "(path to low-noise safetensors file)."
            )
        steps = input_args.get("num_inference_steps")
        if steps != 4:
            raise ValueError(
                f"Wan2.2-Distilled-I2V uses a fixed 4-step schedule; num_inference_steps must be 4, got {steps}."
            )
        guidance_scale = input_args.get("guidance_scale")
        if guidance_scale != 1.0:
            log("Using guidance_scale=1.0. Other guidance-scale values are unsupported for this model.")

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        # Guidance is baked into the distilled weights. guidance_scale=1.0 keeps
        # do_classifier_free_guidance=False, so negative_prompt has no effect.
        output = self.pipe(
            image=input_args["image"],
            height=input_args["height"],
            width=input_args["width"],
            prompt=input_args["prompt"],
            num_inference_steps=input_args["num_inference_steps"],
            num_frames=input_args["num_frames"],
            guidance_scale=1.0,
            guidance_scale_2=None,
            generator=self._make_generator(input_args["seed"]),
        )
        return DiffusionOutput(videos=output.frames, pipe_args=input_args)


@register_model("Wan-AI/Wan2.1-T2V-14B-Diffusers")
@register_model("Wan2.1-T2V")
class xFuserWan21T2VModel(xFuserWanModel):
    min_diffusers_version = "0.35.2"

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        do_cfg = input_args["guidance_scale"] > 1.0
        if do_cfg and not self.config.use_cfg_parallel:
            return 2
        return 1

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_inference_steps=40,
        num_frames=81,
        negative_prompt="bright colors, overexposed, static, blurred details, subtitles, style, artwork, painting, picture, still, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, still picture, cluttered background, three legs, many people in the background, walking backwards",
        guidance_scale=3.5,
        guidance_scale_2=None,
        flow_shift=12,
        num_hybrid_attn_high_precision_steps=5,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        attn2d_row_degree=True,
        attn2d_col_degree=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        use_fp4_gemms=True,
        use_fp6_gemms=True,
        use_a6w4_gemms=True,
        use_hybrid_attn_schedule=True,
        use_parallel_vae=True,
        cross_attention_backend=True,
        supports_sparge_attention_backends=True,
        supports_sol_attention_backends=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_step_caching=True,
    )
    settings = ModelSettings(
        mod_value=8,
        fps=16,
        model_output_type="video",
        model_name="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        tiny_vae="taew2_1",
        output_name="wan2.1_t2v",
        fp8_gemm_module_list=["transformer.blocks"],
        fp8_text_encoder_module_list=["text_encoder.encoder.block"],
        fp4_gemm_module_list=["transformer.blocks"],
        fp8_precision_overrides=(
            "0.",
            "1.",
            "2.",
            "3.",
            "4.",
            "5.",
            "6.",
            "7.",
            "8.",
            "9.",
            "30.",
            "31.",
            "32.",
            "33.",
            "34.",
            "35.",
            "36.",
            "37.",
            "38.",
            "39.",
        ),
        fsdp_strategy=COMMON_FSDP_STRATEGY,
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("blocks", "Pattern_2"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        },
    )

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        self.pipe.scheduler.config.flow_shift = input_args["flow_shift"]

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import WanPipeline
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        transformer = self.loader.load_transformer(
            xFuserWanTransformer3DWrapper,
            init_kwargs={"attention_kwargs": _build_attention_kwargs(self.config)},
        )
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = WanPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        output = self.pipe(
            height=input_args["height"],
            width=input_args["width"],
            prompt=input_args["prompt"],
            negative_prompt=input_args["negative_prompt"],
            num_inference_steps=input_args["num_inference_steps"],
            num_frames=input_args["num_frames"],
            guidance_scale=input_args["guidance_scale"],
            guidance_scale_2=input_args["guidance_scale_2"],
            generator=self._make_generator(input_args["seed"]),
        )
        return DiffusionOutput(videos=output.frames, pipe_args=input_args)


@register_model("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
@register_model("Wan2.1-T2V-1.3B")
class xFuserWan21T2V1_3BModel(xFuserWan21T2VModel):
    """Wan2.1 text-to-video, 1.3B checkpoint.

    Same diffusers WanTransformer3DModel as the 14B checkpoint, but with 12
    attention heads and 30 blocks, trained for 480P.
    """

    attention_heads = 12

    # Model card settings: 480x832, 81 frames, guidance 5.0, and the checkpoint
    # scheduler's flow_shift of 3.0, which the Wan authors recommend for 480P.
    default_input_values = replace(
        xFuserWan21T2VModel.default_input_values,
        height=480,
        width=832,
        num_inference_steps=50,
        guidance_scale=5.0,
        flow_shift=3.0,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        self.settings.output_name = "wan2.1_t2v_1.3b"
        # The 14B list keeps its first and last ten blocks in FP8 under --use_fp4_gemms
        # and names blocks 30-39, which do not exist here. Apply the same rule to the
        # 30 blocks of this checkpoint.
        self.settings.fp8_precision_overrides = tuple(f"{i}." for i in (*range(10), *range(20, 30)))


@register_model("Wan-AI/Wan2.2-T2V-A14B-Diffusers")
@register_model("Wan2.2-T2V")
class xFuserWan22T2VModel(xFuserWan21T2VModel):
    load_support = LoadSupport(
        meta_transformers=("transformer", "transformer_2"),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )

    # See xFuserWan22I2VModel: "fbcache" == DBCache first-block (Fn_compute_blocks=1).
    capabilities = replace(
        xFuserWan21T2VModel.capabilities,
        use_aiter_int8_gemms=True,
        use_fp8_comms=True,
        use_hybrid_gemm_schedule=True,
        supports_attention_a2a=True,
        supports_attention_a2a_output=True,
        pre_attention_monokernel=True,
        post_attention_monokernel=True,
        text_kv_cache=True,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
        self.settings.output_name = "wan2.2_t2v"
        self.settings.fsdp_strategy["transformer_2"] = {
            "wrap_attrs": ["blocks"],
            "dtype": torch.bfloat16,
        }
        self.settings.fp8_gemm_module_list = ["transformer.blocks", "transformer_2.blocks"]
        self.settings.int8_gemm_module_list = ["transformer.blocks", "transformer_2.blocks"]
        self.settings.fp8_text_encoder_module_list = ["text_encoder.encoder.block"]
        self.settings.fp8_precision_overrides = None
        self.settings.transformer_attr_names = ["transformer", "transformer_2"]
        self.settings.step_cache_config = {
            "dbcache": DBCacheSettings(
                adapter=[
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer"
                    ),
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer_2"
                    ),
                ],
                preset=[
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=4
                    ),
                    DBCachePreset(
                        Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra", max_warmup_steps=2
                    ),
                ],
            ),
            # "True" FBCache: plain first-block residual cache (Fn_compute_blocks=1) on
            # both experts, with the TaylorSeer calibrator and SCM policy disabled so it
            # matches FLUX.2-style FBCache rather than full DBCache.
            "fbcache": DBCacheSettings(
                adapter=[
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer"
                    ),
                    CacheDitAdapterConfig(
                        blocks=(("blocks", "Pattern_2"),), enable_separate_cfg=True, transformer_attr="transformer_2"
                    ),
                ],
                preset=[
                    DBCachePreset(
                        Fn_compute_blocks=1,
                        residual_diff_threshold=0.12,
                        scm_policy=None,
                        enable_taylorseer=False,
                        max_warmup_steps=4,
                    ),
                    DBCachePreset(
                        Fn_compute_blocks=1,
                        residual_diff_threshold=0.12,
                        scm_policy=None,
                        enable_taylorseer=False,
                        max_warmup_steps=2,
                    ),
                ],
            ),
        }

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import WanPipeline
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        attn_kwargs = {"attention_kwargs": _build_attention_kwargs(self.config)}
        transformer = self.loader.load_transformer(xFuserWanTransformer3DWrapper, init_kwargs=attn_kwargs)
        transformer_2 = self.loader.load_transformer(
            xFuserWanTransformer3DWrapper, subfolder="transformer_2", init_kwargs=attn_kwargs
        )
        if getattr(self.config, "post_attention_monokernel", False):
            for expert in (transformer, transformer_2):
                expert.use_post_attention_monokernel(text_kv_cache=self.config.text_kv_cache)
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = WanPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            transformer_2=transformer_2,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        if self.config.pre_attention_monokernel:
            from xfuser.model_executor.models.transformers.transformer_wan import require_monokernel_qkv

            for name in self.settings.transformer_attr_names:
                require_monokernel_qkv(getattr(self.pipe, name), name)
        if getattr(self.config, "post_attention_monokernel", False):
            for name in self.settings.transformer_attr_names:
                getattr(self.pipe, name).keep_fp32_norm_weights()

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        try:
            return super()._run_pipe(input_args)
        finally:
            if getattr(self.config, "text_kv_cache", False):
                from xfuser.model_executor.layers import cross_kv_cache

                cross_kv_cache.clear()  # a generation's text K/V does not outlive it, even when it raises

    def _get_compiled_pipe_components(self):
        return ["transformer", "transformer_2"]

    def _get_compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        return _steps_reaching_low_noise_expert(self.pipe, input_args["num_inference_steps"])

    def _prefer_blockwise_compile(self) -> bool:
        # The post-attention stack compiles block by block: torch 2.14's Inductor makes the whole
        # transformer about 0.8 s per video slower with aiter_fp8 attention. The text K/V cache
        # also needs it, as it keys on the text states each transformer's own forward, left
        # eager, keeps per prompt.
        return getattr(self.config, "post_attention_monokernel", False) or super()._prefer_blockwise_compile()


@register_model("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
@register_model("Wan2.2-TI2V")
class xFuserWan22TI2VModel(xFuserWan21T2VModel):
    attention_heads = 24

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        attn2d_row_degree=True,
        attn2d_col_degree=True,
        fully_shard_degree=True,
        use_cfg_parallel=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        use_fp4_gemms=True,
        use_fp8_comms=True,
        use_fp6_gemms=True,
        use_a6w4_gemms=True,
        use_hybrid_attn_schedule=True,
        use_hybrid_gemm_schedule=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        cross_attention_backend=True,
        supports_sparge_attention_backends=True,
        supports_sol_attention_backends=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_step_caching=True,
    )

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.use_cfg_parallel and config.task != "i2v":
            raise ValueError("Wan2.2-TI2V supports CFG parallelism only for the i2v task.")

    default_input_values = DefaultInputValues(
        height=736,
        width=1280,
        num_inference_steps=50,
        num_frames=121,
        negative_prompt="bright colors, overexposed, static, blurred details, subtitles, style, artwork, painting, picture, still, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, still picture, cluttered background, three legs, many people in the background, walking backwards",
        guidance_scale=5.0,
        guidance_scale_2=None,
        flow_shift=5,
        num_hybrid_attn_high_precision_steps=5,
        num_hybrid_gemm_high_precision_steps=5,
    )
    settings = ModelSettings(
        mod_value=32,
        fps=24,
        model_output_type="video",
        model_name="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        tiny_vae="taew2_2",
        output_name="wan2.2_ti2v",
        fp8_gemm_module_list=["transformer.blocks"],
        fp8_text_encoder_module_list=["text_encoder.encoder.block"],
        fp4_gemm_module_list=["transformer.blocks"],
        fp8_precision_overrides=("0.", "1.", "28.", "29."),
        fp8_precision_override_suffixes=(".net.0.proj", ".net.2"),
        fsdp_strategy=COMMON_FSDP_STRATEGY,
        valid_tasks=["i2v", "t2v"],
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("blocks", "Pattern_2"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=3, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
            # "True" FBCache: plain first-block residual cache (Fn_compute_blocks=1) with
            # the TaylorSeer calibrator and SCM policy disabled so it matches FLUX.2-style
            # FBCache rather than full DBCache.
            "fbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("blocks", "Pattern_2"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(
                    Fn_compute_blocks=1, residual_diff_threshold=0.12, scm_policy=None, enable_taylorseer=False
                ),
            ),
        },
    )

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.models.transformers.transformer_wan import (
            xFuserWanTransformer3DWrapper,
        )

        transformer = self.loader.load_transformer(
            xFuserWanTransformer3DWrapper,
            init_kwargs={"attention_kwargs": _build_attention_kwargs(self.config)},
        )
        from diffusers import WanPipeline

        pipe_class = xFuserWanImageToVideoPipeline if self.config.task == "i2v" else WanPipeline
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = pipe_class.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        kwargs = {
            "height": input_args["height"],
            "width": input_args["width"],
            "prompt": input_args["prompt"],
            "negative_prompt": input_args["negative_prompt"],
            "num_inference_steps": input_args["num_inference_steps"],
            "num_frames": input_args["num_frames"],
            "guidance_scale": input_args["guidance_scale"],
            "guidance_scale_2": input_args["guidance_scale_2"],
            "generator": self._make_generator(input_args["seed"]),
        }
        if self.config.task == "i2v":
            kwargs["image"] = input_args["image"]
        output = self.pipe(**kwargs)
        return DiffusionOutput(videos=output.frames, pipe_args=input_args)

    def _get_compile_warmup_steps(self, input_args: dict) -> Optional[int]:
        return None  # full warmup cycle

    def _preprocess_args_images(self, input_args: dict) -> dict:
        input_args = super()._preprocess_args_images(input_args)
        if self.config.task != "i2v":
            return input_args

        image = input_args["input_images"][0]
        width, height = input_args["width"], input_args["height"]
        if input_args.get("resize_input_images", False):
            image = resize_and_crop_image(
                image,
                target_height=height,
                target_width=width,
                mod_value=self.settings.mod_value,
            )
        else:
            image = resize_image_to_max_area(image, height, width, self.settings.mod_value)
        input_args["height"] = image.height
        input_args["width"] = image.width
        input_args["image"] = image
        return input_args

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments"""
        super()._validate_args(input_args)
        images = input_args.get("input_images", [])
        if self.config.task == "i2v":
            if len(images) != 1:
                raise ValueError("Exactly one input image is required for Wan TI2V model when using i2v task.")
        else:
            if len(images) != 0:
                raise ValueError("No input images should be provided for Wan TI2V model when using t2v task.")


@register_model("Wan-AI/Wan2.1-VACE-14B-diffusers")
@register_model("Wan-AI/Wan2.1-VACE-1.3B-diffusers")
@register_model("Wan2.1-VACE-14B")
@register_model("Wan2.1-VACE-1.3B")
class xFuserWan21VACEModel(xFuserWanModel):
    min_diffusers_version = "0.35.2"

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        cross_attention_backend=True,
        enable_tiling=True,
        enable_slicing=True,
        fully_shard_degree=True,
        supports_step_caching=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
    )

    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_inference_steps=30,
        num_frames=81,
        negative_prompt="bright colors, overexposed, static, blurred details, subtitles, style, artwork, painting, picture, still, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, still picture, cluttered background, three legs, many people in the background, walking backwards",
        guidance_scale=5.0,
    )

    settings = ModelSettings(
        fps=16,
        model_output_type="video",
        fp8_gemm_module_list=["transformer.blocks", "transformer.vace_blocks"],
        tiny_vae="taew2_1",
        fp8_text_encoder_module_list=["text_encoder.encoder.block"],
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["blocks", "vace_blocks"],
                "dtype": torch.bfloat16,
            },
            "text_encoder": {
                "wrap_attrs": ["encoder.block"],
            },
        },
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        if "14B" in config.model:
            self.settings.model_name = "Wan-AI/Wan2.1-VACE-14B-diffusers"
            self.settings.output_name = "wan.2.1_vace_14b"
        else:
            self.settings.model_name = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
            self.settings.output_name = "wan.2.1_vace_1.3b"
            self.attention_heads = 12
        # Only cache `blocks`; vace_blocks have a different forward pattern not supported by cache-dit.
        self.settings.step_cache_config = {
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("blocks", "Pattern_2"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        }

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import WanVACEPipeline
        from xfuser.model_executor.models.transformers.transformer_wan_vace import (
            xFuserWanVACETransformer3DWrapper,
        )

        transformer = self.loader.load_transformer(xFuserWanVACETransformer3DWrapper)
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = WanVACEPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            transformer=transformer,
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        # The checkpoints' scheduler carries the 480p shift, 3.0; Wan samples 720p with 5.0.
        flow_shift = input_args.get("flow_shift")
        if flow_shift is None and input_args["height"] * input_args["width"] >= 720 * 1280:
            flow_shift = 5.0
        if flow_shift is not None:
            self.pipe.scheduler.config.flow_shift = flow_shift

    def _prepare_video_and_mask(
        self, first_img: Image, last_img: Image, height: int, width: int, num_frames: int
    ) -> tuple[List[Image.Image], List[Image.Image]]:
        """Prepare video and mask for Wan VACE model"""
        first_img = first_img.resize((width, height))
        last_img = last_img.resize((width, height))
        frames = []
        frames.append(first_img)
        # Ideally, this should be 127.5 to match original code, but they perform computation on numpy arrays
        # whereas we are passing PIL images. If you choose to pass numpy arrays, you can set it to 127.5 to
        # match the original code.
        frames.extend([Image.new("RGB", (width, height), (128, 128, 128))] * (num_frames - 2))
        frames.append(last_img)
        mask_black = Image.new("L", (width, height), 0)
        mask_white = Image.new("L", (width, height), 255)
        mask = [mask_black, *[mask_white] * (num_frames - 2), mask_black]
        return frames, mask

    def _preprocess_args_images(self, input_args: dict) -> dict:
        """Preprocess image inputs if necessary"""
        self._validate_args(input_args)
        images = [load_image(path) for path in input_args.get("input_images", [])]
        video, mask = self._prepare_video_and_mask(
            images[0], images[1], input_args["height"], input_args["width"], input_args["num_frames"]
        )
        input_args["video"] = video
        input_args["mask"] = mask
        return input_args

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        # --prompt arrives as a list; WanVACEPipeline only accepts a single string.
        if isinstance(args.get("prompt"), list) and len(args["prompt"]) == 1:
            args["prompt"] = args["prompt"][0]
        return args

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        output = self.pipe(
            height=input_args["height"],
            width=input_args["width"],
            prompt=input_args["prompt"],
            negative_prompt=input_args["negative_prompt"],
            num_inference_steps=input_args["num_inference_steps"],
            num_frames=input_args["num_frames"],
            guidance_scale=input_args["guidance_scale"],
            generator=self._make_generator(input_args["seed"]),
            video=input_args["video"],
            mask=input_args["mask"],
        )
        return DiffusionOutput(videos=output.frames, pipe_args=input_args)

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments"""
        super()._validate_args(input_args)
        prompt = input_args["prompt"]
        if isinstance(prompt, list) and len(prompt) != 1:
            raise ValueError("Wan VACE supports one prompt per run; diffusers' WanVACEPipeline cannot batch prompts.")
        images = input_args.get("input_images", [])
        if len(images) != 2:
            raise ValueError("Exactly two input images are required for Wan VACE model (first frame and last frame).")
