from dataclasses import replace

import diffusers
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from xfuser.model_executor.cache import (
    DBCachePreset,
    CacheDitAdapterConfig,
    DBCacheSettings,
)
from xfuser.model_executor.models.runner_models.base_model import (
    register_model,
    xFuserModel,
    ModelCapabilities,
    ModelFeatures,
    DefaultInputValues,
    DiffusionOutput,
    ModelSettings,
    prefer_mha_v4,
)
from xfuser import xFuserArgs
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import get_runtime_state, get_ulysses_parallel_world_size
from xfuser.core.utils.runner_utils import log
from xfuser.envs import PACKAGES_CHECKER
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    STANDARD_LOAD_ROUTES,
)


_QWEN_IMAGE_NUM_LAYERS = 60


def _configure_qwen_pipefusion_stages(config: xFuserArgs) -> None:
    """Choose a balanced default while accepting any valid 60-block split."""
    pp_degree = config.pipefusion_parallel_degree
    if pp_degree <= 1:
        return
    if getattr(config, "ulysses_degree", 1) > 1 or getattr(config, "ring_degree", 1) > 1:
        raise ValueError(
            "Qwen Image PipeFusion does not yet compose with sequence parallelism; use pure PP or CFG-parallel x PP."
        )
    if pp_degree > _QWEN_IMAGE_NUM_LAYERS:
        raise ValueError(
            f"Qwen Image PipeFusion cannot split {_QWEN_IMAGE_NUM_LAYERS} transformer blocks across {pp_degree} stages."
        )

    if config.attn_layer_num_for_pp is None:
        blocks_per_stage, remainder = divmod(_QWEN_IMAGE_NUM_LAYERS, pp_degree)
        config.attn_layer_num_for_pp = [blocks_per_stage + (stage < remainder) for stage in range(pp_degree)]
    elif sum(config.attn_layer_num_for_pp) != _QWEN_IMAGE_NUM_LAYERS:
        raise ValueError(
            f"Qwen Image --attn_layer_num_for_pp must assign all {_QWEN_IMAGE_NUM_LAYERS} transformer blocks."
        )


def _load_qwen_pipefusion_pipeline(model, pipeline_cls):
    from diffusers.models.transformers.transformer_qwenimage import (
        QwenImageTransformer2DModel,
    )

    model.engine_config.runtime_config.dtype = torch.bfloat16
    transformer, pipeline_kwargs = model.loader.plan_pipefusion_components(
        QwenImageTransformer2DModel,
        torch_dtype=torch.bfloat16,
    )
    pipe = pipeline_cls.from_pretrained(
        pretrained_model_name_or_path=model.settings.model_name,
        torch_dtype=torch.bfloat16,
        engine_config=model.engine_config,
        **pipeline_kwargs,
        **model._tiny_vae_kwargs(dtype=torch.bfloat16),
    )
    if transformer is not None:
        model.loader.mark_pipeline_stage_blockwise(pipe.transformer, transformer)
    return pipe


def _fuses_qkv_under_sdma(config: xFuserArgs) -> bool:
    """Whether Qwen-Image's attention layers compute Q, K and V of each stream with one GEMM.

    Only under the SDMA all-to-all, where the fused GEMM measured faster; under the default
    all-to-all it measured no gain for Qwen-Image and a loss for Qwen-Image-Edit. A PipeFusion
    stage runs diffusers' own transformer, and RDNA4 is not measured.
    """
    return config.ulysses_a2a == "sdma" and config.pipefusion_parallel_degree <= 1 and not PACKAGES_CHECKER._on_rdna4()


class _SingleFrameVAEMixin:
    """The VAE both Qwen-Image runners share: a video VAE that only ever sees one frame here.

    Its decoder's causal 3D convolutions then run as 2D ones (`fold_single_frame_causal_convs`):
    decoding a 2048x2048 image on an MI350X goes from 265 ms to 163 ms. Most of the rest is the
    mid-block attention, one head of 384 dimensions, which the VAE manager zero-pads to 512 where
    that is the faster kernel (`pad_attention_heads`): 125 ms.
    """

    def _enable_options(self) -> None:
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d

        self._vae_manager.fold_single_frame_convs(self._decoding_vaes(), (QwenImageCausalConv3d,))
        super()._enable_options()

    def _compiles_vae_decoder(self) -> bool:
        """Compile the VAE decoder alongside the transformer."""
        return True

    def _vae_decoder_compile_options(self) -> dict:
        return {"nhwc_convs": True}


@register_model("Qwen/Qwen-Image-Edit-2511")
@register_model("Qwen/Qwen-Image-Edit-2509")
@register_model("Qwen/Qwen-Image-Edit")
@register_model("Qwen-Image-Edit-2511")
@register_model("Qwen-Image-Edit-2509")
@register_model("Qwen-Image-Edit")
class xFuserQwenImageEditModel(_SingleFrameVAEMixin, xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 24
    SHORT_CUDAGRAPH_CAPTURE = True

    min_diffusers_version = "0.37.0"

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        pipefusion_parallel_degree=True,
        use_cfg_parallel=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
        use_fp8_comms=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_step_caching=True,
    )
    default_input_values = DefaultInputValues(
        num_inference_steps=50,
        guidance_scale=4.0,
        negative_prompt=" ",
    )
    settings = ModelSettings(
        model_name="Qwen/Qwen-Image-Edit",
        output_name="qwen_image_edit",
        tiny_vae="taew2_1",
        model_output_type="image",
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks"],
            },
            "text_encoder": {
                "wrap_attrs": ["model.language_model.layers"],
            },
        },
        fp8_gemm_module_list=["transformer.transformer_blocks"],
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("transformer_blocks", "Pattern_1"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=6, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        },
        fp8_text_encoder_module_list=["text_encoder.model.language_model.layers"],
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        prefer_mha_v4(self.settings, "auto")
        # 2509 and 2511 are Edit Plus checkpoints: diffusers loads them with
        # QwenImageEditPlusPipeline, which conditions on a list of images.
        self._is_edit_plus = False
        if "2511" in config.model:
            self.settings.model_name = "Qwen/Qwen-Image-Edit-2511"
            self.settings.output_name = "qwen_image_edit_2511"
            self._is_edit_plus = True
        elif "2509" in config.model:
            self.settings.model_name = "Qwen/Qwen-Image-Edit-2509"
            self.settings.output_name = "qwen_image_edit_2509"
            self._is_edit_plus = True
        if config.pipefusion_parallel_degree > 1:
            if self._is_edit_plus:
                raise ValueError("Qwen Image Edit Plus 2509/2511 does not support PipeFusion.")
            _configure_qwen_pipefusion_stages(config)

    def _get_compile_mode(self) -> str:
        # CUDA graphs are incompatible with cross-step caching and re-capture pathologically on RDNA4.
        if self.config.cache_method or PACKAGES_CHECKER._on_rdna4():
            return "default"
        return "reduce-overhead"

    def _fuses_projections(self) -> bool:
        return _fuses_qkv_under_sdma(self.config)

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.pipelines.pipeline_qwen_image_edit import (
            xFuserQwenImageEditPipeline,
            xFuserQwenImageEditPlusPipeline,
        )

        if self.config.pipefusion_parallel_degree > 1:
            from xfuser.model_executor.pipelines.pipeline_qwen_image_edit import (
                xFuserQwenImageEditPipeFusionPipeline,
            )

            return _load_qwen_pipefusion_pipeline(self, xFuserQwenImageEditPipeFusionPipeline)

        from xfuser.model_executor.models.transformers.transformer_qwen import (
            xFuserQwenImageTransformerWrapper,
        )

        transformer = self.loader.load_transformer(xFuserQwenImageTransformerWrapper)
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipeline_cls = xFuserQwenImageEditPlusPipeline if self._is_edit_plus else xFuserQwenImageEditPipeline
        if pipeline_cls is None:
            raise ImportError(f"{self.settings.model_name} needs a diffusers release with QwenImageEditPlusPipeline.")
        pipe = pipeline_cls.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        self.pipe.batched_true_cfg = self._batches_true_cfg()
        if self.pipe.batched_true_cfg:
            log("Qwen-Image-Edit: true CFG runs its two branches as one batch.")

    def _batches_true_cfg(self) -> bool:
        """Whether both true-CFG branches can run as one batch with each row exact.

        The batch pads the shorter prompt and keeps every row off its padding with per-row key
        packing, which the AITER FAv3 kernel and BF16 MHA v4 serve. MHA v4 does not split
        calls carrying per-row key lengths, so an explicit split count keeps the two calls.
        """
        config = self.config
        state = get_runtime_state()
        if (
            config.cache_method
            or (config.ring_degree or 1) > 1
            or config.pipefusion_parallel_degree > 1
            or config.use_fp8_comms
            or state.has_attention_schedule()
        ):
            return False
        backend = state.attention_backend
        if backend == AttentionBackendType.AITER:
            return True
        if backend == AttentionBackendType.AITER_BF16:
            from xfuser.core.attention.backends.aiter_mha_v4.kernel import HAS_SEQLENS_K

            splits = state.runtime_config.mha_v4_kv_splits
            return HAS_SEQLENS_K and (splits == "auto" or splits == 1)
        return False

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        images = input_args["input_images"]
        kwargs = {
            "image": images if self._is_edit_plus else images[0],
            "prompt": input_args["prompt"],
            "negative_prompt": input_args["negative_prompt"],
            "num_inference_steps": input_args["num_inference_steps"],
            "true_cfg_scale": input_args["guidance_scale"],
            "generator": self._make_generator(input_args["seed"]),
        }
        if "height" in input_args:
            kwargs["height"] = input_args["height"]
        if "width" in input_args:
            kwargs["width"] = input_args["width"]

        output = self.pipe(**kwargs)
        return DiffusionOutput(images=output.images if output else [], pipe_args=input_args)

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments"""
        super()._validate_args(input_args)
        images = input_args.get("input_images", [])
        if self._is_edit_plus:
            if not images:
                raise ValueError(f"At least one input image is required for {self.settings.model_name}.")
        elif len(images) != 1:
            raise ValueError("Exactly one input image is required for Qwen Image Edit model.")


@register_model("Qwen/Qwen-Image-2512")
@register_model("Qwen/Qwen-Image")
@register_model("Qwen-Image-2512")
@register_model("Qwen-Image")
class xFuserQwenImageModel(_SingleFrameVAEMixin, xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 24
    SHORT_CUDAGRAPH_CAPTURE = True

    min_diffusers_version = "0.37.0"

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        pipefusion_parallel_degree=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        supports_step_caching=True,
        use_fp8_text_encoder=True,
        use_fp8_comms=True,
        use_parallel_vae=True,
        enable_tiling=True,
        enable_slicing=True,
    )
    features = ModelFeatures(shards_modulation=True)
    default_input_values = DefaultInputValues(
        height=928,
        width=1664,
        num_inference_steps=50,
        guidance_scale=0.0,
    )
    settings = ModelSettings(
        model_name="Qwen/Qwen-Image",
        tiny_vae="taew2_1",
        output_name="qwen_image",
        model_output_type="image",
        fp8_gemm_module_list=["transformer.transformer_blocks"],
        fp8_text_encoder_module_list=["text_encoder.model.language_model.layers"],
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks"],
            },
            "text_encoder": {
                "wrap_attrs": ["model.language_model.layers"],
            },
        },
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("transformer_blocks", "Pattern_1"),),
                    enable_separate_cfg=False,
                ),
                preset=DBCachePreset(Fn_compute_blocks=6, residual_diff_threshold=0.12, scm_policy="ultra"),
            )
        },
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        prefer_mha_v4(self.settings, "auto", gfx942=True)
        if "2512" in config.model:
            self.settings.model_name = "Qwen/Qwen-Image-2512"
            self.settings.output_name = "qwen_image_2512"
        _configure_qwen_pipefusion_stages(config)

    def _fuses_projections(self) -> bool:
        return _fuses_qkv_under_sdma(self.config)

    def _get_compile_mode(self) -> str:
        # CUDA graphs are incompatible with cross-step caching and re-capture pathologically on RDNA4.
        if self.config.cache_method or PACKAGES_CHECKER._on_rdna4():
            return "default"
        return "reduce-overhead"

    def _load_model(self) -> DiffusionPipeline:
        if self.config.pipefusion_parallel_degree > 1:
            from xfuser.model_executor.pipelines.pipeline_qwen_image import (
                xFuserQwenImagePipeFusionPipeline,
            )

            return _load_qwen_pipefusion_pipeline(self, xFuserQwenImagePipeFusionPipeline)

        from diffusers import QwenImagePipeline
        from xfuser.model_executor.models.transformers.transformer_qwen import (
            xFuserQwenImageTransformerWrapper,
        )

        transformer = self.loader.load_transformer(xFuserQwenImageTransformerWrapper)
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = QwenImagePipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            quantization_config=te_quant,
            **te_kwargs,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        kwargs = {
            "prompt": input_args["prompt"],
            "height": input_args["height"],
            "width": input_args["width"],
            "negative_prompt": input_args["negative_prompt"],
            "num_inference_steps": input_args["num_inference_steps"],
            "true_cfg_scale": input_args["guidance_scale"],
            "generator": self._make_generator(input_args["seed"]),
        }

        output = self.pipe(**kwargs)
        return DiffusionOutput(images=output.images if output else [], pipe_args=input_args)


@register_model("Qwen/Qwen-Image-2.1")
@register_model("Qwen-Image-2.1")
class xFuserQwenImage21Model(xFuserModel):
    """Qwen-Image 2.1 T2I / image-conditioned runner.

    Single-stream block-causal transformer with a prefix KV cache; needs diffusers >= 0.41.0.
    ``--input_images`` are condition images, and without ``--height``/``--width`` the output
    follows the last one's aspect ratio. No Ring: it would split the block-causal mask.
    """

    # From the registered checkpoint's transformer config.
    attention_heads = 32

    features = ModelFeatures(transposes_linears=True)

    min_diffusers_version = "0.41.0"
    attention_head_dims = frozenset({128})
    # Measured on the base checkpoint only; Turbo keeps the global default.
    default_mha_v4 = True

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        fully_shard_degree=True,
        use_fp8_gemms=True,
        enable_tiling=True,
        enable_slicing=True,
        use_parallel_vae=True,
    )
    # No height/width: _preprocess_args_images resolves them, from the condition image when given.
    default_input_values = DefaultInputValues(
        num_inference_steps=40,
        # true_cfg_scale; 2.1 is meant to be sampled without guidance (cfg off at 1.0).
        # No default negative_prompt: with CFG off it would be ignored, and passing it
        # only makes diffusers warn that it has no effect.
        guidance_scale=1.0,
    )
    settings = ModelSettings(
        model_name="Qwen/Qwen-Image-2.1",
        output_name="qwen_image_21",
        model_output_type="image",
        tiny_vae="taeqi2_1",
        fp8_gemm_module_list=["transformer.transformer_blocks"],
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks"],
            },
            "text_encoder": {
                "wrap_attrs": ["model.language_model.layers"],
            },
        },
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        if self.default_mha_v4:
            prefer_mha_v4(self.settings, "auto")

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        # group and sequential offload send the sharded impl back to DistVAE, which cannot shard this VAE
        leaf_offload = config.enable_group_cpu_offload or config.enable_sequential_cpu_offload
        sharded = getattr(config, "parallel_vae_impl", "distvae") == "sharded" and not leaf_offload
        if config.use_parallel_vae and not config.enable_tiling and not sharded:
            raise ValueError(
                "Qwen-Image-2.1 parallel VAE distributes whole decode tiles; add --enable_tiling, or use "
                "--parallel_vae_impl sharded (not with group or sequential CPU offload)."
            )

    def _decodes_vae_sharded_on_one_rank(self) -> bool:
        return True

    def _fuses_projections(self) -> bool:
        # RDNA4 is not measured.
        return not PACKAGES_CHECKER._on_rdna4()

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import QwenImage21Pipeline
        from xfuser.model_executor.models.transformers.transformer_qwenimage21 import (
            xFuserQwenImage21TransformerWrapper,
        )

        transformer = self.loader.load_transformer(xFuserQwenImage21TransformerWrapper)
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = QwenImage21Pipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            quantization_config=te_quant,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
            **te_kwargs,
        )
        return pipe

    @staticmethod
    def _qwen_image21_output_size(images, height, width, resolution=2048):
        """Return the output (height, width).

        An explicit height and width are used as given. Otherwise the output keeps the last
        condition image's aspect ratio at about ``resolution x resolution`` pixels, or is
        ``resolution x resolution`` when there are no condition images.

        ``calculate_dimensions`` needs diffusers 0.41.0.
        """
        if height is not None and width is not None:
            return height, width
        if height is not None or width is not None:
            raise ValueError("Qwen-Image-2.1 needs both --height and --width, or neither.")
        if images:
            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

            image_width, image_height = images[-1].size
            width, height, _ = calculate_dimensions(resolution * resolution, image_width / image_height)
            return height, width
        return resolution, resolution

    def _preprocess_args_images(self, input_args: dict) -> dict:
        input_args = super()._preprocess_args_images(input_args)
        explicit = input_args.get("height") is not None and input_args.get("width") is not None
        height, width = self._qwen_image21_output_size(
            input_args["input_images"], input_args.get("height"), input_args.get("width")
        )
        input_args["height"], input_args["width"] = height, width
        if not explicit:
            source = "last input image's aspect ratio" if input_args["input_images"] else "model default"
            log(f"Qwen-Image-2.1: output size {width}x{height} (from {source}).")
        return input_args

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        from xfuser.model_executor.models.transformers.transformer_qwenimage21 import (
            xFuserQwenImage21AttnProcessor,
        )

        blocks = self.pipe.transformer.transformer_blocks
        for block in blocks:
            block.attn.set_processor(xFuserQwenImage21AttnProcessor())
        log(f"Qwen-Image-2.1: decode attention uses {get_runtime_state().attention_backend.name}.")
        if usp_sdma.selected() and get_ulysses_parallel_world_size() > 1:
            # Said here: the exchange is inside the compiled blocks, where Dynamo can drop a logging call.
            usp_sdma.warn_fallback("Qwen-Image-2.1 does its own Ulysses exchange, which SDMA does not cover")
        if not self.config.use_torch_compile:
            log("Qwen-Image-2.1: block-causal prefill uses per-segment SDPA.")

    def _prefer_blockwise_compile(self) -> bool:
        return True

    def _compile_model(self, input_args: dict) -> None:
        # flex_attention is only efficient compiled, so the one-call prefill is set up here, not at load.
        from xfuser.model_executor.models.transformers.transformer_qwenimage21 import xFuserQwenImage21FlexAttnProcessor

        blocks = self.pipe.transformer.transformer_blocks
        for block in blocks:
            block.attn.set_processor(xFuserQwenImage21FlexAttnProcessor())
        log(f"Qwen-Image-2.1: block-causal prefill uses flex_attention on {len(blocks)} blocks.")
        from xfuser.model_executor.layers.vae_sharded import decode as vae_sharded

        # the sharded decode runs its own kernels and collectives inside the decoder's modules
        if not vae_sharded.installed(self.pipe.vae):
            self.pipe.vae.decoder.compile(mode=self._get_compile_mode(), dynamic=self._get_compile_dynamic())
            log("Qwen-Image-2.1: torch.compile enabled for the VAE decoder.")
        super()._compile_model(input_args)

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        # Passed through on purpose. The pipeline enables classifier-free guidance
        # only when this is greater than 1 and a negative prompt is set; the default
        # of 1.0 is the unguided sampling 2.1 is meant to use.
        true_cfg_scale = input_args["guidance_scale"]
        kwargs = {
            "prompt": input_args["prompt"],
            "image": input_args["input_images"] or None,
            "height": input_args["height"],
            "width": input_args["width"],
            "num_inference_steps": input_args["num_inference_steps"],
            "true_cfg_scale": true_cfg_scale,
            "generator": self._make_generator(input_args["seed"]),
        }
        negative_prompt = input_args.get("negative_prompt")
        if true_cfg_scale > 1 and negative_prompt:
            kwargs["negative_prompt"] = negative_prompt

        output = self.pipe(**kwargs)
        return DiffusionOutput(images=output.images, pipe_args=input_args)


@register_model("Qwen/Qwen-Image-2.1-Turbo")
@register_model("Qwen-Image-2.1-Turbo")
class xFuserQwenImage21TurboModel(xFuserQwenImage21Model):
    """Qwen-Image 2.1 Turbo: the 2.1 architecture distilled to 8 denoising steps.

    The checkpoint saves its sampling sigmas, and QwenImage21Pipeline uses them in place of
    ``num_inference_steps``, so any other step count would be silently ignored.
    """

    _TURBO_STEPS = 8
    default_mha_v4 = False

    default_input_values = replace(xFuserQwenImage21Model.default_input_values, num_inference_steps=_TURBO_STEPS)
    settings = replace(
        xFuserQwenImage21Model.settings,
        model_name="Qwen/Qwen-Image-2.1-Turbo",
        output_name="qwen_image_21_turbo",
    )

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        if not getattr(self.pipe.config, "sample_sigmas", None):
            raise RuntimeError(
                f"diffusers {diffusers.__version__} dropped the checkpoint's sample_sigmas, so "
                f"Qwen-Image-2.1-Turbo would sample with the wrong schedule. "
                f"Requires diffusers>={self.min_diffusers_version}."
            )
        super()._post_load_and_state_initialization(input_args)

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        steps = input_args.get("num_inference_steps")
        if steps != self._TURBO_STEPS:
            raise ValueError(
                f"Qwen-Image-2.1-Turbo uses the checkpoint's {self._TURBO_STEPS}-step schedule; "
                f"num_inference_steps must be {self._TURBO_STEPS}, got {steps}."
            )
