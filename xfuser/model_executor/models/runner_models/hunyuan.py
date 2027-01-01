import torch
import copy
import dataclasses
import json
import numpy as np
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from collections import OrderedDict
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from xfuser import xFuserArgs
from xfuser.model_executor.models.runner_models.base_model import (
    xFuserModel,
    register_model,
    ModelCapabilities,
    DefaultInputValues,
    DiffusionOutput,
    ModelSettings,
    prefer_mha_v4,
)
from xfuser.core.utils.runner_utils import (
    log,
    negative_prompt_per_prompt,
    resize_and_crop_image,
    fix_llama_tokenizer_pretokenizer,
)
from xfuser.compile import install_inductor_passes
from xfuser.core.utils.video_utils import video_frames_to_numpy
from xfuser.model_executor.cache import (
    DBCachePreset,
    CacheDitAdapterConfig,
    DBCacheSettings,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    LoadRoute,
    STANDARD_LOAD_ROUTES,
    UnsupportedLoadContract,
)


def _causal_frame_mask(n_frame: int, n_hw: int, dtype, device, batch_size: int = None) -> torch.Tensor:
    """``HunyuanVideo15AttnBlock.prepare_causal_attention_mask`` without its loop over tokens.

    Each token attends to the tokens of its own frame and of the frames before it.
    Dynamo unrolls the original loop into one write per token.
    """
    frame = torch.arange(n_frame * n_hw, device=device) // n_hw
    mask = torch.full((frame.numel(), frame.numel()), float("-inf"), dtype=dtype, device=device)
    mask = mask.masked_fill(frame[None, :] <= frame[:, None], 0)
    if batch_size is not None:
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
    return mask


@register_model("tencent/HunyuanVideo")
@register_model("HunyuanVideo")
class xFuserHunyuanvideoModel(xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 24

    # HunyuanVideoPipeline and HunyuanVideoTransformer3DModel both exist at the 0.33
    # install floor, so there is nothing extra to ask for here.
    min_diffusers_version = None

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=("text_encoder",),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        enable_slicing=True,
        enable_tiling=True,
        use_hybrid_attn_schedule=True,
        use_fp8_gemms=True,
        supports_step_caching=True,
        use_fp8_text_encoder=True,
        fully_shard_degree=True,
        use_parallel_vae=True,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_frames=129,
        num_inference_steps=50,
        guidance_scale=6.0,
        num_hybrid_attn_high_precision_steps=5,
    )
    settings = ModelSettings(
        model_name="tencent/HunyuanVideo",
        output_name="hunyuan_video",
        model_output_type="video",
        fps=24,
        fp8_gemm_module_list=["transformer.transformer_blocks", "transformer.single_transformer_blocks"],
        # guidance embedded into timestep conditioning (1 forward pass per step, no separate cfg).
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("transformer_blocks", "Pattern_0"), ("single_transformer_blocks", "Pattern_0")),
                    enable_separate_cfg=False,
                ),
                preset=DBCachePreset(Fn_compute_blocks=4, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        },
        fp8_text_encoder_module_list=["text_encoder.layers"],
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks", "single_transformer_blocks"],
                "dtype": torch.bfloat16,
            },
            # The declared 14G Llama encoder would otherwise be this model's host peak: every rank
            # would load it whole while the transformer fills one block at a time. LlamaModel keeps
            # its decoder layers at the top level, not under "model" as text-only encoders do.
            # text_encoder_2, a 0.2G CLIP, is deliberately absent: wrapping it would add a
            # collective per prompt to save a fraction of a gigabyte.
            "text_encoder": {
                "wrap_attrs": ["layers"],
                # Shards stay on CPU between uses so the encoder's all_gather buffer does not
                # compete with the sharded transformer during encode_prompt.
                "offload_policy": "cpu",
            },
        },
    )

    # The diffusers-format conversion of this repo lives on a PR branch rather than main.
    _DIFFUSERS_FORMAT_REVISION = "refs/pr/18"
    checkpoint_request_defaults = {
        "revision": _DIFFUSERS_FORMAT_REVISION,
    }

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import HunyuanVideoPipeline
        from xfuser.model_executor.models.transformers.transformer_hunyuan_video import (
            xFuserHunyuanVideoTransformer3DWrapper,
        )

        request = self.loader.checkpoint_request()
        transformer_request = request.with_subfolder("transformer")
        transformer = self.loader.load_transformer(
            xFuserHunyuanVideoTransformer3DWrapper,
            checkpoint_request=transformer_request,
        )
        te_kwargs, te_quant = self.loader.plan_text_encoders()
        pipe = HunyuanVideoPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            quantization_config=te_quant,
            **te_kwargs,
            **request.from_pretrained_kwargs(include_subfolder=False),
        )
        fix_llama_tokenizer_pretokenizer(pipe, self.settings.model_name, revision=request.revision)
        return pipe

    def _compiles_vae_decoder(self) -> bool:
        """Compile the VAE decoder alongside the transformer."""
        return True

    def _vae_decoder_compile_options(self) -> dict:
        return {"static_shapes": True, "tile_parallel": True}

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        output = self.pipe(
            prompt=input_args["prompt"],
            height=input_args["height"],
            width=input_args["width"],
            num_frames=input_args["num_frames"],
            num_inference_steps=input_args["num_inference_steps"],
            guidance_scale=input_args["guidance_scale"],
            generator=self._make_generator(input_args["seed"]),
        )
        return DiffusionOutput(videos=output.frames, pipe_args=input_args)

    def _compile_model(self, input_args: dict) -> None:
        """Compile the model using torch.compile"""
        # Install Inductor post-grad pass that defeats a scheduler bug in the
        # asymmetric joint attention path with the AITER Sage backend. The pass
        # is pattern-matched on the FX graph and is a no-op for configurations
        # that don't produce the bad pattern (non-sage backends, symmetric SP).
        install_inductor_passes()
        if self.config.cache_method:
            # The step cache patches transformer.forward, so compile its blocks instead.
            super()._compile_model(input_args)
            return
        if self._compiles_vae_decoder():
            self._compile_vae_decoder()
        super()._enable_compute_comm_overlap()
        self.pipe.transformer.compile()

        compile_args = copy.deepcopy(input_args)
        warmup_steps = self._compile_warmup_steps(input_args)
        if warmup_steps is not None:
            compile_args["num_inference_steps"] = warmup_steps
        self._run_timed_pipe(compile_args)


@register_model("tencent/HunyuanVideo-1.5")
@register_model("Hunyuanvideo-1.5")
@register_model("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v")
@register_model("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v")
@register_model("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v")
@register_model("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v")
class xFuserHunyuanvideo15Model(xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 16

    min_diffusers_version = "0.36.0"

    # True for checkpoints whose guider has scale 1.0 (no CFG): the distilled and sparse variants.
    guidance_free = False

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=(),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        enable_slicing=True,
        enable_tiling=True,
        use_fp8_gemms=True,
        supports_step_caching=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_frames=121,
        num_inference_steps=50,
    )
    settings = ModelSettings(
        output_name="hunyuan_video_1_5",
        model_output_type="video",
        fps=24,
        fp8_gemm_module_list=["transformer.transformer_blocks"],
        mod_value=16,
        # Blocks that _compile_model compiles one by one under a step cache.
        fsdp_strategy={"transformer": {"wrap_attrs": ["transformer_blocks"]}},
        valid_tasks=["i2v", "t2v"],
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(
                    blocks=(("transformer_blocks", "Pattern_0"),),
                    enable_separate_cfg=True,
                ),
                preset=DBCachePreset(Fn_compute_blocks=5, residual_diff_threshold=0.12, scm_policy="ultra"),
            ),
        },
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        prefer_mha_v4(self.settings, "auto", gfx942=True)
        # Registered checkpoint IDs encode their task; output dimensions do not select weights.
        checkpoint_task = config.model.rsplit("_", 1)[-1]
        if checkpoint_task not in ("i2v", "t2v"):
            task = "i2v" if config.task == "i2v" else "t2v"
            self.settings.model_name = f"hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_{task}"
            return
        if config.task and config.task != checkpoint_task:
            raise ValueError(f"{config.model} is a {checkpoint_task} checkpoint and cannot run --task {config.task}.")
        self.settings.model_name = config.model
        if "-480p_" in config.model:
            # The 16:9 size Diffusers picks for the 480p checkpoints' 640 target size.
            self.default_input_values = dataclasses.replace(self.default_input_values, height=480, width=848)

    def _load_model(self) -> DiffusionPipeline:
        if self.config.use_fp8_gemms and self.loader.replicated_broadcast_load():
            raise UnsupportedLoadContract(
                "HunyuanVideo-1.5 --memory_efficient_replicated_load requires unquantized GEMMs; "
                "the FP8 loading route is unverified."
            )
        from diffusers import HunyuanVideo15Pipeline, HunyuanVideo15ImageToVideoPipeline
        from xfuser.model_executor.models.transformers.transformer_hunyuan_video15 import (
            xFuserHunyuanVideo15Transformer3DWrapper,
        )

        task = self.config.task
        pipeline = HunyuanVideo15Pipeline if task == "t2v" else HunyuanVideo15ImageToVideoPipeline
        if self.loader.replicated_broadcast_load():
            transformer = self.loader.load_transformer(
                xFuserHunyuanVideo15Transformer3DWrapper, subfolder="transformer"
            )
        else:
            transformer = xFuserHunyuanVideo15Transformer3DWrapper.from_pretrained(
                self.settings.model_name,
                torch_dtype=torch.bfloat16,
                **self.loader.checkpoint_request("transformer").from_pretrained_kwargs(),
            )
        pipe = pipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        kwargs = {
            "num_inference_steps": input_args["num_inference_steps"],
            "num_frames": input_args["num_frames"],
            "generator": self._make_generator(input_args["seed"]),
            "prompt": input_args["prompt"],
            "negative_prompt": negative_prompt_per_prompt(input_args["prompt"], input_args["negative_prompt"]),
        }
        if self.config.task == "i2v":
            kwargs["image"] = input_args["image"]
        else:  # t2v task
            kwargs["height"] = input_args["height"]
            kwargs["width"] = input_args["width"]

        # HunyuanVideo-1.5 reads its CFG scale from the pipeline's guider, not a call argument.
        guider = self.pipe.guider
        if input_args["guidance_scale"] is not None:
            self.pipe.guider = guider.new(guidance_scale=input_args["guidance_scale"])
        try:
            output = self.pipe(**kwargs, output_type="pt")
        finally:
            self.pipe.guider = guider
        return DiffusionOutput(videos=video_frames_to_numpy(output.frames), pipe_args=input_args)

    def _preprocess_args_images(self, input_args: dict) -> dict:
        """Preprocess input images if necessary based on task and other args"""
        input_args = super()._preprocess_args_images(input_args)
        if self.config.task == "i2v":
            image = input_args["input_images"][0]
            if input_args.get("resize_input_images", False):
                image = resize_and_crop_image(
                    image,
                    target_height=input_args["height"],
                    target_width=input_args["width"],
                    mod_value=self.settings.mod_value,
                )
            input_args["image"] = image
        return input_args

    def _validate_args(self, input_args: dict) -> None:
        """Validate input arguments"""
        super()._validate_args(input_args)
        if self.config.task == "i2v":
            images = input_args.get("input_images", [])
            if len(images) != 1:
                raise ValueError("Exactly one input image is required for HunyuanVideo-1.5 model when task is 'i2v'.")
        if self.guidance_free and input_args.get("negative_prompt"):
            raise ValueError(f"{self.settings.model_name} is guidance-distilled and does not accept a negative prompt.")
        # A guider with scale 1.0 skips the unconditional branch, so the negative prompt would go unused.
        if input_args.get("negative_prompt") and input_args.get("guidance_scale") == 1:
            raise ValueError(
                f"--guidance_scale 1 turns guidance off, so {self.settings.model_name} would ignore --negative_prompt."
            )
        # The step cache pairs transformer calls as (cond, uncond); without guidance it would pair up two steps.
        if input_args.get("guidance_scale") == 1 and not self.guidance_free and self.config.cache_method:
            raise ValueError(
                f"{self.settings.model_name} does not support --cache_method {self.config.cache_method} with "
                "--guidance_scale 1: the step cache expects two transformer calls per step."
            )

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        # As for FLUX.3 klein: scripts pass --guidance_scale to every model, so it is only noted.
        if self.guidance_free and args.get("guidance_scale") is not None:
            log(f"{self.settings.model_name} is guidance-distilled; ignoring --guidance_scale.")
            args["guidance_scale"] = None
        return args

    def _compile_model(self, input_args: dict) -> None:
        """Compile the model using torch.compile"""
        # Install Inductor post-grad pass that defeats a scheduler bug in the
        # asymmetric joint attention path with the AITER Sage backend. The pass
        # is pattern-matched on the FX graph and is a no-op for configurations
        # that don't produce the bad pattern (e.g., symmetric SP, non-sage
        # backends, models without the post-A2A joint cat).
        install_inductor_passes()
        super()._compile_model(input_args)

    def _compiles_vae_decoder(self) -> bool:
        """Compile the VAE decoder alongside the transformer."""
        return True

    def _vae_decoder_compile_options(self) -> dict:
        return {"nhwc_convs": True, "static_shapes": True, "tile_parallel": True}

    def _compile_vae_decoder(self, mode: str = "default") -> None:
        from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import (
            HunyuanVideo15AttnBlock,
            HunyuanVideo15Upsample,
        )

        for vae in self._decoding_vaes():
            for module in vae.decoder.modules():
                if isinstance(module, HunyuanVideo15Upsample):
                    # A NumPy bool in diffusers: Dynamo traces it as a tensor, and the branch on it
                    # sends the whole decoder back to eager.
                    module.add_temporal_upsample = bool(module.add_temporal_upsample)
                elif isinstance(module, HunyuanVideo15AttnBlock):
                    module.prepare_causal_attention_mask = _causal_frame_mask
        super()._compile_vae_decoder(mode)


@register_model("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled")
@register_model("tencent/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled")
@register_model("Hunyuanvideo-1.5-Distilled")
class xFuserHunyuanvideo15DistilledModel(xFuserHunyuanvideo15Model):
    guidance_free = True

    # The distilled 1.5 wrapper is unverified for config-only collective loading.
    load_support = LoadSupport(
        meta_transformers=(),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.NONE,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled"
        self.settings.output_name = "hunyuan_video_1_5_distilled"
        self.settings.valid_tasks = ["i2v"]
        # One transformer call per step: counted as (cond, uncond) pairs, the cache would see half the steps.
        dbcache = self.settings.step_cache_config["dbcache"]
        dbcache.adapter = dataclasses.replace(dbcache.adapter, enable_separate_cfg=False)


HUNYUANVIDEO_15_SPARSE_BLOCK_KEY_MAP = {
    # Image-side attention
    "img_attn_q.": "attn.to_q.",
    "img_attn_k.": "attn.to_k.",
    "img_attn_v.": "attn.to_v.",
    "img_attn_proj.": "attn.to_out.0.",
    "img_attn_q_norm.": "attn.norm_q.",
    "img_attn_k_norm.": "attn.norm_k.",
    # Text-side attention
    "txt_attn_q.": "attn.add_q_proj.",
    "txt_attn_k.": "attn.add_k_proj.",
    "txt_attn_v.": "attn.add_v_proj.",
    "txt_attn_proj.": "attn.to_add_out.",
    "txt_attn_q_norm.": "attn.norm_added_q.",
    "txt_attn_k_norm.": "attn.norm_added_k.",
    # Modulation
    "img_mod.": "norm1.",
    "txt_mod.": "norm1_context.",
    # MLP (img)
    "img_mlp.fc1.": "ff.net.0.proj.",
    "img_mlp.fc2.": "ff.net.2.",
    # MLP (txt)
    "txt_mlp.fc1.": "ff_context.net.0.proj.",
    "txt_mlp.fc2.": "ff_context.net.2.",
}
HUNYUANVIDEO_15_SPARSE_SINGLE_BLOCK_KEY_MAP = {
    "linear1_q.": "attn.to_q.",
    "linear1_k.": "attn.to_k.",
    "linear1_v.": "attn.to_v.",
    "linear1_mlp.": "proj_mlp.",
    "linear2.fc.": "proj_out.",
    "q_norm.": "attn.norm_q.",
    "k_norm.": "attn.norm_k.",
    "modulation.": "norm.",
}


@register_model("tencent/HunyuanVideo-1.5-Sparse")
@register_model("Hunyuanvideo-1.5-Sparse")
@register_model("tencent/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled_sparse")
class xFuserHunyuanvideo15SparseModel(xFuserHunyuanvideo15Model):
    guidance_free = True

    # Sparse weights are composed and remapped outside loader.load_transformer.
    load_support = LoadSupport(
        meta_transformers=(),
        meta_text_encoders=(),
        replicated_meta=False,
        routes=LoadRoute.NONE,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        enable_slicing=True,
        enable_tiling=True,
        supports_sparse_attention_backends=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
    )

    def _validate_ssta_attention_kwargs(self, attn_param: dict) -> None:
        assert attn_param["tile_size"] is not None, "tile_size is not set"
        assert len(attn_param["tile_size"]) == 3, "tile_size must be a tuple of 3 integers"
        assert np.prod(attn_param["tile_size"]) == 128 or np.prod(attn_param["tile_size"]) == 384, (
            "product of ssta_tile_thw must be 128 or 384"
        )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        self.settings.model_name = "tencent/HunyuanVideo-1.5"
        self.settings.output_name = "hunyuan_video_1_5_sparse"
        self.settings.valid_tasks = ["i2v"]
        self.pipe_name = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled"

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import HunyuanVideo15ImageToVideoPipeline
        from xfuser.model_executor.models.transformers.transformer_hunyuan_video15 import (
            xFuserHunyuanVideo15Transformer3DWrapper,
        )

        pipeline = HunyuanVideo15ImageToVideoPipeline
        # Load the distilled transformer (diffusers format) to get non-block weights
        distilled_transformer = xFuserHunyuanVideo15Transformer3DWrapper.from_pretrained(
            self.pipe_name,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=self.loader.checkpoint_request().local_files_only,
        )
        distilled_state = distilled_transformer.state_dict()

        config_path = hf_hub_download(
            self.settings.model_name,
            "config.json",
            subfolder="transformer/720p_i2v_distilled_sparse",
        )
        with open(config_path) as f:
            sparse_config = json.load(f)

        sparse_config["attn_param"]["sparse_text_to_image"] = self.config.use_ssta_sparse_text_to_image
        self._validate_ssta_attention_kwargs(sparse_config["attn_param"])

        transformer = xFuserHunyuanVideo15Transformer3DWrapper(
            in_channels=65,  # diffusers i2v: 32 latent * 2 + 1 mask
            out_channels=sparse_config.get("out_channels", 32),
            num_attention_heads=sparse_config.get("heads_num", 16),
            attention_head_dim=sparse_config.get("hidden_size", 2048) // sparse_config.get("heads_num", 16),
            num_layers=sparse_config.get("mm_double_blocks_depth", 54),
            num_refiner_layers=sparse_config.get("num_refiner_layers", 2),
            mlp_ratio=sparse_config.get("mlp_width_ratio", 4.0),
            patch_size=sparse_config.get("patch_size", 1),
            patch_size_t=sparse_config.get("patch_size_t", 1),
            qk_norm=sparse_config.get("qk_norm_type", "rms_norm"),
            text_embed_dim=sparse_config.get("text_states_dim", 3584),
            text_embed_2_dim=sparse_config.get("text_states_dim_2") or 1472,
            image_embed_dim=sparse_config.get("vision_states_dim", 1152),
            rope_theta=sparse_config.get("rope_theta", 256),
            rope_axes_dim=sparse_config.get("rope_dim_list", (16, 56, 56)),
            target_size=sparse_config.get("target_size", 960),
            task_type="i2v",
            use_meanflow=sparse_config.get("use_meanflow", False),
            attention_kwargs=sparse_config.get("attn_param", None),
        )

        # Load non-block weights from distilled model (already in diffusers naming)
        non_block_state = OrderedDict()
        for key, value in distilled_state.items():
            if not key.startswith("transformer_blocks.") and not key.startswith("single_transformer_blocks."):
                non_block_state[key] = value
        transformer.load_state_dict(non_block_state, strict=False)

        # Load sparse block weights (Tencent format), remap, and load
        weight_file = hf_hub_download(
            self.settings.model_name,
            "diffusion_pytorch_model.safetensors",
            subfolder="transformer/720p_i2v_distilled_sparse",
        )
        state_dict = load_file(weight_file)

        # Remap double_blocks -> transformer_blocks
        BLOCK_REMAP = {
            "double_blocks.": ("transformer_blocks.", HUNYUANVIDEO_15_SPARSE_BLOCK_KEY_MAP),
            "single_blocks.": ("single_transformer_blocks.", HUNYUANVIDEO_15_SPARSE_SINGLE_BLOCK_KEY_MAP),
        }
        remapped = OrderedDict()
        for key, value in state_dict.items():
            for src_prefix, (dst_prefix, key_map) in BLOCK_REMAP.items():
                if key.startswith(src_prefix):
                    parts = key.split(".", 2)
                    block_idx, rest = parts[1], parts[2]
                    for old, new in key_map.items():
                        if rest.startswith(old):
                            rest = new + rest[len(old) :]
                            break
                    remapped[f"{dst_prefix}{block_idx}.{rest}"] = value
                    break

        # Only load block keys to avoid overwriting correct non-block weights with unremapped Tencent keys
        block_state = OrderedDict()
        for key, value in remapped.items():
            if key.startswith("transformer_blocks.") or key.startswith("single_transformer_blocks."):
                block_state[key] = value
        transformer.load_state_dict(block_state, strict=False)
        transformer = transformer.to(torch.bfloat16)

        del distilled_transformer, distilled_state

        pipe = pipeline.from_pretrained(
            pretrained_model_name_or_path=self.pipe_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        return pipe
