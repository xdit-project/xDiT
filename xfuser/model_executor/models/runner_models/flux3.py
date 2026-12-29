import functools
import math
from dataclasses import replace
from types import SimpleNamespace

import torch

from xfuser.config.args import xFuserArgs
from xfuser.core.spectral_progressive_diffusion import EmpiricalSpectrum
from xfuser.core.spectral_progressive_diffusion.hooks import (
    cell_patch_tokens,
    check_static_shift,
    current_grid_metadata,
    patch_token_cells,
)
from xfuser.core.utils.runner_utils import log, logger, resize_and_crop_image
from xfuser.envs import PACKAGES_CHECKER
from xfuser.model_executor.cache.presets import CacheDitAdapterConfig, DBCachePreset, DBCacheSettings
from xfuser.model_executor.layers import fp8_per_token_ln_modulate, usp_sdma
from xfuser.model_executor.models.runner_models.base_model import (
    DIFFUSERS_FROM_SOURCE,
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelFeatures,
    ModelSettings,
    prefer_mha_v4,
    register_model,
    xFuserModel,
)
from xfuser.model_executor.models.runner_models.text_encoder_utils import trim_text_encoder
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    STANDARD_LOAD_ROUTES,
)


def _deepest_text_encoder_layer(blocks) -> int:
    """The deepest Qwen3-VL hidden state the pipeline's text-encoder step reads."""
    for param in blocks.sub_blocks["text_encoder"].inputs:
        if param.name == "text_encoder_out_layers":
            return max(param.default)
    raise ValueError("The FLUX.3 text-encoder step no longer declares text_encoder_out_layers.")


class _Flux3Model(xFuserModel):
    """Shared FLUX.3 image klein runner: text-to-image and image editing.

    ``--input_images`` are reference images (up to 10); without ``--height``/``--width``
    an edit keeps the first reference's aspect ratio at about 1024x1024 pixels. One
    prompt per pipeline call: a prompt list runs one call per prompt. Prompts are encoded
    as given; the model expects full scene captions, which BFL's prompt upsampler
    (black-forest-labs/flux-3-image-klein-pup) writes from a short request.
    """

    # From the registered checkpoints' transformer config.
    attention_heads = 24

    # Flux3Transformer2DModel and the FLUX.3 modular pipeline are in diffusers main
    # (huggingface/diffusers#15046) but no release yet.
    min_diffusers_version = DIFFUSERS_FROM_SOURCE

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        # The modular pipeline loads the text encoder itself.
        meta_text_encoders=(),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        use_cfg_parallel=False,
        use_fp8_gemms=True,
        use_fp6_gemms=True,
        use_hybrid_gemm_schedule=True,
        use_fp8_comms=True,
        fully_shard_degree=True,
        enable_tiling=True,
        enable_slicing=True,
        use_parallel_vae=True,
        vae_dtype=True,
        # The text-mode blocks attend the prompt alone (80-512 tokens) on this backend.
        cross_attention_backend=True,
        # The image, reference and joint stages are long sequences at high resolution (2048² is
        # ~16.4k image tokens), what Sol-Attn's routing is for. The joint blocks compute the
        # prompt's KV blocks and its own query rows exactly.
        supports_sol_attention_backends=True,
        profile_capture_phase=True,
    )
    # Shared by both checkpoints, which add their model and output names with replace().
    settings = ModelSettings(
        model_output_type="image",
        mod_value=16,
        fp8_gemm_module_list=[
            "transformer.txt_mode_blocks",
            "transformer.mode_blocks",
            "transformer.single_transformer_blocks",
        ],
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": [
                    "txt_mode_blocks",
                    "mode_blocks.image",
                    "mode_blocks.image_cond",
                    "single_transformer_blocks",
                ],
                # Setting the dtype keeps the fp32 QK norms out of the FSDP units.
                "dtype": torch.bfloat16,
            },
            "text_encoder": {
                "wrap_attrs": ["model.language_model.layers"],
            },
        },
    )
    # Generation size of text-to-image runs; with reference images the pipeline keeps this
    # area at the first reference's aspect ratio.
    default_size = 1024

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.batch_size is not None and config.batch_size > 1:
            raise ValueError(
                "FLUX.3 encodes one prompt per pipeline call, so --batch_size must be 1; "
                "prompt lists run one call per prompt."
            )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        height, width = input_args.get("height"), input_args.get("width")
        for name, value in (("height", height), ("width", width)):
            if value is not None and value % self.settings.mod_value != 0:
                raise ValueError(f"FLUX.3 needs --{name} divisible by {self.settings.mod_value}, got {value}.")

    def _load_model(self):
        from diffusers import ModularPipeline
        from xfuser.model_executor.models.transformers.transformer_flux3 import (
            xFuserFlux3Transformer2DWrapper,
        )
        from xfuser.model_executor.pipelines.pipeline_flux3 import prepare_flux3_pipeline

        log(f"Loading {self.settings.model_name}")
        transformer = self.loader.load_transformer(xFuserFlux3Transformer2DWrapper)
        pipe = prepare_flux3_pipeline(
            ModularPipeline.from_pretrained(self.settings.model_name), self.settings.model_name
        )
        pipe.update_components(transformer=transformer)
        if self.config.use_cfg_parallel:
            from xfuser.model_executor.pipelines.guiders import xFuserCFGParallelGuidance

            pipe.update_components(guider=xFuserCFGParallelGuidance.from_config(pipe.guider.config))
        # By name: the checkpoints also list the prompt upsampler, a separate 9B model.
        pipe.load_components(names=["text_encoder", "tokenizer"], dtype=torch.bfloat16)
        trim_text_encoder(pipe.text_encoder, _deepest_text_encoder_layer(pipe.blocks))
        # The VAE runs in bf16 by default, as the transformer does: its decode of a 1024x1024
        # image is 53.4 dB PSNR from the fp32 one. --vae_dtype fp32 is BFL's reference and the
        # diffusers FLUX.3 docs' choice.
        pipe.load_components(names=["vae"], dtype=self.config.vae_dtype or torch.bfloat16)
        return pipe

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        self._expose_transformer_signature()
        if fp8_per_token_ln_modulate.requested() and not self.config.use_torch_compile:
            logger.warning(f"{fp8_per_token_ln_modulate.GATE} is set, but does nothing without --use_torch_compile.")

    def _compile_model(self, input_args: dict) -> None:
        # Here: after usp_sdma.prepare, which decides the transformer's compile options, and before compilation
        # sees the blocks.
        if fp8_per_token_ln_modulate.requested():
            self._use_fp8_input_kernel()
        super()._compile_model(input_args)

    def _use_fp8_input_kernel(self) -> None:
        """XFUSER_FLUX3_LN_MOD_FP8=1: the blocks on per-token FP8 linears LayerNorm-modulate and quantize their
        input in one kernel (fp8_per_token_ln_modulate), where it gives the bits of the path it replaces. Not under
        --inductor_autotune_reductions, whose LayerNorm sums in an order that Inductor picks by timing. Logged by
        every rank: each checks the kernel on its own GPU."""
        from xfuser.model_executor.models.transformers.transformer_flux3 import (
            flux3_block_lists,
            use_fp8_input_kernel,
        )

        transformer = self.pipe.transformer
        blocks = [block for blocks in flux3_block_lists(transformer) for block in blocks]
        if self.config.inductor_autotune_reductions:
            taken, reason = 0, "--inductor_autotune_reductions is set"
        else:
            options = None
            if usp_sdma.uses_sdma():
                options = usp_sdma.compile_kwargs(self._get_compile_mode(), transformer)["options"]
            taken, reason = use_fp8_input_kernel(blocks, options)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        message = (
            f"rank {rank}: transformer: {taken} of {len(blocks)} blocks LayerNorm-modulate and FP8-quantize their "
            "input in one kernel"
        )
        if reason is None:
            log(message + ".", log_from_all_processes=True)
        else:
            logger.warning(f"{message}; {fp8_per_token_ln_modulate.GATE} is set, but the others do not: {reason}.")

    def _expose_transformer_signature(self) -> None:
        """Show the denoise step the transformer's real forward parameters.

        The step passes the transformer only the fields its forward signature names.
        FSDP1 wraps the transformer in a module whose forward takes (*args, **kwargs),
        which would drop img_ids and txt_ids.
        """
        transformer = self.pipe.transformer
        inner = getattr(transformer, "module", None)
        if not isinstance(inner, torch.nn.Module):
            return
        outer_forward = transformer.forward

        @functools.wraps(inner.forward)
        def forward(*args, **kwargs):
            return outer_forward(*args, **kwargs)

        transformer.forward = forward

    def _prefer_blockwise_compile(self) -> bool:
        # Compiling the blocks keeps the transformer object, and with it the forward
        # signature the denoise step reads, and leaves the SP shard and gather glue eager.
        return True

    def _get_compiled_pipe_components(self) -> list[str]:
        # Eager, the text encoder is launch-bound: about 2200 small kernels per prompt. Its
        # decoder layers compile blockwise (fsdp_strategy wrap_attrs) like the transformer.
        return ["transformer", "text_encoder"]

    def _compiles_vae_decoder(self) -> bool:
        """Compile the VAE decoder alongside the transformer and the text encoder."""
        return True

    def _block_level_offload_components(self) -> list[str]:
        # The text encoder's decoder layers nest at model.language_model.layers, out of reach
        # of block-level grouping, which would offload the whole encoder as one group.
        return ["transformer"]

    def _get_compile_mode(self) -> str:
        # A sharded forward is launch-bound: graphs cut a compiled u8 1024² forward on
        # MI350X from 22 to 17 ms. Graphs re-capture pathologically on RDNA4, as for FLUX.2.
        if PACKAGES_CHECKER._on_rdna4():
            return "default"
        return "reduce-overhead"

    def _get_runtime_state_pipeline(self):
        # The transformer takes tokens the pipeline already packed 2x2, so it has no
        # patch_size; runtime state reads one, and the 16-pixel token grid.
        config = self.pipe.transformer.config
        return SimpleNamespace(
            transformer=SimpleNamespace(
                config=SimpleNamespace(
                    patch_size=1,
                    in_channels=config.in_channels,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                )
            ),
            vae_scale_factor=self.pipe.vae_scale_factor * 2,
        )

    def _preprocess_args_images(self, input_args: dict) -> dict:
        input_args = super()._preprocess_args_images(input_args)
        images = input_args["input_images"]
        if not images:
            input_args["height"] = input_args.get("height") or self.default_size
            input_args["width"] = input_args.get("width") or self.default_size
        elif input_args.get("resize_input_images", False):
            if input_args.get("height") is None or input_args.get("width") is None:
                raise ValueError("--resize_input_images needs --height and --width.")
            input_args["input_images"] = [
                resize_and_crop_image(
                    image,
                    target_height=input_args["height"],
                    target_width=input_args["width"],
                    mod_value=self.settings.mod_value,
                )
                for image in images
            ]
        return input_args

    def _extra_pipe_kwargs(self, input_args: dict) -> dict:
        return {}

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompts = input_args["prompt"]
        if isinstance(prompts, str):
            prompts = [prompts]
        pipe_kwargs = {
            "height": input_args.get("height"),
            "width": input_args.get("width"),
            "num_inference_steps": input_args["num_inference_steps"],
            "output": "images",
            **self._extra_pipe_kwargs(input_args),
        }
        if input_args.get("input_images"):
            pipe_kwargs["image"] = input_args["input_images"]
        if input_args.get("max_sequence_length") is not None:
            pipe_kwargs["max_sequence_length"] = input_args["max_sequence_length"]

        images, args_per_image = [], []
        try:
            for prompt in prompts:
                # The pipeline draws the noise in fp32 from a CPU generator, as in the model
                # card, so a seed gives the same image as the documented diffusers usage.
                call = {**pipe_kwargs, "prompt": prompt, "generator": torch.Generator().manual_seed(input_args["seed"])}
                if self.config.use_spd:
                    with self._install_spd_hooks(call) as spd_kwargs:
                        image = self.pipe(**spd_kwargs)[0]
                else:
                    image = self.pipe(**call)[0]
                images.append(image)
                # Edits size the output from the reference unless told otherwise.
                args_per_image.append({**input_args, "prompt": prompt, "height": image.height, "width": image.width})
        finally:
            self.pipe.transformer.release_step_constants()
        return DiffusionOutput(images=images, pipe_args=args_per_image)


@register_model("black-forest-labs/flux-3-image-klein")
@register_model("flux-3-image-klein")
@register_model("FLUX.3-image-klein")
class xFuserFlux3KleinModel(_Flux3Model):
    """FLUX.3 image klein: the step-distilled (flow-map) checkpoint, 16 steps without guidance."""

    default_input_values = DefaultInputValues(num_inference_steps=16)
    settings = replace(
        _Flux3Model.settings, model_name="black-forest-labs/flux-3-image-klein", output_name="flux_3_image_klein"
    )

    # Both inputs are unused by the distilled model. A negative prompt is content the user
    # expects to change the image, so it is refused; --guidance_scale is a sampling knob
    # that scripts pass to every model, so it is only noted.
    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if input_args.get("negative_prompt"):
            raise ValueError("FLUX.3 klein is guidance-distilled and does not accept a negative prompt.")

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        if args.get("guidance_scale") is not None:
            log("FLUX.3 klein is guidance-distilled; ignoring --guidance_scale.")
        return args


def _flux3_spd_full_grid(pipe, arguments):
    """Cells of the prepared FLUX.3 call: (B, h*w, 4C) noise tokens unpatchify to (B, C, 2h, 2w).

    ``arguments`` are the pipeline state after the native prepare-latents block, so height and
    width are resolved (reference editing sizes from the reference).
    """
    check_static_shift("FLUX.3", pipe.scheduler)
    size = pipe.vae_scale_factor * 2
    patch_hw = (arguments["height"] // size, arguments["width"] // size)
    if arguments["latents"].shape[1] != patch_hw[0] * patch_hw[1]:
        raise ValueError(f"FLUX.3 SPD latents must be the full {patch_hw} patch grid")
    return (2 * patch_hw[0], 2 * patch_hw[1])


def _flux3_spd_hooks(pipe, arguments, request, current_grid):
    """Target ``img_ids`` at the current grid; reference-image ids are separate and stay native.

    The native ids enumerate the (h, w) patch grid row by row with constant time and layer axes,
    so a smaller grid's ids are the leading rows and columns of the full ones.
    """
    patch_hw = (request.grids[-1][0] // 2, request.grids[-1][1] // 2)

    def target_ids(grid, img_ids):
        ids = img_ids.view(*patch_hw, img_ids.shape[-1])
        return ids[: grid[0] // 2, : grid[1] // 2].reshape(-1, img_ids.shape[-1])

    return [current_grid_metadata(pipe, request, current_grid, "img_ids", target_ids)]


_FLUX3_KLEIN_BASE_SPD_SPECTRUM = EmpiricalSpectrum(
    name="FLUX.3 klein base",
    log_amplitude=-2.38735613708,
    beta=1.51433722345,
    gamma=0.242831388277,
    frequency_range=(0.0870365875440995, 0.4476489963863404),
    area_range=(24576, 262144),
    log_amplitude_floor=0.338550022107,
)


@register_model("black-forest-labs/flux-3-image-klein-base")
@register_model("flux-3-image-klein-base")
@register_model("FLUX.3-image-klein-base")
class xFuserFlux3KleinBaseModel(_Flux3Model):
    """FLUX.3 image klein base: the undistilled checkpoint, 50 steps with classifier-free guidance.

    ``--use_cfg_parallel`` runs the conditional and unconditional branches on two rank
    groups through xFuserCFGParallelGuidance. ``--negative_prompt`` sets the unconditional branch's prompt (empty by default).
    """

    capabilities = replace(
        _Flux3Model.capabilities, use_cfg_parallel=True, supports_step_caching=True, supports_spd=True
    )
    default_input_values = DefaultInputValues(num_inference_steps=50, guidance_scale=3.5)
    features = ModelFeatures(transposes_linears=True)

    settings = replace(
        _Flux3Model.settings,
        model_name="black-forest-labs/flux-3-image-klein-base",
        output_name="flux_3_image_klein_base",
        step_cache_config={
            "dbcache": DBCacheSettings(
                adapter=CacheDitAdapterConfig(blocks=(("single_transformer_blocks", "Pattern_1"),)),
                # "ultra" without TaylorSeer takes about 5 % less time but left visible faults in some images.
                preset=DBCachePreset(
                    Fn_compute_blocks=2,
                    residual_diff_threshold=0.16,
                    scm_policy="fast",
                    enable_taylorseer=True,
                ),
            ),
        },
    )

    @staticmethod
    def spd_power(cutoff: float, full_hw: tuple[int, int]) -> float:
        if full_hw not in ((256, 256), (512, 512)):
            raise ValueError("FLUX.3 base SPD requires an effective output of 2048×2048 or 4096×4096 pixels.")
        return _FLUX3_KLEIN_BASE_SPD_SPECTRUM(cutoff, full_hw)

    @property
    def spd_integration(self) -> dict:
        # The native block classes exist only in diffusers builds with FLUX.3, so they load here.
        from diffusers.modular_pipelines.flux3.before_denoise import Flux3PrepareLatentsStep
        from diffusers.modular_pipelines.flux3.denoise import Flux3LoopAfterDenoiser

        return dict(
            solver="flow_euler",
            full_grid=_flux3_spd_full_grid,
            to_cells=patch_token_cells,
            to_latents=cell_patch_tokens,
            hooks=_flux3_spd_hooks,
            blocks=(Flux3PrepareLatentsStep, Flux3LoopAfterDenoiser),
        )

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.use_spd and config.spd_scales not in ((1.0,), (0.5, 1.0), (0.75, 1.0)):
            raise ValueError("FLUX.3 base SPD requires --spd_scales 0.5 1 or 0.75 1 for reduced-grid denoising.")
        if config.cache_method and (
            config.cache_method != "dbcache"
            or not config.use_cfg_parallel
            or config.ulysses_degree != 4
            or (config.ring_degree or 1) != 1
            or config.pipefusion_parallel_degree != 1
        ):
            raise ValueError(
                "FLUX.3 base DBCache requires CFG parallel with Ulysses degree 4, Ring and PipeFusion off."
            )

    def _customize_settings(self, config) -> None:
        super()._customize_settings(config)
        prefer_mha_v4(self.settings, "auto", gfx942=True)

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        # Without CFG parallel the guider calls the transformer once per branch; it turns
        # guidance off only at a scale of 1 (math.isclose).
        guidance_scale = input_args["guidance_scale"]
        if guidance_scale is not None and not math.isclose(guidance_scale, 1.0) and not self.config.use_cfg_parallel:
            return 2
        return 1

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        guidance_scale = input_args.get("guidance_scale")
        # The guider turns guidance off at a scale of 1 (math.isclose), leaving one branch.
        if self.config.use_cfg_parallel and guidance_scale is not None and math.isclose(guidance_scale, 1.0):
            raise ValueError("--use_cfg_parallel needs classifier-free guidance; --guidance_scale 1 disables it.")

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        # The guider runs the two branches as two forwards on one rank, unless CFG parallel puts
        # them on two rank groups or a scale of 1 leaves one. Per-step schedules count forwards,
        # so a step's two branches must share an entry.
        guidance_scale = input_args.get("guidance_scale")
        if guidance_scale is not None and not math.isclose(guidance_scale, 1.0) and not self.config.use_cfg_parallel:
            return 2
        return 1

    def _extra_pipe_kwargs(self, input_args: dict) -> dict:
        negative_prompt = input_args.get("negative_prompt")
        return {"negative_prompt": negative_prompt} if negative_prompt else {}

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        self.pipe.guider.guidance_scale = input_args["guidance_scale"]
        return super()._run_pipe(input_args)
