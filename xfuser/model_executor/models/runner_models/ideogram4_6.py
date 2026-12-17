from __future__ import annotations

import time
from types import SimpleNamespace

import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

from xfuser.config.args import xFuserArgs
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import GFX950
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import get_model_replica_group
from xfuser.core.utils.runner_utils import log, resize_and_crop_image
from xfuser.model_executor.models.runner_models.base_model import (
    DIFFUSERS_FROM_SOURCE,
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    prefer_mha_v4,
    register_model,
    xFuserModel,
)
from xfuser.model_executor.models.runner_models.ideogram4 import (
    IdeogramFP8LoadingMixin,
    _is_fp8_checkpoint,
    is_json_prompt,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    STANDARD_LOAD_ROUTES,
)
from xfuser.model_executor.pipelines.pipeline_ideogram4 import (
    _broadcast_object_in_group,
    _clone_generator,
)
from xfuser.model_executor.quant.targets import GemmTargets, Select

# The modular blocks that write the JSON caption, with the Qwen3-VL LM head they graft
# onto the text encoder. The LoRA they run is in each model repo's magic_prompt_lora/.
PROMPT_ENHANCER_REPO = "ideogram-ai/Ideogram-4.6-dev-prompt-enhancer"
MAGIC_PROMPT_ADAPTER = "magic_prompt"

# Ideogram46Pipeline.check_inputs refuses other sizes; checked here too so a run fails
# before the weights load.
_MIN_IMAGE_SIDE = 256
_MAX_IMAGE_SIDE = 8192
_MAX_IMAGE_PIXELS = 4096 * 4096
_MAX_ASPECT_RATIO = 6


@register_model("ideogram-ai/Ideogram-4.6-dev")
@register_model("ideogram-ai/Ideogram-4.6-dev-fp8")
@register_model("Ideogram-4.6")
class xFuserIdeogram46Model(IdeogramFP8LoadingMixin, xFuserModel):
    """Ideogram 4.6 dev: text-to-image and reference-conditioned generation in 12 steps.

    ``--input_images`` are reference images. Without ``--height``/``--width`` an edit
    keeps the first reference's size, as in diffusers. With ``--prompt_upsampling``,
    prompts that are not already Ideogram's JSON caption are rewritten into one by the
    magic-prompt LoRA (on the first rank of each model replica, then broadcast), as the
    model expects; without it, prompts are encoded as given. One pipeline call per prompt.
    """

    # Ideogram46Transformer2DModel is in diffusers main (huggingface/diffusers#15555) but no
    # release yet.
    min_diffusers_version = DIFFUSERS_FROM_SOURCE

    # From the transformer config, stated here so a Ulysses degree that cannot work is
    # refused before the download.
    attention_heads = 18
    attention_head_dims = frozenset({256})
    # The processor pads the heads to a multiple of the Ulysses degree, so 4 and 8 run too.
    supports_ulysses_head_padding = True

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        # The text encoder loads whole on every rank: the magic-prompt upsampler runs it on one
        # rank only, which a sharded encoder's collectives would hang on.
        meta_text_encoders=(),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        # The model runs without guidance; guidance_scale > 1 (for LoRAs) runs its second
        # pass after the first, with another conditioning length.
        use_cfg_parallel=False,
        gemm_formats=frozenset({"fp8", "fp4"}),
        use_fp8_comms=True,
        use_hybrid_attn_schedule=True,
        use_hybrid_gemm_schedule=True,
        fully_shard_degree=True,
        use_parallel_vae=True,
        enable_tiling=True,
        enable_slicing=True,
        supports_lora=True,
        # Opt-in: the upsampler's blocks are remote code from PROMPT_ENHANCER_REPO.
        prompt_upsampling=True,
        # The joint [prompt; references; image] attention is ~65.6k tokens at 4096², what Sol-Attn's
        # routing is for, on the hd256 rows of an aiter that has them. The prompt's KV blocks and
        # its own query rows are computed exactly.
        supports_sol_attention_backends=True,
    )
    default_input_values = DefaultInputValues(
        num_inference_steps=12,
        guidance_scale=1.0,
    )
    settings = ModelSettings(
        model_name="ideogram-ai/Ideogram-4.6-dev",
        output_name="ideogram4_6",
        model_output_type="image",
        mod_value=16,
        gemm_targets=GemmTargets(transformer=Select(roots=("transformer.layers",))),
        fsdp_strategy={"transformer": {"wrap_attrs": ["layers"]}},
    )
    # Output size of text-to-image runs, the pipeline's own default.
    default_size = 2048

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        # Ideogram-4.6 is an alias of the bf16 checkpoint.
        if config.model != "Ideogram-4.6":
            self.settings.model_name = config.model
        # Head dim 256 on gfx950: AITER's v3 kernel, the platform default, is the slowest choice.
        # MHA v4 BF16 is the fastest where the installed AITER has its 256 row; without one,
        # torch's SDPA kernel, or the memory-efficient one under ring attention, where SDPA has
        # no path.
        if GFX950.satisfied():
            mha_v4 = attention_registry.get(AttentionBackendType.AITER_BF16)
            ring = (config.ring_degree or 1) > 1
            if 256 in (mha_v4.accepts.head_dims() or ()) and not (ring and mha_v4.ring.unmet() is not None):
                prefer_mha_v4(self.settings, "auto")
            if self.settings.default_attention_backend is None:
                backend = (
                    AttentionBackendType.SDPA_EFFICIENT if (config.ring_degree or 1) > 1 else AttentionBackendType.SDPA
                )
                self.settings.default_attention_backend = backend.name

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.batch_size is not None and config.batch_size > 1:
            raise ValueError(
                "Ideogram 4.6 encodes one prompt per pipeline call, so --batch_size must be 1; "
                "prompt lists run one call per prompt."
            )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        height, width = input_args.get("height"), input_args.get("width")
        if (height is None) != (width is None):
            raise ValueError("Ideogram 4.6 needs both --height and --width, or neither.")
        if height is None:
            return
        if height % self.settings.mod_value or width % self.settings.mod_value:
            raise ValueError(
                f"Ideogram 4.6 needs --height and --width divisible by {self.settings.mod_value}, got {height}x{width}."
            )
        if (
            min(height, width) < _MIN_IMAGE_SIDE
            or max(height, width) > _MAX_IMAGE_SIDE
            or height * width > _MAX_IMAGE_PIXELS
            or max(height, width) > _MAX_ASPECT_RATIO * min(height, width)
        ):
            raise ValueError(
                f"Ideogram 4.6 does not support {height}x{width}: each side must be {_MIN_IMAGE_SIDE} to "
                f"{_MAX_IMAGE_SIDE} pixels, at most 4096x4096 pixels in total, at an aspect ratio of at most "
                f"{_MAX_ASPECT_RATIO}:1."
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

    def _load_model(self) -> DiffusionPipeline:
        from diffusers import Ideogram46Pipeline

        from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
            get_ideogram46_transformer_wrapper_class,
        )

        # settings.model_name, not config.model: the latter can be the alias Ideogram-4.6,
        # which is not a repo.
        model_id = self.settings.model_name
        transformer_class = get_ideogram46_transformer_wrapper_class()
        pipeline_kwargs = {}
        if _is_fp8_checkpoint(model_id):
            if self.loader.fsdp_meta_load() or self.loader.replicated_broadcast_load():
                transformer = self._meta_fp8_transformer(transformer_class, "transformer")
            else:
                transformer = self._load_fp8_transformer(transformer_class, model_id, "transformer")
            pipeline_kwargs["text_encoder"] = self._load_fp8_text_encoder(model_id)
        else:
            transformer = self.loader.load_transformer(transformer_class)
            te_kwargs, te_quant = self.loader.plan_text_encoders()
            pipeline_kwargs.update(te_kwargs, quantization_config=te_quant)

        pipe = Ideogram46Pipeline.from_pretrained(
            model_id,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            **pipeline_kwargs,
        )
        if self.config.lora_path:
            pipe.load_lora_weights(self.config.lora_path, weight_name=self.config.lora_weight_name)
            pipe.fuse_lora(lora_scale=self.config.lora_scale, safe_fusing=True)
            pipe.unload_lora_weights()
        return pipe

    def _load_prompt_upsampler(self, pipe, model_id: str):
        """The magic-prompt upsampler, sharing the pipeline's text encoder, on this rank's device.

        Runs the remote blocks of PROMPT_ENHANCER_REPO. The LoRA goes onto the text encoder
        switched off: it is switched on only while upsampling, as the image pipeline refuses
        to encode prompts with it on. A load that fails takes the LoRA off again and raises.
        """
        try:
            from diffusers import ModularPipeline
            from peft.tuners.tuners_utils import cast_adapter_dtype

            upsampler = ModularPipeline.from_pretrained(PROMPT_ENHANCER_REPO, trust_remote_code=True)
            upsampler.update_components(text_encoder=pipe.text_encoder)
            upsampler.load_components(
                names=["prompt_enhancer_head", "processor"], dtype=torch.bfloat16, trust_remote_code=True
            )
            # The LoRA was trained in float32, and load_adapter alone would cast it to bfloat16.
            lora = {"adapter_name": MAGIC_PROMPT_ADAPTER, "adapter_kwargs": {"subfolder": "magic_prompt_lora"}}
            pipe.text_encoder.load_adapter(model_id, **lora)
            cast_adapter_dtype(pipe.text_encoder, MAGIC_PROMPT_ADAPTER)
            pipe.text_encoder.load_adapter(model_id, **lora, hotswap=True)
            pipe.text_encoder.disable_adapters()
            upsampler.prompt_enhancer_head.to(pipe._execution_device)
        except Exception as error:
            if MAGIC_PROMPT_ADAPTER in (getattr(pipe.text_encoder, "peft_config", None) or {}):
                pipe.text_encoder.delete_adapter(MAGIC_PROMPT_ADAPTER)
            raise RuntimeError(
                f"--prompt_upsampling could not load the magic-prompt upsampler from {PROMPT_ENHANCER_REPO} "
                f"(needs peft): {error}"
            ) from error
        # The first rank of each replica loads it, and the default logger only speaks from the last rank.
        log(
            "Loaded the magic-prompt upsampler: prompts that are not JSON captions are upsampled.",
            log_from_all_processes=True,
        )
        return upsampler

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        self._setup_prompt_upsampler()

    def _setup_prompt_upsampler(self) -> None:
        """Load the upsampler on the first rank of each model replica, the one that runs it.

        After placement, when the replica group exists. Every rank of the replica learns
        whether the load succeeded, so they agree on whether prompts are upsampled.
        """
        self._prompt_upsampler = None
        self._upsamples_prompts = False
        if not self.config.prompt_upsampling:
            return

        def load():
            self._prompt_upsampler = self._load_prompt_upsampler(self.pipe, self.settings.model_name)
            return True

        self._upsamples_prompts = self._on_replica_leader(load, "Loading the prompt upsampler")

    @staticmethod
    def _on_replica_leader(fn, what: str):
        """``fn()`` on the first rank of this model replica, its result on every rank.

        If it raises there, the other ranks raise too, instead of waiting for a broadcast.
        """
        try:
            replica = get_model_replica_group()
        except AssertionError:
            replica = None
        result, failure = None, None
        if replica is None or replica.rank_in_group == 0:
            try:
                result = fn()
            except Exception as error:
                failure = error
        if replica is not None and replica.world_size > 1:
            reason = None if failure is None else f"{type(failure).__name__}: {failure}"
            result, reason = _broadcast_object_in_group((result, reason), replica)
            if reason is not None and failure is None:
                raise RuntimeError(f"{what} failed on the first rank of this model replica: {reason}")
        if failure is not None:
            raise failure
        return result

    def _get_runtime_state_pipeline(self):
        # The transformer takes tokens the pipeline already packed 2x2, so it has no
        # patch_size; runtime state reads one, and the 16-pixel token grid. It also checks the
        # heads against the Ulysses degree: report the count the processor pads them to.
        config = self.pipe.transformer.config
        ulysses_degree = self.config.ulysses_degree or 1
        return SimpleNamespace(
            transformer=SimpleNamespace(
                config=SimpleNamespace(
                    patch_size=1,
                    in_channels=config.in_channels,
                    num_attention_heads=-(-config.num_attention_heads // ulysses_degree) * ulysses_degree,
                    attention_head_dim=config.attention_head_dim,
                )
            ),
            vae_scale_factor=self.pipe.vae_scale_factor * self.pipe.patch_size,
        )

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        # Per-step schedules count forwards; guidance (a scale other than 1, as the pipeline
        # tests it) adds the negative prompt's forward to every step.
        return 2 if input_args["guidance_scale"] != 1.0 else 1

    def _prefer_blockwise_compile(self) -> bool:
        # The forward reads the packed layout from the indicator on the host once per call, and
        # shards and gathers the sequence around the blocks: that glue stays eager.
        return True

    def _upsample_prompt(self, prompt: str, height: int, width: int, images: list, generator) -> str:
        """The JSON caption of ``prompt``, written on the first rank of this model replica.

        Each replica's ranks run the same request, so the others receive its caption.
        The upsampler draws its seed from a copy of ``generator``, so the image noise
        does not depend on whether the prompt was upsampled.
        """

        def caption():
            start = time.perf_counter()
            text_encoder = self.pipe.text_encoder
            text_encoder.enable_adapters()
            try:
                call = {"prompt": prompt, "generator": _clone_generator(generator), "output": "prompt"}
                if images:
                    call["reference_images"] = images
                else:
                    call.update(height=height, width=width)
                result = self._prompt_upsampler(**call)[0]
            finally:
                text_encoder.disable_adapters()
            # This rank alone upsamples, and the default logger only speaks from the last rank.
            log(f"Upsampled the prompt in {time.perf_counter() - start:.2f} s: {result}", log_from_all_processes=True)
            return result

        return self._on_replica_leader(caption, "Prompt upsampling")

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        from diffusers.utils import is_opencv_available

        prompts = input_args["prompt"]
        if isinstance(prompts, str):
            prompts = [prompts]
        images = input_args.get("input_images") or []
        # Snapback restores the pixels an edit left unchanged from the reference, which needs OpenCV.
        snapback = is_opencv_available()
        if images and not snapback:
            log("opencv-python is not installed: edits run without snapback.")
        if input_args.get("max_sequence_length") is not None:
            self.pipe.register_to_config(max_sequence_length=input_args["max_sequence_length"])

        outputs, args_per_image = [], []
        for prompt in prompts:
            generator = self._make_generator(input_args["seed"])
            if self._upsamples_prompts and not is_json_prompt(prompt):
                prompt = self._upsample_prompt(
                    prompt, input_args.get("height"), input_args.get("width"), images, generator
                )
            try:
                image = self.pipe(
                    prompt=prompt,
                    reference_images=[images] if images else None,
                    height=input_args.get("height"),
                    width=input_args.get("width"),
                    num_inference_steps=input_args["num_inference_steps"],
                    guidance_scale=input_args["guidance_scale"],
                    negative_prompt=input_args.get("negative_prompt") or "",
                    snapback=snapback,
                    generator=generator,
                    output_type=input_args.get("output_type", "pil"),
                ).images[0]
            finally:
                # The per-call cache holds this prompt's conditioning, (batch, packed length, 53248)
                # text features among it: free it before the next prompt.
                self.pipe.transformer.release_step_constants()
            outputs.append(image)
            # Edits take the reference's size unless told otherwise.
            size = {"height": image.height, "width": image.width} if hasattr(image, "height") else {}
            args_per_image.append({**input_args, "prompt": prompt, **size})
        return DiffusionOutput(images=outputs, pipe_args=args_per_image)
