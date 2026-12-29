import json
import torch
from diffusers import UniPCMultistepScheduler
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

from xfuser.model_executor.models.runner_models.base_model import (
    ModelSettings,
    xFuserModel,
    register_model,
    ModelCapabilities,
    DefaultInputValues,
    DiffusionOutput,
)
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.utils.runner_utils import log, resize_and_crop_image
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadSupport,
    STANDARD_LOAD_ROUTES,
)
from xfuser.model_executor.models.runner_models.cosmos3_interface import Cosmos3TypedModel

# Only full-precision attention backends produce correct results on Cosmos3.
# Quantized backends (FP8, MXFP4, MLA) cause >50% relative error per layer
# due to extreme K/V dynamic range mismatch in the MoT attention.
COSMOS3_SUPPORTED_ATTN_BACKENDS = frozenset(
    {
        AttentionBackendType.AITER,
        AttentionBackendType.SDPA,
        AttentionBackendType.SDPA_MATH,
        AttentionBackendType.SDPA_EFFICIENT,
        AttentionBackendType.SDPA_FLASH,
        AttentionBackendType.FLASH,
        AttentionBackendType.FLASH_3,
        AttentionBackendType.FLASH_4,
    }
)


COSMOS3_FSDP_STRATEGY = {
    "transformer": {
        "wrap_attrs": ["layers"],
        "dtype": torch.bfloat16,
    },
}


@register_model("nvidia/Cosmos3-Super")
@register_model("Cosmos3-Super")
class xFuserCosmos3SuperModel(Cosmos3TypedModel, xFuserModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 64
    # KV heads remain compact through the Ulysses exchange.
    attention_kv_heads = 8

    # diffusers 0.39.0 is the first release with pipeline_cosmos3_omni.
    min_diffusers_version = "0.39.0"

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=(),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )
    supported_attn_backends = COSMOS3_SUPPORTED_ATTN_BACKENDS
    unsupported_attn_backend_reason = (
        "Quantized attention backends produce >50% relative error on this model "
        "due to extreme K/V dynamic range mismatch in the MoT attention."
    )
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        fully_shard_degree=True,
        use_cfg_parallel=True,
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        use_fp8_gemms=True,
        use_fp4_gemms=True,
        enable_slicing=True,
        enable_tiling=True,
    )
    default_input_values = DefaultInputValues(
        height=720,
        width=1280,
        num_frames=189,
        num_inference_steps=35,
        guidance_scale=6.0,
        flow_shift=10.0,
    )
    settings = ModelSettings(
        model_name="nvidia/Cosmos3-Super",
        output_name="cosmos3_super",
        tiny_vae="taew2_2",
        model_output_type="video",
        fps=24,
        mod_value=16,
        fp8_gemm_module_list=["transformer.layers"],
        fp4_gemm_module_list=["transformer.layers"],
        fp8_precision_overrides=tuple(f"{i}." for i in list(range(10)) + list(range(54, 64))),
        fsdp_strategy=COSMOS3_FSDP_STRATEGY,
    )

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.models.transformers.transformer_cosmos3 import (
            get_cosmos3_transformer_wrapper_class,
        )
        from xfuser.model_executor.pipelines.pipeline_cosmos3_omni import (
            get_cosmos3_pipeline_class,
        )

        xFuserCosmos3OmniTransformerWrapper = get_cosmos3_transformer_wrapper_class()

        transformer = self.loader.load_transformer(xFuserCosmos3OmniTransformerWrapper)

        xFuserCosmos3OmniPipeline = get_cosmos3_pipeline_class()

        pipe = xFuserCosmos3OmniPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            enable_safety_checker=False,
            **self._tiny_vae_kwargs(dtype=torch.bfloat16),
        )
        return pipe

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        # Cosmos3 expects JSON-formatted prompts for best quality. A prompt flag can name
        # a .json file; the prompt is then the serialized contents of that file.
        for key in ("prompt", "negative_prompt"):
            args[key] = _read_json_prompts(args.get(key))
        return args

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompt = input_args.get("prompt", "")
        negative_prompt = input_args.get("negative_prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        if isinstance(negative_prompt, list):
            negative_prompt = negative_prompt[0] if negative_prompt else ""

        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=input_args["height"],
            width=input_args["width"],
            num_frames=input_args["num_frames"],
            num_inference_steps=input_args["num_inference_steps"],
            guidance_scale=input_args["guidance_scale"],
            fps=float(input_args.get("fps") or self.settings.fps),
            enable_sound=False,
            generator=self._make_generator(input_args["seed"]),
            output_type="np",
            add_resolution_template=False,
            add_duration_template=False,
        )
        if "image" in input_args and input_args["image"] is not None:
            kwargs["image"] = input_args["image"]
        output = self.pipe(**kwargs)
        return DiffusionOutput(videos=output.video, pipe_args=input_args)

    def _preprocess_args_images(self, input_args: dict) -> dict:
        input_args = super()._preprocess_args_images(input_args)
        images = input_args.get("input_images", [])
        if images:
            image = images[0]
            width, height = input_args["width"], input_args["height"]
            if input_args.get("resize_input_images", False):
                image = resize_and_crop_image(
                    image,
                    target_height=height,
                    target_width=width,
                    mod_value=self.settings.mod_value,
                )
            input_args["image"] = image
        return input_args

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        super()._post_load_and_state_initialization(input_args)
        flow_shift = input_args.get("flow_shift", 10.0)
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        log(f"Scheduler set to UniPCMultistepScheduler with flow_shift={flow_shift}")
        if self.config.fully_shard_degree > 1:
            if hasattr(self.pipe.transformer, "_patch_time_embedder_for_fsdp"):
                self.pipe.transformer._patch_time_embedder_for_fsdp()


def _read_json_prompts(prompt):
    """``prompt``, with each prompt that names a .json file replaced by the serialized file contents."""
    if isinstance(prompt, list):
        return [_read_json_prompts(item) for item in prompt]
    if isinstance(prompt, str) and prompt.endswith(".json"):
        with open(prompt, "r", encoding="utf-8") as f:
            return json.dumps(json.load(f))
    return prompt


@register_model("nvidia/Cosmos3-Nano")
@register_model("Cosmos3-Nano")
class xFuserCosmos3NanoModel(xFuserCosmos3SuperModel):
    # From the registered checkpoint's transformer config.
    attention_heads = 32
    # KV heads remain compact through the Ulysses exchange.
    attention_kv_heads = 8

    load_support = LoadSupport(
        meta_transformers=("transformer",),
        meta_text_encoders=(),
        replicated_meta=True,
        routes=STANDARD_LOAD_ROUTES,
    )

    settings = ModelSettings(
        model_name="nvidia/Cosmos3-Nano",
        output_name="cosmos3_nano",
        tiny_vae="taew2_2",
        model_output_type="video",
        fps=24,
        mod_value=16,
        fp8_gemm_module_list=["transformer.layers"],
        fp4_gemm_module_list=["transformer.layers"],
        fsdp_strategy=COSMOS3_FSDP_STRATEGY,
    )
