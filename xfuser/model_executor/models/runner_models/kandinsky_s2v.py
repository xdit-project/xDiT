"""Kandinsky S2V 1.0: one reference image and a speech recording to a talking video."""

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from xfuser.core.utils.runner_utils import log
from xfuser.core.utils.video_utils import encode_video
from xfuser.model_executor.models.runner_models.base_model import (
    DIFFUSERS_FROM_SOURCE,
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)

_SAMPLE_RATE = 16000
_BASE = DefaultInputValues(num_inference_steps=50, guidance_scale=3.0)
_DISTILL = DefaultInputValues(num_inference_steps=16, guidance_scale=1.0)


def _settings(variant: str) -> ModelSettings:
    return ModelSettings(
        model_name=f"kandinskylab/Kandinsky-S2V-1.0-{variant}-Diffusers",
        output_name="kandinsky_s2v_" + variant.lower().replace("-", "_"),
        model_output_type="video",
        fps=25,
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["text_transformer_blocks", "audio_transformer_blocks", "visual_transformer_blocks"]
            }
        },
    )


class _KandinskyS2VModel(xFuserModel):
    min_diffusers_version = DIFFUSERS_FROM_SOURCE
    capabilities = ModelCapabilities(
        data_parallel_degree=False,
        use_cfg_parallel=True,
        use_parallel_vae=True,
        enable_tiling=True,
        enable_slicing=False,
    )
    default_input_values = _BASE
    distilled = False

    def _validate_config(self, config):
        super()._validate_config(config)
        if config.batch_size:
            raise ValueError("Kandinsky S2V processes one speech recording at a time. Omit --batch_size.")
        if config.enable_sequential_cpu_offload or config.enable_group_cpu_offload:
            raise ValueError("Kandinsky S2V uses --enable_model_cpu_offload for modular pipeline offloading.")
        size = (config.ulysses_degree or 1) * (config.ring_degree or 1)
        if 32 % size:
            raise ValueError("Kandinsky S2V sequence parallel degree must divide the 32 latent frames per chunk.")

    def _validate_args(self, input_args):
        if len(input_args.get("input_images") or []) != 1:
            raise ValueError("Kandinsky S2V requires exactly one reference image via --input_images.")
        if not input_args.get("input_audio"):
            raise ValueError("Kandinsky S2V requires a speech file via --input_audio.")
        prompt = input_args.get("prompt")
        if isinstance(prompt, list) and len(prompt) > 1:
            raise ValueError("Kandinsky S2V accepts a single prompt.")
        negative = input_args.get("negative_prompt")
        if negative is not None and (not isinstance(negative, str) or not negative.strip()):
            raise ValueError("Kandinsky S2V expects one non-empty negative prompt or no --negative_prompt.")
        if self.distilled and (negative is not None or input_args["guidance_scale"] != 1.0):
            raise ValueError("Kandinsky S2V distill requires guidance_scale=1.0 and no negative prompt.")
        if not math.isfinite(input_args["guidance_scale"]):
            raise ValueError("Kandinsky S2V requires a finite guidance_scale.")
        if self.config.use_cfg_parallel and input_args["guidance_scale"] <= 1:
            raise ValueError("Kandinsky S2V --use_cfg_parallel requires guidance_scale > 1.")
        if input_args["num_inference_steps"] < (1 if self.distilled else 2):
            raise ValueError("Kandinsky S2V requires at least one denoising step (two schedule points for base).")
        height, width = input_args.get("height"), input_args.get("width")
        if (height is None) != (width is None) or (
            height is not None and any(x < 64 or x % 16 for x in (height, width))
        ):
            raise ValueError("Pass both height and width as multiples of 16 (at least 64), or omit both.")

    def preprocess_args(self, input_args):
        if input_args.get("num_frames") is not None:
            raise ValueError("Kandinsky S2V derives num_frames from --input_audio. Omit --num_frames.")
        if input_args.get("dataset_path"):
            raise ValueError("Kandinsky S2V does not support dataset input.")
        args = super().preprocess_args(input_args)
        try:
            from diffusers.modular_pipelines.kandinsky_s2v.modular_pipeline import DEFAULT_PROMPT, select_resolution
        except ImportError as exc:
            raise ImportError("Kandinsky S2V requires Diffusers with the Kandinsky S2V modular pipelines.") from exc
        try:
            import librosa
        except ImportError as exc:
            raise ImportError("Install librosa to load speech recordings for Kandinsky S2V.") from exc

        prompt = args.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else None
        args["prompt"] = prompt if prompt and prompt.strip() else DEFAULT_PROMPT
        if args.get("height") is None:
            args["height"], args["width"] = select_resolution(args["input_images"][0])
        waveform, _ = librosa.load(args["input_audio"], sr=_SAMPLE_RATE, mono=True)
        if len(waveform) * self.settings.fps < _SAMPLE_RATE or not np.isfinite(waveform).all():
            raise ValueError("Kandinsky S2V needs at least 40 ms of finite audio samples.")
        # Immutable float32 samples are shared across the runner's warmup deep copies.
        args["input_audio"] = waveform.tobytes()
        return args

    def _load_model(self):
        from diffusers import ComponentsManager, ModularPipeline
        from diffusers.models.transformers.transformer_kandinsky_s2v import KandinskyS2VTransformer3DModel

        from xfuser.model_executor.models.transformers.transformer_kandinsky_s2v import (
            xFuserKandinskyS2VAttnProcessor,
            xFuserKandinskyS2VTransformer3DWrapper,
        )

        self.manager = ComponentsManager() if self.config.enable_model_cpu_offload else None
        pipe = ModularPipeline.from_pretrained(
            self.settings.model_name, components_manager=self.manager, **self.loader.checkpoint_request().hub_kwargs()
        )
        shard = (self.config.ulysses_degree or 1) * (self.config.ring_degree or 1) > 1
        cls = xFuserKandinskyS2VTransformer3DWrapper if shard else KandinskyS2VTransformer3DModel
        transformer = self.loader.load_transformer(cls, torch_dtype=torch.bfloat16)
        for block in transformer.visual_transformer_blocks:
            block.self_attention.set_processor(xFuserKandinskyS2VAttnProcessor())
        pipe.update_components(transformer=transformer)
        pipe.load_components(dtype=torch.bfloat16)
        if self.config.use_cfg_parallel:
            from xfuser.model_executor.pipelines.guiders import xFuserCFGParallelGuidance

            pipe.update_components(guider=xFuserCFGParallelGuidance.from_config(pipe.guider.config))
        return pipe

    def _enable_cpu_offload(self):
        if self.manager is not None:
            device = self._local_onload_device()
            # Leave half the device for activations, attention and VAE decoding.
            reserve = torch.cuda.get_device_properties(device).total_memory // (2 * 1024**2)
            log(f"Enabling model CPU offload on {device} with a {reserve} MiB reserve.")
            self.manager.enable_auto_cpu_offload(device=device, memory_reserve_margin=f"{reserve}MiB")

    def _get_runtime_state_pipeline(self):
        config = self.pipe.transformer.config
        head_dim = sum(config.axes_dims)
        return SimpleNamespace(
            transformer=SimpleNamespace(
                config=SimpleNamespace(
                    num_attention_heads=config.model_dim // head_dim,
                    attention_head_dim=head_dim,
                    patch_size=config.patch_size[-1],
                    in_channels=config.in_visual_dim,
                )
            ),
            vae_scale_factor=8,
        )

    def _prefer_blockwise_compile(self):
        return True

    def _run_pipe(self, input_args):
        kwargs = {}
        if not self.distilled:
            scale = input_args["guidance_scale"]
            if self.pipe.guider.config.guidance_scale != scale:
                self.pipe.update_components(guider=self.pipe.guider.new(guidance_scale=scale))
            if input_args.get("negative_prompt"):
                kwargs["negative_prompt"] = input_args["negative_prompt"]

        frames = self.pipe(
            image=input_args["input_images"][0],
            audio=np.frombuffer(input_args["input_audio"], dtype=np.float32),
            prompt=input_args["prompt"],
            height=input_args["height"],
            width=input_args["width"],
            num_inference_steps=input_args["num_inference_steps"],
            generator=self._make_generator(input_args["seed"]),
            output_type="np",
            output="videos",
            **kwargs,
        )
        return DiffusionOutput(videos=frames, pipe_args=input_args)

    def save_output(self, output):
        for i, (clip, args) in enumerate(output.get_outputs()):
            path = Path(self.config.output_directory) / f"{self.get_output_name(args)}_{i}.mp4"
            # The AAC encoder expects two channels even for mono speech.
            mono = np.frombuffer(args["input_audio"], dtype=np.float32)
            audio = torch.from_numpy(np.stack((mono, mono)))
            encode_video(
                clip, fps=self.settings.fps, output_path=str(path), audio=audio, audio_sample_rate=_SAMPLE_RATE
            )
            log(f"Output video saved to {path}")


@register_model("kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers")
@register_model("Kandinsky-S2V-1.0-Lite")
class xFuserKandinskyS2VLiteModel(_KandinskyS2VModel):
    attention_heads = 28
    attention_head_dims = frozenset({64})
    settings = _settings("Lite")


@register_model("kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers")
@register_model("Kandinsky-S2V-1.0-Pro")
class xFuserKandinskyS2VProModel(_KandinskyS2VModel):
    attention_heads = 32
    attention_head_dims = frozenset({128})
    settings = _settings("Pro")


@register_model("kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers")
@register_model("Kandinsky-S2V-1.0-Lite-distill")
class xFuserKandinskyS2VLiteDistillModel(xFuserKandinskyS2VLiteModel):
    capabilities = replace(_KandinskyS2VModel.capabilities, use_cfg_parallel=False)
    distilled = True
    default_input_values = _DISTILL
    settings = _settings("Lite-distill")


@register_model("kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers")
@register_model("Kandinsky-S2V-1.0-Pro-distill")
class xFuserKandinskyS2VProDistillModel(xFuserKandinskyS2VProModel):
    capabilities = replace(_KandinskyS2VModel.capabilities, use_cfg_parallel=False)
    distilled = True
    default_input_values = _DISTILL
    settings = _settings("Pro-distill")
