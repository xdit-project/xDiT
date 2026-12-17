from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

from xfuser.core.utils.runner_utils import log
from xfuser.core.utils.video_utils import encode_video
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


class _Kandinsky6Model(xFuserModel):
    """Kandinsky 6.0 TI2VA: text or text+image to video with synchronized audio.

    With ``--input_images`` the first image conditions the first frame (image-to-video+audio);
    the pipeline resizes and center-crops it to the requested size.
    """

    # Kandinsky6TI2VAPipeline is in diffusers main but in no release yet.
    min_diffusers_version = DIFFUSERS_FROM_SOURCE

    # Video blocks have 32 heads of 128 and run Ulysses; the audio blocks (16 heads of 128)
    # and the text blocks are whole on every rank.
    attention_heads = 32
    attention_head_dims = frozenset({128})

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        use_cfg_parallel=False,
        enable_tiling=True,
        enable_slicing=True,
        use_parallel_vae=True,
    )
    settings = ModelSettings(
        model_output_type="video",
        fps=24,
        # VAE stride 8 times the 2x2 patch.
        resolution_divisor=16,
        # The block lists --use_torch_compile compiles one by one. No dtype: the timestep
        # embeddings and modulation layers stay in float32, as diffusers loads them.
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": [
                    "video_text_transformer_blocks",
                    "audio_text_transformer_blocks",
                    "visual_transformer_blocks",
                ],
            },
        },
    )

    def _customize_settings(self, config) -> None:
        super()._customize_settings(config)
        # Head dim 128 on gfx950: AITER MHA v4 is the fastest dense BF16 attention.
        prefer_mha_v4(self.settings, "auto")

    def _load_model(self) -> DiffusionPipeline:
        from xfuser.model_executor.models.transformers.transformer_kandinsky6 import (
            xFuserKandinsky6Transformer3DWrapper,
        )
        from xfuser.model_executor.pipelines.pipeline_kandinsky6 import xFuserKandinsky6TI2VAPipeline

        transformer = self.loader.load_transformer(xFuserKandinsky6Transformer3DWrapper, torch_dtype=torch.bfloat16)
        return xFuserKandinsky6TI2VAPipeline.from_pretrained(
            self.settings.model_name,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            **self.loader.checkpoint_request().from_pretrained_kwargs(),
        )

    def _get_runtime_state_pipeline(self):
        # The transformer config has no head count, head dim or in_channels; report the video
        # stream's, which is the one sequence parallelism shards.
        config = self.pipe.transformer.config
        return SimpleNamespace(
            transformer=SimpleNamespace(
                config=SimpleNamespace(
                    num_attention_heads=config.model_dim // sum(config.axes_dims),
                    attention_head_dim=sum(config.axes_dims),
                    patch_size=config.patch_size[-1],
                    in_channels=2 * config.in_visual_dim + 1 if config.visual_cond else config.in_visual_dim,
                )
            ),
            vae_scale_factor=self.pipe.vae_scale_factor_spatial,
        )

    def _prefer_blockwise_compile(self) -> bool:
        # The forward builds the text mask metadata (a host sync) and shards the video
        # outside the block loop; the blocks themselves compile without breaks.
        return True

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        images = input_args.get("input_images") or []
        if len(images) > 1:
            raise ValueError(f"Kandinsky 6.0 takes at most one input image, got {len(images)}.")

    def _extra_pipe_kwargs(self, input_args: dict) -> dict:
        return {}

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        images = input_args.get("input_images") or []
        output = self.pipe(
            prompt=input_args["prompt"],
            image=images[0] if images else None,
            height=input_args["height"],
            width=input_args["width"],
            num_frames=input_args["num_frames"],
            frame_rate=self.settings.fps,
            num_inference_steps=input_args["num_inference_steps"],
            guidance_scale=input_args["guidance_scale"],
            generator=self._make_generator(input_args["seed"]),
            output_type="np",
            **self._extra_pipe_kwargs(input_args),
        )
        video = SimpleNamespace(frames=output.frames, audio=output.audio)
        return DiffusionOutput(videos=video, pipe_args=input_args)

    def save_output(self, output: DiffusionOutput) -> None:
        sample_rate = self.pipe.audio_sample_rate
        for i, (video, pipe_args) in enumerate(output.get_outputs()):
            frames, audio = video.frames, video.audio
            output_path = f"{self.config.output_directory}/{self.get_output_name(pipe_args)}_{i}.mp4"
            for j, clip in enumerate(frames):
                path = output_path if len(frames) == 1 else output_path.replace(".mp4", f"_{j}.mp4")
                # The vocoder writes mono; the encoder takes stereo.
                waveform = torch.from_numpy(np.asarray(audio[j])).float()[None].repeat(2, 1)
                encode_video(
                    clip, fps=self.settings.fps, output_path=path, audio=waveform, audio_sample_rate=sample_rate
                )
                log(f"Output video saved to {path}")


@register_model("kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers")
@register_model("Kandinsky-6.0-Pro-distill")
class xFuserKandinsky6ProDistillModel(_Kandinsky6Model):
    """Kandinsky 6.0 Pro distilled: 10 PiFlow steps without classifier-free guidance."""

    default_input_values = DefaultInputValues(
        height=480,
        width=864,
        num_frames=121,
        num_inference_steps=10,
        guidance_scale=1.0,
    )
    settings = replace(
        _Kandinsky6Model.settings,
        model_name="kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
        output_name="kandinsky6_pro_distill",
    )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        guidance_scale = input_args.get("guidance_scale")
        if guidance_scale is not None and guidance_scale != 1.0:
            raise ValueError(
                f"Kandinsky 6.0 Pro distill runs without guidance; guidance_scale must be 1.0, got {guidance_scale}."
            )


@register_model("kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers")
@register_model("Kandinsky-6.0-Pro")
class xFuserKandinsky6ProModel(_Kandinsky6Model):
    """Kandinsky 6.0 Pro: 50 flow-matching steps with classifier-free guidance.

    ``--use_cfg_parallel`` runs the conditional and unconditional branches on two rank groups.
    ``--negative_prompt`` sets the unconditional branch's prompt (the pipeline's default
    negative prompt otherwise).
    """

    capabilities = replace(_Kandinsky6Model.capabilities, use_cfg_parallel=True)
    default_input_values = DefaultInputValues(
        height=480,
        width=864,
        num_frames=121,
        num_inference_steps=50,
        guidance_scale=5.0,
    )
    settings = replace(
        _Kandinsky6Model.settings,
        model_name="kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers",
        output_name="kandinsky6_pro",
    )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        guidance_scale = input_args.get("guidance_scale")
        # The pipeline runs the unconditional branch only above a scale of 1.
        if self.config.use_cfg_parallel and guidance_scale is not None and guidance_scale <= 1.0:
            raise ValueError("--use_cfg_parallel needs classifier-free guidance; --guidance_scale 1 disables it.")

    def _calculate_hybrid_attention_step_multiplier(self, input_args: dict) -> int:
        # Without CFG parallel each step runs the conditional and the unconditional forward on one
        # rank; per-step schedules count forwards, so a step's two branches share an entry.
        guidance_scale = input_args.get("guidance_scale")
        if guidance_scale is not None and guidance_scale > 1.0 and not self.config.use_cfg_parallel:
            return 2
        return 1

    def _extra_pipe_kwargs(self, input_args: dict) -> dict:
        negative_prompt = input_args.get("negative_prompt")
        return {"negative_prompt": negative_prompt} if negative_prompt else {}
