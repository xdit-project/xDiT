"""MAGI-2 Preview joint audio/video generation from its upstream checkpoint."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import get_world_group
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)


@register_model("sand-ai/MAGI-2-preview")
@register_model("MAGI-2-preview")
class xFuserMagi2PreviewUSPModel(xFuserModel):
    resolution = "540p"
    attention_heads = 24
    attention_head_dims = frozenset({128})
    supported_attn_backends = frozenset({AttentionBackendType.SDPA_FLASH, AttentionBackendType.CUDNN})
    capabilities = ModelCapabilities(data_parallel_degree=False, use_vae_channels_last_format=False)
    settings = ModelSettings(
        model_name="sand-ai/MAGI-2-preview",
        output_name="magi2_preview",
        model_output_type="video",
        fps=12.5,
        resolution_divisor=16,
        default_attention_backend="SDPA_FLASH",
    )
    default_input_values = DefaultInputValues(
        height=512,
        width=896,
        num_frames=125,
        num_inference_steps=100,
        guidance_scale=5.0,
        guidance_scale_2=7.0,
        flow_shift=7.0,
    )

    def __new__(cls, config):
        # The original checkpoint ID also accepted a user-supplied native configuration.
        if config.model == "sand-ai/MAGI-2-preview" and os.environ.get("MAGI2_CONFIG"):
            from .magi2 import xFuserMagi2PreviewModel

            return xFuserMagi2PreviewModel(config)
        return super().__new__(cls)

    def _validate_config(self, config):
        super()._validate_config(config)
        if 48 % (config.ulysses_degree * config.ring_degree):
            raise ValueError(
                "MAGI-2 Preview needs a sequence parallel degree that divides its 48-token packing alignment"
            )
        if config.batch_size is not None or config.dataset_path is not None:
            raise ValueError("MAGI-2 Preview generates one video per request")
        if (
            config.use_torch_compile
            or config.enable_model_cpu_offload
            or config.enable_sequential_cpu_offload
            or config.enable_group_cpu_offload
        ):
            raise ValueError("MAGI-2 Preview uses its upstream compiler and component offload configuration")

    def _validate_args(self, args):
        super()._validate_args(args)
        if args["num_frames"] != self.default_input_values.num_frames:
            raise ValueError(f"{self.settings.model_name} requires --num_frames {self.default_input_values.num_frames}")
        if isinstance(args["prompt"], list) and len(args["prompt"]) != 1:
            raise ValueError("Pass one prompt to MAGI-2 Preview")
        if len(args.get("input_images") or []) > 1:
            raise ValueError("Pass at most one image for MAGI-2 Preview image-to-video generation")

    def _load_model(self):
        from xfuser.model_executor.models.customized.magi2 import load_preview_pipeline

        pipeline = load_preview_pipeline(
            get_world_group().world_size, self.config.attention_backend or "SDPA_FLASH", resolution=self.resolution
        )
        self._default_negative_prompt = pipeline.evaluator.inference_engine.negative_prompt
        return pipeline

    def _get_runtime_state_pipeline(self):
        config = self.pipe.config.arch_config
        return SimpleNamespace(
            transformer=SimpleNamespace(
                config=SimpleNamespace(
                    num_attention_heads=self.attention_heads,
                    attention_head_dim=config.head_dim,
                    patch_size=1,
                    in_channels=config.video_in_channels,
                )
            ),
            vae_scale_factor=self.pipe.config.evaluation_config.vae_stride[1],
        )

    def _post_load_and_state_initialization(self, input_args):
        # Magi2Pipeline has already placed the local EP slices and installed the
        # component-specific offload policies used by its inference engine.
        pass

    def _stage_sizes(self, input_args):
        return dict(preview_width=input_args["width"], preview_height=input_args["height"])

    def _run_pipe(self, input_args):
        engine = self.pipe.evaluator.inference_engine
        engine.cfg_config.video_txt_guidance_scale = input_args["guidance_scale"]
        engine.cfg_config.audio_txt_guidance_scale = input_args["guidance_scale_2"]
        engine.shift = input_args["flow_shift"]
        negative_prompt = input_args.get("negative_prompt")
        engine.negative_prompt = self._default_negative_prompt if negative_prompt is None else negative_prompt
        torch.manual_seed(input_args["seed"])
        torch.cuda.manual_seed_all(input_args["seed"])
        prompt = input_args["prompt"]
        images = input_args.get("input_images")
        video, audio = engine.evaluate(
            prompt=prompt[0] if isinstance(prompt, list) else prompt,
            image=images[0] if images else None,
            seconds=10.0,
            **self._stage_sizes(input_args),
            br_num_inference_steps=input_args["num_inference_steps"],
        )
        output = DiffusionOutput(videos=[video] if video is not None else [], pipe_args=input_args)
        output.audio = audio
        return output

    def save_output(self, output):
        for video, args in output.get_outputs():
            prefix = str(Path(self.config.output_directory) / self.get_output_name(args))
            evaluator = self.pipe.evaluator
            evaluator._save_video(video, prefix, seconds=10.0, output_fps=self.settings.fps)
            if output.audio is not None:
                evaluator._mux_audio(prefix, output.audio, evaluator.inference_engine.audio_vae.sample_rate)
                # Upstream leaves the WAV behind when FFmpeg fails to merge audio into the MP4.
                if Path(f"{prefix}_audio.wav").exists():
                    raise RuntimeError(f"MAGI-2 failed to mux audio into {prefix}.mp4")
            video_path = Path(f"{prefix}.mp4")
            if not video_path.is_file() or video_path.stat().st_size == 0:
                raise RuntimeError(f"MAGI-2 did not write a nonempty video at {video_path}")


@register_model("MAGI-2-preview-1080p")
class xFuserMagi2RefinedModel(xFuserMagi2PreviewUSPModel):
    """Run the released 100-step Preview and five-step windowed Refiner."""

    resolution = "1080p"
    attention_kv_heads = 8
    capabilities = replace(xFuserMagi2PreviewUSPModel.capabilities, ring_degree=False)
    settings = replace(
        xFuserMagi2PreviewUSPModel.settings, model_name="MAGI-2-preview-1080p", output_name="magi2_refined", fps=25
    )
    default_input_values = replace(
        xFuserMagi2PreviewUSPModel.default_input_values, height=1088, width=1920, num_frames=249
    )

    def _validate_args(self, args):
        super()._validate_args(args)
        if (args["width"], args["height"]) != (1920, 1088):
            raise ValueError("The released Refiner preset requires --width 1920 --height 1088")

    def _stage_sizes(self, input_args):
        return dict(
            preview_width=896,
            preview_height=512,
            refiner_width=input_args["width"],
            refiner_height=input_args["height"],
            magi2_refiner_num_inference_steps=self.pipe.config.evaluation_config.magi2_refiner_num_inference_steps,
        )
