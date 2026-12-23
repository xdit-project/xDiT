"""SANA-Video 2.5 (NVlabs): text to 24 fps video with synchronized 32 kHz stereo audio."""

import os
from types import SimpleNamespace

import torch

from xfuser.core.attention import registry as attention_registry
from xfuser.core.distributed import get_classifier_free_guidance_world_size, get_world_group
from xfuser.core.utils.runner_utils import log
from xfuser.core.utils.video_utils import encode_video_with_audio
from xfuser.envs import get_device
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    _parse_attention_backend,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)

SANA_VIDEO25_REPO = "Efficient-Large-Model/SANA-Video_2.5"
# Upstream's config.json names these sources for the VAEs; the repo ships neither.
_VIDEO_VAE_REPO = "Efficient-Large-Model/LTX-2.3-Diffusers"
_AUDIO_VAE_REPO = "MiniMaxAI/MiniMax-H3"
_FPS = 24
# The softmax anchor layers are the ones Ulysses shards: 16 heads of 256, from SanaVideo25Vision's defaults
# (hidden_size 4096, softmax_head_dim 256). The config checks need them before any weights are loaded; the runtime
# state reads them from the loaded model.
_SOFTMAX_HEADS = 16
_SOFTMAX_HEAD_DIM = 256


class SanaVideo25DiffusionOutput(DiffusionOutput):
    def __init__(self, videos, audio, audio_sample_rate: int, pipe_args) -> None:
        super().__init__(videos=videos, pipe_args=pipe_args)
        self.audio = audio
        self.audio_sample_rate = audio_sample_rate


@register_model(SANA_VIDEO25_REPO)
@register_model("SANA-Video-2.5")
class xFuserSanaVideo25Model(xFuserModel):
    """SANA-Video 2.5 base model: 30-step stochastic sampler with video and audio CFG."""

    checkpoint_file = "checkpoints/SANA_Video_2.5.safetensors"
    fewstep = False
    # AutoencoderKLMiniMaxH3Audio, the audio VAE, first shipped in diffusers 0.40.0 (AutoencoderKLLTX2Video earlier).
    min_diffusers_version = "0.40.0"
    # Softmax anchors 256, text cross-attention 128, audio attention 64.
    attention_head_dims = frozenset({64, 128, 256})
    attention_heads = _SOFTMAX_HEADS

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        data_parallel_degree=False,
        use_cfg_parallel=True,
        # The main backend serves the softmax anchors; text, audio and AV attention run on this one.
        cross_attention_backend=True,
        # Tiling bounds the LTX-2 video VAE's decode memory. Parallel decode is not offered: whole-tile
        # distribution is slower than one rank at 768p, and row sharding needs bands of 4 of the 24 latent rows.
        enable_tiling=True,
    )
    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=5 * _FPS,
        num_inference_steps=30,
        # Video CFG after the high-noise phase (upstream: 3 while sigma > 0.85, then 6); audio CFG stays 7.
        guidance_scale=6.0,
        flow_shift=12.0,
        negative_prompt="",
    )
    settings = ModelSettings(
        model_name=SANA_VIDEO25_REPO,
        output_name="sana_video25",
        model_output_type="video",
        fps=_FPS,
        resolution_divisor=32,
    )

    def _validate_config(self, config) -> None:
        super()._validate_config(config)
        # The base check accepts a backend that serves any of the model's head dims. Here the main backend runs
        # only the 256-wide softmax anchors; 64 and 128 always go to the cross-attention backend.
        backend = _parse_attention_backend(config.attention_backend, "attention backend")
        spec = attention_registry.find(backend) if backend is not None else None
        served = spec.accepts.head_dims() if spec is not None else None
        if served is not None and _SOFTMAX_HEAD_DIM not in served:
            raise ValueError(
                f"--attention_backend {backend.name} serves head dimension "
                f"{', '.join(str(d) for d in sorted(served))}, but it runs only SANA-Video 2.5's softmax attention, "
                f"whose head dimension is {_SOFTMAX_HEAD_DIM}. Pick a backend that serves {_SOFTMAX_HEAD_DIM}; "
                "--cross_attention_backend selects the backend of the other attention calls."
            )
        if config.enable_model_cpu_offload or config.enable_sequential_cpu_offload or config.enable_group_cpu_offload:
            raise ValueError("SANA-Video 2.5 does not support CPU offloading.")
        if config.batch_size is not None or config.dataset_path is not None:
            raise ValueError("SANA-Video 2.5 generates one clip per request and does not support batching or datasets.")

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        prompt = input_args["prompt"]
        if isinstance(prompt, list) and len(prompt) != 1:
            raise ValueError("SANA-Video 2.5 generates one clip per request; pass a single --prompt.")
        if input_args.get("input_images"):
            raise ValueError("SANA-Video 2.5 is text to video; it takes no --input_images.")
        num_frames = input_args["num_frames"]
        if num_frames is None or num_frames <= 0 or num_frames % _FPS:
            raise ValueError(
                f"SANA-Video 2.5 generates whole seconds at {_FPS} fps: --num_frames must be a positive multiple "
                f"of {_FPS} (the model card uses 120, 240 and 360 for 5, 10 and 15 s), got {num_frames}."
            )

    def preprocess_args(self, input_args: dict) -> dict:
        args = super().preprocess_args(input_args)
        if isinstance(args.get("prompt"), list):
            args["prompt"] = args["prompt"][0]
        duration = args["num_frames"] // _FPS
        if duration not in (5, 10, 15):
            log(f"SANA-Video 2.5 was trained on 5, 10 and 15 s clips; generating {duration} s.")
        return args

    def _compiles_vae_decoder(self) -> bool:
        """--use_torch_compile also compiles the LTX-2 video VAE's decoder."""
        return True

    def _vae_decoder_compile_options(self) -> dict:
        # One clip shape per request; NHWC convolutions spare MIOpen a transpose around every convolution on ROCm.
        return {"nhwc_convs": True, "static_shapes": True}

    def _checkpoint_root(self) -> str:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            self.settings.model_name, allow_patterns=[self.checkpoint_file, "text_encoder/*", "config.json"]
        )

    def _load_model(self):
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLLTX2Video, AutoencoderKLMiniMaxH3Audio
        from safetensors.torch import load_file

        from xfuser.model_executor.models.customized.sana_video25 import (
            Qwen3VLTextEncoder,
            SanaVideo25Pipeline,
            SanaVideo25Transformer,
        )

        root = self._checkpoint_root()
        device = get_device(get_world_group().local_rank)
        weights = os.path.join(root, self.checkpoint_file)

        # Build the 17B-parameter model on meta and read the weights straight onto the device.
        log(f"Loading {self.settings.model_name} ({self.checkpoint_file})")
        with init_empty_weights(include_buffers=False):
            transformer = SanaVideo25Transformer()
        if self.fewstep:
            transformer.enable_fewstep()
        missing, unexpected = transformer.load_state_dict(
            load_file(weights, device=str(device)), strict=False, assign=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"{weights} does not match the SANA-Video 2.5 module tree: {len(missing)} missing keys "
                f"(e.g. {missing[:3]}), {len(unexpected)} unexpected (e.g. {unexpected[:3]})."
            )
        transformer.eval().requires_grad_(False)

        vae_config = AutoencoderKLLTX2Video.load_config(_VIDEO_VAE_REPO, subfolder="vae")
        overrides = {}
        if "upsample_type" not in vae_config and "decoder_upsample_type" in vae_config:
            # The released LTX 2.3 config lists the upsamplers in encoder order; diffusers wants decoder order.
            overrides["upsample_type"] = tuple(reversed(vae_config["decoder_upsample_type"]))
        vae = AutoencoderKLLTX2Video.from_pretrained(
            _VIDEO_VAE_REPO, subfolder="vae", torch_dtype=torch.bfloat16, **overrides
        ).eval()
        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            _AUDIO_VAE_REPO, subfolder="audio_vae", torch_dtype=torch.float32
        ).eval()
        text_encoder = Qwen3VLTextEncoder.from_pretrained(os.path.join(root, "text_encoder"), device=device)
        return SanaVideo25Pipeline(transformer, vae, audio_vae, text_encoder, fps=_FPS)

    def _get_runtime_state_pipeline(self):
        # DiTRuntimeState reads diffusers-style fields; Ulysses shards the softmax anchors' heads.
        video = self.pipe.transformer.video
        config = SimpleNamespace(
            num_attention_heads=video.hidden_size // video.softmax_head_dim,
            attention_head_dim=video.softmax_head_dim,
            patch_size=1,
            in_channels=video.in_channels,
        )
        return SimpleNamespace(transformer=SimpleNamespace(config=config), vae_scale_factor=32)

    def _pipe_kwargs(self, input_args: dict) -> dict:
        return {
            "guidance_scale": input_args["guidance_scale"],
            "flow_shift": input_args["flow_shift"],
        }

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        from xfuser.model_executor.models.customized.sana_video25 import cfg_parallel_split

        frames, waveform = self.pipe(
            prompt=input_args["prompt"],
            negative_prompt=input_args.get("negative_prompt") or "",
            height=input_args["height"],
            width=input_args["width"],
            duration=input_args["num_frames"] // _FPS,
            num_inference_steps=input_args["num_inference_steps"],
            seed=input_args["seed"],
            cfg_split=cfg_parallel_split if get_classifier_free_guidance_world_size() > 1 else None,
            **self._pipe_kwargs(input_args),
        )
        return SanaVideo25DiffusionOutput(
            videos=[frames.cpu().numpy()],
            audio=[waveform.cpu()],
            audio_sample_rate=self.pipe.audio_sample_rate,
            pipe_args=input_args,
        )

    def save_output(self, output: DiffusionOutput) -> None:
        for index, (video, pipe_args) in enumerate(output.get_outputs()):
            output_path = f"{self.config.output_directory}/{self.get_output_name(pipe_args)}_{index}.mp4"
            encode_video_with_audio(
                torch.from_numpy(video),
                audio=output.audio[index].clamp(-1, 1),
                audio_sample_rate=output.audio_sample_rate,
                fps=self.settings.fps,
                output_path=output_path,
            )
            log(f"Output video with audio saved to {output_path}")


@register_model("SANA-Video-2.5-fewstep")
class xFuserSanaVideo25FewStepModel(xFuserSanaVideo25Model):
    """SANA-Video 2.5 few-step model: 8 or 4 steps on a fixed noise grid, without guidance."""

    checkpoint_file = "checkpoints/SANA_Video_2.5_fewstep.safetensors"
    fewstep = True
    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=True,
        data_parallel_degree=False,
        use_cfg_parallel=False,
        cross_attention_backend=True,
        # Tiling bounds the LTX-2 video VAE's decode memory. Parallel decode is not offered: whole-tile
        # distribution is slower than one rank at 768p, and row sharding needs bands of 4 of the 24 latent rows.
        enable_tiling=True,
    )
    default_input_values = DefaultInputValues(
        height=768,
        width=1344,
        num_frames=5 * _FPS,
        num_inference_steps=8,
    )
    settings = ModelSettings(
        model_name=SANA_VIDEO25_REPO,
        output_name="sana_video25_fewstep",
        model_output_type="video",
        fps=_FPS,
        resolution_divisor=32,
    )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if input_args["num_inference_steps"] not in (4, 8):
            raise ValueError(
                f"The SANA-Video 2.5 few-step model samples in 8 or 4 steps, got {input_args['num_inference_steps']}."
            )
        if input_args.get("guidance_scale") not in (None, 1.0):
            raise ValueError("The SANA-Video 2.5 few-step model samples without guidance; drop --guidance_scale.")
        if input_args.get("flow_shift") is not None:
            raise ValueError("The SANA-Video 2.5 few-step model sets its noise schedule itself; drop --flow_shift.")
        if input_args.get("negative_prompt"):
            raise ValueError("The SANA-Video 2.5 few-step model samples without guidance; drop --negative_prompt.")

    def _pipe_kwargs(self, input_args: dict) -> dict:
        return {}

    def _get_compile_warmup_steps(self, input_args: dict) -> int:
        # The sampler runs only its 8- and 4-step grids; both reach the same transformer graphs.
        return 4
