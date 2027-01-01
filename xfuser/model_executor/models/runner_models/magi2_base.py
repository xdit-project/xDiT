"""MAGI-2 (sand-ai/MAGI-2): text or text + first frame to video with synchronized audio.

The model code in ``xfuser.model_executor.models.customized.magi2_base`` and the weights are under the MAGI Model Community
License Agreement, which restricts commercial use; see the LICENSE file there. MAGI-2-preview is a different, smaller
model with its own runners (magi2.py on ROCm, magi2_usp.py on CUDA).

Every rank is a Ulysses rank and an expert-parallel rank: it attends a share of the heads and holds the experts of a
share of the 16 MoE heads, so ``--ulysses_degree`` is the world size and divides the 8 key/value heads.
"""

import os

import torch
import torch.distributed as dist

from diffusers.utils import load_image

from xfuser.config import xFuserArgs
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import get_world_group
from xfuser.core.distributed.runtime_state import select_default_attention_backend
from xfuser.core.utils.runner_utils import log
from xfuser.core.utils.video_utils import encode_video
from xfuser.envs import _is_cuda
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    _selected_attention_backends,
    prefer_mha_v4,
    register_model,
    xFuserModel,
)

_REPO = "sand-ai/MAGI-2"
_VIDEO_DECODER_REPO = "sand-ai/MAGI-2-TurboVAED"
_TEXT_ENCODER_REPO = "Qwen/Qwen3.5-27B"
_VAE = ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth")
_AUDIO_VAE = ("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt")

# The (width, height) the model generates, 16:9, 9:16, 4:3, 3:4, 1:1 and 21:9 at 540p and at 720p.
SIZES = (
    *((896, 512), (512, 896), (832, 624), (624, 832), (720, 720), (1120, 480)),
    *((1280, 720), (720, 1280), (1120, 832), (832, 1120), (960, 960), (1472, 640)),
)


@register_model("sand-ai/MAGI-2")
@register_model("MAGI-2")
class xFuserMagi2BaseModel(xFuserModel):
    attention_heads = 64
    attention_kv_heads = 8
    attention_head_dims = frozenset({128})
    # The attention sinks need a dense backend that returns the log-sum-exp and takes grouped K/V heads. BF16 is as
    # accurate as the released code; the quantized MHA v4 formats trade accuracy for speed.
    supported_attn_backends = frozenset(
        {
            AttentionBackendType.FLASH,
            AttentionBackendType.AITER,
            AttentionBackendType.AITER_BF16,
            AttentionBackendType.AITER_BF16FP8,
            AttentionBackendType.AITER_MXFP8,
            AttentionBackendType.AITER_F8F6,
            AttentionBackendType.AITER_F6F6,
            AttentionBackendType.AITER_F6F4,
            AttentionBackendType.AITER_MXFP4,
        }
    )
    unsupported_attn_backend_reason = "MAGI-2's attention sinks need a backend that returns the log-sum-exp."
    frame_rates = (25.0, 12.5)

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        data_parallel_degree=False,
        use_vae_channels_last_format=False,
    )
    default_input_values = DefaultInputValues(height=720, width=1280, num_frames=250, num_inference_steps=16)
    settings = ModelSettings(
        model_name=_REPO,
        output_name="magi2",
        model_output_type="video",
        fps=25,
        resolution_divisor=16,
    )

    def _customize_settings(self, config: xFuserArgs) -> None:
        super()._customize_settings(config)
        prefer_mha_v4(self.settings, "auto")
        if self.settings.default_attention_backend is None and _is_cuda():
            # The platform default there is a backend that this model has not been run with.
            self.settings.default_attention_backend = AttentionBackendType.FLASH.name

    def _validate_config(self, config: xFuserArgs) -> None:
        super()._validate_config(config)
        if config.ulysses_a2a != "default":
            raise ValueError(f"MAGI-2 does not support --ulysses_a2a {config.ulysses_a2a}.")
        for flag in ("enable_sequential_cpu_offload", "enable_group_cpu_offload"):
            if getattr(config, flag, False):
                raise ValueError(f"MAGI-2 does not support --{flag}.")

    @staticmethod
    def _check_inputs(input_args: dict) -> None:
        """What the model cannot honour, checked before any download."""
        if not input_args["prompt"]:
            raise ValueError("MAGI-2 needs a prompt.")
        for key in ("num_frames", "num_inference_steps"):
            if input_args[key] < 1:
                raise ValueError(f"--{key} must be at least 1, got {input_args[key]}.")
        if input_args.get("audio_prompt"):
            raise ValueError("MAGI-2 does not take --audio_prompt: describe the sound in --prompt.")
        for key in ("negative_prompt", "guidance_scale", "guidance_scale_2", "flow_shift", "max_sequence_length"):
            if input_args.get(key) is not None:
                raise ValueError(f"MAGI-2 does not take --{key}: it samples without guidance on its own schedule.")
        if len(input_args.get("input_images") or []) > 1:
            raise ValueError("MAGI-2 takes at most one input image, the first frame.")
        size = (input_args["width"], input_args["height"])
        if size not in SIZES:
            raise ValueError(
                f"MAGI-2 does not generate {size[0]}x{size[1]}. Sizes: {', '.join(f'{w}x{h}' for w, h in SIZES)}"
            )

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        self._check_inputs(input_args)

    def _check_attention_backends(self) -> None:
        """Refuse, before the checkpoint is downloaded, a run whose attention could not return the log-sum-exp or could
        not run here. Without a named backend the runtime takes the platform's, which can be SDPA."""
        backends = _selected_attention_backends(self.config, include_cross=False)
        for backend in backends or [select_default_attention_backend()]:
            if backend not in self.supported_attn_backends:
                supported = ", ".join(sorted(b.name for b in self.supported_attn_backends))
                raise ValueError(
                    f"No attention backend is set, and the default here is {backend.name}. "
                    f"{self.unsupported_attn_backend_reason} Install AITER or FlashAttention. Supported backends: {supported}."
                )
            unavailable = attention_registry.get(backend).unavailable()
            if unavailable is not None:
                raise ValueError(f"Attention backend {backend.name} cannot run here: {unavailable}")

    def _load_model(self):
        world, degree = dist.get_world_size(), self.config.ulysses_degree or 1
        if degree != world:
            raise ValueError(f"MAGI-2 runs Ulysses over every rank: --ulysses_degree must be {world}, got {degree}")
        from huggingface_hub import hf_hub_download, snapshot_download

        from xfuser.core.distributed.parallel_state import initialize_model_parallel, model_parallel_is_initialized
        from xfuser.model_executor.models.customized.magi2_base import loading, parallel
        from xfuser.model_executor.models.customized.magi2_base.config import ModelConfig
        from xfuser.model_executor.models.customized.magi2_base.pipeline import Magi2BasePipeline
        from xfuser.model_executor.models.customized.magi2_base.transformer import compile_pointwise

        compile_pointwise(self.config.use_torch_compile)
        rank = get_world_group().local_rank
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        if not model_parallel_is_initialized():
            # A diffusers pipeline gets these from DiTRuntimeState; this runner's runtime state is external.
            initialize_model_parallel(sequence_parallel_degree=degree, ulysses_degree=degree)
        self._check_attention_backends()
        checkpoint = snapshot_download(self.settings.model_name)
        transformer = loading.load_model(ModelConfig(), checkpoint, device)
        if not parallel.is_main():
            return Magi2BasePipeline(transformer, None, None, None, None, device)

        from xfuser.model_executor.models.magi2.model.vae2_2 import get_vae2_2
        from xfuser.model_executor.models.customized.magi2_base.ear_vae import AudioDecoder
        from xfuser.model_executor.models.customized.magi2_base.text_encoder import PromptEncoder

        return Magi2BasePipeline(
            transformer,
            PromptEncoder(
                snapshot_download(_TEXT_ENCODER_REPO), device, offload=bool(self.config.enable_model_cpu_offload)
            ),
            lambda: get_vae2_2(hf_hub_download(*_VAE), device, weight_dtype=torch.float32),
            loading.load_video_decoder(snapshot_download(_VIDEO_DECODER_REPO), device),
            AudioDecoder(hf_hub_download(*_AUDIO_VAE), os.path.join(checkpoint, "audio_latent_stats.safetensors")).to(
                device
            ),
            device,
        )

    def _get_runtime_state_pipeline(self):
        return None  # not a diffusers pipeline; xDiT keeps an external runtime state

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        pass

    def _set_eval_mode(self) -> None:
        pass  # the loaders do

    def _enable_options(self) -> None:
        pass  # --enable_model_cpu_offload is applied while loading: it keeps the text encoder on the host

    def _compile_model(self, input_args: dict) -> None:
        """Compile the transformer's pointwise chains in a one-step run. The GEMMs, attention and MoE kernels between
        them stay as they are."""
        self._run_timed_pipe({**input_args, "num_inference_steps": 1})

    def _decoding_vaes(self):
        return []

    def prepare_run(self, input_args: dict) -> None:
        pass  # no xDiT step schedule or VAE manager state to reset

    def _preprocess_args_images(self, input_args: dict) -> dict:
        self._validate_args(input_args)
        # The pipeline crops the first frame to the output size itself.
        input_args["input_images"] = [load_image(path) for path in input_args.get("input_images") or []]
        return input_args

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompts = input_args["prompt"]
        prompts = prompts if isinstance(prompts, list) else [prompts]
        images = input_args.get("input_images") or [None]
        clips = [
            self.pipe(
                prompt,
                height=input_args["height"],
                width=input_args["width"],
                num_frames=input_args["num_frames"],
                fps=float(input_args.get("frame_rate") or self.settings.fps),
                num_inference_steps=input_args["num_inference_steps"],
                seed=input_args["seed"],
                image=images[0],
            )
            for prompt in prompts
        ]
        if clips[0] is None:  # only the last rank decodes
            return DiffusionOutput(pipe_args=input_args)
        return DiffusionOutput(videos=clips, pipe_args=input_args)

    def save_output(self, output: DiffusionOutput) -> None:
        if not output.videos:
            return
        from xfuser.model_executor.models.customized.magi2_base.config import SAMPLE_RATE

        for index, ((frames, waveform), pipe_args) in enumerate(output.get_outputs()):
            path = f"{self.config.output_directory}/{self.get_output_name(pipe_args)}_{index}.mp4"
            fps = float(pipe_args.get("frame_rate") or self.settings.fps)
            waveform = waveform[:, : round(len(frames) / fps * SAMPLE_RATE)]  # the audio latents overshoot the clip
            encode_video(frames, fps=fps, output_path=path, audio=waveform, audio_sample_rate=SAMPLE_RATE)
            log(f"Output video saved to {path}", log_from_all_processes=True)  # only the decoding rank runs this
