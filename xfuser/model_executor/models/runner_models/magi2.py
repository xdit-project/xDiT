"""MAGI-2-preview (SandAI) on xDiT.

The model, sampler and codecs are SandAI's inference code vendored under
``xfuser.model_executor.models.magi2``; this runner owns process-group setup, inputs and outputs.

Parallelism follows the reference: Ulysses context parallelism over all ranks (``--ulysses_degree``)
and expert parallelism for the multi-head MoE over the same ranks.

Weights: the ``sand-ai/MAGI-2-preview`` snapshot (``preview/``, ``text_encoder/``, ``vae/``,
``turbo_vae/``, ``stable-audio-open-1.0/``) is taken from ``MAGI2_CKPT_ROOT`` when set, and from the
Hugging Face cache otherwise (downloaded there on first use).
"""

import os
from typing import Optional

import torch
import torch.distributed as dist

from xfuser.config import xFuserArgs
from xfuser.core.distributed import get_world_group
from xfuser.model_executor.models.runner_models.base_model import (
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
    register_model,
    xFuserModel,
)
from xfuser.core.utils.runner_utils import log

_MAGI2_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "magi2")
_SECONDS = 10.0  # the only clip length the preview model supports

# Components that stay on the GPU by default: MI355X holds the whole model, the reference
# defaults (text encoder on CPU, preview roundtrip) target 80 GB GPUs.
_OFFLOAD_DEFAULTS = {
    "MAGI2_TEXT_ENC_OFFLOAD_MODE": "gpu",
    "MAGI2_PREVIEW_OFFLOAD_MODE": "gpu",
    "MAGI2_VAE_OFFLOAD_MODE": "gpu",
}


class _Magi2Pipe:
    """Holds the reference engine; not a diffusers pipeline."""

    def __init__(self, pipeline):
        self.magi2 = pipeline
        self.engine = pipeline.evaluator.inference_engine
        self.model = pipeline.model

    def components(self):
        return {"model": self.model}


@register_model("sand-ai/MAGI-2-preview")
@register_model("MAGI-2-preview")
class xFuserMagi2PreviewModel(xFuserModel):
    attention_heads = 24
    attention_head_dims = frozenset({128})

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        data_parallel_degree=False,
        use_vae_channels_last_format=False,
    )
    default_input_values = DefaultInputValues(
        height=512,
        width=896,
        num_inference_steps=100,
    )
    settings = ModelSettings(
        model_name="sand-ai/MAGI-2-preview",
        output_name="magi2_preview",
        model_output_type="video",
        fps=12,
    )

    def __init__(self, config: xFuserArgs) -> None:
        super().__init__(config)
        self._audio = None
        self._video_fps = None

    # ------------------------------------------------------------------ loading

    def _magi2_config(self):
        from xfuser.model_executor.models.magi2.common.magi2_config import load_config

        if not os.environ.get("MAGI2_CKPT_ROOT"):
            from huggingface_hub import snapshot_download

            os.environ["MAGI2_CKPT_ROOT"] = snapshot_download(self.settings.model_name)
        for key, value in _OFFLOAD_DEFAULTS.items():
            os.environ.setdefault(key, value)
        cfg = load_config(os.path.join(_MAGI2_DIR, "configs", "magi2_preview.json"))
        world = dist.get_world_size()
        cp = self.config.ulysses_degree or 1
        if cp != world:
            raise ValueError(f"MAGI-2 runs Ulysses over every rank: --ulysses_degree must be {world}, got {cp}")
        cfg.engine_config.cp_size = cp
        cfg.engine_config.ep_size = world
        cfg.engine_config.seed = self.config.seed if getattr(self.config, "seed", None) is not None else 42
        return cfg

    def _load_model(self):
        from xfuser.model_executor.models.magi2.infra.distributed import (
            initialize_expert_parallel,
            initialize_model_parallel,
        )
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Pipeline

        from xfuser.core.distributed.parallel_state import initialize_model_parallel as xdit_model_parallel
        from xfuser.core.distributed.parallel_state import model_parallel_is_initialized

        cfg = self._magi2_config()
        torch.cuda.set_device(get_world_group().local_rank)
        if not model_parallel_is_initialized():
            # A diffusers pipeline gets these from DiTRuntimeState; this runner's runtime state is external.
            pc = self.engine_config.parallel_config
            xdit_model_parallel(
                data_parallel_degree=pc.dp_degree,
                classifier_free_guidance_degree=pc.cfg_degree,
                sequence_parallel_degree=pc.sp_degree,
                ulysses_degree=pc.ulysses_degree,
                ring_degree=pc.ring_degree,
                tensor_parallel_degree=pc.tp_degree,
                pipeline_parallel_degree=pc.pp_degree,
                fully_shard_degree=pc.fs_degree,
                vae_parallel_size=pc.vae_parallel_size,
                use_parallel_vae=pc.use_parallel_vae,
            )
        initialize_model_parallel(
            cp_size=cfg.engine_config.cp_size,
            distributed_timeout_minutes=cfg.engine_config.distributed_timeout_minutes,
        )
        if cfg.engine_config.ep_size > 1:
            initialize_expert_parallel(cfg.engine_config.ep_size)
        log(f"MAGI-2: cp={cfg.engine_config.cp_size} ep={cfg.engine_config.ep_size}")
        self._magi2_cfg = cfg
        return _Magi2Pipe(Magi2Pipeline(cfg))

    def _get_runtime_state_pipeline(self):
        return None  # not a diffusers pipeline; xDiT keeps an external runtime state

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        pass

    def _set_eval_mode(self) -> None:
        self.pipe.model.eval()

    def _enable_options(self) -> None:
        pass

    def _decoding_vaes(self):
        return []

    def prepare_run(self, input_args: dict) -> None:
        pass  # no xDiT step schedules or VAE manager state to reset

    # ------------------------------------------------------------------ running

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        if input_args["height"] % 16 or input_args["width"] % 16:
            raise ValueError("MAGI-2 needs height and width divisible by 16")

    def _preprocess_args_images(self, input_args: dict) -> dict:
        # The reference engine loads its own first-frame image from a path.
        self._validate_args(input_args)
        return input_args

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompt = input_args["prompt"]
        if isinstance(prompt, list):
            prompt = prompt[0]
        images = input_args.get("input_images") or []
        image = images[0] if images else None
        seed = input_args.get("seed", 42)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        engine = self.pipe.engine
        video_np, audio_np = engine.evaluate(
            prompt=prompt,
            image=image,
            seconds=_SECONDS,
            preview_width=input_args["width"],
            preview_height=input_args["height"],
            br_num_inference_steps=input_args["num_inference_steps"],
        )
        self._audio = (audio_np, engine.audio_vae.sample_rate) if audio_np is not None else None
        self._video_fps = float(self._magi2_cfg.evaluation_config.fps)
        if video_np is None:  # only the first context-parallel rank decodes
            return DiffusionOutput(pipe_args=input_args)
        return DiffusionOutput(videos=[video_np], pipe_args=input_args)

    def save_output(self, output: DiffusionOutput) -> None:
        if not output.videos:
            return
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Evaluator

        for index, (video, pipe_args) in enumerate(output.get_outputs()):
            prefix = f"{self.config.output_directory}/{self.get_output_name(pipe_args)}_{index}"
            Magi2Evaluator._save_video(video, prefix, _SECONDS, output_fps=self._video_fps)
            path = f"{prefix}.mp4"
            if self._audio is not None:
                Magi2Evaluator._mux_audio(prefix, self._audio[0], self._audio[1])
                path = f"{prefix}_av.mp4"
            log(f"Output video saved to {path}")
