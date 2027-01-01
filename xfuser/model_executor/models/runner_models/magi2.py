"""MAGI-2-preview (SandAI) on xDiT, ROCm.

On ROCm, ``MAGI-2-preview`` / ``sand-ai/MAGI-2-preview`` select this runner and ``MAGI-2-preview-1080p`` its 1080p
preset; on CUDA the same names select runner_models/magi2_usp.py.

The model, sampler and codecs are SandAI's inference code vendored under
``xfuser.model_executor.models.magi2``; this runner owns process-group setup, inputs and outputs.

Parallelism: Ulysses context parallelism over all ranks (``--ulysses_degree`` = world size) and expert
parallelism for the multi-head MoE, its size the largest divisor of the world size that divides the 12 MoE
heads (4 on 8 GPUs: two replicas of 3 heads per rank, no padding heads).

Options come from xDiT's flags, mapped in magi2/rocm/options.py: ``--ulysses_a2a sdma`` (+
``--ulysses_sdma_overlap_qkv``), ``--use_fp8_comms``, ``--attention_backend``, ``--gemm_quantization``,
``--use_parallel_vae``, and ``--height`` / ``--width`` above the 512x896 preview for the
1080p-class refiner. The fused ROCm kernels are used whenever available.

Weights: the ``sand-ai/MAGI-2-preview`` snapshot (``preview/``, ``text_encoder/``, ``vae/``,
``turbo_vae/``, ``stable-audio-open-1.0/``, ``refiner/``): ``MAGI2_CKPT_ROOT`` when it is set (a local checkpoint
directory), otherwise the Hugging Face cache (downloaded there on first use). ``MAGI2_*_OFFLOAD_MODE`` set by the
user are kept; otherwise every component stays on the GPU.
"""

import os
from dataclasses import replace

import torch
import torch.distributed as dist

from xfuser.config import xFuserArgs
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import get_world_group
from xfuser.model_executor.models.magi2.rocm import options as _opts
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
_HF_REPO = "sand-ai/MAGI-2-preview"
# Modules the vendored code needs beyond xDiT's own dependencies (pip install "xfuser[magi2]")
_EXTRA_MODULES = ("pydantic_settings", "unfoldNd", "scipy", "soundfile", "imageio", "imageio_ffmpeg")
_SECONDS = 10.0  # the only clip length the preview model supports

# Components that stay on the GPU by default: MI355X holds the whole model, the reference
# defaults (text encoder on CPU, preview roundtrip) target 80 GB GPUs.
_OFFLOAD_DEFAULTS = {
    "MAGI2_TEXT_ENC_OFFLOAD_MODE": "gpu",
    "MAGI2_PREVIEW_OFFLOAD_MODE": "gpu",
    "MAGI2_VAE_OFFLOAD_MODE": "gpu",
    "MAGI2_REFINER_OFFLOAD_MODE": "gpu",
}


# The preview stage's native resolution; larger --height/--width run the refiner to that size.
_PREVIEW_PIXELS = 512 * 896


def _preview_size(width: int, height: int) -> tuple:
    """(width, height) the preview stage generates for a requested output size."""
    if width * height <= _PREVIEW_PIXELS:
        return width, height
    return (896, 512) if width >= height else (512, 896)


# The refiner has 32 query and 8 KV heads: Ulysses splits the KV heads, so its degree must divide 8 (the
# preview's 24 heads are checked through attention_heads).
_REFINER_KV_HEADS = 8


def _ep_size(world: int, moe_heads: int) -> int:
    return max(d for d in range(1, world + 1) if world % d == 0 and moe_heads % d == 0)


def _magi2_options(config, size: tuple, world: int, moe_heads: int):
    """The MAGI-2 options from xDiT's configuration (see magi2/rocm/options.py for the mapping)."""
    from xfuser.model_executor.models.magi2.rocm import options as opts

    # the flags were checked before loading (_validate_config, supported_attn_backends)
    backend = config.attention_backend or "AITER_BF16"
    backend = getattr(backend, "name", str(backend)).upper()
    attn_backend, attn_format = opts.ATTENTION_FORMATS[backend]
    if config.gemm_quantization_spec.is_pure("fp6"):
        # xDiT's high-precision target overrides (--gemm_config) need a tiered low=fp4 profile, which MAGI-2
        # does not run; fp6 takes the model's own split.
        quantized = frozenset(opts.QUANT_TARGETS)
    else:
        quantized = frozenset()
    width, height = size
    refiner = (width, height) if width * height > _PREVIEW_PIXELS else None
    return opts.Magi2Options(
        sdma=config.ulysses_a2a == "sdma",
        early_kv=bool(config.ulysses_sdma_overlap_qkv),
        fp8_return=bool(config.use_fp8_comms),
        attn_backend=attn_backend,
        attn_format=attn_format,
        quantized=quantized,
        parallel_vae=bool(config.use_parallel_vae),
        refiner_size=refiner,
        ep_size=_ep_size(world, moe_heads),
        fused_kernels=opts.rocm(),
    )


class _Magi2Pipe:
    """Holds the reference engine; not a diffusers pipeline."""

    def __init__(self, pipeline):
        self.magi2 = pipeline
        self.engine = pipeline.evaluator.inference_engine
        self.model = pipeline.model

    def components(self):
        return {"model": self.model}


@register_model("sand-ai/MAGI-2-preview", platform="rocm")
@register_model("MAGI-2-preview", platform="rocm")
class xFuserMagi2PreviewModel(xFuserModel):
    attention_heads = 24
    attention_head_dims = frozenset({128})
    # MAGI-2 runs its own attention (rocm/attention.py): --attention_backend names its kernel and format
    # (rocm/options.py ATTENTION_FORMATS).
    supported_attn_backends = frozenset(AttentionBackendType[name] for name in _opts.ATTENTION_FORMATS)
    unsupported_attn_backend_reason = "MAGI-2 runs its own AITER attention (magi2/rocm/attention.py)."

    capabilities = ModelCapabilities(
        ulysses_degree=True,
        ring_degree=False,
        data_parallel_degree=False,
        use_vae_channels_last_format=False,
        use_parallel_vae=True,
        use_fp6_gemms=True,
        use_fp8_comms=True,
        # --use_fp8_comms is MAGI-2's FP8 return of the attention output on its SDMA transport
        # (rocm/attn_return.py), not xDiT's FP8 Q/K/V all-to-all.
        fp8_comms_runner_managed=True,
    )
    default_input_values = DefaultInputValues(
        height=512,
        width=896,
        num_inference_steps=100,
    )
    settings = ModelSettings(
        model_name=_HF_REPO,
        output_name="magi2_preview",
        model_output_type="video",
        fps=12,
        default_attention_backend="AITER_BF16",  # quantized formats are opt-in
    )

    def __init__(self, config: xFuserArgs) -> None:
        super().__init__(config)
        self._audio = None
        self._video_fps = None

    def initialize(self, input_args: dict) -> None:
        # The output size (input_args carries the model defaults) decides at load whether the refiner runs:
        # check it, and the inputs, before loading.
        self._output_size = (input_args["width"], input_args["height"])
        self._refuse_unused_inputs(input_args)
        degree = self.config.ulysses_degree or 1
        if self._output_size[0] * self._output_size[1] > _PREVIEW_PIXELS and _REFINER_KV_HEADS % degree:
            raise ValueError(
                f"The MAGI-2 refiner (--height / --width above 512x896) has {_REFINER_KV_HEADS} KV heads: "
                f"--ulysses_degree must divide {_REFINER_KV_HEADS}, got {degree}"
            )
        super().initialize(input_args)

    def _validate_config(self, config: xFuserArgs) -> None:
        # Before any weights are downloaded or loaded.
        super()._validate_config(config)
        spec = config.gemm_quantization_spec
        if spec.is_pure("fp6"):
            from xfuser.model_executor.models.magi2.rocm import a6w6_linear
            from xfuser.model_executor.models.magi2.rocm import moe as rocm_moe

            if _opts.rocm() and not (a6w6_linear.available() and rocm_moe.available()):
                raise ValueError(
                    "MAGI-2 --gemm_quantization fp6 needs an AITER with the A6W6 host GEMM, the MXFP6 A store "
                    "and the one-stage fused MoE (aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host, "
                    "mxfp6_a_store, aiter.ops.flydsl.fused_moe_onestage)"
                )
        elif not spec.is_pure("none"):
            raise ValueError(f"MAGI-2 supports --gemm_quantization none or fp6; got {spec}")
        if config.use_fp8_comms and not (config.ulysses_a2a == "sdma" and config.ulysses_sdma_overlap_qkv):
            # the FP8 return rides on the K/V-first SDMA exchange
            raise ValueError(
                "MAGI-2 --use_fp8_comms (FP8 attention-output return) needs --ulysses_a2a sdma "
                "--ulysses_sdma_overlap_qkv"
            )
        if getattr(config, "ulysses_sdma_kernel_issue", False):
            raise ValueError(
                "MAGI-2's SDMA exchanges are issued from the host; --ulysses_sdma_kernel_issue is not supported"
            )
        for flag in (
            "use_torch_compile",
            "enable_model_cpu_offload",
            "enable_sequential_cpu_offload",
            "enable_group_cpu_offload",
        ):
            if getattr(config, flag, False):
                raise ValueError(
                    f"MAGI-2 does not support --{flag} (the reference engine places and runs its own components)"
                )

    # ------------------------------------------------------------------ loading

    def _magi2_config(self):
        import importlib.util

        # before importing the vendored code and before any download, and only when the model loads (the
        # registry-wide tests construct the runner without the extra)
        missing = [m for m in _EXTRA_MODULES if importlib.util.find_spec(m) is None]
        if missing:
            raise ValueError(f"MAGI-2 needs {', '.join(missing)}: pip install 'xfuser[magi2]'")
        from xfuser.model_executor.models.magi2.common.magi2_config import load_config
        from xfuser.model_executor.models.magi2.rocm import options as opts

        world = dist.get_world_size()
        cp = self.config.ulysses_degree or 1
        if cp != world:  # before any download
            raise ValueError(f"MAGI-2 runs Ulysses over every rank: --ulysses_degree must be {world}, got {cp}")
        # The vendored code reads its checkpoint root and component placement from these.
        if not os.environ.get("MAGI2_CKPT_ROOT"):
            from huggingface_hub import snapshot_download

            os.environ["MAGI2_CKPT_ROOT"] = snapshot_download(_HF_REPO)
        for key, value in _OFFLOAD_DEFAULTS.items():
            os.environ.setdefault(key, value)  # a user's own placement wins (e.g. a smaller GPU)
        options = _magi2_options(self.config, self._output_size, world, moe_heads=12)
        opts.set_options(options)
        name = "magi2_refiner.json" if options.refiner_size else "magi2_preview.json"
        cfg = load_config(os.path.join(_MAGI2_DIR, "configs", name))
        assert cfg.arch_config.moe_config.num_heads == 12, cfg.arch_config.moe_config.num_heads
        cfg.engine_config.cp_size = cp
        cfg.engine_config.ep_size = options.ep_size
        cfg.engine_config.seed = self.config.seed if getattr(self.config, "seed", None) is not None else 42
        return cfg

    def _load_model(self):
        # First: it names a missing xfuser[magi2] dependency before the vendored imports below need it.
        cfg = self._magi2_config()
        from xfuser.model_executor.models.magi2.infra.distributed import (
            initialize_expert_parallel,
            initialize_model_parallel,
        )
        from xfuser.model_executor.models.magi2.pipeline.pipeline import Magi2Pipeline
        from xfuser.model_executor.models.magi2.rocm import options as opts

        from xfuser.core.distributed.parallel_state import initialize_model_parallel as xdit_model_parallel
        from xfuser.core.distributed.parallel_state import model_parallel_is_initialized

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
        log(f"MAGI-2: cp={cfg.engine_config.cp_size} ep={cfg.engine_config.ep_size} {opts.get()}")
        self._magi2_cfg = cfg
        return _Magi2Pipe(Magi2Pipeline(cfg))

    def _install_phase_timers(self, engine) -> None:
        """Time the engine's phases with CUDA events on the current stream (no synchronize inside the run); read once
        after the request (_log_phase_times)."""
        self._phase_events = []

        def wrap(obj, name):
            fn = getattr(obj, name)

            def timed(*args, **kwargs):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                out = fn(*args, **kwargs)
                end.record()
                self._phase_events.append((name, start, end))
                return out

            setattr(obj, name, timed)

        for name in (
            "get_text_embedding",
            "_encode_images",
            "decode_video",
            "decode_audio",
            "post_process",
            "evaluate_magi2_refiner_with_latent",
        ):
            wrap(engine, name)
        wrap(engine.sampler, "sample")

    def _enable_parallel_vae(self) -> None:
        """Decode the turbo VAE's windows on every context-parallel rank (it is loaded on the first only)."""
        from xfuser.model_executor.models.magi2.infra.distributed import psm
        from xfuser.model_executor.models.magi2.model.turbo_vaed import get_turbo_vaed
        from xfuser.model_executor.models.magi2.rocm import vae as rocm_vae

        engine = self.pipe.engine
        cfg = self._magi2_cfg.evaluation_config
        if not cfg.use_turbo_vae:
            log("--use_parallel_vae needs the turbo VAE (use_turbo_vae); decoding on one rank")
            return
        if not hasattr(engine, "turbo_vae"):
            engine.turbo_vae = get_turbo_vaed(
                cfg.student_config, cfg.student_ckpt, engine.device, weight_dtype=engine.dtype
            )
        group = psm.get_parallel_group("cp")
        engine.decode_video = lambda latent: rocm_vae.decode_video(engine, latent, group)
        log(f"MAGI-2: turbo VAE decode over {dist.get_world_size(group)} ranks")

    def _get_runtime_state_pipeline(self):
        return None  # not a diffusers pipeline; xDiT keeps an external runtime state

    def _warm_text_encoder(self) -> None:
        """Encode a dummy prompt once at load time: the first call of the Qwen3.5 encoder in a process
        spends ~5-20 s on one-time setup (hipBLASLt heuristics per GEMM shape, torch op dispatch,
        MIOpen conv search, Triton JIT), which otherwise lands on the first request."""
        import time

        t = time.perf_counter()
        engine = self.pipe.engine
        # Every rank: the source rank encodes, all ranks take the broadcast, so the group's RCCL
        # communicator (created lazily on the first collective) is set up here as well.
        engine.get_text_embedding(
            "A short warm-up prompt about a quiet forest, so the encoder's kernels are set up before the first request."
        )
        torch.cuda.synchronize()
        log(f"MAGI-2: text encoder and its broadcast warmed up in {time.perf_counter() - t:.1f} s")

    def _post_load_and_state_initialization(self, input_args: dict) -> None:
        from xfuser.model_executor.models.magi2.rocm import moe as rocm_moe
        from xfuser.model_executor.models.magi2.rocm.options import rocm as opts_rocm
        from xfuser.model_executor.models.magi2.rocm import vae as rocm_vae

        self._warm_text_encoder()

        if rocm_vae.enabled():
            self._enable_parallel_vae()

        if rocm_moe.backend() != "fused" and opts_rocm():
            log(
                "MAGI-2: the installed AITER has no one-stage fused MoE (aiter.ops.flydsl.fused_moe_onestage); "
                "the MoE runs the Triton reference kernel"
            )
        if rocm_moe.backend() == "fused":
            from xfuser.model_executor.models.magi2.model.magi2_preview import CoreMultiHeadMoE

            # Convert the expert weights to the fused kernel's layout (and release the bf16 originals) now,
            # before any activations, rather than inside the first step.
            for module in self.pipe.model.modules():
                if isinstance(module, CoreMultiHeadMoE) and module.has_real_moe_heads:
                    rocm_moe.prepare(module)

    def _set_eval_mode(self) -> None:
        self.pipe.model.eval()

    def _enable_options(self) -> None:
        pass

    def _decoding_vaes(self):
        return []

    def prepare_run(self, input_args: dict) -> None:
        pass  # no xDiT step schedules or VAE manager state to reset

    # ------------------------------------------------------------------ running

    @staticmethod
    def _refuse_unused_inputs(input_args: dict) -> None:
        """One prompt, at most one image, and none of the inputs the reference engine sets itself."""
        prompt = input_args.get("prompt")
        if isinstance(prompt, list) and len(prompt) != 1:
            raise ValueError("MAGI-2 supports one prompt per request.")
        if len(input_args.get("input_images") or []) > 1:
            raise ValueError("MAGI-2 takes at most one input image.")
        for key in ("negative_prompt", "guidance_scale", "num_frames"):
            if input_args.get(key) is not None:
                raise ValueError(
                    f"MAGI-2 does not take --{key}: it generates a fixed {_SECONDS:.0f} s clip with its own "
                    "negative prompt and CFG scales."
                )

    def _log_phase_times(self) -> None:
        times = {}
        for name, start, end in self._phase_events:
            end.synchronize()
            times[name] = times.get(name, 0.0) + start.elapsed_time(end) / 1000.0
        self._phase_events.clear()
        if dist.get_rank() == 0:  # the rank that decodes the video and audio
            log("MAGI-2 phases: " + " ".join(f"{k}={v:.2f}s" for k, v in times.items()), log_from_all_processes=True)

    def _validate_args(self, input_args: dict) -> None:
        super()._validate_args(input_args)
        self._refuse_unused_inputs(input_args)
        if input_args["height"] % 16 or input_args["width"] % 16:
            raise ValueError("MAGI-2 needs height and width divisible by 16 (the 1080p tier is 1088x1920)")
        from xfuser.model_executor.models.magi2.rocm import options as opts

        size = (input_args["width"], input_args["height"])
        refiner = size if size[0] * size[1] > _PREVIEW_PIXELS else None
        # After load only: the refiner stage is loaded (or not) for the size the model was initialized with.
        if getattr(self, "_magi2_cfg", None) is not None and refiner != opts.get().refiner_size:
            raise ValueError(f"MAGI-2 loaded for output size {opts.get().refiner_size or 'preview'}; got {size}")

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
        if not hasattr(self, "_phase_events"):
            self._install_phase_timers(engine)
        self._phase_events.clear()  # a request that raised part way leaves no phases behind
        from xfuser.model_executor.models.magi2.rocm import options as opts

        size = opts.get().refiner_size
        refiner = {}
        if size:
            steps = self._magi2_cfg.evaluation_config.magi2_refiner_num_inference_steps
            refiner = dict(refiner_width=size[0], refiner_height=size[1], magi2_refiner_num_inference_steps=steps)
        preview_w, preview_h = _preview_size(input_args["width"], input_args["height"])
        video_np, audio_np = engine.evaluate(
            prompt=prompt,
            image=image,
            seconds=_SECONDS,
            preview_width=preview_w,
            preview_height=preview_h,
            br_num_inference_steps=input_args["num_inference_steps"],
            **refiner,
        )
        self._log_phase_times()
        self._audio = (audio_np, engine.audio_vae.sample_rate) if audio_np is not None else None
        # The refiner doubles the latent frames (2T - 1), so the clip plays at twice the frame rate.
        self._video_fps = float(self._magi2_cfg.evaluation_config.fps) * (2 if size else 1)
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
            if self._audio is not None:  # muxed in place
                Magi2Evaluator._mux_audio(prefix, self._audio[0], self._audio[1])
            log(f"Output video saved to {prefix}.mp4", log_from_all_processes=True)  # only the saving rank runs this


@register_model("MAGI-2-preview-1080p", platform="rocm")
class xFuserMagi2Preview1080pModel(xFuserMagi2PreviewModel):
    """The 1080p tier (the preview, then the refiner to 1088x1920) by default; other sizes as for MAGI-2-preview."""

    settings = replace(xFuserMagi2PreviewModel.settings, model_name="MAGI-2-preview-1080p", output_name="magi2_refined")
    default_input_values = replace(xFuserMagi2PreviewModel.default_input_values, height=1088, width=1920)
