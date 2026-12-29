"""FP8 Ulysses all-to-all communication.

Encapsulates the whole fp8-comms feature -- per-layer calibration state, the
calibration lifecycle, the per-step observation hooks, and the quantized
all-to-all helpers -- so that runtime_state / base_model / usp / transformer_wan
only make thin calls into it. Modelled on VAEManager (runner_models/vae_manager.py).

This module is a leaf: it imports nothing from usp / attention_backend /
runtime_state / base_model at module scope. Those are imported lazily inside the
methods that need them (once, at startup, or via the already-established lazy
pattern in the compiled attention path), which keeps the import graph acyclic.
"""

import copy
import functools
import os
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from xfuser.logger import init_logger
from xfuser.config.config import DEFAULT_FP8_COMMS_SAFETY_FACTOR
from xfuser.core.utils.aiter_imports import load_aiter

logger = init_logger(__name__)


@functools.cache
def _fp8_dtype() -> torch.dtype:
    """Return the dtype that the kernel quantizes to.

    It is e4m3fnuz on gfx942 and e4m3fn on gfx950, and their maxima differ
    (240 vs 448), so the calibration scale depends on it. The fallback applies
    only on a machine without AITER, where fp8 comms cannot run. Import AITER
    here and not at module load: the import initializes the GPU runtime (#1041).
    `dtypes` is an attribute of the package, not a module that imports by name.
    """
    fp8 = getattr(getattr(load_aiter(), "dtypes", None), "fp8", None)
    return torch.float8_e4m3fn if fp8 is None else fp8


_FP8_LOG_SCALES = os.environ.get("XFUSER_FP8_LOG_SCALES", "").lower() in ("1", "true")


class Fp8CommsCall(NamedTuple):
    """The per-layer fp8-comms scales for one attention call.

    A single opaque argument threaded through USP so the attention signature does
    not need a separate parameter per scale. ``None`` at a call site means fp8 comms
    is off for that call. A NamedTuple (not a plain object) so torch.compile traces
    the field access without a graph break.
    """

    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    o_scale: torch.Tensor


class Fp8CommsModelState:
    """Per-transformer FP8 comms calibration state (one entry per self-attn layer)."""

    def __init__(self, num_layers: int):
        self.q_running_max = torch.zeros(num_layers, dtype=torch.float32)
        self.k_running_max = torch.zeros(num_layers, dtype=torch.float32)
        self.v_running_max = torch.zeros(num_layers, dtype=torch.float32)
        self.o_running_max = torch.zeros(num_layers, dtype=torch.float32)
        # `synced` means calibrated scales were scattered into the attn buffers
        # and USP should quantize from here on. Calibration that measures nothing
        # raises rather than leaving the model unsynced.
        self.synced = False

    def to_device_(self, device: torch.device):
        self.q_running_max = self.q_running_max.to(device)
        self.k_running_max = self.k_running_max.to(device)
        self.v_running_max = self.v_running_max.to(device)
        self.o_running_max = self.o_running_max.to(device)


class Fp8CommsState:
    """Holds all state for FP8 Ulysses all-to-all communication.

    Per-layer scales live on each self-attention module as compile-friendly buffers;
    this class holds per-model running amaxes during calibration only.
    """

    def __init__(
        self,
        fixed_scale: Optional[float] = None,
        safety_factor: float = DEFAULT_FP8_COMMS_SAFETY_FACTOR,
    ):
        if fixed_scale is not None and fixed_scale <= 0:
            raise ValueError(f"fp8_comms_scale must be positive, got {fixed_scale}.")
        if not 0 < safety_factor <= 1:
            raise ValueError(f"fp8_comms_safety_factor must be in (0, 1], got {safety_factor}.")
        self.fixed_scale = fixed_scale
        # Calibrated per-layer scale = amax / (FP8_MAX * safety_factor). A smaller
        # safety_factor enlarges the scale, so the calibrated amax maps further below
        # FP8_MAX and live values above the calibrated peak no longer clip.
        self.safety_factor = safety_factor
        self._models: dict[int, Fp8CommsModelState] = {}

    @classmethod
    def from_config(cls, config) -> "Optional[Fp8CommsState]":
        """Build the state from an EngineConfig, or None when fp8-comms is off / inapplicable."""
        runtime_config = config.runtime_config
        if not runtime_config.use_fp8_comms:
            return None
        ulysses_degree = config.parallel_config.sp_config.ulysses_degree or 1
        if ulysses_degree <= 1:
            raise ValueError("--use_fp8_comms requires ulysses_degree > 1.")
        scale = runtime_config.fp8_comms_scale
        safety_factor = runtime_config.fp8_comms_safety_factor
        if scale is not None:
            logger.warning(f"FP8 communication enabled with fixed scale {scale}.")
        else:
            logger.warning(
                "FP8 communication enabled with static per-layer scaling "
                f"(calibrated once before inference; safety_factor={safety_factor})."
            )
        return cls(fixed_scale=scale, safety_factor=safety_factor)

    # ---- per-model registration / state ------------------------------------

    def register_model(self, model, num_layers: int) -> None:
        """Register a transformer for per-layer FP8 comms calibration."""
        model_id = id(model)
        if model_id in self._models:
            return
        self._models[model_id] = Fp8CommsModelState(num_layers)
        if self.fixed_scale is not None:
            self.apply_fixed_scales_to_model(model)
            self._models[model_id].synced = True

    def get_model_state(self, model) -> Optional[Fp8CommsModelState]:
        return self._models.get(id(model))

    def apply_fixed_scales_to_model(self, model) -> None:
        """Broadcast a fixed scale to all self-attention layer buffers."""
        scale = float(self.fixed_scale)
        for attn in resolve_fp8_comms_eligible_modules(model):
            attn.fp8_q_scale.fill_(scale)
            attn.fp8_k_scale.fill_(scale)
            attn.fp8_v_scale.fill_(scale)
            attn.fp8_o_scale.fill_(scale)

    def to_device_(self, device: torch.device):
        for model_state in self._models.values():
            model_state.to_device_(device)

    # ---- calibration amax accumulation (compiled-region safe) --------------

    def update_running_max(
        self,
        model,
        layer_idx: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        """Update running amaxes in-place for one layer. Safe inside compiled region when unsynced."""
        model_state = self._models.get(id(model))
        if model_state is None or model_state.synced:
            return
        idx = layer_idx.reshape(-1).long()
        q_amax = q.abs().amax().reshape(1)
        k_amax = k.abs().amax().reshape(1)
        v_amax = v.abs().amax().reshape(1)
        model_state.q_running_max.index_copy_(
            0, idx, torch.maximum(model_state.q_running_max.index_select(0, idx), q_amax)
        )
        model_state.k_running_max.index_copy_(
            0, idx, torch.maximum(model_state.k_running_max.index_select(0, idx), k_amax)
        )
        model_state.v_running_max.index_copy_(
            0, idx, torch.maximum(model_state.v_running_max.index_select(0, idx), v_amax)
        )

    def update_o_running_max(
        self,
        model,
        layer_idx: torch.Tensor,
        o_descale: torch.Tensor,
    ):
        """Update o running amaxes in-place for one layer. Safe inside compiled region when unsynced."""
        model_state = self._models.get(id(model))
        if model_state is None or model_state.synced:
            return
        idx = layer_idx.reshape(-1).long()
        o_amax = o_descale.abs().amax().reshape(1)
        model_state.o_running_max.index_copy_(
            0, idx, torch.maximum(model_state.o_running_max.index_select(0, idx), o_amax)
        )

    def _scatter_scales_to_model(
        self,
        model,
        q_scales: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
        o_scales: torch.Tensor,
    ):
        # Same order as install_fp8_comms_layer_state, so index i is the layer that
        # carries fp8_comms_layer_idx == i.
        for i, attn in enumerate(resolve_fp8_comms_eligible_modules(model)):
            attn.fp8_q_scale.copy_(q_scales[i : i + 1])
            attn.fp8_k_scale.copy_(k_scales[i : i + 1])
            attn.fp8_v_scale.copy_(v_scales[i : i + 1])
            attn.fp8_o_scale.copy_(o_scales[i : i + 1])

    def sync(self, model) -> None:
        """All-reduce per-layer running amaxes and scatter scales into the attn buffers.

        Call outside the compiled region after a calibration forward pass.
        """
        if self.fixed_scale is not None or model is None:
            return
        model_state = self.get_model_state(model)
        if model_state is None or model_state.synced:
            return
        if (
            model_state.q_running_max.max() == 0
            and model_state.k_running_max.max() == 0
            and model_state.v_running_max.max() == 0
        ):
            # Degrading to bf16 here would silently turn --use_fp8_comms into a no-op
            # and make the run indistinguishable from one without the flag. Every
            # other way fp8 comms cannot apply is rejected up front by
            # validate_fp8_comms_config, so refuse this one too.
            raise RuntimeError(
                f"[fp8_comms] calibration observed no activations for "
                f"{model.__class__.__name__}, so there are no scales to apply. The "
                f"calibration pass never ran a pre-quantization backend (AITER_FP8 or "
                f"AITER_FLYDSL_FP8) on the self-attention layers: check that the bound "
                f"attention modules are the ones USP actually runs."
            )
        dtype_max = torch.finfo(_fp8_dtype()).max
        maxes = torch.stack(
            [
                model_state.q_running_max,
                model_state.k_running_max,
                model_state.v_running_max,
                model_state.o_running_max,
            ],
            dim=0,
        )
        from xfuser.core.distributed.parallel_state import get_ulysses_parallel_group, shared_sequence_parallel

        dist.all_reduce(maxes, op=dist.ReduceOp.MAX, group=get_ulysses_parallel_group())
        # Every rank of an exchange needs its scales: those of a module that the guidance branches run
        # together count the maxima of all their ranks.
        modules = resolve_fp8_comms_eligible_modules(model)
        shared = [i for i, attn in enumerate(modules) if hasattr(attn, "shared_ulysses_degree")]
        if shared:
            with shared_sequence_parallel():
                over_all = maxes[:, shared]
                dist.all_reduce(over_all, op=dist.ReduceOp.MAX, group=get_ulysses_parallel_group())
                maxes[:, shared] = over_all
        # A smaller safety_factor enlarges the scale so live values above the
        # calibrated amax still map below FP8_MAX -> no clipping. Free for fp8.
        scales = maxes.clamp(min=1e-6) / (dtype_max * self.safety_factor)
        self._scatter_scales_to_model(model, scales[0], scales[1], scales[2], scales[3])
        model_state.q_running_max.zero_()
        model_state.k_running_max.zero_()
        model_state.v_running_max.zero_()
        model_state.o_running_max.zero_()
        model_state.synced = True
        if dist.get_rank() == 0:
            q_scales, k_scales, v_scales, o_scales = scales[0], scales[1], scales[2], scales[3]
            logger.info(
                f"[fp8_comms] {model.__class__.__name__} per-layer scales synced: "
                f"q=[{q_scales.min().item():.6f}, {q_scales.max().item():.6f}] "
                f"k=[{k_scales.min().item():.6f}, {k_scales.max().item():.6f}] "
                f"v=[{v_scales.min().item():.6f}, {v_scales.max().item():.6f}] "
                f"o=[{o_scales.min().item():.6f}, {o_scales.max().item():.6f}] "
                f"(amax q={maxes[0].max().item():.4f} k={maxes[1].max().item():.4f} "
                f"v={maxes[2].max().item():.4f} o={maxes[3].max().item():.4f})"
            )

    # ---- lifecycle hooks (called from base_model, thin) --------------------

    def register_models(self, pipe) -> None:
        """Register the pipe's transformer(s) and move running-max buffers to GPU.

        A transformer declares candidate layers by calling
        ``register_fp8_comms_eligible_modules`` (usually next to installing USP
        processors). That order fixes each layer's scale index, so it must match
        between the calibration pass and inference.
        """
        for name in ("transformer", "transformer_2"):
            transformer = getattr(pipe, name, None)
            if transformer is None:
                continue
            attn_modules = resolve_fp8_comms_eligible_modules(transformer)
            if not attn_modules:
                raise RuntimeError(
                    f"[fp8_comms] {transformer.__class__.__name__} ({name}) registered "
                    f"no eligible attention modules, so fp8 comms cannot activate for "
                    f"it. The transformer wrapper must call "
                    f"register_fp8_comms_eligible_modules() where it installs its USP "
                    f"attention processors."
                )
            install_fp8_comms_layer_state(transformer, attn_modules)
            self.register_model(transformer, len(attn_modules))
        if torch.cuda.is_available():
            self.to_device_(torch.device("cuda", torch.cuda.current_device()))

    def needs_calibration(self) -> bool:
        """Dynamic (calibrated) scaling needs a throwaway pass; fixed scale does not."""
        return self.fixed_scale is None

    def calibrate(
        self,
        pipe,
        input_args: dict,
        run_pipe_fn,
        split_prompts_fn=None,
        batch_size: Optional[int] = None,
    ) -> None:
        """Run one throwaway pipe call to calibrate per-layer FP8 comms scales.

        ``run_pipe_fn`` / ``split_prompts_fn`` are supplied by the runner so this class
        stays free of runner internals.
        """
        from xfuser.core.utils.runner_utils import log

        log("Calibrating FP8 comms scales (throwaway inference pass)...")
        calib_args = copy.deepcopy(input_args)
        if split_prompts_fn is not None:
            calib_args = split_prompts_fn(calib_args)
        if batch_size and isinstance(calib_args.get("prompt"), list):
            calib_args["prompt"] = calib_args["prompt"][:batch_size]
        run_pipe_fn(calib_args)
        for name in ("transformer", "transformer_2"):
            transformer = getattr(pipe, name, None)
            if transformer is not None:
                self.sync(transformer)
        log("FP8 comms calibration complete.")

    # ---- per-step observation hooks (called from the transformer forward) --

    def observe_qkv(self, attn, query, key, value, backend) -> bool:
        """During calibration, measure amaxes on the tensors USP will quantize.

        USP Hadamard-rotates Q,K before the fp8 all-to-all, so measure rotated copies
        (measurement-only; the flowing tensors are untouched). Returns True when this
        model's calibrated scales are ready to apply on this step.
        """
        fp8_owner = getattr(attn, "fp8_comms_owner", None)
        if fp8_owner is None or not hasattr(attn, "fp8_comms_layer_idx"):
            return False
        model_state = self.get_model_state(fp8_owner)
        if model_state is None:
            return False
        if model_state.synced:
            return True
        calib_query, calib_key = _rotate_for_backend(query, key, backend)
        self.update_running_max(fp8_owner, attn.fp8_comms_layer_idx, calib_query, calib_key, value)
        return False

    def observe_output(self, attn, out) -> None:
        """During calibration, measure the attention-output amax for one layer."""
        fp8_owner = getattr(attn, "fp8_comms_owner", None)
        if fp8_owner is None or not hasattr(attn, "fp8_comms_layer_idx"):
            return
        model_state = self.get_model_state(fp8_owner)
        if model_state is None or model_state.synced:
            return
        self.update_o_running_max(fp8_owner, attn.fp8_comms_layer_idx, out)


# ---- attention hooks (called from USP / Wan) -------------------------------
#
# Free functions so USP can attach FP8 comms without a wrapper, and so Wan's
# hybrid path can splat extras without a `fp8_comms is None` guard.


_FP8_COMMS_ELIGIBLE_MODULES_ATTR = "_fp8_comms_eligible_modules"


def register_fp8_comms_eligible_modules(transformer, modules) -> None:
    """Record attention modules eligible for Ulysses FP8 communications.

    Registration provides per-layer calibration state but does not force FP8:
    hybrid schedules still gate communications on the effective backend for
    each call. The order is the per-layer scale index for calibration and
    scatter. Include every self-attention module that executes an eligible
    Ulysses collective, including refiners; omit cross-attention and modules
    without that collective.

    Walking ``named_modules()`` is the wrong default for the same reason.
    """
    object.__setattr__(transformer, _FP8_COMMS_ELIGIBLE_MODULES_ATTR, tuple(modules))


def resolve_fp8_comms_eligible_modules(transformer) -> list:
    return list(getattr(transformer, _FP8_COMMS_ELIGIBLE_MODULES_ATTR, ()))


def install_fp8_comms_layer_state(transformer, attn_modules) -> None:
    """Register the per-layer fp8-comms buffers on each self-attention module.

    Owns the buffer contract (names/shapes + owner link). Buffers are non-persistent
    (kept out of the state_dict) and registered pre-compile so torch.compile captures
    them as graph inputs. Called after the model is loaded/moved to its device (via
    register_models), so each buffer is placed on its module's device rather than
    defaulting to CPU.
    """
    for layer_idx, attn in enumerate(attn_modules):
        device = next(attn.parameters()).device
        for name in ("fp8_q_scale", "fp8_k_scale", "fp8_v_scale", "fp8_o_scale"):
            attn.register_buffer(name, torch.ones(1, dtype=torch.float32, device=device), persistent=False)
        attn.register_buffer(
            "fp8_comms_layer_idx",
            torch.tensor([layer_idx], dtype=torch.long, device=device),
            persistent=False,
        )
        # Plain attribute (not an nn.Module child) so the transformer is not
        # registered as a submodule of attn (which would recurse forever).
        object.__setattr__(attn, "fp8_comms_owner", transformer)


def fp8_attention_kwargs(fp8_comms, attn, query, key, value, is_cross_attention, backend) -> dict:
    """Extras to splat into the attention call for fp8 comms, or ``{}`` when it does not apply.

    Gates on the backend before observing: calibration must measure the rotated Q/K, and only
    pre-quantization backends rotate, so observing on a non-rotating hybrid step would inflate
    the scale with the unrotated amax.
    """
    if is_cross_attention or fp8_comms is None:
        return {}
    if not _accepts_prequantized(backend):
        return {}
    synced = fp8_comms.observe_qkv(attn, query, key, value, backend)
    if not synced:
        return {}
    return {"fp8_comms": _call_scales(attn)}


def _call_scales(attn) -> Fp8CommsCall:
    return Fp8CommsCall(attn.fp8_q_scale, attn.fp8_k_scale, attn.fp8_v_scale, attn.fp8_o_scale)


def synced_call(fp8_comms, attn, backend) -> Optional[Fp8CommsCall]:
    """The scales of a self-attention call once calibration has synced them, else None: for a
    caller that has no whole Q/K/V to observe, and leaves the call to one that does until then."""
    if fp8_comms is None or not _accepts_prequantized(backend):
        return None
    owner = getattr(attn, "fp8_comms_owner", None)
    state = None if owner is None else fp8_comms.get_model_state(owner)
    if state is None or not state.synced or not hasattr(attn, "fp8_comms_layer_idx"):
        return None
    return _call_scales(attn)


def fp8_observe_output(fp8_comms, attn, out, is_cross_attention) -> None:
    """Measure the attention-output amax for calibration (no-op when fp8 comms is off/cross-attn)."""
    if is_cross_attention or fp8_comms is None:
        return
    fp8_comms.observe_output(attn, out)


# ---- backend facts, read from the spec rather than a list here -------------


def _spec(backend):
    from xfuser.core.attention import registry

    return registry.find(backend)


def _accepts_prequantized(backend) -> bool:
    """Whether this backend can be handed fp8 Q/K/V plus descales."""
    spec = _spec(backend)
    return spec is not None and spec.accepts_prequantized


def _rotate_for_backend(query, key, backend):
    """Rotate Q/K the way this backend's fp8 path expects, or leave them.

    Returns the inputs untouched for backends that do not rotate, so callers
    apply it unconditionally. Declared on the spec, so a new fp8 backend that
    rotates cannot be silently left out the way a hardcoded list allowed.
    """
    spec = _spec(backend)
    if spec is None or spec.prequant_rotate is None:
        return query, key
    return spec.prequant_rotate(query, key)


# ---- the codec: what an FP8 call puts on the wire, whichever all-to-all carries it ----


def _per_tensor_quant(x: torch.Tensor, scale_t: torch.Tensor):
    """Quantize x to FP8 with a fixed pre-allocated scale. Returns (x_fp8, descale)."""
    import aiter

    fp8_dtype = aiter.dtypes.fp8
    dtype_max = torch.finfo(fp8_dtype).max
    # Clamp before the cast: fp8 has no saturation, so overflow would cast to NaN.
    x_fp8 = (x.float() / scale_t).clamp(-dtype_max, dtype_max).to(fp8_dtype)
    return x_fp8, scale_t


def quantize_inputs(query, key, value, call: Fp8CommsCall, backend):
    """Q and K rotated as `backend`'s FP8 path expects, and Q/K/V quantized with the layer's scales."""
    query, key = _rotate_for_backend(query, key, backend)
    return tuple(_per_tensor_quant(x, s)[0] for x, s in zip((query, key, value), call[:3]))


def hadamard_wire_dtype(backend) -> Optional[torch.dtype]:
    """The FP8 dtype `quantize_inputs` writes when it rotates Q/K for `backend` with
    hadamard.rotate_qk, else None: what a kernel that fuses this codec has to reproduce."""
    import aiter

    from xfuser.core.attention.numerics import hadamard

    spec = _spec(backend)
    if spec is None or spec.prequant_rotate is not hadamard.rotate_qk:
        return None
    return aiter.dtypes.fp8


def prequantized_kwargs(q_descale, k_descale, v_descale) -> dict:
    """The attention kwargs for a backend that is handed `quantize_inputs`' tensors."""
    return {"pre_quantized": True, "q_descale": q_descale, "k_descale": k_descale, "v_descale": v_descale}


def quantize_output(out: torch.Tensor, o_scale: torch.Tensor) -> torch.Tensor:
    return _per_tensor_quant(out, o_scale)[0]


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _quantize_kernel(src, dst, scale, n, FP8_MAX: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(src + offs, mask=mask).to(tl.float32) / tl.load(scale).to(tl.float32)
        x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        tl.store(dst + offs, x.to(dst.dtype.element_ty), mask=mask)

except ImportError:  # pragma: no cover - only where Triton is absent
    _quantize_kernel = None

_QUANTIZE_BLOCK = 4096


def quantize_output_eager(out: torch.Tensor, o_scale: torch.Tensor) -> torch.Tensor:
    """`quantize_output` in one pass, for code that runs eagerly (inside an op), where the torch
    ops take four over the output (convert, divide, clamp, cast). The result has `out`'s strides."""
    quantized = torch.empty_like(out, dtype=_fp8_dtype())
    # empty_like keeps the strides only of a dense tensor, which the kernel walks as flat storage.
    if _quantize_kernel is None or not out.is_cuda or quantized.stride() != out.stride():
        return quantize_output(out, o_scale)
    n = out.numel()
    _quantize_kernel[(triton.cdiv(n, _QUANTIZE_BLOCK),)](
        out, quantized, o_scale, n, FP8_MAX=torch.finfo(quantized.dtype).max, BLOCK=_QUANTIZE_BLOCK
    )
    return quantized


def dequantize_output(out_fp8: torch.Tensor, o_scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (out_fp8.float() * o_scale).to(dtype)


# ---- quantized all-to-all helpers (called from USP, thin) ------------------


def fp8_comms_input_all_to_all(query, key, value, q_scale, k_scale, v_scale, backend):
    """Rotate Q,K, quantize Q/K/V to FP8 using per-layer scales, and run interleaved
    input all-to-alls. Returns (query, key, value, attn_kwargs_update, qkv_amaxes)."""
    from xfuser.model_executor.layers.usp import _ft_c_input_all_to_all

    query, key = _rotate_for_backend(query, key, backend)
    q_fp8, q_descale = _per_tensor_quant(query, q_scale)
    query = _ft_c_input_all_to_all(q_fp8)
    k_fp8, k_descale = _per_tensor_quant(key, k_scale)
    key = _ft_c_input_all_to_all(k_fp8)
    v_fp8, v_descale = _per_tensor_quant(value, v_scale)
    value = _ft_c_input_all_to_all(v_fp8)

    qkv_amaxes = (q_descale.item(), k_descale.item(), v_descale.item()) if _FP8_LOG_SCALES else None
    return query, key, value, prequantized_kwargs(q_descale, k_descale, v_descale), qkv_amaxes


def fp8_comms_output_all_to_all(out: torch.Tensor, o_scale: torch.Tensor, qkv_amaxes=None):
    """Quantize attention output to FP8, run output all-to-all, dequantize back."""
    from xfuser.model_executor.layers.usp import _ft_c_output_all_to_all

    if _FP8_LOG_SCALES and qkv_amaxes is not None:
        out_amax = out.abs().amax().item()
        rank = dist.get_rank()
        q_amax, k_amax, v_amax = qkv_amaxes
        logger.info(
            f"[fp8_scales rank{rank}] q_amax={q_amax:.4f} k_amax={k_amax:.4f} "
            f"v_amax={v_amax:.4f} out_amax={out_amax:.4f}"
        )
    restore_dtype = out.dtype
    out_fp8 = quantize_output(out, o_scale)
    return dequantize_output(_ft_c_output_all_to_all(out_fp8), o_scale, restore_dtype)


# ---- config validation (module-level, mirrors validate_vae_config) ---------


def setup_fp8_comms(
    fp8_comms,
    pipe,
    input_args,
    run_pipe_fn,
    split_prompts_fn=None,
    batch_size=None,
) -> None:
    """Register the pipe's transformers and run calibration if needed.

    No-op when fp8 comms is off (``fp8_comms is None``). Owns the register -> calibrate
    sequence so the runner only makes one call; ``run_pipe_fn``/``split_prompts_fn`` are
    runner callbacks (calibration must run the pipe, which the runner owns).
    """
    if fp8_comms is None:
        return
    fp8_comms.register_models(pipe)
    if fp8_comms.needs_calibration():
        fp8_comms.calibrate(
            pipe,
            input_args,
            run_pipe_fn,
            split_prompts_fn=split_prompts_fn,
            batch_size=batch_size,
        )


def validate_fp8_comms_config(config, capabilities, settings) -> None:
    """Raise if --use_fp8_comms is requested but unsupported by the model/config; no-op if off."""
    if not config.use_fp8_comms:
        return
    from xfuser.core.attention import registry as attention_registry
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed.attention_schedule import AttentionSchedule

    def _parse(name, kind):
        if name is None:
            return None
        try:
            return AttentionBackendType[name.upper()]
        except KeyError:
            raise ValueError(f"Invalid {kind}: {name}")

    if not capabilities.use_fp8_comms:
        raise ValueError(f"Model {settings.model_name} does not support --use_fp8_comms.")
    if getattr(config, "pipefusion_parallel_degree", 1) > 1:
        raise ValueError(
            "--use_fp8_comms does not support PipeFusion because its joint-attention "
            "path cannot mix FP8 communication tensors with BF16 joint tensors."
        )
    if (config.ulysses_degree or 1) <= 1:
        raise ValueError("--use_fp8_comms requires ulysses_degree > 1.")
    if config.enable_sequential_cpu_offload or config.enable_model_cpu_offload or config.enable_group_cpu_offload:
        # The per-layer scale and running-max buffers cannot be reliably co-located
        # with the attention tensors when layers move on and off the GPU.
        raise ValueError("--use_fp8_comms is not supported with CPU offload.")
    effective_backends = set()
    if config.attention_backend:
        effective_backends.add(_parse(config.attention_backend, "attention backend"))
    if config.use_hybrid_attn_schedule:
        if config.hybrid_attn_schedule:
            effective_backends.update(
                AttentionSchedule.from_comma_delimited_string(config.hybrid_attn_schedule).backends
            )
        else:
            if config.hybrid_attn_low_precision_backend:
                effective_backends.add(
                    _parse(
                        config.hybrid_attn_low_precision_backend,
                        "hybrid low-precision attention backend",
                    )
                )
            if config.hybrid_attn_high_precision_backend:
                effective_backends.add(
                    _parse(
                        config.hybrid_attn_high_precision_backend,
                        "hybrid high-precision attention backend",
                    )
                )
    supports_prequant = attention_registry.types_where(accepts_prequantized=True)
    if not effective_backends & supports_prequant:
        raise ValueError(
            f"--use_fp8_comms requires an attention backend that supports pre-quantization "
            f"({', '.join(sorted(b.name for b in supports_prequant))}). "
            f"Set --attention_backend, --hybrid_attn_schedule, or "
            f"--hybrid_attn_low_precision_backend / --hybrid_attn_high_precision_backend "
            f"so at least one scheduled backend supports pre-quantization."
        )
    logger.info(
        "fp8 comms feeds pre-quantized Q/K/V to AITER MHA v4 when eligible, "
        "with the dense FP8 attention kernel retained as the fallback."
    )
