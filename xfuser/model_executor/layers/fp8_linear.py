import functools
import os
import torch
import torch.nn as nn
from typing import Optional

from xfuser.core.utils.aiter_imports import load_aiter, require_aiter

# base_model.py reports a missing AITER before fp8 is used.
_SHUFFLE = "aiter.ops.shuffle"
_PRESHUFFLE_GEMM = "aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale"


@functools.lru_cache(maxsize=1)
def _hip_quant_per_1x128():
    # aiter.get_hip_quant rebuilds a dispatch dict + functools.partial on every call (its
    # triton twin get_triton_quant is lru_cached; the hip one is not).
    aiter = require_aiter()
    return aiter.get_hip_quant(aiter.QuantType.per_1x128)


def _has_preshuffle() -> bool:
    """Return True if AITER has the preshuffle blockscale GEMM. Older AITER does not have it."""
    gemm = load_aiter(_PRESHUFFLE_GEMM)
    return hasattr(gemm, "gemm_a8w8_blockscale_preshuffle") and load_aiter(_SHUFFLE) is not None


_FP8_BLOCK = 128
_PRESHUFFLE_LAYOUT = (16, 16)

# Default off: AITER has no tuned block-128 preshuffle kernel for gfx1201, so preshuffle falls back
# to a small-M triton config and measured ~25% slower than plain there. Set XFUSER_FP8_PRESHUFFLE=1
# on an arch that does have one.
_PRESHUFFLE_ENABLED = os.environ.get("XFUSER_FP8_PRESHUFFLE", "0") != "0"


def _fp8_dtype() -> torch.dtype:
    from xfuser.envs import _is_npu

    if _is_npu():
        # AITER is ROCm-only and unavailable on NPU, so its `aiter.dtypes.fp8`
        # alias is not reachable there. Use torch's native e4m3fn dtype, which
        # carries the same finfo max (448.0) as AITER's fp8 alias.
        return torch.float8_e4m3fn
    return require_aiter().dtypes.fp8


def _fp8_max() -> float:
    return torch.finfo(_fp8_dtype()).max


def _quantize_weight_blocks(w_blocks: torch.Tensor, w_amax: torch.Tensor) -> torch.Tensor:
    fp8_max = _fp8_max()
    # One scale-mul + in-place clamp, then cast — avoids the extra full-size bf16 temps a
    # (divide, multiply, clamp) chain would materialise at load time.
    scale = (fp8_max / w_amax)[:, None, :, None]
    return (w_blocks * scale).clamp_(-fp8_max, fp8_max).to(_fp8_dtype())


def _pad_cols_to_multiple(t: torch.Tensor, block: int) -> tuple[torch.Tensor, bool]:
    c_pad = (-t.shape[-1]) % block
    if c_pad == 0:
        return t, False
    return torch.nn.functional.pad(t, (0, c_pad)), True


def quantize_weight_to_fp8_blockscale_plain(
    weight: torch.Tensor,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-128 FP8 quantize a weight to the plain (non-preshuffle) layout.

    Returns (w_fp8 [N, K] fp8, w_scale [ceil(N/128), ceil(K/128)] float32). Mirrors
    xFuserFP8BlockScaleLinear._quantize_weights' plain branch; used by the transformers
    HfQuantizer load path (aiter_fp8_quantizer), which stores fp8 under a state-dict
    key rather than calling load_and_quantize_weights.
    """
    N, K = weight.shape
    n_blocks = (N + _FP8_BLOCK - 1) // _FP8_BLOCK
    k_blocks = (K + _FP8_BLOCK - 1) // _FP8_BLOCK
    target = device if device is not None else weight.device
    w = weight.to(device=target)
    r_pad = (-N) % _FP8_BLOCK
    c_pad = (-K) % _FP8_BLOCK
    if r_pad or c_pad:
        w = torch.nn.functional.pad(w, (0, c_pad, 0, r_pad))
    w_blocks = w.reshape(n_blocks, _FP8_BLOCK, k_blocks, _FP8_BLOCK)
    w_amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    w_scale = w_amax.float() / _fp8_max()
    w_q = _quantize_weight_blocks(w_blocks, w_amax)
    w_q = w_q.reshape(n_blocks * _FP8_BLOCK, k_blocks * _FP8_BLOCK)
    if r_pad or c_pad:
        w_q = w_q[:N, :K].contiguous()
    return w_q, w_scale


_FP8_NPU_DEQUANT_CACHE: dict = {}
_FP8_NPU_DEQUANT_CACHE_MAX = 1024
# Cap the transient fp32 upcast of one dequantized weight to this many bytes by
# chunking the N dimension of the NPU reference GEMM (see _fp8_blockscale_gemm_npu).
_FP8_NPU_DEQUANT_CHUNK_BYTES = 1 << 30  # 1 GiB


def clear_fp8_npu_dequant_cache() -> None:
    """Clear the NPU block-128 dequant cache (loading-time guard).

    The cache key mixes id()/data_ptr()/_version; inference tensors keep
    _version == 0, so if a weight tensor is freed and a new tensor is later
    allocated at the same address, a stale dequantized entry from a previous
    model could be served. Steady-state inference does not trigger it, but
    clearing at weight-load time removes the hazard.
    """
    _FP8_NPU_DEQUANT_CACHE.clear()


def _tensor_version(t: torch.Tensor) -> int:
    try:
        return t._version
    except RuntimeError:
        # torch.inference_mode tensors do not track a version counter.
        return 0


def _fp8_blockscale_gemm_npu(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    """NPU branch: reference dequantized matmul for the block-128 FP8 GEMM.

    910B3 cannot cast float8_e4m3fn on-device (the aclnn fp8 copy is unsupported
    in this torch_npu/CANN build), so the block dequantization runs on the host
    and the fp32 result is transferred to the NPU for the matmul. The dequantized
    weight is cached in fp16 (same footprint as fp8) so repeated per-step calls
    only move the layer to the device instead of re-dequantizing on every forward.
    The matmul is chunked over N so the transient fp32 upcast of the weight stays
    bounded on the device (a whole-layer fp32 upcast can OOM a 64G card on the
    largest layers). This is a correctness-preserving reference path (identical
    math to the GPU kernel modulo dtype rounding), kept as the conservative NPU
    default until a native ``torch_npu.npu_quant_matmul`` (w8a8) hookup is wired
    in. Never reached on GPU/CPU.
    """
    n_, k_ = w_fp8.shape
    n_blocks = (n_ + _FP8_BLOCK - 1) // _FP8_BLOCK
    k_blocks = (k_ + _FP8_BLOCK - 1) // _FP8_BLOCK
    cache_key = (
        id(w_fp8),
        # Inference tensors (created under torch.inference_mode) do not track a
        # version counter; treat them as version 0 so the key stays stable.
        _tensor_version(w_fp8),
        w_fp8.data_ptr(),
        w_scale.data_ptr(),
    )
    w_deq16 = _FP8_NPU_DEQUANT_CACHE.get(cache_key)
    if w_deq16 is None:
        w = w_fp8.detach().to(device="cpu", dtype=torch.float32)
        scale = w_scale.detach().to(device="cpu", dtype=torch.float32)
        pad_n = n_blocks * _FP8_BLOCK - n_
        pad_k = k_blocks * _FP8_BLOCK - k_
        if pad_n or pad_k:
            w = torch.nn.functional.pad(w, (0, pad_k, 0, pad_n))
        w_blocks = w.reshape(n_blocks, _FP8_BLOCK, k_blocks, _FP8_BLOCK)
        w_deq = (w_blocks * scale[:n_blocks, :k_blocks][:, None, :, None]).reshape(
            n_blocks * _FP8_BLOCK, k_blocks * _FP8_BLOCK
        )[:n_, :k_]
        w_deq16 = w_deq.to(torch.float16).contiguous()
        if len(_FP8_NPU_DEQUANT_CACHE) >= _FP8_NPU_DEQUANT_CACHE_MAX:
            # FIFO: drop the oldest inserted entry instead of clearing the whole
            # cache, so a large model keeps its hot layers resident.
            _FP8_NPU_DEQUANT_CACHE.pop(next(iter(_FP8_NPU_DEQUANT_CACHE)))
        _FP8_NPU_DEQUANT_CACHE[cache_key] = w_deq16
    x32 = x.to(torch.float32)
    # Chunk over the output (N) dimension so the fp32 upcast of the dequantized
    # weight stays bounded on the device (this branch runs when x.device.type is
    # "npu"). Chunking over N is mathematically identical: each output element's
    # K-reduction is unchanged.
    chunk = max(1, _FP8_NPU_DEQUANT_CHUNK_BYTES // max(1, k_ * 4))
    if n_ <= chunk:
        out = torch.matmul(x32, w_deq16.to(device=x.device, dtype=torch.float32).transpose(0, 1))
    else:
        parts = []
        for start in range(0, n_, chunk):
            end = min(start + chunk, n_)
            w32 = w_deq16[start:end].to(device=x.device, dtype=torch.float32).transpose(0, 1)
            parts.append(torch.matmul(x32, w32))
        out = torch.cat(parts, dim=-1)
    return out.to(torch.bfloat16)


@torch.library.custom_op("xfuser::fp8_blockscale_gemm", mutates_args=())
def _fp8_blockscale_gemm(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    if x.device.type == "npu":
        # NPU: AITER's ROCm/CUDA kernel is unavailable; use the reference
        # dequantized matmul (see _fp8_blockscale_gemm_npu). GPU path untouched.
        return _fp8_blockscale_gemm_npu(x, w_fp8, w_scale)
    K = x.shape[1]
    x_padded, needs_pad = _pad_cols_to_multiple(x, _FP8_BLOCK)
    x_q, x_scale = _hip_quant_per_1x128()(x_padded, quant_dtype=_fp8_dtype())
    if needs_pad:
        x_q = x_q[:, :K].contiguous()
    return require_aiter().gemm_a8w8_blockscale(x_q, w_fp8, x_scale, w_scale)


@_fp8_blockscale_gemm.register_fake
def _(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    M = x.shape[0]
    N = w_fp8.shape[0]
    return torch.empty(M, N, dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("xfuser::fp8_blockscale_gemm_preshuffle", mutates_args=())
def _fp8_blockscale_gemm_preshuffle(
    x: torch.Tensor,
    w_shuffle: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    k_padded: int,
) -> torch.Tensor:
    # Weight already in (N/16, K*16) fragment order from load. x_scale must be
    # transposed-contiguous — the preshuffle kernel reads it as is_x_scale_tranposed=True (sic).
    if x.device.type == "npu":
        # Preshuffle layout is AITER-specific (shuffle_weight fragment order); the
        # NPU reference branch cannot dequant it without aiter. Conservative default:
        # refuse explicitly on NPU. Unreachable in practice because preshuffle
        # requires AITER's shuffle_weight at load time.
        raise NotImplementedError(
            "FP8 blockscale preshuffle GEMM is not enabled on NPU: the preshuffle "
            "layout is AITER/ROCm-only with no NPU dequant path. Use the plain "
            "(non-preshuffle) path or --gemm_quantization none."
        )
    K = x.shape[1]
    if K < k_padded:
        x = torch.nn.functional.pad(x, (0, k_padded - K))
    x_q, x_scale = _hip_quant_per_1x128()(x, quant_dtype=_fp8_dtype())
    x_scale = x_scale.transpose(0, 1).contiguous().view(x_scale.shape[0], x_scale.shape[1])
    out = require_aiter(_PRESHUFFLE_GEMM).gemm_a8w8_blockscale_preshuffle(
        x_q, w_shuffle, x_scale, w_scale, dtype=torch.bfloat16
    )
    return out[:, :n].contiguous() if out.shape[1] != n else out


@_fp8_blockscale_gemm_preshuffle.register_fake
def _(
    x: torch.Tensor,
    w_shuffle: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    k_padded: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=x.device)


def _rehome_sentinel(sentinel: torch.Tensor, fn) -> torch.Tensor:
    """Put the `weight` sentinel wherever `fn` puts real tensors, without copying it.

    A meta sentinel reaches here whenever a layer is quantized under the replicated meta context:
    the broadcast fills weight_fp8 and weight_scale with real data but cannot rehome a plain
    __dict__ attribute, so the pipeline's later move to device is the first thing to touch it, and
    that move is a copy meta cannot satisfy. The sentinel holds no data to copy — it exists only to
    advertise dtype and device — so rebuild it on the target instead of moving it.
    """
    if sentinel.is_meta:
        return fn(torch.empty(0, dtype=sentinel.dtype))
    return fn(sentinel)


class xFuserFP8BlockScaleLinear(nn.Module):
    """
    Drop-in nn.Linear replacement, block-128 FP8 w8a8 on AITER.

    Weights pre-quantized at load time. Activations quantized inside the custom op
    via aiter.get_hip_quant(QuantType.per_1x128) — fused with GEMM under torch.compile.
    Plain gemm_a8w8_blockscale by default; preshuffle (offline weight reorder for
    gemm_a8w8_blockscale_preshuffle) is opt-in via XFUSER_FP8_PRESHUFFLE=1 — it measured
    ~25% slower on gfx1201/RDNA4.

    Scale shapes:
        weight_scale: [ceil(N/128), ceil(K/128)]
        x_scale (runtime): [M, K/128]
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None, preshuffle: bool = True
    ):
        super().__init__()
        # Preshuffle needs a newer AITER and can be disabled via env for A/B measurement.
        # Fall back to the plain blockscale path when the kernel is absent or forced off.
        if preshuffle and (not _PRESHUFFLE_ENABLED or not _has_preshuffle()):
            preshuffle = False
        self.in_features = in_features
        self.out_features = out_features
        self.preshuffle = preshuffle
        # Dtype of the original bf16/fp16 linear, used for the `weight` sentinel.
        self._compute_dtype = dtype or torch.bfloat16
        self.register_parameter("weight", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def load_and_quantize_weights(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self._quantize_weights(weight, device=device)
        if bias is not None and self.bias is not None:
            target = device if device is not None else bias.device
            self.bias = torch.nn.Parameter(bias.to(device=target, dtype=bias.dtype).detach())
        self._install_weight_sentinel()

    def _install_weight_sentinel(self) -> None:
        """Keep `weight` a real, 0-element, bf16 tensor once fp8 lives in `weight_fp8`.

        T5-family text encoders cast activations to `wo.weight.dtype` unless it is int8; an fp8
        `weight` would force an fp8 activation into the bf16/fp16-only AITER quant kernel (abort),
        and a None `weight` raises AttributeError. A bf16 sentinel makes the dtype match so no cast
        happens; forward uses `weight_fp8`.

        Stored as a plain __dict__ attribute (not a param/buffer): it must stay invisible to
        named_parameters/named_buffers so it neither inflates the replicated-broadcast tensor count
        (rank0 vs peers must agree) nor collides with the DiT quantizer's later `weight` handling.
        0-element ⇒ no VRAM.
        """
        self._parameters.pop("weight", None)
        self._buffers.pop("weight", None)
        dev = self.weight_fp8.device if getattr(self, "weight_fp8", None) is not None else None
        self.__dict__["weight"] = torch.empty(0, dtype=self._compute_dtype, device=dev)

    def absorb_fp8_weight_from_weight_attr(self) -> None:
        """Move loader-stored fp8 out of `weight` into `weight_fp8`, then install the sentinel.

        The transformers HfQuantizer path stores fp8 under `weight` (the loader requires that key);
        normalize it to the DiT layout (fp8 in `weight_fp8`, bf16 sentinel in `weight`). Plain
        layout — the TE swap uses preshuffle=False. No-op if `weight` is not fp8.
        """
        weight = getattr(self, "weight", None)
        if weight is None or weight.dtype != _fp8_dtype():
            return
        self.weight_fp8 = nn.Parameter(weight.data, requires_grad=False)
        self._install_weight_sentinel()

    def _quantize_weights(self, weight: torch.Tensor, device: Optional[torch.device] = None) -> None:
        N, K = weight.shape
        n_blocks = (N + _FP8_BLOCK - 1) // _FP8_BLOCK
        k_blocks = (K + _FP8_BLOCK - 1) // _FP8_BLOCK

        target = device if device is not None else weight.device
        w = weight.to(device=target)
        r_pad = (-N) % _FP8_BLOCK
        c_pad = (-K) % _FP8_BLOCK
        if r_pad or c_pad:
            w = torch.nn.functional.pad(w, (0, c_pad, 0, r_pad))
            was_padded = True
        else:
            was_padded = False

        w_blocks = w.reshape(n_blocks, _FP8_BLOCK, k_blocks, _FP8_BLOCK)
        w_amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)  # [n_blocks, k_blocks]
        w_scale = w_amax.float() / _fp8_max()

        w_q = _quantize_weight_blocks(w_blocks, w_amax)
        w_q = w_q.reshape(n_blocks * _FP8_BLOCK, k_blocks * _FP8_BLOCK)

        # bf16 weight is done with; drop it before shuffle/slice so the load peak isn't
        # bf16 + fp8(w_q) + fp8(w_shuffle) held at once.
        del w, w_blocks

        # Preshuffle stores the 128-padded weight permanently. For 128-aligned dims that
        # matches plain's numel (free speed), but for non-aligned dims the padding is pure
        # persistent VRAM waste. Only preshuffle when padding is zero; otherwise store exact
        # [N,K] plain (forward reads self.preshuffle, so flip it here too).
        if self.preshuffle and was_padded:
            self.preshuffle = False

        if self.preshuffle:
            # Dims are 128-aligned here (128-multiples satisfy the kernel's N%16, K%32 rule).
            n_pad = n_blocks * _FP8_BLOCK
            k_pad = k_blocks * _FP8_BLOCK
            shuffle_weight = require_aiter(_SHUFFLE).shuffle_weight
            w_shuffle = shuffle_weight(w_q, _PRESHUFFLE_LAYOUT).reshape(
                n_pad // _PRESHUFFLE_LAYOUT[0], k_pad * _PRESHUFFLE_LAYOUT[0]
            )
            self.weight_fp8 = nn.Parameter(w_shuffle, requires_grad=False)
            self.register_buffer("weight_scale", w_scale, persistent=True)
            return

        if was_padded:
            w_q = w_q[:N, :K].contiguous()

        # weight_fp8 as Parameter (not buffer) so FSDP2 shards it across ranks.
        # requires_grad=False: inference only, no gradient needed.
        self.weight_fp8 = nn.Parameter(w_q, requires_grad=False)
        self.register_buffer("weight_scale", w_scale, persistent=True)

    def _gemm_operands(self, x: torch.Tensor):
        """Resolve the weight and its scale, both on the device the GEMM will launch on.

        The kernel takes each of these as a raw pointer, so one of them on host aborts the launch
        naming only an argument index. They are different kinds of state and no single mechanism
        carries all of it: `weight_fp8` is a parameter FSDP2 shards and restores from its own copy,
        `weight_scale` an ordinary buffer that only a module move carries, and `weight` a plain
        attribute that neither looks at. A route that touches one and not the others separates them —
        the scale is what lags behind a sharded component onloaded per forward by
        --enable_model_cpu_offload. The scale is [ceil(N/128), ceil(K/128)] floats, small enough to
        rehome here rather than trust the move; a misplaced weight is too big to move under the
        caller's feet, so say so instead of letting the kernel abort on a pointer number.
        """
        # DiT streaming path stores fp8 in `weight_fp8` (and nulls `weight`); the transformers
        # HfQuantizer path stores fp8 under `weight` (state-dict fill). Resolve either.
        weight_fp8 = getattr(self, "weight_fp8", None)
        if weight_fp8 is None:
            weight_fp8 = self.weight
        if weight_fp8 is None:
            raise RuntimeError(
                "FP8 weight not initialized. Call load_and_quantize_weights() or load a checkpoint first."
            )
        scale = self.weight_scale
        if scale.device != x.device:
            scale = scale.to(x.device)
            self.weight_scale = scale
        if weight_fp8.device != x.device:
            raise RuntimeError(
                f"FP8 weight is on {weight_fp8.device} but its activation is on {x.device}, so the "
                "block-scale GEMM has nothing it can launch. The weight was left behind by whatever "
                "last moved this module."
            )
        return weight_fp8, scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        original_shape = input.shape
        x = input.reshape(-1, self.in_features)
        if x.dtype not in (torch.bfloat16, torch.float16):
            compute_dtype = (
                self._compute_dtype if self._compute_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            )
            x = x.to(compute_dtype)
        weight_fp8, weight_scale = self._gemm_operands(x)
        if self.preshuffle:
            k_padded = ((self.in_features + _FP8_BLOCK - 1) // _FP8_BLOCK) * _FP8_BLOCK
            output = torch.ops.xfuser.fp8_blockscale_gemm_preshuffle(
                x,
                weight_fp8,
                weight_scale,
                self.out_features,
                k_padded,
            ).to(input.dtype)
        else:
            output = torch.ops.xfuser.fp8_blockscale_gemm(
                x,
                weight_fp8,
                weight_scale,
            ).to(input.dtype)
        if self.bias is not None:
            output = output + self.bias
        return output.view(*original_shape[:-1], self.out_features)

    def move_fp8_weights_to(self, device) -> None:
        """Move just the quantized weight tensors (and the `weight` sentinel that advertises their
        device) to `device`, leaving everything else alone.

        Load-time eviction needs this instead of a plain .to(): a freshly quantized layer can still
        hold tensors that cannot move, such as a meta `bias` the loader has yet to stream.
        """
        self.weight_fp8 = nn.Parameter(self.weight_fp8.data.to(device), requires_grad=False)
        self.weight_scale = self.weight_scale.to(device)
        sentinel = self.__dict__.get("weight")
        if sentinel is not None:
            self.__dict__["weight"] = _rehome_sentinel(sentinel, lambda t: t.to(device))

    def _apply(self, fn, *args, **kwargs):
        """Carry the `weight` sentinel along with .to()/.cuda()/.cpu().

        nn.Module._apply only walks _parameters and _buffers, and the sentinel is deliberately
        neither, so a module move would leave it advertising a stale device. Anything that probes
        `weight` then reads the wrong one. T5 does exactly that, via `wo.weight.dtype`.
        """
        module = super()._apply(fn, *args, **kwargs)
        sentinel = module.__dict__.get("weight")
        if sentinel is not None:
            module.__dict__["weight"] = _rehome_sentinel(sentinel, fn)
        return module

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
