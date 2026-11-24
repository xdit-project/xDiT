"""Wan's FFN as two A6W6 host GEMMs (XDIT_FUSED_FFN=1, with MXFP6 GEMMs).

FFN up applies its bias and the tanh GELU in its epilogue and stores the result straight
as FFN down's MXFP6 A (bit for bit ``quant_mxfp6_gemm`` of the BF16 GELU output); FFN
down applies its bias. This replaces the up GEMM, the bias + GELU kernel and the
quantize between them. Both projections are packed in the host's row order
(``xFuserMXFP6Linear.weight_packed_host``).
"""

import os
from typing import Optional

import torch

FUSED_FFN = os.environ.get("XDIT_FUSED_FFN", "0") == "1"
_KERNELS = {}
_BUFFERS = {}
_COLUMNS = {}


def is_fused_ffn_layer(full_name: str) -> bool:
    """The FFN projections to pack in the host layout (``runner_utils``)."""
    return FUSED_FFN and (full_name.endswith("ffn.net.0.proj") or full_name.endswith("ffn.net.2"))


def _kernel(k, **kw):
    key = (k, tuple(sorted(kw.items())))
    kern = _KERNELS.get(key)
    if kern is None:
        from aiter.jit.utils.chip_info import get_cu_num
        from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w

        kern = _KERNELS[key] = compile_a6w6_host_4w(K=k, num_cu=get_cu_num(), bias=True, **kw)
    return kern


def _columns(bias):
    cols = _COLUMNS.get(bias.data_ptr())
    if cols is None:
        cols = _COLUMNS[bias.data_ptr()] = bias.float().contiguous()
    return cols


@torch.library.custom_op("xfuser::fused_ffn_a6w6", mutates_args=())
def fused_ffn_a6w6(
    x: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    b_up: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    b_down: torch.Tensor,
) -> torch.Tensor:
    import aiter

    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    a, a_scale = aiter.quant_mxfp6_gemm(x2)
    return _ffn(a, a_scale, x2.shape[0], x2.shape[1], w_up, s_up, b_up, w_down, s_down, b_down).view(
        *shape[:-1], b_down.numel()
    )


def _ffn(a, a_scale, m, k, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None):
    import aiter
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    hidden, n = b_up.numel(), b_down.numel()
    x = a
    key = (m, hidden, x.device.index)
    buf = _BUFFERS.get(key)
    if buf is None:
        packed, scales = aiter.quant_mxfp6_gemm(torch.zeros(m, hidden, dtype=torch.bfloat16, device=x.device))
        buf = _BUFFERS[key] = (torch.zeros_like(packed), torch.zeros_like(scales))
    h, h_scale = buf
    stream = fx.Stream(torch.cuda.current_stream())
    dummy = _columns(b_up)[:1]
    _run_compiled(
        _kernel(k, out_a=True, gelu=True, out_c=False),
        a.view(-1),
        w_up.view(-1),
        dummy,
        a_scale.view(-1),
        s_up.view(-1),
        _columns(b_up),
        dummy,
        dummy,
        h.data_ptr(),
        h_scale.data_ptr(),
        m,
        hidden,
        stream,
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if residual is None:
        _run_compiled(
            _kernel(hidden),
            h.view(-1),
            w_down.view(-1),
            out.view(-1),
            h_scale.view(-1),
            s_down.view(-1),
            _columns(b_down),
            dummy,
            dummy,
            m,
            n,
            stream,
        )
    else:
        # out = bf16(residual + gate * bf16(FFN)): the block's gated residual in the epilogue.
        residual = residual.contiguous()
        gate = gate.float().reshape(-1).contiguous()
        _run_compiled(
            _kernel(hidden, residual_gate=True),
            h.view(-1),
            w_down.view(-1),
            out.view(-1),
            h_scale.view(-1),
            s_down.view(-1),
            _columns(b_down),
            dummy,
            dummy,
            residual.data_ptr(),
            gate.data_ptr(),
            m,
            n,
            stream,
        )
    return out


@fused_ffn_a6w6.register_fake
def _(x, w_up, s_up, b_up, w_down, s_down, b_down):
    return x.new_empty((*x.shape[:-1], b_down.numel()), dtype=torch.bfloat16)


def fused_ffn_forward(ffn, hidden_states):
    """diffusers FeedForward (GELU tanh -> dropout -> Linear) through ``fused_ffn_a6w6`` when
    both projections carry the host layout; otherwise its own forward."""
    up, down = ffn.net[0].proj, ffn.net[2]
    if not (hasattr(up, "weight_packed_host") and hasattr(down, "weight_packed_host")):
        return ffn._unfused_forward(hidden_states)
    out = torch.ops.xfuser.fused_ffn_a6w6(
        hidden_states.to(torch.bfloat16),
        up.weight_packed_host,
        up.weight_scale_host,
        up.bias,
        down.weight_packed_host,
        down.weight_scale_host,
        down.bias,
    )
    return out.to(hidden_states.dtype)


@torch.library.custom_op("xfuser::fused_ffn_a6w6_prequantized", mutates_args=())
def fused_ffn_a6w6_prequantized(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    rows: int,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    b_up: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    b_down: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fused_ffn_a6w6`` on an input already packed as ``quant_mxfp6_gemm`` packs it: [rows, out];
    with ``residual`` and ``gate``, ``bf16(residual + gate * FFN)``."""
    return _ffn(a, a_scale, rows, _in_features(w_up, b_up), w_up, s_up, b_up, w_down, s_down, b_down, residual, gate)


@fused_ffn_a6w6_prequantized.register_fake
def _(a, a_scale, rows, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None):
    return a.new_empty((rows, b_down.numel()), dtype=torch.bfloat16)


def _in_features(w_up, b_up):
    """K of the up projection from its packed size: rows * (K / 128 + PADK) * 24576 / 256."""
    tiles = w_up.numel() // 24576 // (b_up.numel() // 256)
    return (tiles - 2) * 128


def fused_ffn_prequantized(ffn, a, a_scale, like, residual=None, gate=None):
    """The FFN on its input already packed (XDIT_FUSED_NORMS): shaped like ``like``; with
    ``residual`` and ``gate`` (a [D] FP32 vector), ``bf16(residual + gate * FFN)``."""
    up, down = ffn.net[0].proj, ffn.net[2]
    if not (hasattr(up, "weight_packed_host") and hasattr(down, "weight_packed_host")):
        raise RuntimeError("XDIT_FUSED_NORMS needs the FFN in the A6W6 host layout (XDIT_FUSED_FFN=1)")
    rows = like.numel() // like.shape[-1]
    out = torch.ops.xfuser.fused_ffn_a6w6_prequantized(
        a,
        a_scale,
        rows,
        up.weight_packed_host,
        up.weight_scale_host,
        up.bias,
        down.weight_packed_host,
        down.weight_scale_host,
        down.bias,
        None if residual is None else residual.reshape(rows, -1),
        gate,
    )
    return out.view(*like.shape[:-1], -1)


@torch.library.custom_op("xfuser::a6w6_host_linear", mutates_args=())
def a6w6_host_linear(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A projection on its input packed as ``quant_mxfp6_gemm`` packs it, on the A6W6 host with the bias in
    the epilogue (weight in the host's row order): [rows, out]; with ``residual`` ([rows, out] BF16) and
    ``gate`` ([out] FP32), ``bf16(residual + gate * out)``."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    n = bias.numel()
    k = _in_features(weight, bias)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=a.device)
    stream = fx.Stream(torch.cuda.current_stream())
    dummy = _columns(bias)[:1]
    if residual is None:
        _run_compiled(
            _kernel(k),
            a.view(-1),
            weight.view(-1),
            out.view(-1),
            a_scale.view(-1),
            weight_scale.view(-1),
            _columns(bias),
            dummy,
            dummy,
            rows,
            n,
            stream,
        )
    else:
        residual = residual.reshape(rows, n).contiguous()
        # Without a gate the host's epilogue skips the gate loads (gate_ones).
        gate = None if gate is None else gate.float().reshape(-1).contiguous()
        _run_compiled(
            _kernel(k, residual_gate=True, gate_ones=gate is None),
            a.view(-1),
            weight.view(-1),
            out.view(-1),
            a_scale.view(-1),
            weight_scale.view(-1),
            _columns(bias),
            dummy,
            dummy,
            residual.data_ptr(),
            0 if gate is None else gate.data_ptr(),
            rows,
            n,
            stream,
        )
    return out


@a6w6_host_linear.register_fake
def _(a, a_scale, rows, weight, weight_scale, bias, residual=None, gate=None):
    return a.new_empty((rows, bias.numel()), dtype=torch.bfloat16)


def host_linear(linear, quantized, like, residual=None, gate=None):
    """``linear`` (MXFP6, host layout, with bias) on its input packed as ``quantized``: shaped like ``like`` with
    the projection's width."""
    rows = like.numel() // like.shape[-1]
    out = torch.ops.xfuser.a6w6_host_linear(
        quantized[0],
        quantized[1],
        rows,
        linear.weight_packed_host,
        linear.weight_scale_host,
        linear.bias,
        None if residual is None else residual.reshape(rows, -1),
        gate,
    )
    return out.view(*like.shape[:-1], -1)
