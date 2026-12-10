"""Wan's FFN as two A6W6 host GEMMs (``--post_attention_monokernel``), through AITER's
``a6w6_host_ops``.

FFN up applies its bias and the tanh GELU in its epilogue and stores the result straight
as FFN down's MXFP6 A (bit for bit ``quant_mxfp6_gemm`` of the BF16 GELU output); FFN
down applies its bias. This replaces the up GEMM, the bias + GELU kernel and the
quantize between them. Both projections are packed in the host's row order
(``xFuserMXFP6Linear.weight_packed_host``).
"""

from typing import Optional

import torch

_COLUMNS = {}


def _columns(bias):
    """``bias`` as the FP32 the host GEMM takes; a parameter's copy is made once and kept."""
    key = (bias.data_ptr(), bias.numel(), bias.dtype)
    cols = _COLUMNS.get(key)
    if cols is None:
        cols = _COLUMNS[key] = bias.float().contiguous()
    return cols


def _gate(gate):
    return None if gate is None else gate.float().reshape(-1).contiguous()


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


def _ffn(a, a_scale, rows, k, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None):
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear, a6w6_host_linear_to_a

    h, h_scale = a6w6_host_linear_to_a(a, a_scale, w_up, s_up, _columns(b_up), rows=rows, in_features=k, gelu=True)
    # With a residual: out = bf16(residual + gate * bf16(FFN)), the block's gated residual in the epilogue.
    return a6w6_host_linear(
        h,
        h_scale,
        w_down,
        s_down,
        _columns(b_down),
        rows=rows,
        in_features=b_up.numel(),
        residual=None if residual is None else residual.contiguous(),
        gate=None if residual is None else _gate(gate),
    )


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
    in_features: int,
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
    return _ffn(a, a_scale, rows, in_features, w_up, s_up, b_up, w_down, s_down, b_down, residual, gate)


@fused_ffn_a6w6_prequantized.register_fake
def _(a, a_scale, rows, in_features, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None):
    return a.new_empty((rows, b_down.numel()), dtype=torch.bfloat16)


def fused_ffn_prequantized(ffn, a, a_scale, like, residual=None, gate=None):
    """The FFN on its input already packed: shaped like ``like``; with ``residual`` and ``gate``
    (a [D] FP32 vector), ``bf16(residual + gate * FFN)``."""
    up, down = ffn.net[0].proj, ffn.net[2]
    if not (hasattr(up, "weight_packed_host") and hasattr(down, "weight_packed_host")):
        raise RuntimeError("a packed FFN input needs the FFN in the A6W6 host layout (--post_attention_monokernel)")
    rows = like.numel() // like.shape[-1]
    out = torch.ops.xfuser.fused_ffn_a6w6_prequantized(
        a,
        a_scale,
        rows,
        up.in_features,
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
    in_features: int,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A projection on its input packed as ``quant_mxfp6_gemm`` packs it, on the A6W6 host with the bias in
    the epilogue (weight in the host's row order): [rows, out]; with ``residual`` ([rows, out] BF16) and
    ``gate`` ([out] FP32, or None for ones), ``bf16(residual + gate * out)``."""
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear as linear

    n = bias.numel()
    return linear(
        a,
        a_scale,
        weight,
        weight_scale,
        _columns(bias),
        rows=rows,
        in_features=in_features,
        residual=None if residual is None else residual.reshape(rows, n).contiguous(),
        gate=None if residual is None else _gate(gate),
    )


@a6w6_host_linear.register_fake
def _(a, a_scale, rows, in_features, weight, weight_scale, bias, residual=None, gate=None):
    return a.new_empty((rows, bias.numel()), dtype=torch.bfloat16)


def host_linear(linear, quantized, like, residual=None, gate=None):
    """``linear`` (MXFP6, host layout, with bias) on its input packed as ``quantized``: shaped like ``like`` with
    the projection's width."""
    rows = like.numel() // like.shape[-1]
    out = torch.ops.xfuser.a6w6_host_linear(
        quantized[0],
        quantized[1],
        rows,
        linear.in_features,
        linear.weight_packed_host,
        linear.weight_scale_host,
        linear.bias,
        None if residual is None else residual.reshape(rows, -1),
        gate,
    )
    return out.view(*like.shape[:-1], -1)
