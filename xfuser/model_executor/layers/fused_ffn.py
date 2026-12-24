"""Wan's FFN as two host GEMMs (``--post_attention_monokernel``), on AITER's A6W6 host
(``a6w6_host_ops``) or A4W4 host (``a4w4_host_ops``).

FFN up applies its bias and the tanh GELU in its epilogue and stores the result straight
as FFN down's A (bit for bit ``quant_mxfp6_gemm``, or the MXFP4 quantize, of the BF16 GELU
output); FFN down applies its bias. This replaces the up GEMM, the bias + GELU kernel and the
quantize between them. Both projections are packed in the host's row order
(``xFuserMXFP6Linear.weight_packed_host``, ``xFuserMXFP4Linear.weight_shuffle_host``); with
the hybrid GEMM schedule, each step runs on its active linears' host.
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


def step_linear(linear):
    """The linear ``linear`` runs this step: a hybrid GEMM schedule's active one, or itself."""
    return linear.active_linear() if hasattr(linear, "active_linear") else linear


def host_gemm(linear) -> Optional[str]:
    """The host GEMM ``linear`` runs on this step: "a6w6" or "a4w4" when its step linear is
    packed in that host's row order, else None."""
    linear = step_linear(linear)
    if hasattr(linear, "weight_packed_host"):
        return "a6w6"
    if hasattr(linear, "weight_shuffle_host"):
        return "a4w4"
    return None


def host_weight(linear):
    """``linear``'s step linear with its weight and scales in the host's row order."""
    linear = step_linear(linear)
    weight = linear.weight_packed_host if hasattr(linear, "weight_packed_host") else linear.weight_shuffle_host
    return linear, weight, linear.weight_scale_host


def _host_ops(gemm):
    """AITER's ``(linear, linear_to_a)`` on the ``gemm`` host."""
    if gemm == "a4w4":
        from aiter.ops.flydsl.a4w4_host_ops import a4w4_host_linear, a4w4_host_linear_to_a

        return a4w4_host_linear, a4w4_host_linear_to_a
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear, a6w6_host_linear_to_a

    return a6w6_host_linear, a6w6_host_linear_to_a


def _quantize(x2, gemm):
    """``x2`` as the ``gemm`` host takes its A."""
    import aiter

    if gemm == "a4w4":
        return aiter.get_hip_quant(aiter.QuantType.per_1x32)(x2, shuffle=True)
    return aiter.quant_mxfp6_gemm(x2)


def _ffn(a, a_scale, rows, k, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None, gemm="a6w6"):
    linear, linear_to_a = _host_ops(gemm)
    h, h_scale = linear_to_a(a, a_scale, w_up, s_up, _columns(b_up), rows=rows, in_features=k, gelu=True)
    # With a residual: out = bf16(residual + gate * bf16(FFN)), the block's gated residual in the epilogue.
    return linear(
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


def _fused_ffn(x, w_up, s_up, b_up, w_down, s_down, b_down, gemm):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    a, a_scale = _quantize(x2, gemm)
    return _ffn(a, a_scale, x2.shape[0], x2.shape[1], w_up, s_up, b_up, w_down, s_down, b_down, gemm=gemm).view(
        *shape[:-1], b_down.numel()
    )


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
    return _fused_ffn(x, w_up, s_up, b_up, w_down, s_down, b_down, "a6w6")


@fused_ffn_a6w6.register_fake
def _(x, w_up, s_up, b_up, w_down, s_down, b_down):
    return x.new_empty((*x.shape[:-1], b_down.numel()), dtype=torch.bfloat16)


@torch.library.custom_op("xfuser::fused_ffn_a4w4", mutates_args=())
def fused_ffn_a4w4(
    x: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    b_up: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    b_down: torch.Tensor,
) -> torch.Tensor:
    """``fused_ffn_a6w6`` on the A4W4 host."""
    return _fused_ffn(x, w_up, s_up, b_up, w_down, s_down, b_down, "a4w4")


@fused_ffn_a4w4.register_fake
def _(x, w_up, s_up, b_up, w_down, s_down, b_down):
    return x.new_empty((*x.shape[:-1], b_down.numel()), dtype=torch.bfloat16)


def _host_ffn(ffn):
    """The FFN's host GEMM this step with ``host_weight`` of up and down, or None when they
    are not both packed for the same host."""
    up, down = ffn.net[0].proj, ffn.net[2]
    gemm = host_gemm(up)
    if gemm is None or host_gemm(down) != gemm:
        return None
    return gemm, host_weight(up), host_weight(down)


def fused_ffn_forward(ffn, hidden_states):
    """diffusers FeedForward (GELU tanh -> dropout -> Linear) through ``fused_ffn_a6w6`` or
    ``fused_ffn_a4w4`` when both projections carry that host's layout; otherwise its own forward."""
    host = _host_ffn(ffn)
    if host is None:
        return ffn._unfused_forward(hidden_states)
    gemm, (up, w_up, s_up), (down, w_down, s_down) = host
    op = torch.ops.xfuser.fused_ffn_a4w4 if gemm == "a4w4" else torch.ops.xfuser.fused_ffn_a6w6
    out = op(hidden_states.to(torch.bfloat16), w_up, s_up, up.bias, w_down, s_down, down.bias)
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


@torch.library.custom_op("xfuser::fused_ffn_a4w4_prequantized", mutates_args=())
def fused_ffn_a4w4_prequantized(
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
    """``fused_ffn_a6w6_prequantized`` on the A4W4 host, the input in MXFP4 (``xfuser::mxfp4_quantize``)."""
    return _ffn(a, a_scale, rows, in_features, w_up, s_up, b_up, w_down, s_down, b_down, residual, gate, "a4w4")


@fused_ffn_a4w4_prequantized.register_fake
def _(a, a_scale, rows, in_features, w_up, s_up, b_up, w_down, s_down, b_down, residual=None, gate=None):
    return a.new_empty((rows, b_down.numel()), dtype=torch.bfloat16)


def fused_ffn_prequantized(ffn, a, a_scale, like, residual=None, gate=None):
    """The FFN on its input already packed for this step's host: shaped like ``like``; with
    ``residual`` and ``gate`` (a [D] FP32 vector), ``bf16(residual + gate * FFN)``."""
    host = _host_ffn(ffn)
    if host is None:
        raise RuntimeError(
            "a packed FFN input needs the FFN in the A6W6 or A4W4 host layout (--post_attention_monokernel)"
        )
    gemm, (up, w_up, s_up), (down, w_down, s_down) = host
    rows = like.numel() // like.shape[-1]
    ops = torch.ops.xfuser
    op = ops.fused_ffn_a4w4_prequantized if gemm == "a4w4" else ops.fused_ffn_a6w6_prequantized
    out = op(
        a,
        a_scale,
        rows,
        up.in_features,
        w_up,
        s_up,
        up.bias,
        w_down,
        s_down,
        down.bias,
        None if residual is None else residual.reshape(rows, -1),
        gate,
    )
    return out.view(*like.shape[:-1], -1)


def _host_linear(a, a_scale, rows, in_features, weight, weight_scale, bias, residual, gate, gemm):
    linear, _ = _host_ops(gemm)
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
    return _host_linear(a, a_scale, rows, in_features, weight, weight_scale, bias, residual, gate, "a6w6")


@a6w6_host_linear.register_fake
def _(a, a_scale, rows, in_features, weight, weight_scale, bias, residual=None, gate=None):
    return a.new_empty((rows, bias.numel()), dtype=torch.bfloat16)


@torch.library.custom_op("xfuser::a4w4_host_linear", mutates_args=())
def a4w4_host_linear(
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
    """``a6w6_host_linear`` on the A4W4 host, the input in MXFP4 (``xfuser::mxfp4_quantize``)."""
    return _host_linear(a, a_scale, rows, in_features, weight, weight_scale, bias, residual, gate, "a4w4")


@a4w4_host_linear.register_fake
def _(a, a_scale, rows, in_features, weight, weight_scale, bias, residual=None, gate=None):
    return a.new_empty((rows, bias.numel()), dtype=torch.bfloat16)


def host_linear(linear, quantized, like, residual=None, gate=None):
    """``linear`` (with bias, its step linear in a host's layout) on its input packed for that host as
    ``quantized``: shaped like ``like`` with the projection's width."""
    gemm = host_gemm(linear)
    linear, weight, weight_scale = host_weight(linear)
    rows = like.numel() // like.shape[-1]
    op = torch.ops.xfuser.a4w4_host_linear if gemm == "a4w4" else torch.ops.xfuser.a6w6_host_linear
    out = op(
        quantized[0],
        quantized[1],
        rows,
        linear.in_features,
        weight,
        weight_scale,
        linear.bias,
        None if residual is None else residual.reshape(rows, -1),
        gate,
    )
    return out.view(*like.shape[:-1], -1)
