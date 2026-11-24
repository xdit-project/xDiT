"""Wan's FFN as two A6W6 host GEMMs (XDIT_FUSED_FFN=1, with MXFP6 GEMMs).

FFN up applies its bias and the tanh GELU in its epilogue and stores the result straight
as FFN down's MXFP6 A (bit for bit ``quant_mxfp6_gemm`` of the BF16 GELU output); FFN
down applies its bias. This replaces the up GEMM, the bias + GELU kernel and the
quantize between them. Both projections are packed in the host's row order
(``xFuserMXFP6Linear.weight_packed_host``).
"""

import os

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
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    m, k = x2.shape
    hidden, n = b_up.numel(), b_down.numel()
    a, a_scale = aiter.quant_mxfp6_gemm(x2)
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
    return out.view(*shape[:-1], n)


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
