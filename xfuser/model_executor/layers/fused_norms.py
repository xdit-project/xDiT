"""Wan's residual + LayerNorm + modulation sites, each straight into the next GEMM's MXFP6 A
(XDIT_FUSED_NORMS=1, with the monokernel and MXFP6 GEMMs).

AITER's ``residual_norm_quant`` does, per row, ``r = bf16(res + x * gate)`` (stored),
``y = bf16(LayerNorm(r) * mul + add)`` and stores ``y`` as ``quant_mxfp6_gemm`` packs it,
in one pass. The Wan block (``transformer_wan.fused_block_forward``) uses it at three
sites: norm1 + modulation into the pre-attention monokernel (no residual), gate +
residual + norm2 into the cross-attention Q projection, and residual + norm3 +
modulation into the FFN.
"""

import os

import torch

FUSED_NORMS = os.environ.get("XDIT_FUSED_NORMS", "0") == "1"
_KERNELS = {}


def _kernel(d, eps, residual):
    key = (d, eps, residual)
    k = _KERNELS.get(key)
    if k is None:
        from aiter.ops.flydsl.kernels.residual_norm_quant import compile_residual_norm_quant

        k = _KERNELS[key] = compile_residual_norm_quant(d, eps, residual=residual)
    return k


def _a_buffers(rows, d, device):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    packed, scale = mxfp6_gemm_pack_size(rows, d)
    return torch.empty(packed, dtype=torch.uint8, device=device), torch.empty(scale, dtype=torch.uint8, device=device)


def _run(x, res, gate, mul, add, res_out, a, s, rows, d, eps, residual):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    zero = 0
    _run_compiled(
        _kernel(d, eps, residual),
        x.data_ptr() if x is not None else zero,
        res.data_ptr(),
        gate.data_ptr() if gate is not None else zero,
        mul.data_ptr(),
        add.data_ptr(),
        res_out.data_ptr() if res_out is not None else zero,
        a.data_ptr(),
        s.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )


@torch.library.custom_op("xfuser::residual_norm_quant", mutates_args=())
def residual_norm_quant(
    x: torch.Tensor, res: torch.Tensor, gate: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(``bf16(res + x * gate)``, MXFP6 A of ``bf16(LayerNorm(r) * mul + add)``)."""
    d = res.shape[-1]
    rows = res.numel() // d
    res_out = torch.empty_like(res)
    a, s = _a_buffers(rows, d, res.device)
    _run(
        x.contiguous(),
        res.contiguous(),
        gate.float().contiguous(),
        mul.float().contiguous(),
        add.float().contiguous(),
        res_out,
        a,
        s,
        rows,
        d,
        eps,
        True,
    )
    return res_out, a, s


@residual_norm_quant.register_fake
def _(x, res, gate, mul, add, eps):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = res.shape[-1]
    packed, scale = mxfp6_gemm_pack_size(res.numel() // d, d)
    return torch.empty_like(res), res.new_empty(packed, dtype=torch.uint8), res.new_empty(scale, dtype=torch.uint8)


@torch.library.custom_op("xfuser::norm_quant", mutates_args=())
def norm_quant(
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 A of ``bf16(LayerNorm(res) * mul + add)``."""
    d = res.shape[-1]
    rows = res.numel() // d
    a, s = _a_buffers(rows, d, res.device)
    _run(
        None,
        res.contiguous(),
        None,
        mul.float().contiguous(),
        add.float().contiguous(),
        None,
        a,
        s,
        rows,
        d,
        eps,
        False,
    )
    return a, s


@norm_quant.register_fake
def _(res, mul, add, eps):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = res.shape[-1]
    packed, scale = mxfp6_gemm_pack_size(res.numel() // d, d)
    return res.new_empty(packed, dtype=torch.uint8), res.new_empty(scale, dtype=torch.uint8)
