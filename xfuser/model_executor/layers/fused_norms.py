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


def _kernel(d, eps, residual, add_one=False):
    key = (d, eps, residual, add_one)
    k = _KERNELS.get(key)
    if k is None:
        from aiter.ops.flydsl.kernels.residual_norm_quant import compile_residual_norm_quant

        k = _KERNELS[key] = compile_residual_norm_quant(d, eps, residual=residual, add_one=add_one)
    return k


_F32 = {}


def _f32(t):
    """``t`` as contiguous FP32; a parameter's copy (BF16 norm weights) is made once and kept."""
    if t.dtype == torch.float32:
        return t.contiguous()
    key = (t.data_ptr(), t.numel(), t.dtype)
    got = _F32.get(key)
    if got is None:
        got = _F32[key] = t.float().contiguous()
    return got


def _a_buffers(rows, d, device):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    packed, scale = mxfp6_gemm_pack_size(rows, d)
    return torch.empty(packed, dtype=torch.uint8, device=device), torch.empty(scale, dtype=torch.uint8, device=device)


def _run(x, res, gate, mul, add, res_out, a, s, rows, d, eps, residual, add_one=False):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    zero = 0
    _run_compiled(
        _kernel(d, eps, residual, add_one),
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
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float, add_one: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 A of ``bf16(LayerNorm(res) * m + add)``, ``m = 1 + mul`` with ``add_one`` (AdaLN's scale as is)."""
    d = res.shape[-1]
    rows = res.numel() // d
    a, s = _a_buffers(rows, d, res.device)
    _run(None, res.contiguous(), None, _f32(mul), _f32(add), None, a, s, rows, d, eps, False, add_one)
    return a, s


@norm_quant.register_fake
def _(res, mul, add, eps, add_one=False):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = res.shape[-1]
    packed, scale = mxfp6_gemm_pack_size(res.numel() // d, d)
    return res.new_empty(packed, dtype=torch.uint8), res.new_empty(scale, dtype=torch.uint8)


@torch.library.custom_op("xfuser::adaln_modulation", mutates_args=())
def adaln_modulation(table: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
    """``table + temb`` in FP32, [6, D]: a Wan block's six AdaLN vectors in one kernel. Left to Inductor, the sum
    is recomputed in a separate small kernel for every fused op that takes one of the vectors; as one opaque op,
    each consumer gets a contiguous row of it."""
    # temb to FP32 first: a mixed-dtype add takes PyTorch's templated path, which launches two work-groups for these
    # 30k elements (~76 us); the same-dtype add is a few us. Same values (the cast is exact).
    return torch.add(table.float(), temb.float()).reshape(table.shape[-2], table.shape[-1])


@adaln_modulation.register_fake
def _(table, temb):
    return table.new_empty((table.shape[-2], table.shape[-1]), dtype=torch.float32)
