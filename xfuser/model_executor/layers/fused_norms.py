"""Wan's LayerNorm + modulation sites, each straight into the next GEMM's MXFP6 or MXFP4 A
(``--post_attention_monokernel``).

AITER's ``norm_quant`` (``a6w6_host_ops``) does per row ``y = bf16(LayerNorm(res) * mul +
add)`` and stores ``y`` as ``quant_mxfp6_gemm`` packs it, in one pass; ``a4w4_host_ops``'
stores it as ``get_hip_quant(QuantType.per_1x32)(y, shuffle=True)`` returns it. The Wan
block (``transformer_wan.fused_block_forward``) uses them at three sites: norm1 +
modulation into the pre-attention monokernel, norm2 into the cross-attention Q projection,
and norm3 + modulation into the FFN. The residuals before norm2 and norm3 run in the
epilogues of the GEMMs that precede them.
"""

import torch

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


@torch.library.custom_op("xfuser::norm_quant", mutates_args=())
def norm_quant(
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float, add_one: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 A of ``bf16(LayerNorm(res) * m + add)``, ``m = 1 + mul`` with ``add_one`` (AdaLN's scale as is)."""
    from aiter.ops.flydsl.a6w6_host_ops import norm_quant as quantize

    return quantize(res.contiguous(), _f32(mul), _f32(add), eps=eps, add_one=add_one)


@norm_quant.register_fake
def _(res, mul, add, eps, add_one=False):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = res.shape[-1]
    packed, scale = mxfp6_gemm_pack_size(res.numel() // d, d)
    return res.new_empty(packed, dtype=torch.uint8), res.new_empty(scale, dtype=torch.uint8)


@torch.library.custom_op("xfuser::norm_quant_mxfp4", mutates_args=())
def norm_quant_mxfp4(
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float, add_one: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``norm_quant`` into the MXFP4 A of the A4W4 GEMMs: codes and shuffled E8M0 scales, as bytes."""
    from aiter.ops.flydsl.a4w4_host_ops import norm_quant as quantize

    codes, scales = quantize(res.contiguous(), _f32(mul), _f32(add), eps=eps, add_one=add_one)
    return codes.view(torch.uint8), scales.view(torch.uint8)


@norm_quant_mxfp4.register_fake
def _(res, mul, add, eps, add_one=False):
    from xfuser.model_executor.layers.mxfp4_linear import mxfp4_scale_shape

    d = res.shape[-1]
    rows = res.numel() // d
    return res.new_empty((rows, d // 2), dtype=torch.uint8), res.new_empty(
        mxfp4_scale_shape(rows, d), dtype=torch.uint8
    )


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
