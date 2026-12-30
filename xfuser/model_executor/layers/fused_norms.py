"""Wan's LayerNorm + modulation sites, each straight into the next GEMM's MXFP6 or INT8 A
(``--post_attention_monokernel``).

AITER's ``norm_quant`` (``a6w6_host_ops``) does per row ``y = bf16(LayerNorm(res) * mul +
add)`` and stores ``y`` as ``quant_mxfp6_gemm`` packs it, in one pass; ``int8_host_ops``'
stores it in INT8 with one scale per row. The Wan block
(``transformer_wan.fused_block_forward``) uses them at three sites: norm1 + modulation into
the pre-attention monokernel, norm2 into the cross-attention Q projection, and norm3 +
modulation into the FFN. The residuals before norm2 and norm3 run in the epilogues of the
GEMMs that precede them.
"""

import torch


@torch.library.custom_op("xfuser::norm_quant", mutates_args=())
def norm_quant(
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float, add_one: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 A of ``bf16(LayerNorm(res) * m + add)``, ``m = 1 + mul`` with ``add_one`` (AdaLN's scale as is).
    ``mul`` and ``add`` are FP32; the block passes its norm weights' FP32 buffers (``keep_fp32_norm_weights``)."""
    from aiter.ops.flydsl.a6w6_host_ops import norm_quant as quantize

    return quantize(res.contiguous(), mul.float().contiguous(), add.float().contiguous(), eps=eps, add_one=add_one)


@norm_quant.register_fake
def _(res, mul, add, eps, add_one=False):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = res.shape[-1]
    packed, scale = mxfp6_gemm_pack_size(res.numel() // d, d)
    return res.new_empty(packed, dtype=torch.uint8), res.new_empty(scale, dtype=torch.uint8)


@torch.library.custom_op("xfuser::norm_quant_int8", mutates_args=())
def norm_quant_int8(
    res: torch.Tensor, mul: torch.Tensor, add: torch.Tensor, eps: float, add_one: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``norm_quant`` into the A of the INT8 GEMMs: INT8 [rows, D], and one FP32 scale per row."""
    from aiter.ops.flydsl.int8_host_ops import norm_quant as quantize

    return quantize(res.contiguous(), mul.float().contiguous(), add.float().contiguous(), eps=eps, add_one=add_one)


@norm_quant_int8.register_fake
def _(res, mul, add, eps, add_one=False):
    d = res.shape[-1]
    rows = res.numel() // d
    return res.new_empty((rows, d), dtype=torch.int8), res.new_empty((rows,), dtype=torch.float32)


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
