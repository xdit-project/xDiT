"""FLUX.3's Q, K and V sent through the SDMA Ulysses exchange as the MXFP6 operands its attention reads.

Under --ulysses_sdma_overlap_qkv FLUX.3 projects and sends Q, K and V one head group at a time, in bf16, and AITER's
MXFP6 attention converts them on the receiver. All of it can happen before the send instead:

    in bf16     projection | norm, RoPE, pack          | send, 2 bytes a value   | wait | seven conversions | attention
    as MXFP6    projection | norm, RoPE, convert, pack | send, 0.8 bytes a value | wait | rest of the rows  | attention

The projection may come from any linear. A head group's operands are those AITER's own quantizers make, up to the order
of the keys (`layout.py`) and the roundings of today's path to bf16, which the fused kernel leaves out.
"""

import torch

from xfuser.config.attention_a2a import AttentionA2AConfig
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed.sdma import ulysses
from xfuser.logger import init_logger, log_once
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.layers.flux3_mxfp6_wire.layout import K_REC, TILE, V_REC, V_SREC, D, layout_of
from xfuser.model_executor.layers.flydsl_utils import flydsl_check
from xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl import _arch, _rmsnorm_weight

logger = init_logger(__name__)

try:
    from xfuser.model_executor.layers.flux3_mxfp6_wire import kernels

    _IMPORTED = True
except Exception:  # pragma: no cover - only exercised where FlyDSL or its helpers in AITER are absent
    _IMPORTED = False

has_kernels = flydsl_check(_IMPORTED)

WIRE = "flux3-mxfp6"
PROFILE = "mxfp6-mxfp6"  # Attention A2A's name of these operands
BACKENDS = (AttentionBackendType.AITER_F6F6, AttentionBackendType.AITER_MXFP6)


class _Operands(ulysses.GroupFormat):
    def inbox_bytes(self, rows, heads, world):
        return layout_of(rows, heads, world).inbox_bytes

    def copies(self, rows, heads, world, sender, receiver):
        return layout_of(rows, heads, world).copies(sender, receiver)

    def completes(self, rows):
        return rows % TILE != 0

    def complete(self, rows, heads, world, regions):
        # Regions of one size follow one another in the inbox, and one launch converts them.
        for size in sorted(set(heads), reverse=True):
            alike = [region for h, region in zip(heads, regions) if h == size]
            kernels.convert_tail(alike[0], rows=rows, heads=size, world=world, groups=len(alike))

    def attend(self, rows, region, heads, world):
        from xfuser.core.attention.backends.aiter_mha_v4.attention_a2a import packed_output_views
        from xfuser.core.attention.backends.aiter_mha_v4.kernel import mha_v4_attention_a2a_packed

        at = layout_of(rows, heads, world)

        def part(piece, nbytes):
            return region[at.inbox[piece] : at.inbox[piece] + nbytes]

        tokens, records = at.sequence * heads, at.all_records * heads
        payloads = part("q", tokens * 96), part("k", records * K_REC + 256), part("v", records * V_REC)
        scales = part("qs", tokens * 4), part("ks", tokens * 4 + 64), part("vs", records * V_SREC)
        codecs = AttentionA2AConfig(profile=PROFILE).codecs
        operands, scales = packed_output_views(payloads, scales, (1, at.sequence, heads, D), codecs)
        return mha_v4_attention_a2a_packed(*operands, *scales, PROFILE, D**-0.5).transpose(1, 2)


ulysses.register_packed_format(WIRE, _Operands())


@torch.library.custom_op("xfuser::flux3_qkv_mxfp6_pack", mutates_args=())
def _pack(
    qkv: torch.Tensor,  # [S, 3 * G * D] bf16, rows may be strided
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    spec: list[int],
    g: int,
    group_name: str,
) -> torch.Tensor:
    """Head group g's image from its projection; this rank's own part goes into its region of the inbox."""
    log_once(logger, WIRE, "FLUX.3 sends Q, K and V as the MXFP6 operands of its attention.")
    group, exchange = usp_sdma._group(group_name), ulysses.Exchange.decode(spec, qkv.dtype)
    image = _pack_fake(qkv, wq, wk, cos, sin, eps, spec, g, group_name)
    kernels.pack(
        qkv,
        image.view(torch.uint8),
        ulysses.own_region(group, exchange, g),
        *(wq, wk, cos, sin),
        heads=exchange.sizes[g][0],
        world=exchange.world,
        rank=group.rank(),
        eps=eps,
    )
    return image


@_pack.register_fake
def _pack_fake(qkv, wq, wk, cos, sin, eps, spec, g, group_name):
    exchange = ulysses.Exchange.decode([int(n) for n in spec], qkv.dtype)  # the row count may be symbolic
    at = layout_of(exchange.rows[0], exchange.sizes[g][0], exchange.world)
    # In the dtype of the exchange's output, which it takes from what it sends.
    return qkv.new_empty(at.world * at.stage_bytes // 2)


def operands(attn, rotary_emb, batch, rows, backend, attention_kwargs, scales):
    """`usp_sdma.grouped_qkv_attention`'s `operands` for a FLUX.3 attention: None for a call that sends bf16 or FP8."""
    weights = [_rmsnorm_weight(norm, D) for norm in (attn.norm_q, attn.norm_k)]
    if (
        backend not in BACKENDS
        or not usp_sdma.kernel_issued()
        or scales is not None  # FP8 communication
        or any(value is not None for value in (attention_kwargs or {}).values())
        or batch != 1
        or rows < TILE
        or rotary_emb is None
        or any(t.dtype != torch.float32 or tuple(t.shape) != (rows, D) or not t.is_contiguous() for t in rotary_emb)
        or any(w is None or w.dtype != torch.float32 for w in weights)
        or attn.norm_q.eps != attn.norm_k.eps
        or not has_kernels()
        or _arch(rotary_emb[0]) != "gfx950"
        or torch.is_grad_enabled()
    ):
        return None
    eps = float(attn.norm_q.eps)

    def image(qkv, spec, g, group_name):
        rows = qkv.flatten(0, 1)
        return torch.ops.xfuser.flux3_qkv_mxfp6_pack(rows, *weights, *rotary_emb, eps, spec, g, group_name)

    return ulysses.PackedWire(WIRE), image
