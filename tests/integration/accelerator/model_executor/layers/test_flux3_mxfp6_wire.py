"""FLUX.3's MXFP6 operands from its packing kernel against those of AITER's quantizers. One GPU: every rank's launch,
then the copies between the ranks in torch."""

import pytest

pytestmark = pytest.mark.rocm

torch = pytest.importorskip("torch")

EPS = 1e-6


@pytest.fixture(scope="module")
def device():
    from xfuser.core.utils.aiter_imports import load_module

    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950" or load_module("xfuser.model_executor.layers.flux3_mxfp6_wire.kernels") is None:
        pytest.skip(f"requires FlyDSL and AITER's MXFP6 attention on gfx950, found {arch}")
    return torch.device("cuda", 0)


def _inputs(generator, device, rows, groups_heads, world):
    from xfuser.model_executor.layers.flux3_mxfp6_wire.layout import D

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    projections = [
        (randn(rows, 3 * groups_heads * D) * torch.exp(randn(rows, 1) * 0.5)).bfloat16() for _ in range(world)
    ]
    weights = [1 + 0.2 * randn(D) for _ in range(2)]
    angles = [randn(rows, D // 2).repeat_interleave(2, dim=1) * 3 for _ in range(world)]
    return projections, weights, [(a.cos(), a.sin()) for a in angles]


def _exact_operands(projection, weights, rotary, heads):
    """Q, K and V [rows, heads, D] in fp32, as `xFuserFlux3AttnProcessor._norm_rope` makes them."""
    q, k, v = (x.float().unflatten(-1, (heads, -1)) for x in projection.chunk(3, dim=-1))
    cos, sin = (t[:, None] for t in rotary)
    out = []
    for x, weight in ((q, weights[0]), (k, weights[1])):
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weight
        turned = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)
        out.append(x * cos + turned * sin)
    return (*out, v)


# Rows with and without a tail, all head group sizes, 4 and 8 ranks: FLUX.3 at 2048x2048 has 4116 joint rows a rank.
@pytest.mark.parametrize(("rows", "heads", "world"), [(4116, 3, 4), (1044, 3, 4), (256, 2, 8), (192, 1, 8)])
@torch.no_grad()
def test_the_operands_are_those_of_aiters_quantizers(device, rows, heads, world):
    from aiter.ops import mha_v4, mha_v4_quant

    from xfuser.model_executor.layers import flux3_mxfp6_wire
    from xfuser.model_executor.layers.flux3_mxfp6_wire import kernels
    from xfuser.model_executor.layers.flux3_mxfp6_wire.layout import V_REC, V_SREC, Layout

    at, generator = Layout(rows, heads, world), torch.Generator(device=device).manual_seed(rows)
    projections, weights, rotary = _inputs(generator, device, rows, world * heads, world)
    # Not zeros: a byte that is read and that nothing wrote shows.
    images, inboxes = (
        [torch.full((nbytes,), 255, dtype=torch.uint8, device=device) for _ in range(world)]
        for nbytes in (world * at.stage_bytes, at.inbox_bytes)
    )
    for rank in range(world):
        kernels.pack(
            *(projections[rank], images[rank], inboxes[rank], *weights, flux3_mxfp6_wire.rope_pairs(rotary[rank])),
            **dict(heads=heads, world=world, rank=rank, eps=EPS),
        )
    receiver = world - 1
    for sender in range(receiver):
        for src, dst, nbytes in at.copies(sender, receiver):
            inboxes[receiver][dst : dst + nbytes] = images[sender][src : src + nbytes]
    region = inboxes[receiver]
    if at.tail:
        two = region.repeat(2)  # the regions of two head groups
        kernels.convert_tail(region, rows=rows, heads=heads, world=world)
        kernels.convert_tail(two, rows=rows, heads=heads, world=world, groups=2)
        assert torch.equal(two, region.repeat(2))

    parts = [_exact_operands(p, weights, r, world * heads) for p, r in zip(projections, rotary)]
    mine = slice(receiver * heads, (receiver + 1) * heads)
    q, k, v = (torch.cat([part[t][:, mine] for part in parts]) for t in range(3))
    whole = at.records * 128
    order = torch.cat([torch.arange(r * rows, r * rows + whole) for r in range(world)])
    order = torch.cat([order, *(torch.arange(r * rows + whole, (r + 1) * rows) for r in range(world))]).to(device)

    # V is converted as it is, so to the bytes of AITER's quantizer.
    codes, scales = mha_v4_quant.quantize_v_mxfp6_fp6_p(v[order][None].bfloat16())
    for piece, want, nbytes in (("v", codes, V_REC), ("vs", scales, V_SREC)):
        nbytes *= heads * at.all_records
        want = want.as_strided((want.untyped_storage().nbytes(),), (1,), 0).view(torch.uint8)[:nbytes]
        assert torch.equal(region[at.inbox[piece] : at.inbox[piece] + nbytes], want), piece

    # Q and K are not rounded to bf16 on their way, so some of their codes are a step from those AITER makes of the bf16
    # values. The attention on them has to be as near to exact attention as AITER's own (0.997 to 1.004 of its error).
    stock = mha_v4.mha_v4(*(x[None].bfloat16().contiguous() for x in (q, k, v)), *[mha_v4.AttentionFormat.MXFP6] * 3)
    out = flux3_mxfp6_wire._Operands().attend(rows, region, heads, world)
    exact = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(0, 1) for x in (q, k, v)))
    ours, aiters = ((x[0].float() - exact).norm().item() for x in (out, stock.transpose(1, 2)))
    assert ours < 1.02 * aiters
