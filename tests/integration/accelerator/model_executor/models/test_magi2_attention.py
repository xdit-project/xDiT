"""MAGI-2's ROCm attention stand-ins (magi2/rocm/attention.py, refiner_attention.py) against fp32 torch."""

import pytest
import torch

pytestmark = pytest.mark.rocm


@pytest.fixture(scope="module", autouse=True)
def _rocm_with_aiter():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    pytest.importorskip("aiter")


def _rand(*shape, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda").bfloat16()


def _attend(q, k, v, mask=None):
    """fp32 softmax attention per head: q [N, hq, d], k/v [M, hk, d] (GQA), mask [N, M] -> out, lse [hq, N]."""
    rep = q.shape[1] // k.shape[1]
    k, v = k.float().repeat_interleave(rep, 1), v.float().repeat_interleave(rep, 1)
    s = torch.einsum("nhd,mhd->hnm", q.float(), k) * q.shape[-1] ** -0.5
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse[..., None]).nan_to_num(0.0)
    return torch.einsum("hnm,mhd->nhd", p, v), lse


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("backend", ["v3", "v4"])
@pytest.mark.parametrize("with_sink", [False, True])
def test_varlen_with_sink(monkeypatch, backend, with_sink):
    """fa3_varlen_func_with_sink: per-segment attention, the sink logits folded into the softmax."""
    from xfuser.model_executor.models.magi2.rocm import attention, options

    monkeypatch.setattr(options, "_OPTIONS", options.Magi2Options(attn_backend=backend))
    H, D = 4, 128
    lens = [1500, 300, 2048, 17]  # long segments batched on v4, short ones on v3
    T = sum(lens)
    q, k, v = _rand(T, H, D, seed=1), _rand(T, H, D, seed=2), _rand(T, H, D, seed=3)
    sink = (_rand(3, H, seed=4).float() * 2).bfloat16() if with_sink else None
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")

    out = attention.fa3_varlen_func_with_sink(q, k, v, cu, cu, max(lens), max(lens), sink=sink, softmax_scale=D**-0.5)
    ref = torch.empty(T, H, D, device="cuda")
    for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
        o, lse = _attend(q[a:b], k[a:b], v[a:b])
        if sink is not None:  # sink tokens: extra logits with no value
            lse_sink = torch.logsumexp(sink.float(), 0)  # [H]
            o = o * torch.sigmoid(lse - lse_sink[:, None]).transpose(0, 1)[..., None]
        ref[a:b] = o
    assert _rel(out, ref) < 1e-2


def _refiner_ranges(video_blocks, block, text, neighbours, align):
    """Refiner-like ranges: each 128-row video query block attends to a few key blocks (shifted by `align`
    so they are or are not page aligned) and the text tail; text queries attend to everything."""
    N = video_blocks * block + text
    q_ranges, k_ranges = [], []
    for i in range(video_blocks):
        q = (i * block, (i + 1) * block)
        for j in sorted({max(0, min(video_blocks - 1, i + o)) for o in neighbours}):
            k_start = j * block + (align if j else 0)
            q_ranges.append(q)
            k_ranges.append((k_start, (j + 1) * block))
        q_ranges.append(q)
        k_ranges.append((video_blocks * block, N))
    q_ranges.append((video_blocks * block, N))
    k_ranges.append((0, N))
    return N, q_ranges, k_ranges


@pytest.mark.parametrize("align", [0, 8], ids=["paged", "gathered"])
@pytest.mark.parametrize("hq,hk", [(4, 4), (8, 2)])
def test_refiner_flex_attention(align, hq, hk):
    """flex_attention (MagiAttention's FFA over (q range, k range) pairs): paged and gathered plans."""
    from xfuser.model_executor.models.magi2.rocm import refiner_attention

    D = 128
    N, qr, kr = _refiner_ranges(video_blocks=12, block=128, text=77, neighbours=(-2, 0, 1), align=align)
    q, k, v = _rand(N, hq, D, seed=5), _rand(N, hk, D, seed=6), _rand(N, hk, D, seed=7)
    q_ranges = torch.tensor(qr, dtype=torch.int32, device="cuda")
    k_ranges = torch.tensor(kr, dtype=torch.int32, device="cuda")

    out, lse = refiner_attention.flex_attention(q, k, v, q_ranges, k_ranges)
    mask = torch.zeros(N, N, dtype=torch.bool, device="cuda")
    for (qa, qb), (ka, kb) in zip(qr, kr):
        mask[qa:qb, ka:kb] = True
    ref, ref_lse = _attend(q, k, v, mask)
    assert _rel(out, ref) < 1e-2
    torch.testing.assert_close(lse.float(), ref_lse.transpose(0, 1), rtol=0, atol=2e-2)


def test_refiner_dense_attention():
    """flash_attn_func stand-in, [b, s, h, d] dense non-causal."""
    from xfuser.model_executor.models.magi2.rocm import refiner_attention

    b, s, h, d = 2, 333, 4, 128
    q, k, v = _rand(b, s, h, d, seed=8), _rand(b, s, h, d, seed=9), _rand(b, s, h, d, seed=10)
    out = refiner_attention.flash_attn_func(q, k, v)
    ref = torch.stack([_attend(q[i], k[i], v[i])[0] for i in range(b)])
    assert _rel(out, ref) < 1e-2
