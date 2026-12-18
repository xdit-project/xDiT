"""MAGI-2's FlyDSL attention prologue / epilogue (magi2/rocm/qk_rope.py, attn_return.py) against torch."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.rocm

D = 128


@pytest.fixture(scope="module", autouse=True)
def _gfx950_with_kernels():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip("requires gfx950")
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from xfuser.model_executor.models.magi2.rocm import a6w6_linear

    if not a6w6_linear.available():
        pytest.skip("requires an AITER with MAGI-2's FlyDSL kernels (gemm_a6w6_4wave_host, mxfp6_a_store)")


def _norm(n_mod, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n_mod * D, device="cuda", generator=g) * 0.1
    return SimpleNamespace(weight=w, weight_bias=1.0, eps=1e-6)


def _ref_norm_rope(x, inv_perm, modality, norm, cos, sin):
    """x [T, H, D] permuted order -> natural order, rmsnorm * (w[modality] + 1), rotate-half RoPE, fp32."""
    x = x[inv_perm].float()
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
    w = norm.weight.view(-1, D)[modality if norm.weight.numel() > D else torch.zeros_like(modality)]
    n = x * r * (w[:, None, :] + norm.weight_bias)
    R = cos.shape[-1]
    c, s = cos[:, None, :].float(), sin[:, None, :].float()
    n1, n2 = n[..., :R], n[..., R : 2 * R]
    return torch.cat([n1 * c - n2 * s, n2 * c + n1 * s, n[..., 2 * R :]], -1)


def _peer_major(x, peers):
    T, H, _ = x.shape
    return x.view(T, peers, H // peers, D).transpose(0, 1).contiguous()


def _close(out, ref):
    # computed in fp32 and rounded to bf16 once: at most an ulp apart from the bf16 of the fp32 reference
    torch.testing.assert_close(out.float(), ref.bfloat16().float(), rtol=1 / 128, atol=1e-2)


@pytest.mark.parametrize("R", [16, 32, 64])
@pytest.mark.parametrize("n_mod", [1, 2])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32, torch.uint8])
def test_qk_norm_rope(R, n_mod, cs_dtype, idx_dtype):
    from xfuser.model_executor.models.magi2.rocm import qk_rope

    T, H = 333, 6
    torch.manual_seed(0)
    qkv = torch.randn(T, 3 * H * D, device="cuda").bfloat16()
    inv_perm = torch.randperm(T, device="cuda")
    modality = torch.randint(0, n_mod, (T,), device="cuda")
    qn, kn = _norm(n_mod, 1), _norm(n_mod, 2)
    perm_in = inv_perm if idx_dtype == torch.uint8 else inv_perm.to(idx_dtype)  # a permutation needs > 8 bits
    mod_in = modality.to(idx_dtype)
    rope = torch.randn(T, 2 * R, device="cuda").to(cs_dtype)
    sin, cos = rope.tensor_split(2, -1)
    q, k, v = qk_rope.qk_norm_rope(qkv, perm_in, mod_in, qn, kn, cos, sin, H, D)
    x = qkv.view(T, 3, H, D)
    _close(q, _ref_norm_rope(x[:, 0], inv_perm, modality, qn, cos, sin))
    _close(k, _ref_norm_rope(x[:, 1], inv_perm, modality, kn, cos, sin))
    torch.testing.assert_close(v, x[:, 2][inv_perm], rtol=0, atol=0)


@pytest.mark.parametrize("peers", [1, 8])
def test_q_and_kv_norm_rope_peer_major(peers):
    from xfuser.model_executor.models.magi2.rocm import qk_rope

    T, H, R = 257, 24, 32
    torch.manual_seed(1)
    q_in = torch.randn(T, H * D, device="cuda").bfloat16()
    kv = torch.randn(T, 2 * H * D, device="cuda").bfloat16()
    inv_perm = torch.randperm(T, device="cuda")
    modality = torch.randint(0, 2, (T,), device="cuda", dtype=torch.int32)
    qn, kn = _norm(2, 3), _norm(2, 4)
    sin, cos = torch.randn(T, 2 * R, device="cuda").tensor_split(2, -1)
    q = qk_rope.q_norm_rope(q_in, inv_perm, modality, qn, kn, cos, sin, H, D, peers=peers)
    k, v = qk_rope.kv_norm_rope(kv, inv_perm, modality, qn, kn, cos, sin, H, D, peers=peers)
    q_ref = _ref_norm_rope(q_in.view(T, H, D), inv_perm, modality, qn, cos, sin)
    k_ref = _ref_norm_rope(kv.view(T, 2, H, D)[:, 0], inv_perm, modality, kn, cos, sin)
    v_ref = kv.view(T, 2, H, D)[:, 1][inv_perm]
    if peers > 1:
        q_ref, k_ref, v_ref = (_peer_major(t, peers) for t in (q_ref, k_ref, v_ref))
    _close(q, q_ref)
    _close(k, k_ref)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)


def _ref_gate(o_nat, g, perm):
    s = torch.sigmoid(g.float()).bfloat16().float()
    return (o_nat[perm].float() * s[..., None]).bfloat16().flatten(1)


@pytest.mark.parametrize("peers", [1, 8])
def test_gate_permute(peers):
    from xfuser.model_executor.models.magi2.rocm import qk_rope

    T, H = 301, 24
    torch.manual_seed(2)
    o = torch.randn(T, H, D, device="cuda").bfloat16()
    g = torch.randn(T, 2 * H, device="cuda").bfloat16()[:, :H]  # strided, as a slice of a projection
    perm = torch.randperm(T, device="cuda", dtype=torch.int32 if peers > 1 else torch.int64)
    out = qk_rope.gate_permute(o if peers == 1 else _peer_major(o, peers), g, perm, peers=peers)
    _close(out, _ref_gate(o, g, perm))


@pytest.mark.parametrize("sink", [False, True])
def test_fp8_return_round_trip(sink):
    """fold_quant on the attention ranks' rows, gate_permute_fp8 on the token owner, vs torch."""
    from xfuser.model_executor.models.magi2.rocm import attn_return

    P, T, hp = 8, 97, 3
    H = P * hp
    torch.manual_seed(3)
    o = (torch.randn(P * T, hp, D, device="cuda") * torch.rand(P * T, hp, 1, device="cuda") * 4).bfloat16()
    lse = torch.randn(2 * hp, P * T, device="cuda")[:hp]  # strided rows
    lse_sink = torch.randn(hp, device="cuda") if sink else None
    box = attn_return.fold_quant(o, lse, lse_sink, P)
    assert box.numel() == P * attn_return.block_bytes(T, hp, D)

    of = o.float()
    if sink:
        of = of * torch.sigmoid(lse - lse_sink[:, None]).T[..., None]
    scale = (of.abs().amax(-1) / 448.0).clamp_min(1e-30)  # [P*T, hp]
    blocks = box.view(P, -1)
    codes = blocks[:, : T * hp * D].contiguous().view(torch.float8_e4m3fn).view(P * T, hp, D)
    scales = blocks[:, T * hp * D :].contiguous().view(torch.float32).view(P * T, hp)
    torch.testing.assert_close(scales, scale, rtol=1e-6, atol=0)
    ref_codes = (of / scale[..., None]).to(torch.float8_e4m3fn)
    # the same fp8 code, or a neighbour where o / scale lands on a rounding tie
    diff = (codes.float() - ref_codes.float()).abs() / ref_codes.float().abs().clamp_min(2**-6)
    assert (diff <= 0.125).all() and (codes.view(torch.uint8) != ref_codes.view(torch.uint8)).float().mean() < 1e-3

    deq = (codes.float() * scales[..., None]).bfloat16().view(P, T, hp, D).transpose(0, 1).reshape(T, H, D)
    g = torch.randn(T, H, device="cuda").bfloat16()
    perm = torch.randperm(T, device="cuda")
    out = attn_return.gate_permute_fp8(box, g, perm, P, T, H, D)
    torch.testing.assert_close(out.float(), _ref_gate(deq, g, perm).float(), rtol=1 / 128, atol=1e-3)
