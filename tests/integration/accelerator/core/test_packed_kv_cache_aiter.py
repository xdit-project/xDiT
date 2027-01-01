"""ROCm accelerator tests for PackedKVCache on AITER mha_v4 (BF16, MXFP8, MXFP6, CUDA graphs, eviction)."""

import pytest
import torch

from xfuser.core.cache_manager.packed_kv_cache import PackedKVCache, _aiter_mha_v4, _pytorch_gqa_attention

pytestmark = [pytest.mark.accelerator, pytest.mark.rocm]


def _require_rocm_mha_v4():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("ROCm GPU required")
    mha_v4, quant = _aiter_mha_v4()
    if mha_v4 is None or quant is None or not hasattr(mha_v4, "_mha_v4_fwd_launch"):
        pytest.skip("AITER mha_v4 API not available")


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8", "mxfp6"])
@pytest.mark.parametrize("kv_splits", [1, 4])
def test_packed_kv_cache_append_prefix_reset_and_kv_splits(fmt, kv_splits):
    _require_rocm_mha_v4()
    torch.manual_seed(0)
    device = torch.device("cuda")
    # Power-of-two GQA (4:1) runs on every AITER build with mha_v4; non-pow2 ratios are tested below when supported.
    hq, hk, dh = 32, 8, 128
    scale = dh**-0.5

    cache = PackedKVCache(
        num_layers=1,
        kv_heads=hk,
        head_dim=dh,
        capacity=4096,
        fmt=fmt,
        kv_splits=kv_splits,
        device=device,
        dtype=torch.bfloat16,
    )
    if fmt != "bf16" and not cache.packed:
        pytest.skip(f"Packed AITER path inactive for {fmt} on this GPU")

    # Non-tile-aligned prefix (144 tokens = 1 tile + 16 tail)
    k_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    v_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    cache.put(0, k_pre, v_pre)
    cache.commit(144)
    cache.snapshot_prefix()

    # Append 8 blocks of 256 tokens (total 2192 keys)
    ks, vs = [k_pre], [v_pre]
    for _ in range(8):
        k = torch.randn(1, 256, hk, dh, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 256, hk, dh, device=device, dtype=torch.bfloat16)
        cache.put(0, k, v)
        cache.commit(256)
        ks.append(k)
        vs.append(v)

    q = torch.randn(1, 128, hq, dh, device=device, dtype=torch.bfloat16)
    kq = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
    vq = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
    out = cache.attend(0, q, kq, vq, scale)
    ref = _pytorch_gqa_attention(q, torch.cat((*ks, kq), dim=1), torch.cat((*vs, vq), dim=1), scale)
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    tol = {"bf16": 0.015, "mxfp8": 0.06, "mxfp6": 0.08}[fmt]
    assert rel_l2.item() < tol, f"{fmt} splits={kv_splits} rel_l2={rel_l2.item():.4f}"

    # When native dense kv_splits is active, kv_splits=4 must match kv_splits=1 closely
    if kv_splits > 1 and cache._has_native_kv_splits and cache.packed:
        cache.kv_splits = 1
        out_s1 = cache.attend_cached(0, q, scale)
        cache.kv_splits = kv_splits
        split_diff = (out.float() - out_s1.float()).norm() / out_s1.float().norm().clamp(min=1e-6)
        assert split_diff.item() < 0.02, f"{fmt} splits={kv_splits} vs splits=1 diff={split_diff.item():.4f}"

    # Reset back to 144-token prefix and verify prefix attention survives
    cache.reset(to_prefix=True)
    assert cache.length == 144
    out_pre = cache.attend(0, q, kq, vq, scale)
    ref_pre = _pytorch_gqa_attention(q, torch.cat((k_pre, kq), dim=1), torch.cat((v_pre, vq), dim=1), scale)
    rel_pre = (out_pre.float() - ref_pre.float()).norm() / ref_pre.float().norm().clamp(min=1e-6)
    assert rel_pre.item() < tol, f"{fmt} after reset rel_l2={rel_pre.item():.4f}"
    cache.clear()


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8", "mxfp6"])
def test_packed_kv_cache_cuda_graph_replay_matches_eager(fmt):
    _require_rocm_mha_v4()
    torch.manual_seed(1)
    device = torch.device("cuda")
    hq, hk, dh = 16, 4, 128
    scale = dh**-0.5

    eager = PackedKVCache(1, hk, dh, 1024, fmt=fmt, kv_splits=1, device=device, dtype=torch.bfloat16)
    graph_cache = PackedKVCache(1, hk, dh, 1024, fmt=fmt, kv_splits=1, device=device, dtype=torch.bfloat16)
    if fmt != "bf16" and not eager.packed:
        pytest.skip(f"Packed AITER path inactive for {fmt} on this GPU")

    # Non-tile-aligned prefix (144 tokens) committed identically to both caches
    k_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    v_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    for c in (eager, graph_cache):
        c.put(0, k_pre, v_pre)
        c.commit(144)

    # Static buffers for graph capture of attend() at append length 128
    q_buf = torch.randn(1, 128, hq, dh, device=device, dtype=torch.bfloat16)
    k_buf = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
    v_buf = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
    out_buf = torch.empty_like(q_buf)

    # Warm up once on the side stream before graph capture (calibrates MXFP8 v_scale and Triton/JIT caches)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph_cache.place(128, sq=128, hq=hq)
        graph_cache.attend(0, q_buf, k_buf, v_buf, scale, out=out_buf)
        graph_cache.rollback()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    graph_cache.place(128, sq=128, hq=hq)
    with torch.cuda.graph(graph, stream=stream):
        graph_cache.attend(0, q_buf, k_buf, v_buf, scale, out=out_buf)
    graph_cache.rollback()

    # Replay across 3 growing lengths (272, 400, 528) without recapturing
    for step in range(3):
        q = torch.randn(1, 128, hq, dh, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)

        ref_out = eager.attend(0, q, k, v, scale)
        eager.commit(128)

        q_buf.copy_(q)
        k_buf.copy_(k)
        v_buf.copy_(v)
        graph_cache.place(128, sq=128, hq=hq)
        graph.replay()
        torch.cuda.synchronize()
        graph_cache.commit(128)

        max_diff = (out_buf.float() - ref_out.float()).abs().max().item()
        assert max_diff == 0.0, f"{fmt} step {step} eager vs graph max_diff={max_diff}"

    del graph
    eager.clear()
    graph_cache.clear()


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8", "mxfp6"])
@pytest.mark.parametrize("smooth", [False, True])
def test_packed_kv_cache_graph_stays_valid_across_resets(fmt, smooth):
    _require_rocm_mha_v4()
    torch.manual_seed(5)
    device = torch.device("cuda")
    hq, hk, dh, s = 16, 4, 128, 200
    scale = dh**-0.5

    def make_cache():
        return PackedKVCache(1, hk, dh, 1024, fmt=fmt, kv_splits=1, k_smooth_first_view=smooth, device=device)

    cache = make_cache()
    if fmt != "bf16" and not cache.packed:
        pytest.skip(f"Packed AITER path inactive for {fmt} on this GPU")

    def rand(tokens, heads, shift=0.0):
        return (torch.randn(1, tokens, heads, dh, device=device) + shift).to(torch.bfloat16)

    k_pre, v_pre = rand(s, hk, 1.0), rand(s, hk)
    cache.put(0, k_pre, v_pre)
    cache.commit(s)
    cache.snapshot_prefix()

    q_buf, k_buf, v_buf = rand(64, hq), rand(s, hk), rand(s, hk)
    cache.attend(0, q_buf, k_buf, v_buf, scale)
    cache.rollback()
    cache.place(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cache.attend(0, q_buf, k_buf, v_buf, scale)
    cache.rollback()

    for round_idx in range(2):
        # The reference never resets or replays: a new cache of the same format, run eagerly.
        eager = make_cache()
        eager.put(0, k_pre, v_pre)
        eager.commit(s)
        for step in range(3):
            q, k, v = rand(64, hq), rand(s, hk, -0.5), rand(s, hk)
            q_buf.copy_(q)
            k_buf.copy_(k)
            v_buf.copy_(v)
            cache.place(s)
            graph.replay()
            ref = eager.attend(0, q, k, v, scale)
            rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm()
            assert rel_l2.item() < 1e-3, f"{fmt} round {round_idx} step {step} rel_l2={rel_l2.item():.4f}"
            cache.commit(s)
            eager.commit(s)
        cache.reset()

    del graph
    cache.clear()


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_packed_kv_cache_evict_on_rocm(fmt):
    _require_rocm_mha_v4()
    torch.manual_seed(2)
    device = torch.device("cuda")
    hq, hk, dh = 16, 4, 128
    scale = dh**-0.5

    cache = PackedKVCache(1, hk, dh, 1024, fmt=fmt, kv_splits=1, device=device, dtype=torch.bfloat16)
    if fmt != "bf16" and not cache.packed:
        pytest.skip(f"Packed AITER path inactive for {fmt} on this GPU")

    blocks_k = [torch.randn(1, 64, hk, dh, device=device, dtype=torch.bfloat16) for _ in range(4)]
    blocks_v = [torch.randn(1, 64, hk, dh, device=device, dtype=torch.bfloat16) for _ in range(4)]
    for bk, bv in zip(blocks_k, blocks_v):
        cache.put(0, bk, bv)
        cache.commit(64)

    # Pin block 0 (64 sink tokens), evict block 1 (64 tokens), keep blocks 0, 2, 3
    cache.evict(64, sink_tokens=64)
    assert cache.length == 192

    q = torch.randn(1, 64, hq, dh, device=device, dtype=torch.bfloat16)
    out = cache.attend_cached(0, q, scale)
    ref_k = torch.cat((blocks_k[0], blocks_k[2], blocks_k[3]), dim=1)
    ref_v = torch.cat((blocks_v[0], blocks_v[2], blocks_v[3]), dim=1)
    ref = _pytorch_gqa_attention(q, ref_k, ref_v, scale)
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    tol = 0.015 if fmt == "bf16" else 0.06
    assert rel_l2.item() < tol, f"{fmt} after evict rel_l2={rel_l2.item():.4f}"
    cache.clear()


def test_packed_kv_cache_mxfp6_evict_raises_and_copy_from_preserves_prefix():
    _require_rocm_mha_v4()
    torch.manual_seed(3)
    device = torch.device("cuda")
    hq, hk, dh = 16, 4, 128
    scale = dh**-0.5

    src = PackedKVCache(1, hk, dh, 512, fmt="mxfp6", kv_splits=1, device=device, dtype=torch.bfloat16)
    if not src.packed:
        pytest.skip("Packed AITER path inactive for mxfp6 on this GPU")

    k_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    v_pre = torch.randn(1, 144, hk, dh, device=device, dtype=torch.bfloat16)
    src.put(0, k_pre, v_pre)
    src.commit(144)
    src.snapshot_prefix()

    k_ext = torch.randn(1, 96, hk, dh, device=device, dtype=torch.bfloat16)
    v_ext = torch.randn(1, 96, hk, dh, device=device, dtype=torch.bfloat16)
    src.put(0, k_ext, v_ext)
    src.commit(96)

    with pytest.raises(NotImplementedError):
        src.evict(32)

    dst = PackedKVCache(1, hk, dh, 1024, fmt="mxfp6", kv_splits=1, device=device, dtype=torch.bfloat16)
    dst.copy_from(src)
    assert dst.length == 240
    q = torch.randn(1, 32, hq, dh, device=device, dtype=torch.bfloat16)
    out_dst = dst.attend_cached(0, q, scale)
    out_src = src.attend_cached(0, q, scale)
    assert torch.equal(out_dst, out_src)

    dst.reset(to_prefix=True)
    assert dst.length == 144
    out_pre = dst.attend_cached(0, q, scale)
    ref_pre = _pytorch_gqa_attention(q, k_pre, v_pre, scale)
    rel_l2 = (out_pre.float() - ref_pre.float()).norm() / ref_pre.float().norm().clamp(min=1e-6)
    assert rel_l2.item() < 0.08, f"mxfp6 copy_from+reset rel_l2={rel_l2.item():.4f}"
    src.clear()
    dst.clear()


def test_packed_kv_cache_mxfp8_first_view_k_smoothing():
    _require_rocm_mha_v4()
    torch.manual_seed(4)
    device = torch.device("cuda")
    hq, hk, dh = 16, 4, 128
    scale = dh**-0.5

    cache = PackedKVCache(
        1, hk, dh, 1024, fmt="mxfp8", kv_splits=1, k_smooth_first_view=True, device=device, dtype=torch.bfloat16
    )
    if not cache.packed:
        pytest.skip("Packed AITER path inactive for mxfp8 on this GPU")

    mu = torch.randn(1, 1, hk, dh, device=device, dtype=torch.bfloat16) * 8.0
    ks, vs = [], []
    for _ in range(3):
        k = mu + torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, 128, hk, dh, device=device, dtype=torch.bfloat16)
        cache.put(0, k, v)
        cache.commit(128)
        ks.append(k)
        vs.append(v)

    q = torch.randn(1, 64, hq, dh, device=device, dtype=torch.bfloat16)
    kq = mu + torch.randn(1, 64, hk, dh, device=device, dtype=torch.bfloat16) * 0.5
    vq = torch.randn(1, 64, hk, dh, device=device, dtype=torch.bfloat16)
    out = cache.attend(0, q, kq, vq, scale)
    ref = _pytorch_gqa_attention(q, torch.cat((*ks, kq), dim=1), torch.cat((*vs, vq), dim=1), scale)
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel_l2.item() < 0.06, f"mxfp8 k_smooth rel_l2={rel_l2.item():.4f}"
    cache.clear()
