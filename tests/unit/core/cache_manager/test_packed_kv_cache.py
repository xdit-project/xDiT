"""Unit tests for PackedKVCache: append, rollback, prefix reset, first-view K-smoothing, and mirroring."""

import pytest
import torch

from xfuser.core.cache_manager.packed_kv_cache import PackedKVCache, _pytorch_gqa_attention


def test_append_rollback_and_commit_match_uncached_6to1_gqa():
    torch.manual_seed(0)
    hq, hk, dh = 12, 2, 16  # 6:1 GQA ratio (same ratio as Atlas 48:8)
    scale = 32.0 / dh
    cache = PackedKVCache(num_layers=2, kv_heads=hk, head_dim=dh, capacity=160, fmt="bf16", dtype=torch.float32)

    ks_all, vs_all = [], []
    for step in range(4):
        s = 13 + step * 5  # intentionally non-aligned token counts
        q = torch.randn(1, s, hq, dh)
        k_noisy = torch.randn(1, s, hk, dh)
        v_noisy = torch.randn(1, s, hk, dh)

        # Speculative denoising pass: sees committed history + noisy view, then rolls back
        out_spec = cache.attend(0, q, k_noisy, v_noisy, scale)
        ref_k = torch.cat((*ks_all, k_noisy), dim=1) if ks_all else k_noisy
        ref_v = torch.cat((*vs_all, v_noisy), dim=1) if vs_all else v_noisy
        ref_spec = _pytorch_gqa_attention(q, ref_k, ref_v, scale)
        assert torch.allclose(out_spec, ref_spec, atol=1e-5, rtol=1e-5)

        cache.rollback()
        assert int(cache.seqlens.item()) == cache.length

        # Clean pass commits clean K/V permanently
        k_clean = torch.randn(1, s, hk, dh)
        v_clean = torch.randn(1, s, hk, dh)
        cache.put_and_record_tail(0, k_clean, v_clean)
        cache.commit(s)
        ks_all.append(k_clean)
        vs_all.append(v_clean)
        assert cache.length == sum(t.shape[1] for t in ks_all)
        assert int(cache.seqlens.item()) == cache.length


def test_prefix_snapshot_and_reset_restores_exact_attention():
    torch.manual_seed(1)
    hq, hk, dh = 6, 1, 16
    scale = 1.0 / (dh**0.5)
    cache = PackedKVCache(num_layers=1, kv_heads=hk, head_dim=dh, capacity=256, fmt="bf16", dtype=torch.float32)

    k_pre = torch.randn(1, 37, hk, dh)
    v_pre = torch.randn(1, 37, hk, dh)
    cache.put_and_record_tail(0, k_pre, v_pre)
    cache.commit(37)
    cache.snapshot_prefix()

    q = torch.randn(1, 11, hq, dh)
    kq = torch.randn(1, 11, hk, dh)
    vq = torch.randn(1, 11, hk, dh)
    before = cache.attend(0, q, kq, vq, scale).clone()
    cache.rollback()

    # Append 2 views of extra history, then reset back to prefix
    for _ in range(2):
        cache.put_and_record_tail(0, torch.randn(1, 40, hk, dh), torch.randn(1, 40, hk, dh))
        cache.commit(40)
    assert cache.length == 117

    cache.reset(to_prefix=True)
    assert cache.length == 37
    assert int(cache.seqlens.item()) == 37
    after = cache.attend(0, q, kq, vq, scale)
    assert torch.equal(before, after)


def test_first_view_k_smoothing_is_softmax_invariant():
    torch.manual_seed(2)
    hq, hk, dh = 6, 1, 16
    scale = 1.0 / (dh**0.5)
    c_raw = PackedKVCache(num_layers=1, kv_heads=hk, head_dim=dh, capacity=128, fmt="bf16", dtype=torch.float32)
    c_sm = PackedKVCache(
        num_layers=1, kv_heads=hk, head_dim=dh, capacity=128, fmt="bf16", k_smooth_first_view=True, dtype=torch.float32
    )

    # Strong common-mode K (95% energy in shared mean) across 3 appended views
    mu = torch.randn(1, 1, hk, dh) * 10.0
    for _ in range(3):
        k = mu + torch.randn(1, 16, hk, dh) * 0.5
        v = torch.randn(1, 16, hk, dh)
        c_raw.put_and_record_tail(0, k, v)
        c_raw.commit(16)
        c_sm.put_and_record_tail(0, k, v)
        c_sm.commit(16)

    q = torch.randn(1, 8, hq, dh)
    kq = mu + torch.randn(1, 8, hk, dh) * 0.5
    vq = torch.randn(1, 8, hk, dh)
    out_raw = c_raw.attend(0, q, kq, vq, scale)
    out_sm = c_sm.attend(0, q, kq, vq, scale)
    assert torch.allclose(out_raw, out_sm, atol=1e-4, rtol=1e-4)
    # Smoothed cached K has near-zero mean compared to raw cached K
    assert c_sm.k[0][:, :48].abs().mean() < 0.2 * c_raw.k[0][:, :48].abs().mean()


def test_first_view_k_smoothing_survives_prefix_reset():
    torch.manual_seed(8)
    hq, hk, dh = 6, 2, 16
    cache = PackedKVCache(
        num_layers=1, kv_heads=hk, head_dim=dh, capacity=128, k_smooth_first_view=True, dtype=torch.float32
    )
    k_pre, v_pre = torch.randn(1, 16, hk, dh) + 3.0, torch.randn(1, 16, hk, dh)
    cache.put(0, k_pre, v_pre)
    cache.commit(16)
    cache.snapshot_prefix()

    q = torch.randn(1, 8, hq, dh)
    for _ in range(2):
        k, v = torch.randn(1, 16, hk, dh) - 1.0, torch.randn(1, 16, hk, dh)
        out = cache.attend(0, q, k, v, 0.25)
        ref = _pytorch_gqa_attention(q, torch.cat((k_pre, k), dim=1), torch.cat((v_pre, v), dim=1), 0.25)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
        cache.commit(16)
        cache.reset()


def test_copy_from_and_clear_isolate_mirrored_caches():
    torch.manual_seed(3)
    src = PackedKVCache(num_layers=2, kv_heads=2, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    for i in range(2):
        src.put_and_record_tail(i, torch.randn(1, 12, 2, 16), torch.randn(1, 12, 2, 16))
    src.commit(12)
    src.snapshot_prefix()
    for i in range(2):
        src.put_and_record_tail(i, torch.randn(1, 8, 2, 16), torch.randn(1, 8, 2, 16))
    src.commit(8)

    dst = PackedKVCache(num_layers=2, kv_heads=2, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    dst.copy_from(src)
    assert dst.length == 20
    assert torch.equal(dst.k[0][:, :20], src.k[0][:, :20])

    # copy_from preserves src's prefix boundary (12), not src's full length (20)
    dst.reset(to_prefix=True)
    assert dst.length == 12
    assert src.length == 20

    # Mutating dst must not affect src
    dst.put_and_record_tail(0, torch.ones(1, 10, 2, 16), torch.ones(1, 10, 2, 16))
    dst.commit(10)
    assert src.length == 20 and dst.length == 22

    # Full reset clears prefix boundary too
    dst.reset(to_prefix=False)
    assert dst.length == 0 and int(dst.seqlens.item()) == 0

    dst.clear()
    assert dst.length == 0 and dst.k == [] and dst.v == []


def test_evict_clamps_prefix_when_crossing_boundary():
    torch.manual_seed(6)
    cache = PackedKVCache(num_layers=1, kv_heads=2, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    cache.put(0, torch.randn(1, 20, 2, 16), torch.randn(1, 20, 2, 16))
    cache.commit(20)
    cache.snapshot_prefix()
    cache.evict(8, sink_tokens=4)
    assert cache.length == 12
    cache.reset(to_prefix=True)
    assert cache.length == 12


def test_non_cuda_packed_formats_fallback_cleanly():
    torch.manual_seed(7)
    for fmt in ("mxfp8", "mxfp6"):
        cache = PackedKVCache(
            num_layers=1, kv_heads=2, head_dim=128, capacity=256, fmt=fmt, device="cpu", dtype=torch.float32
        )
        assert not cache.packed
        q = torch.randn(1, 4, 8, 128)
        k = torch.randn(1, 16, 2, 128)
        v = torch.randn(1, 16, 2, 128)
        out = cache.attend(0, q, k, v, 128**-0.5)
        ref = _pytorch_gqa_attention(q, k, v, 128**-0.5)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_overflow_raises():
    cache = PackedKVCache(num_layers=1, kv_heads=1, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    with pytest.raises(ValueError, match="Cache overflow"):
        cache.put(0, torch.zeros(1, 129, 1, 16), torch.zeros(1, 129, 1, 16))


def test_multilayer_put_commit_and_last_written_kv():
    torch.manual_seed(4)
    cache = PackedKVCache(num_layers=3, kv_heads=2, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    ks_in = [torch.randn(1, 17, 2, 16) for _ in range(3)]
    vs_in = [torch.randn(1, 17, 2, 16) for _ in range(3)]
    for i in range(3):
        cache.put(i, ks_in[i], vs_in[i])
    cache.commit(17)
    got_k, got_v = cache.last_written_kv()
    assert len(got_k) == 3 and len(got_v) == 3
    for i in range(3):
        assert torch.equal(got_k[i], ks_in[i])
        assert torch.equal(got_v[i], vs_in[i])
    assert cache.length == 17


def test_evict_sliding_window_with_pinned_sinks_and_attend_cached():
    torch.manual_seed(5)
    hq, hk, dh = 8, 2, 16
    scale = 1.0 / (dh**0.5)
    cache = PackedKVCache(num_layers=2, kv_heads=hk, head_dim=dh, capacity=128, fmt="bf16", dtype=torch.float32)

    blocks_k = [torch.randn(1, 10, hk, dh) for _ in range(4)]
    blocks_v = [torch.randn(1, 10, hk, dh) for _ in range(4)]
    for bk, bv in zip(blocks_k, blocks_v):
        for layer in range(2):
            cache.put(layer, bk, bv)
        cache.commit(10)
    assert cache.length == 40

    # Keep first block (10 sink tokens), evict second block (10 tokens), retain blocks 0, 2, 3
    cache.evict(10, sink_tokens=10)
    assert cache.length == 30
    assert int(cache.seqlens.item()) == 30

    q = torch.randn(1, 6, hq, dh)
    out = cache.attend_cached(0, q, scale)
    ref_k = torch.cat((blocks_k[0], blocks_k[2], blocks_k[3]), dim=1)
    ref_v = torch.cat((blocks_v[0], blocks_v[2], blocks_v[3]), dim=1)
    ref = _pytorch_gqa_attention(q, ref_k, ref_v, scale)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # New append after eviction writes cleanly at index 30
    k_new = torch.randn(1, 8, hk, dh)
    v_new = torch.randn(1, 8, hk, dh)
    out_app = cache.attend(0, q, k_new, v_new, scale)
    ref_app = _pytorch_gqa_attention(q, torch.cat((ref_k, k_new), dim=1), torch.cat((ref_v, v_new), dim=1), scale)
    assert torch.allclose(out_app, ref_app, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="Cannot evict"):
        cache.evict(25, sink_tokens=10)


def test_input_validation_errors():
    with pytest.raises(ValueError, match="must be positive"):
        PackedKVCache(num_layers=0, kv_heads=2, head_dim=16, capacity=128)
    with pytest.raises(ValueError, match="Unsupported cache format"):
        PackedKVCache(num_layers=1, kv_heads=2, head_dim=16, capacity=128, fmt="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kv_splits"):
        PackedKVCache(num_layers=1, kv_heads=2, head_dim=16, capacity=128, kv_splits=0)

    cache = PackedKVCache(num_layers=1, kv_heads=2, head_dim=16, capacity=128, fmt="bf16", dtype=torch.float32)
    with pytest.raises(IndexError, match="layer_idx"):
        cache.put(1, torch.zeros(1, 8, 2, 16), torch.zeros(1, 8, 2, 16))
    with pytest.raises(IndexError, match="layer_idx"):
        cache.attend_cached(-1, torch.zeros(1, 4, 4, 16), 0.25)
    with pytest.raises(ValueError, match="KV head/dim mismatch"):
        cache.put(0, torch.zeros(1, 8, 4, 16), torch.zeros(1, 8, 4, 16))
    with pytest.raises(RuntimeError, match="Not all layers"):
        cache.last_written_kv()
