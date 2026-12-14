"""Regression for issue #1130: non-contiguous gate/scale must not enter the kernel.

The Triton path indexes ``gate`` / ``scale`` as packed ``(B, D)``.  A
``chunk``/``expand``/strided view with ``B >= 2`` (or non-unit feature stride
for any ``B``) keeps a strided reshape and would silently misread rows (and can
OOB).  The wrapper must fall back to the eager reference whenever the packed
layout or matching device is not met, while keeping ``B == 1`` chunked views
and contiguous ``B >= 1`` modulations on the fused Triton path.
"""

from __future__ import annotations

import pytest
import torch

from xfuser.model_executor.layers.fused_gated_residual_norm_zimage import (
    _reference,
    fused_gated_residual_norm,
)


def _rms_norm(dim: int, device: str, dtype: torch.dtype):
    return torch.nn.RMSNorm(dim, eps=1e-5, dtype=dtype, device=device)


def _make_noncontiguous_pair(
    layout: str,
    d: int,
    device: str,
    dtype: torch.dtype,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if layout == "chunk":
        b = 2
        mod = torch.randn(b, 1, 6 * d, device=device, dtype=dtype)
        _, gate, scale, _, _, _ = mod.chunk(6, dim=-1)
        assert gate.stride(0) == 6 * d and scale.stride(0) == 6 * d
        return b, gate, scale

    if layout == "expand":
        b = 2
        # Place large canary values in row 1 right after row 0 so any OOB read
        # past the expanded (1, D) backing row is immediately observable.
        buf_g = torch.full((2, d), 1000.0, device=device, dtype=dtype)
        buf_g[0] = 0.5
        gate = buf_g[:1].unsqueeze(1).expand(b, 1, d)
        buf_s = torch.full((2, d), 1000.0, device=device, dtype=dtype)
        buf_s[0] = 1.0
        scale = buf_s[:1].unsqueeze(1).expand(b, 1, d)
        assert gate.stride(0) == 0 and scale.stride(0) == 0
        return b, gate, scale

    if layout == "slice_batch":
        b = 2
        gate_buf = torch.randn(b * 2, 1, d, device=device, dtype=dtype)
        scale_buf = 1.0 + torch.randn(b * 2, 1, d, device=device, dtype=dtype)
        gate = gate_buf[::2]
        scale = scale_buf[::2]
        assert gate.stride(0) != d and scale.stride(0) != d
        return b, gate, scale

    if layout == "slice_feature_b2":
        b = 2
        gate = torch.randn(b, 1, 2 * d, device=device, dtype=dtype)[..., ::2]
        scale = (1.0 + torch.randn(b, 1, 2 * d, device=device, dtype=dtype))[..., ::2]
        assert gate.stride(-1) == 2 and scale.stride(-1) == 2
        return b, gate, scale

    if layout == "slice_feature_b1":
        b = 1
        gate = torch.randn(b, 1, 2 * d, device=device, dtype=dtype)[..., ::2]
        scale = (1.0 + torch.randn(b, 1, 2 * d, device=device, dtype=dtype))[..., ::2]
        assert gate.stride(-1) == 2 and scale.stride(-1) == 2
        return b, gate, scale

    if layout == "only_gate_chunk":
        b = 2
        mod = torch.randn(b, 1, 6 * d, device=device, dtype=dtype)
        _, gate, _, _, _, _ = mod.chunk(6, dim=-1)
        scale = 1.0 + torch.randn(b, 1, d, device=device, dtype=dtype)
        assert gate.stride(0) == 6 * d and scale.is_contiguous()
        return b, gate, scale

    if layout == "only_scale_chunk":
        b = 2
        mod = torch.randn(b, 1, 6 * d, device=device, dtype=dtype)
        _, _, scale, _, _, _ = mod.chunk(6, dim=-1)
        gate = torch.randn(b, 1, d, device=device, dtype=dtype).tanh()
        assert gate.is_contiguous() and scale.stride(0) == 6 * d
        return b, gate, scale

    raise ValueError(f"Unknown layout: {layout}")


_LAYOUTS = [
    "chunk",
    "expand",
    "slice_batch",
    "slice_feature_b2",
    "slice_feature_b1",
    "only_gate_chunk",
    "only_scale_chunk",
]

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_noncontiguous_gate_scale_matches_reference_cpu(layout: str):
    torch.manual_seed(0)
    s, d = 16, 64
    device, dtype = "cpu", torch.float32
    b, gate, scale = _make_noncontiguous_pair(layout, d, device, dtype)
    assert gate.shape == (b, 1, d)
    assert scale.shape == (b, 1, d)

    res = torch.randn(b, s, d, device=device, dtype=dtype)
    y = torch.randn(b, s, d, device=device, dtype=dtype)
    norm_post = _rms_norm(d, device, dtype)
    norm_pre = _rms_norm(d, device, dtype)

    with torch.no_grad():
        x1_ref, h_ref = _reference(res, y, gate, norm_post, norm_pre, scale)
        x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)

    assert torch.equal(x1, x1_ref)
    assert torch.equal(h, h_ref)


@pytest.mark.accelerator
@requires_gpu
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_noncontiguous_gate_scale_matches_reference_cuda(layout: str, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    s, d = 16, 64
    device, dtype = "cuda", torch.bfloat16
    b, gate, scale = _make_noncontiguous_pair(layout, d, device, dtype)
    assert gate.shape == (b, 1, d)
    assert scale.shape == (b, 1, d)

    res = torch.randn(b, s, d, device=device, dtype=dtype)
    y = torch.randn(b, s, d, device=device, dtype=dtype)
    norm_post = _rms_norm(d, device, dtype)
    norm_pre = _rms_norm(d, device, dtype)

    if hasattr(torch.ops.xfuser, "zimage_gated_residual_norm"):

        def _forbid_kernel(*args, **kwargs):
            raise AssertionError(f"Triton kernel must not be invoked for layout={layout}")

        monkeypatch.setattr(torch.ops.xfuser, "zimage_gated_residual_norm", _forbid_kernel)

    with torch.no_grad():
        x1_ref, h_ref = _reference(res, y, gate, norm_post, norm_pre, scale)
        x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)

    assert torch.equal(x1, x1_ref)
    assert torch.equal(h, h_ref)


@pytest.mark.accelerator
@requires_gpu
def test_chunked_sentinel_no_cross_chunk_read():
    """Batch 1 must read its own chunk rather than batch 0's adjacent chunk."""
    b, s, d = 2, 16, 256
    device = "cuda"
    dtype = torch.bfloat16
    res = torch.zeros(b, s, d, device=device, dtype=dtype)
    y = torch.ones(b, s, d, device=device, dtype=dtype)
    norm_post = _rms_norm(d, device, dtype)
    norm_pre = _rms_norm(d, device, dtype)

    mod = torch.empty(b, 1, 6 * d, device=device, dtype=dtype)
    for b_idx in range(b):
        for c_idx in range(6):
            mod[b_idx, 0, c_idx * d : (c_idx + 1) * d] = float((b_idx + 1) * 10 + c_idx)
    _, gate, scale, _, _, _ = mod.chunk(6, dim=-1)

    with torch.no_grad():
        x1_ref, h_ref = _reference(res, y, gate, norm_post, norm_pre, scale)
        x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)

    assert torch.equal(x1, x1_ref)
    assert torch.equal(h, h_ref)


@pytest.mark.accelerator
@requires_gpu
def test_b1_chunked_gate_scale_stays_on_triton_fast_path(monkeypatch: pytest.MonkeyPatch):
    """For B == 1, chunked (1, 1, D) with stride(-1) == 1 stays on the Triton path."""
    torch.manual_seed(2)
    b, s, d = 1, 32, 128
    device = "cuda"
    dtype = torch.bfloat16
    res = torch.randn(b, s, d, device=device, dtype=dtype)
    y = torch.randn(b, s, d, device=device, dtype=dtype)
    mod = torch.randn(b, 1, 6 * d, device=device, dtype=dtype)
    _, gate, scale, _, _, _ = mod.chunk(6, dim=-1)
    assert gate.stride() == (6 * d, 6 * d, 1)
    norm_post = _rms_norm(d, device, dtype)
    norm_pre = _rms_norm(d, device, dtype)

    orig_op = torch.ops.xfuser.zimage_gated_residual_norm
    calls = 0

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.xfuser, "zimage_gated_residual_norm", _spy)

    with torch.no_grad():
        x1_ref, h_ref = _reference(res, y, gate, norm_post, norm_pre, scale)
        x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)

    assert calls == 1
    torch.testing.assert_close(x1.float(), x1_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(h.float(), h_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.accelerator
@requires_gpu
@pytest.mark.parametrize("mismatch_arg", ["gate", "scale", "y"])
def test_device_mismatch_falls_back_to_reference(mismatch_arg: str, monkeypatch: pytest.MonkeyPatch):
    """Mismatched tensor devices must bypass the Triton launch and hit PyTorch error handling."""
    b, s, d = 2, 16, 64
    dtype = torch.bfloat16
    res = torch.randn(b, s, d, device="cuda", dtype=dtype)
    y = torch.randn(b, s, d, device="cpu" if mismatch_arg == "y" else "cuda", dtype=dtype)
    gate = torch.randn(b, 1, d, device="cpu" if mismatch_arg == "gate" else "cuda", dtype=dtype)
    scale = 1.0 + torch.randn(b, 1, d, device="cpu" if mismatch_arg == "scale" else "cuda", dtype=dtype)
    norm_post = _rms_norm(d, "cuda", dtype)
    norm_pre = _rms_norm(d, "cuda", dtype)

    def _forbid_kernel(*args, **kwargs):
        raise AssertionError("Triton kernel must not be invoked on device mismatch")

    monkeypatch.setattr(torch.ops.xfuser, "zimage_gated_residual_norm", _forbid_kernel)

    with torch.no_grad(), pytest.raises(RuntimeError):
        fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)


@pytest.mark.accelerator
@requires_gpu
@pytest.mark.parametrize("b", [1, 2])
def test_contiguous_bf16_cuda_path_matches_reference_loosely(b: int, monkeypatch: pytest.MonkeyPatch):
    """Sanity: contiguous envelope (including Z-Image chunk+tanh/1+) still uses Triton."""
    torch.manual_seed(1)
    s, d = 32, 128
    device = "cuda"
    dtype = torch.bfloat16
    res = torch.randn(b, s, d, device=device, dtype=dtype)
    y = torch.randn(b, s, d, device=device, dtype=dtype)
    mod = torch.randn(b, 4 * d, device=device, dtype=dtype)
    _, gate_raw, scale_raw, _ = mod.unsqueeze(1).chunk(4, dim=2)
    gate = gate_raw.tanh()
    scale = 1.0 + scale_raw
    norm_post = _rms_norm(d, device, dtype)
    norm_pre = _rms_norm(d, device, dtype)

    orig_op = torch.ops.xfuser.zimage_gated_residual_norm
    calls = 0

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.xfuser, "zimage_gated_residual_norm", _spy)

    with torch.no_grad():
        x1_ref, h_ref = _reference(res, y, gate, norm_post, norm_pre, scale)
        x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)

    assert calls == 1
    torch.testing.assert_close(x1.float(), x1_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(h.float(), h_ref.float(), rtol=2e-2, atol=2e-2)
