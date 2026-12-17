import pytest
import torch


pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels"),
]


def _require_free_vram(min_bytes: int) -> None:
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_bytes:
        free_gib = free_bytes / (1 << 30)
        need_gib = min_bytes / (1 << 30)
        pytest.skip(f"Need >= {need_gib:.1f} GiB free VRAM, got {free_gib:.1f} GiB")


def test_quantize_rows_int8_large_row_offset_no_int32_overflow():
    """Regression test for int32 row * D overflow when M * D >= 2^31."""
    pytest.importorskip("triton")
    from xfuser.model_executor.layers.aiter_int8_linear import _quantize_rows_int8

    # 524289 * 4096 = 2,147,487,744 > 2^31 - 1 (last row base offset == 2^31).
    m, d = 524_289, 4_096
    _require_free_vram(8 * (1 << 30))

    x = quantized = scale = None
    try:
        x = torch.zeros((m, d), device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(0)
        x[0] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        x[-1] = torch.randn(d, device="cuda", dtype=torch.bfloat16)

        quantized, scale = _quantize_rows_int8(x)

        for row_idx in (0, -1):
            ref_f32 = x[row_idx].float()
            ref_scale = torch.clamp(ref_f32.abs().amax(), min=1e-12) / 127.0
            ref_q = torch.clamp(torch.round(ref_f32 / ref_scale), -128.0, 127.0).to(torch.int8)
            torch.testing.assert_close(scale.view(-1)[row_idx], ref_scale, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(quantized[row_idx].to(torch.int16), ref_q.to(torch.int16), rtol=0, atol=1)
    finally:
        del x, quantized, scale
        torch.cuda.empty_cache()


def test_gated_residual_norm_large_row_offset_no_int32_overflow(monkeypatch: pytest.MonkeyPatch):
    """Regression test for int32 row * stride overflow when M * D >= 2^31."""
    pytest.importorskip("triton")
    from xfuser.model_executor.layers.fused_gated_residual_norm_zimage import (
        _reference,
        fused_gated_residual_norm,
    )

    # 559242 * 3840 = 2,147,489,280 > 2^31 - 1 (last row base offset > 2^31).
    m, d = 559_242, 3_840
    # Four (1, m, d) bf16 tensors (res, y, x1, h) take ~16.0 GiB plus allocator overhead.
    _require_free_vram(18 * (1 << 30))

    orig_op = torch.ops.xfuser.zimage_gated_residual_norm
    calls = 0

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.xfuser, "zimage_gated_residual_norm", _spy)

    res = y = x1 = h = None
    try:
        res = torch.zeros((1, m, d), device="cuda", dtype=torch.bfloat16)
        y = torch.zeros((1, m, d), device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(1)
        res[0, 0] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        res[0, -1] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        y[0, 0] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        y[0, -1] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn((1, 1, d), device="cuda", dtype=torch.bfloat16).tanh()
        scale = 1.0 + torch.randn((1, 1, d), device="cuda", dtype=torch.bfloat16)
        norm_post = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16, device="cuda")
        norm_pre = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16, device="cuda")

        with torch.no_grad():
            x1, h = fused_gated_residual_norm(res, y, gate, norm_post, norm_pre, scale)
            assert calls == 1

            for sl in (slice(0, 1), slice(-1, None)):
                ref_x1, ref_h = _reference(res[:, sl], y[:, sl], gate, norm_post, norm_pre, scale)
                torch.testing.assert_close(x1[:, sl], ref_x1, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(h[:, sl], ref_h, rtol=2e-2, atol=2e-2)
    finally:
        del res, y, x1, h
        torch.cuda.empty_cache()
