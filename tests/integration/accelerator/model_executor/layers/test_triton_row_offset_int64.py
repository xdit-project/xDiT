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


def test_gated_residual_norm_large_row_offset_no_int32_overflow():
    """Regression test for int32 row * stride overflow when M * D >= 2^31."""
    pytest.importorskip("triton")
    from xfuser.model_executor.layers.fused_gated_residual_norm_zimage import (
        _reference,
        fused_gated_residual_norm,
    )

    # 559242 * 3840 = 2,147,489,280 > 2^31 - 1 (last row base offset > 2^31).
    m, d = 559_242, 3_840
    _require_free_vram(16 * (1 << 30))

    x = x1 = h = None
    try:
        x = torch.zeros((m, d), device="cuda", dtype=torch.bfloat16)
        x1 = torch.zeros((m, d), device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(1)
        x[0] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        x[-1] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        x1[0] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        x1[-1] = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        x_head_orig = x[0:1].clone()
        x_tail_orig = x[-1:].clone()
        gate = torch.randn(d, device="cuda", dtype=torch.float32) * 0.5
        weight = torch.randn(d, device="cuda", dtype=torch.bfloat16)

        h = fused_gated_residual_norm(x, x1, gate, weight, 1e-5, out=x)

        for row_idx, x_orig in ((0, x_head_orig), (-1, x_tail_orig)):
            x1_row = x1[0:1] if row_idx == 0 else x1[-1:]
            ref_h = _reference(x_orig, x1_row, gate, weight, 1e-5)
            h_row = h[0:1] if row_idx == 0 else h[-1:]
            torch.testing.assert_close(h_row, ref_h, rtol=1e-2, atol=1e-2)
    finally:
        del x, x1, h
        torch.cuda.empty_cache()
