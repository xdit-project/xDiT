"""The AITER INT8 GEMM's bias: fused into its epilogue where AITER takes it, added after otherwise."""

import sys
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import aiter_int8_linear

REJECTION = "gemm_a8w8_bpreshuffle INT8 does not fuse bias; add it after the GEMM"


def _aiter(monkeypatch, gemm):
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(gemm_a8w8_bpreshuffle=gemm))
    monkeypatch.setattr(
        aiter_int8_linear, "_quantize_rows_int8", lambda rows: (rows.to(torch.int8), torch.ones(rows.shape[0]))
    )
    monkeypatch.setattr(aiter_int8_linear, "_FUSES_BIAS", True)


def _operands():
    return (
        torch.zeros(2, 8, dtype=torch.bfloat16),
        torch.zeros(4, 8, dtype=torch.int8),
        torch.ones(4),
        torch.arange(4, dtype=torch.bfloat16),
    )


def test_the_bias_goes_into_the_gemm_epilogue(monkeypatch):
    biases = []

    def gemm(x, w, x_scale, w_scale, bias=None):
        biases.append(bias)
        return torch.ones(x.shape[0], w.shape[0], dtype=torch.bfloat16) + bias

    _aiter(monkeypatch, gemm)
    x, w, w_scale, bias = _operands()

    output = aiter_int8_linear._aiter_int8_gemm(x, w, w_scale, bias)

    assert len(biases) == 1 and biases[0] is not None
    assert torch.equal(output, torch.ones(2, 4, dtype=torch.bfloat16) + bias)


def test_an_aiter_without_the_fused_bias_gets_it_added_after(monkeypatch):
    biases = []

    def gemm(x, w, x_scale, w_scale, bias=None):
        biases.append(bias)
        if bias is not None:
            raise ValueError(REJECTION)
        return torch.ones(x.shape[0], w.shape[0], dtype=torch.bfloat16)

    _aiter(monkeypatch, gemm)
    x, w, w_scale, bias = _operands()

    first = aiter_int8_linear._aiter_int8_gemm(x, w, w_scale, bias)
    second = aiter_int8_linear._aiter_int8_gemm(x, w, w_scale, bias)

    expected = torch.ones(2, 4, dtype=torch.bfloat16) + bias
    assert torch.equal(first, expected) and torch.equal(second, expected)
    # Only the first call offers the bias.
    assert [b is None for b in biases] == [False, True, True]


def test_other_gemm_errors_are_not_taken_for_a_missing_fused_bias(monkeypatch):
    def gemm(x, w, x_scale, w_scale, bias=None):
        raise ValueError("gemm_a8w8_bpreshuffle INT8 operands must share one device")

    _aiter(monkeypatch, gemm)

    with pytest.raises(ValueError, match="share one device"):
        aiter_int8_linear._aiter_int8_gemm(*_operands())
    assert aiter_int8_linear._FUSES_BIAS
