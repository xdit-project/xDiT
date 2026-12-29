"""The fused FFN and the host linears run on the host GEMM of each step's linears (--post_attention_monokernel)."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import fused_ffn


class _A6W6Linear:
    """Packed for the A6W6 host."""

    in_features = 16

    def __init__(self, out_features=32):
        self.weight_packed_host, self.weight_scale_host = torch.zeros(1), torch.zeros(1)
        self.bias = torch.zeros(out_features)


class _A4W4Linear:
    """Quantized for the A4W4 host."""

    in_features = 16

    def __init__(self, out_features=32):
        self.weight_shuffle_host, self.weight_scale_host = torch.zeros(1), torch.zeros(1)
        self.bias = torch.zeros(out_features)


class _HybridLinear:
    """The hybrid GEMM schedule's pair."""

    def __init__(self, high):
        self.high_precision_linear, self.low_precision_linear, self.high = _A6W6Linear(), _A4W4Linear(), high

    def active_linear(self):
        return self.high_precision_linear if self.high else self.low_precision_linear


def _ffn(up, down):
    return SimpleNamespace(net=[SimpleNamespace(proj=up), None, down], _unfused_forward=lambda x: "unfused")


def _host_weight(linear, gemm):
    return linear.weight_packed_host if gemm == "a6w6" else linear.weight_shuffle_host


@pytest.mark.parametrize(
    ("linear", "gemm"),
    [
        (_A6W6Linear(), "a6w6"),
        (_A4W4Linear(), "a4w4"),
        (_HybridLinear(high=True), "a6w6"),
        (_HybridLinear(high=False), "a4w4"),
        (torch.nn.Linear(16, 32), None),
    ],
)
def test_host_gemm_is_the_host_of_the_steps_linear(linear, gemm):
    assert fused_ffn.host_gemm(linear) == gemm


@pytest.mark.parametrize(("up", "down"), [(_A6W6Linear(), _A4W4Linear()), (_A4W4Linear(), torch.nn.Linear(32, 16))])
def test_fused_ffn_runs_its_own_forward_unless_both_projections_share_a_host(up, down):
    ffn = _ffn(up, down)

    assert fused_ffn.fused_ffn_forward(ffn, torch.zeros(4, 16)) == "unfused"
    with pytest.raises(RuntimeError, match="needs the FFN in the A6W6 or A4W4 host layout"):
        fused_ffn.fused_ffn_prequantized(ffn, None, None, torch.zeros(4, 16))


@pytest.mark.parametrize(
    ("make", "gemm"),
    [
        (lambda: (_A6W6Linear(), _A6W6Linear(16)), "a6w6"),
        (lambda: (_A4W4Linear(), _A4W4Linear(16)), "a4w4"),
        (lambda: (_HybridLinear(high=False), _HybridLinear(high=False)), "a4w4"),
    ],
)
def test_fused_ffn_runs_on_its_projections_host(monkeypatch, make, gemm):
    up, down = make()
    calls = []
    monkeypatch.setattr(
        torch.ops.xfuser, f"fused_ffn_{gemm}_prequantized", lambda *args: calls.append(args) or torch.zeros(4, 16)
    )
    monkeypatch.setattr(torch.ops.xfuser, f"fused_ffn_{gemm}", lambda *args: calls.append(args) or torch.zeros(4, 16))
    residual, gate = torch.zeros(1, 4, 16), torch.ones(16)

    out = fused_ffn.fused_ffn_prequantized(_ffn(up, down), "codes", "scales", residual, residual, gate)
    fused_ffn.fused_ffn_forward(_ffn(up, down), torch.zeros(1, 4, 16))

    assert out.shape == (1, 4, 16)
    prequantized, plain = calls
    up, down = fused_ffn.step_linear(up), fused_ffn.step_linear(down)
    assert prequantized[:4] == ("codes", "scales", 4, 16)
    assert prequantized[4] is _host_weight(up, gemm) and prequantized[5] is up.weight_scale_host
    assert prequantized[7] is _host_weight(down, gemm) and prequantized[8] is down.weight_scale_host
    assert prequantized[6] is up.bias and prequantized[9] is down.bias
    assert torch.equal(prequantized[10], residual.reshape(4, 16)) and prequantized[11] is gate
    assert plain[1] is _host_weight(up, gemm) and plain[4] is _host_weight(down, gemm)


@pytest.mark.parametrize(
    ("linear", "gemm"), [(_A6W6Linear(), "a6w6"), (_A4W4Linear(), "a4w4"), (_HybridLinear(high=True), "a6w6")]
)
def test_host_linear_runs_on_the_linears_host(monkeypatch, linear, gemm):
    calls = []
    monkeypatch.setattr(torch.ops.xfuser, f"{gemm}_host_linear", lambda *args: calls.append(args) or torch.zeros(4, 32))

    out = fused_ffn.host_linear(linear, ("codes", "scales"), torch.zeros(1, 4, 16))

    assert out.shape == (1, 4, 32)
    (args,) = calls
    step = fused_ffn.step_linear(linear)
    assert args[:4] == ("codes", "scales", 4, 16)
    assert args[4] is _host_weight(step, gemm) and args[5] is step.weight_scale_host and args[6] is step.bias
    assert args[7] is None and args[8] is None
