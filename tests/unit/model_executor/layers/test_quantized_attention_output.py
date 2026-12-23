"""Output projections that consume a quantized attention output, with fake AITER kernels."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from xfuser.model_executor.layers import mixed_mxfp_linear, mxfp4_linear, mxfp6_linear, quantized_attention_output
from xfuser.config.attention_a2a_codecs import E4M3_EXTERNAL_SCALE, e4m3_external_scale_from_amax
from xfuser.model_executor.layers.quantized_attention_output import (
    QuantizedAttentionOutput,
    attention_output_codec,
    project_attention_output,
)

IN_FEATURES = 64
OUT_FEATURES = 16


def _fake_gemm(activation_packed, rows, out_features):
    """A GEMM result that depends on every packed activation byte."""
    total = activation_packed.view(torch.uint8).to(torch.int64).sum().item()
    return torch.full((rows, out_features), float(total % 251), dtype=torch.bfloat16)


def _fake_pack(tensor, packed_size, scale_size):
    data = (tensor.float().abs() * 7).to(torch.int64).flatten() % 256
    packed = data.repeat(packed_size // data.numel() + 1)[:packed_size].to(torch.uint8)
    return packed, torch.ones(scale_size, dtype=torch.uint8)


@pytest.fixture
def fake_mxfp4(monkeypatch):
    def get_hip_quant(_):
        def quantize(tensor, shuffle=True):
            assert shuffle
            packed, scale = _fake_pack(tensor, tensor.shape[0] * tensor.shape[1] // 2, tensor.shape[0])
            return packed.view(tensor.shape[0], -1), scale.view(tensor.shape[0], 1)

        return quantize

    def gemm_a4w4(a_quant, w_quant, a_scale, w_scale, bpreshuffle=True, bias=None):
        assert bpreshuffle and bias is None
        return _fake_gemm(a_quant, a_quant.shape[0], w_quant.shape[0])

    fake = SimpleNamespace(
        QuantType=SimpleNamespace(per_1x32=object()),
        dtypes=SimpleNamespace(fp4x2=torch.uint8, fp8_e8m0=torch.uint8),
        get_hip_quant=get_hip_quant,
        gemm_a4w4=gemm_a4w4,
    )
    monkeypatch.setitem(sys.modules, "aiter", fake)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", SimpleNamespace(shuffle_weight=lambda weight, layout: weight))
    return fake


@pytest.fixture
def fake_mxfp6(monkeypatch):
    def pack_size(rows, features):
        return rows * features * 3 // 4, rows * features // 32

    def quantize(tensor):
        return _fake_pack(tensor, *pack_size(*tensor.shape))

    def gemm_a6w6(
        activation_packed, weight_packed, activation_scale, weight_scale, rows, out_features, in_features, dtype
    ):
        return _fake_gemm(activation_packed, rows, out_features)

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.gemm_op_a6w6",
        SimpleNamespace(mxfp6_gemm_pack_size=pack_size, quant_mxfp6_gemm=quantize, gemm_a6w6=gemm_a6w6),
    )
    return quantize


def _activation(rows=6):
    torch.manual_seed(0)
    return torch.randn(1, rows, IN_FEATURES, dtype=torch.bfloat16)


def _project(linear, payload, scale, codec, logical_shape):
    return project_attention_output(linear, QuantizedAttentionOutput(payload, scale, codec), logical_shape)


class _Consumer(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.prequantized_input_codec = codec
        self.calls = []

    def forward_prequantized(self, payload, scale, logical_shape):
        self.calls.append((payload, scale, logical_shape))
        return payload


@pytest.mark.parametrize(
    ("layer", "codec"),
    [
        (lambda: mxfp4_linear.xFuserMXFP4Linear(IN_FEATURES, OUT_FEATURES), "mxfp4"),
        (lambda: mxfp6_linear.xFuserMXFP6Linear(IN_FEATURES, OUT_FEATURES), "mxfp6"),
        (lambda: mixed_mxfp_linear.xFuserA6W4Linear(IN_FEATURES, OUT_FEATURES), "mxfp6"),
        (lambda: nn.Linear(IN_FEATURES, OUT_FEATURES), None),
    ],
)
def test_codec_is_the_activation_format_of_the_projection_gemm(layer, codec):
    assert attention_output_codec(layer()) == codec


@pytest.mark.parametrize(("use_high_precision", "codec"), [(True, "mxfp6"), (False, "mxfp4")])
def test_hybrid_projection_follows_the_active_linear(monkeypatch, use_high_precision, codec):
    monkeypatch.setattr(
        mxfp4_linear,
        "get_runtime_state",
        lambda: SimpleNamespace(use_high_precision_gemm=use_high_precision),
    )
    high, low = _Consumer("mxfp6"), _Consumer("mxfp4")
    hybrid = mxfp4_linear.xFuserHybridMXFP4Linear(high, low)
    payload, scale = torch.zeros(2, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8)

    assert attention_output_codec(hybrid) == codec
    assert _project(hybrid, payload, scale, codec, (1, 2, IN_FEATURES)) is payload
    active, inactive = (high, low) if use_high_precision else (low, high)
    assert active.calls == [(payload, scale, (1, 2, IN_FEATURES))]
    assert inactive.calls == []


def test_registered_adapter_provides_the_consumer_for_modules_it_supports(monkeypatch):
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES)
    consumer = _Consumer("mxfp4")
    monkeypatch.setattr(
        quantized_attention_output, "_ADAPTERS", [lambda module: consumer if module is linear else None]
    )
    payload, scale = torch.zeros(2, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8)

    assert attention_output_codec(linear) == "mxfp4"
    assert attention_output_codec(nn.Linear(IN_FEATURES, OUT_FEATURES)) is None
    assert _project(linear, payload, scale, "mxfp4", (1, 2, IN_FEATURES)) is payload
    assert consumer.calls == [(payload, scale, (1, 2, IN_FEATURES))]


def test_projection_rejects_an_output_quantized_for_another_gemm():
    payload, scale = torch.zeros(2, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8)

    with pytest.raises(RuntimeError, match="quantized as mxfp4, but the projection consumes mxfp6"):
        _project(_Consumer("mxfp6"), payload, scale, "mxfp4", (1, 2, IN_FEATURES))
    with pytest.raises(RuntimeError, match="the projection consumes None"):
        _project(nn.Linear(IN_FEATURES, OUT_FEATURES), payload, scale, "mxfp4", (1, 2, IN_FEATURES))


def _torchao_fp8_linear(block_size):
    pytest.importorskip("torchao")
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import Float8Tensor

    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    qdata = torch.zeros(OUT_FEATURES, IN_FEATURES, dtype=torch.float8_e4m3fn)
    scale = torch.ones(OUT_FEATURES // block_size[0], IN_FEATURES // block_size[1])
    weight = Float8Tensor(qdata, scale, block_size=block_size, dtype=torch.bfloat16)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    return linear


def test_torchao_per_tensor_and_per_row_fp8_projections_use_external_scales():
    assert attention_output_codec(_torchao_fp8_linear([OUT_FEATURES, IN_FEATURES])) == E4M3_EXTERNAL_SCALE
    assert attention_output_codec(_torchao_fp8_linear([1, IN_FEATURES])) == E4M3_EXTERNAL_SCALE
    assert attention_output_codec(_torchao_fp8_linear([8, 32])) is None


@pytest.mark.parametrize(
    ("weight_block_size", "activation_block_size", "activation_scale_shape"),
    [([OUT_FEATURES, IN_FEATURES], [6, IN_FEATURES], (1, 1)), ([1, IN_FEATURES], [1, IN_FEATURES], (6, 1))],
    ids=["per_tensor", "per_row"],
)
def test_torchao_fp8_projection_scales_every_row_with_the_destination_descale(
    monkeypatch, weight_block_size, activation_block_size, activation_scale_shape
):
    linear = _torchao_fp8_linear(weight_block_size)
    activations = []

    def fake_linear(activation, weight, bias):
        activations.append(activation)
        return torch.zeros(activation.shape[0], OUT_FEATURES, dtype=torch.bfloat16)

    monkeypatch.setattr(torch.nn.functional, "linear", fake_linear)
    payload = torch.zeros(6 * IN_FEATURES, dtype=torch.uint8)

    output = _project(linear, payload, torch.tensor([0.25]), E4M3_EXTERNAL_SCALE, (1, 6, IN_FEATURES))

    (activation,) = activations
    assert output.shape == (1, 6, OUT_FEATURES)
    assert list(activation.block_size) == activation_block_size
    assert activation.scale.is_contiguous()
    assert torch.equal(activation.scale, torch.full(activation_scale_shape, 0.25))


@pytest.mark.parametrize(("float8_dtype", "fp8_max"), [(torch.float8_e4m3fn, 448.0), (torch.float8_e4m3fnuz, 240.0)])
def test_external_scale_divides_in_the_activation_dtype(float8_dtype, fp8_max):
    amax = torch.tensor([3.140625, 0.0], dtype=torch.bfloat16)

    scale = e4m3_external_scale_from_amax(amax, float8_dtype)

    assert scale.dtype is torch.float32
    assert torch.equal(scale, (amax.clamp(min=1e-12) / fp8_max).float())
    assert scale[0] != torch.tensor(3.140625) / fp8_max


def test_mxfp4_prequantized_forward_matches_forward(fake_mxfp4):
    linear = mxfp4_linear.xFuserMXFP4Linear(IN_FEATURES, OUT_FEATURES)
    activation = _activation()
    payload, scale = fake_mxfp4.get_hip_quant(None)(activation.view(-1, IN_FEATURES), shuffle=True)

    assert torch.equal(_project(linear, payload, scale, "mxfp4", tuple(activation.shape)), linear(activation))
    with pytest.raises(ValueError, match="does not match logical input shape"):
        _project(linear, payload[1:], scale, "mxfp4", tuple(activation.shape))


def test_mxfp6_prequantized_forward_matches_forward(fake_mxfp6):
    linear = mxfp6_linear.xFuserMXFP6Linear(IN_FEATURES, OUT_FEATURES)
    activation = _activation()
    payload, scale = fake_mxfp6(activation.view(-1, IN_FEATURES))

    assert torch.equal(_project(linear, payload, scale, "mxfp6", tuple(activation.shape)), linear(activation))
    with pytest.raises(ValueError, match="do not match logical input shape"):
        _project(linear, payload[1:], scale, "mxfp6", tuple(activation.shape))
