"""Which per-token FP8 GEMMs run on AITER's 4-wave kernel."""

import warnings
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import fp8_per_token_linear


@pytest.mark.parametrize(
    ("rows", "out_features", "fills"),
    [
        (4096, 4096, True),  # one full round of 256 blocks
        (4352, 4096, False),  # 16 blocks more, in a second round
        (4116, 3072, True),  # one round, 204 blocks
        (4116, 5120, False),  # two rounds, 340 blocks
        (4116, 12288, True),  # four rounds, 816 blocks
        (1044, 3072, False),  # one round, 60 blocks
    ],
)
def test_a_product_fills_the_gpu_when_its_last_round_of_blocks_does(rows, out_features, fills):
    assert fp8_per_token_linear.fills_the_gpu(rows, out_features, cus=256) is fills


@pytest.mark.parametrize(
    ("in_features", "is_cuda", "kernel", "takes"),
    [
        (4096, True, object(), True),
        (4096, True, None, False),
        (4096, False, object(), False),
        (4160, True, object(), False),
        (128, True, object(), False),
    ],
)
def test_the_four_wave_kernel_needs_aiters_kernel_and_an_inner_size_it_reads(
    monkeypatch, in_features, is_cuda, kernel, takes
):
    monkeypatch.setattr(fp8_per_token_linear, "_four_wave_gemm", lambda: kernel)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=256))
    weight = SimpleNamespace(shape=(4096, in_features), is_cuda=is_cuda, device="cuda:0")

    assert fp8_per_token_linear.takes_four_waves(4096, weight) is takes


@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "takes"),
    [
        (59400, 12288, 3072, True),
        (118800, 12288, 3072, False),  # the output, 2.9 GB: HunyuanVideo at 720x1280, 129 frames, on one GPU
        (174848, 4096, 12288, False),  # the input
        (4096, 174848, 12288, False),  # the weight
        (0, 4096, 4096, False),
    ],
)
def test_the_four_wave_kernel_takes_no_product_past_its_32_bit_offsets(
    monkeypatch, rows, out_features, in_features, takes
):
    monkeypatch.setattr(fp8_per_token_linear, "_four_wave_gemm", lambda: object())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=256))
    weight = SimpleNamespace(shape=(out_features, in_features), is_cuda=True, device="cuda:0")

    assert fp8_per_token_linear.takes_four_waves(rows, weight) is takes


def test_a_compiled_region_takes_the_choice_as_a_constant(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=256))
    weight = SimpleNamespace(shape=(4096, 4096), is_cuda=True, device="cuda:0")

    @torch.compile(backend="eager", fullgraph=True)
    def region(x):
        return x + 1 if fp8_per_token_linear.takes_four_waves(x.shape[0], weight) else x

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert region(torch.zeros(4096)).sum() == (4096 if fp8_per_token_linear._has_four_wave_gemm() else 0)
    torch._dynamo.reset()


@pytest.mark.parametrize("ready", [False, True], ids=["bf16", "codes"])
def test_the_four_wave_kernel_gets_codes_that_are_ready_as_they_are(monkeypatch, ready):
    """A FLUX.3 block may hand its Q/K/V and gate-up linears one input that is already quantized."""
    launches, quantized = [], []

    def quantize(x, quant_dtype):
        quantized.append(x)
        return x.to(quant_dtype), torch.ones(x.shape[0], 1)

    def gemm(x, weight, x_scale, weight_scale, swiglu=False):
        launches.append((x, x_scale))
        return torch.zeros(x.shape[0], weight.shape[0] // (2 if swiglu else 1), dtype=torch.bfloat16)

    monkeypatch.setattr(fp8_per_token_linear, "_hipblaslt", lambda: None)
    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_four_wave_gemm", lambda: gemm)
    monkeypatch.setattr(fp8_per_token_linear, "takes_four_waves", lambda rows, weight: True)
    layer = fp8_per_token_linear.xFuserFP8PerTokenLinear(32, 64, bias=False)
    layer.weight_fp8 = torch.nn.Parameter(torch.ones(64, 32).to(torch.float8_e4m3fn), requires_grad=False)
    layer.register_buffer("weight_scale", torch.ones(1, 64))
    activation = torch.nn.Identity()
    swiglu = fp8_per_token_linear.FP8PerTokenSwiGLU(layer, activation)
    x, scale = torch.ones(1, 3, 32, dtype=torch.bfloat16), None
    if ready:
        x, scale = x.to(torch.float8_e4m3fn), torch.full((3, 1), 0.5)

    assert swiglu.takes(x, layer, activation, scale)
    assert layer(x, scale).shape == (1, 3, 64) and swiglu(x, scale).shape == (1, 3, 32)

    assert len(launches) == 2 and len(quantized) == (0 if ready else 2)
    assert all(codes.dtype == torch.float8_e4m3fn for codes, _ in launches)
    if ready:
        assert all(x_scale is scale for _, x_scale in launches)
