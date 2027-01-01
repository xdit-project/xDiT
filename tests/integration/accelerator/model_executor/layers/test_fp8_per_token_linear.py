import pytest
import torch

from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
from xfuser.model_executor.layers import fp8_per_token_linear
from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear

pytestmark = pytest.mark.rocm


@pytest.fixture
def per_token_fp8():
    """Skip unless AITER's per-token FP8 GEMM is selected here. Asked when the test runs: the check
    imports AITER, which must not happen during collection."""
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(f"AITER per-token FP8 is not selected: {reason}")


def _relative_l2(actual, expected, dim):
    return ((actual - expected).norm(dim=dim) / expected.norm(dim=dim)).max().item()


@torch.no_grad()
def test_fp8_per_token_linear_matches_bf16_linear(per_token_fp8):
    generator = torch.Generator(device="cuda").manual_seed(17)
    m, k, n = 131, 512, 272
    x, weight, bias = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for shape in ((2, m, k), (n, k), (n,))
    )
    # Rows and output channels three orders of magnitude apart: a scale applied to the wrong row
    # or channel shows in that row's or channel's error.
    x *= torch.logspace(-2, 1, m, device="cuda", dtype=torch.bfloat16)[:, None]
    weight *= torch.logspace(-2, 1, n, device="cuda", dtype=torch.bfloat16)[:, None]
    # Zero rows, like sequence padding, must give exactly the bias.
    x[:, -3:] = 0
    layer = xFuserFP8PerTokenLinear(k, n, device="meta", dtype=torch.bfloat16)
    layer.load_and_quantize_weights(weight, bias, device="cuda")

    output = layer(x)
    reference = torch.nn.functional.linear(x.float(), weight.float())
    assert output.shape == (2, m, n) and output.dtype == torch.bfloat16
    product = (output.float() - bias.float())[:, :-3].flatten(0, 1)
    assert _relative_l2(product, reference[:, :-3].flatten(0, 1), dim=1) < 0.08
    assert _relative_l2(product, reference[:, :-3].flatten(0, 1), dim=0) < 0.08
    assert torch.equal(output[:, -3:], bias.expand(2, 3, n))
    assert torch.equal(layer(x), output)
    assert layer(x[:, :0]).shape == (2, 0, n)
    assert torch.equal(torch.compile(layer, fullgraph=True)(x), output)
    torch._dynamo.reset()


@torch.no_grad()
def test_the_four_wave_kernel_gives_hipblaslts_product(per_token_fp8, monkeypatch):
    """Rows and columns that end inside a block, and a gate-up GEMM with its SwiGLU in the same launch."""
    if fp8_per_token_linear._four_wave_gemm() is None:
        pytest.skip("AITER has no 4-wave GEMM of plain FP8 weights")
    generator = torch.Generator(device="cuda").manual_seed(17)
    m, k, n = 4116, 1536, 12256
    x, weight = (torch.randn(shape, device="cuda", generator=generator).bfloat16() for shape in ((1, m, k), (n, k)))
    layer = xFuserFP8PerTokenLinear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
    layer.load_and_quantize_weights(weight, device="cuda")
    assert fp8_per_token_linear.takes_four_waves(m, layer.weight_fp8)
    activation = torch.nn.Identity()
    swiglu = fp8_per_token_linear.FP8PerTokenSwiGLU(layer, activation)
    assert swiglu.takes(x, layer, activation)
    assert not swiglu.takes(x[:, :64], layer, activation) and not swiglu.takes(x.float(), layer, activation)

    four_wave, fused = layer(x), swiglu(x)
    codes, scale = fp8_per_token_linear._quantize_rows()(x[0], quant_dtype=layer.weight_fp8.dtype)
    assert swiglu.takes(codes[None], layer, activation, scale)
    assert torch.equal(layer(codes[None], scale), four_wave) and torch.equal(swiglu(codes[None], scale), fused)
    monkeypatch.setattr(fp8_per_token_linear, "takes_four_waves", lambda rows, weight: False)
    hipblaslt = layer(x)

    gate, up = hipblaslt.float().chunk(2, dim=-1)
    for actual, expected in ((four_wave, hipblaslt.float()), (fused, torch.nn.functional.silu(gate) * up)):
        assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
        assert _relative_l2(actual.float()[0], expected[0], dim=1) < 5e-3
        assert _relative_l2(actual.float()[0], expected[0], dim=0) < 5e-3


@pytest.mark.parametrize("offload_to_cpu", [False, True])
@torch.no_grad()
def test_per_token_conversion_replaces_the_linears_its_gemm_takes(per_token_fp8, offload_to_cpu):
    """Converted from the host, as the loader does before it moves the pipeline: each linear is
    quantized on the GPU and left there, or on the host under CPU offload. hipb_mm refuses an output
    width that is not a multiple of 16; that linear stays a BF16 nn.Linear."""
    model = torch.nn.Sequential(torch.nn.Linear(64, 48), torch.nn.Linear(48, 40)).to(torch.bfloat16)

    replaced = quantize_linear_layers_to_fp8_per_token(
        model, device=torch.device("cuda"), offload_to_cpu=offload_to_cpu
    )

    assert replaced == 1
    assert type(model[0]) is xFuserFP8PerTokenLinear and type(model[1]) is torch.nn.Linear
    assert model[0].weight_fp8.device.type == ("cpu" if offload_to_cpu else "cuda")
    assert model[0].weight.dtype == torch.bfloat16 and model[0].weight.numel() == 0


@torch.no_grad()
def test_grouped_q_k_v_projection_is_the_separate_projections_columns(per_token_fp8, monkeypatch):
    """Under --ulysses_sdma_overlap_qkv a head group's one FP8 GEMM gives, column for column, what the
    separate Q, K and V GEMMs give. The BF16 grouping of linears that output their own column index
    tells which columns a group holds."""
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.model_executor.layers import usp_sdma

    monkeypatch.setattr(usp_sdma, "_config", lambda: UlyssesA2AConfig("sdma", 2, overlap_qkv=True))
    generator = torch.Generator(device="cuda").manual_seed(5)
    heads, k, n, world = 24, 256, 1536, 4

    def attention(linears):
        attn = torch.nn.Module()
        attn.heads = heads
        attn.to_q, attn.to_k, attn.to_v = linears
        assert usp_sdma._prepare_grouped_qkv(attn, world)
        return attn

    linears = []
    for _ in range(3):
        weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=generator)
        weight *= torch.logspace(-2, 1, n, device="cuda", dtype=torch.bfloat16)[:, None]
        linear = xFuserFP8PerTokenLinear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
        linear.load_and_quantize_weights(weight, device="cuda")
        linears.append(linear)
    grouped = attention(linears)
    columns = []
    for i in range(3):
        index = torch.nn.Linear(1, n, bias=False, device="cuda")
        index.weight.copy_(torch.arange(i * n, (i + 1) * n, device="cuda", dtype=torch.float32)[:, None])
        columns.append(index)
    index = attention(columns)
    assert grouped._xfuser_sdma_qkv_format == "fp8"

    x = torch.randn(1, 4116, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    separate = torch.cat([linear(x) for linear in linears], dim=-1)
    for g in range(len(grouped._xfuser_sdma_qkv_layout[1])):
        taken = getattr(index, f"_xfuser_sdma_qkv_w{g}")[:, 0].long()
        actual = usp_sdma._group_projection(grouped, x, g)
        # The grouped GEMM is wider, so hipBLASLt may pick another kernel: bf16 rounding differences.
        # rtol 1.6e-2 allows two to four bf16 steps.
        torch.testing.assert_close(actual, separate[..., taken], rtol=1.6e-2, atol=1e-5)
