import pytest
import torch

from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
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
def test_compiled_projections_of_one_input_share_its_conversion(per_token_fp8, monkeypatch):
    """Inductor's graph under the pass converts the input of Q, K and V once, and gives the bits of the three
    linears that convert it themselves."""
    from xfuser.compile import shared_fp8_inputs
    from xfuser.model_executor.layers import fp8_per_token_linear

    generator = torch.Generator(device="cuda").manual_seed(3)
    linears = torch.nn.ModuleList()
    for _ in range(3):
        layer = xFuserFP8PerTokenLinear(512, 256, bias=False, device="meta", dtype=torch.bfloat16)
        layer.load_and_quantize_weights(
            torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, generator=generator), device="cuda"
        )
        linears.append(layer)
    converted, quantize = [], fp8_per_token_linear._quantize_rows()

    def counted(x, quant_dtype):
        converted.append(x.shape)
        return quantize(x, quant_dtype=quant_dtype)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: counted)

    def project(x):
        y = torch.nn.functional.layer_norm(x, (512,))
        return [linear(y) for linear in linears]

    x = torch.randn(1, 1027, 512, device="cuda", dtype=torch.bfloat16, generator=generator)
    x[:, -1] = 0
    torch._dynamo.reset()
    expected = torch.compile(project, fullgraph=True)(x)
    assert len(converted) == 3

    torch._dynamo.reset()
    with torch._inductor.config.patch(post_grad_custom_pre_pass=None):
        shared_fp8_inputs.install()
        converted.clear()
        actual = torch.compile(project, fullgraph=True)(x)
    torch._dynamo.reset()
    assert converted == [(1027, 512)]
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))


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
