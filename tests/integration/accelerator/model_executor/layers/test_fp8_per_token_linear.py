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
