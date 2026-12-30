"""The one-kernel LayerNorm-modulate and per-token FP8 quantization against exact math and the path it replaces."""

import pytest
import torch

transformer_flux3 = pytest.importorskip(
    "xfuser.model_executor.models.transformers.transformer_flux3", reason="needs Diffusers with FLUX.3"
)

from diffusers.models.transformers.transformer_flux3 import (  # noqa: E402
    Flux3ModeTransformerBlock,
    Flux3SingleTransformerBlock,
)

from xfuser.core.utils.runner_utils import (  # noqa: E402
    aiter_fp8_per_token_reason,
    quantize_linear_layers_to_fp8_per_token,
)
from xfuser.model_executor.layers import fp8_per_token_linear, fp8_per_token_ln_modulate  # noqa: E402
from xfuser.model_executor.layers.fp8_per_token_ln_modulate import FP8_DTYPE, ln_modulate_fp8  # noqa: E402

pytestmark = pytest.mark.rocm

# FLUX.3 klein base: 3,072 wide, 24 heads of 128, LayerNorm eps 1e-6.
K, HEADS, EPS = 3072, 24, 1e-6


@pytest.fixture(scope="module", autouse=True)
def _per_token_fp8():
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(reason)


def _randn(*shape, seed, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=generator) * scale).to(torch.bfloat16)


def _rows(n, seed):
    """[n, K] rows, 1 % of the channels 20 times larger."""
    x = _randn(n, K, seed=seed)
    x[:, : K // 100] *= 20
    return x


def _modulate(x, shift, scale, dtype):
    x, shift, scale = (t.to(dtype) for t in (x, shift, scale))
    return (1 + scale) * torch.nn.functional.layer_norm(x, (K,), None, None, EPS) + shift


def _quantize(y):
    return fp8_per_token_linear._quantize_rows()(y, quant_dtype=FP8_DTYPE)


def _steps(codes, scales, exact):
    """Each value's distance from ``exact`` in FP8 steps at that value."""
    value = (exact / scales).abs().clamp(min=2.0**-6)
    return (codes.double() * scales - exact).abs() / scales / torch.exp2(torch.floor(torch.log2(value)) - 3)


# FLUX.3 klein base at 2048x2048 on 4 GPUs, 80 text tokens: the image blocks' rows, the joint blocks' on rank 0 and
# on the others; then one row of each.
@pytest.mark.parametrize(("text_rows", "rows"), [(0, 4096), (80, 4036), (0, 4116), (1, 1)])
@torch.no_grad()
def test_values_are_within_an_fp8_and_a_bf16_rounding_of_exact_math(text_rows, rows):
    segments = [
        (_rows(n, seed=n), _randn(K, seed=n + 1, scale=0.5), _randn(K, seed=n + 2, scale=0.5))
        for n in (text_rows, rows)
        if n
    ]
    exact = torch.cat([_modulate(*segment, torch.float64) for segment in segments])
    stock = _quantize(torch.cat([_modulate(*segment, torch.bfloat16) for segment in segments]))
    *text, content = segments

    codes, scales = ln_modulate_fp8(*content, EPS, *text)

    assert codes.shape == (text_rows + rows, K) and scales.shape == (text_rows + rows, 1)
    error = _steps(codes, scales.double(), exact)
    # Half an FP8 step, and half a bf16 one: 1/16 of an FP8 step at most.
    assert error.max() < 0.57
    assert error.mean() <= _steps(stock[0], stock[1].reshape(-1, 1).double(), exact).mean()


@torch.no_grad()
def test_rows_of_zeros_are_zeros_and_a_nan_stays_in_its_row():
    x = _rows(3, seed=0)
    x[1, 5] = float("nan")
    zero = torch.zeros(K, device="cuda", dtype=torch.bfloat16)

    codes, scales = ln_modulate_fp8(x, zero, zero, EPS)
    assert codes[1].isnan().all() and codes.float()[[0, 2]].isfinite().all() and scales.isfinite().all()

    codes, scales = ln_modulate_fp8(x[[0, 2]], zero, zero - 1, EPS)
    assert not codes.float().any() and scales.isfinite().all() and (scales > 0).all()


@torch.no_grad()
def test_rows_apart_in_memory_are_read_as_rows():
    x, shift, scale = _rows(16, seed=0), _randn(K, seed=1), _randn(K, seed=2)
    expected = ln_modulate_fp8(x, shift, scale, EPS)
    strided = torch.cat([x, x], dim=1)[:, :K]
    for actual, e in zip(ln_modulate_fp8(strided, shift, scale, EPS), expected):
        assert torch.equal(actual.float(), e.float())


def _block(cls, seed):
    """A FLUX.3 block of klein base's size, attending on one GPU."""
    torch.manual_seed(seed)
    block = cls(dim=K, num_attention_heads=HEADS, attention_head_dim=K // HEADS).to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        for linear in block.modules():
            if isinstance(linear, torch.nn.Linear):
                linear.weight.normal_(0.0, linear.in_features**-0.5)
    block.attn.processor = transformer_flux3.xFuserFlux3AttnProcessor()
    block.attn.processor.local = True
    return block


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(("text_rows", "rows"), [(None, 1024), (80, 944), (0, 1024)], ids=["mode", "joint", "no-text"])
@torch.no_grad()
def test_a_block_on_the_kernel_is_as_close_to_the_bf16_block_as_the_stock_fp8_block(
    monkeypatch, text_rows, rows, compiled
):
    monkeypatch.setattr(
        transformer_flux3, "attention", lambda q, k, v, **kw: torch.nn.functional.scaled_dot_product_attention(q, k, v)
    )
    mode = text_rows is None
    block = _block(Flux3ModeTransformerBlock if mode else Flux3SingleTransformerBlock, seed=rows)

    def segment(n, seed):
        return _rows(n, seed=seed)[None], _randn(1, 1, 3 * K, seed=seed + 1, scale=0.5).expand(-1, n, -1)

    (x, mod), total = segment(rows, seed=4), rows + (text_rows or 0)
    angles = torch.rand(total, K // HEADS // 2, device="cuda").repeat_interleave(2, dim=-1) * 6.3
    rotary = (angles.cos(), angles.sin())
    if mode:
        args = (x, mod, rotary)
    else:
        text, text_mod = segment(text_rows, seed=6)
        args = (x, text, mod, text_mod, rotary)

    def run():
        torch._dynamo.reset()
        out = (torch.compile(block, fullgraph=True) if compiled else block)(*args)
        return torch.cat([out] if mode else list(out), dim=1).double()

    bf16 = run()
    assert quantize_linear_layers_to_fp8_per_token(block, device=torch.device("cuda")) == 6
    calls = {"quantize": 0}
    quantize_rows = fp8_per_token_linear._quantize_rows()

    def quantize(*a, **kw):
        calls["quantize"] += 1
        return quantize_rows(*a, **kw)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    stock = run()
    assert calls["quantize"] == 6
    monkeypatch.setattr(transformer_flux3, "flux3_block_lists", lambda transformer: ([transformer],))
    assert transformer_flux3.use_fp8_input_kernel(block) == 1
    calls["quantize"] = 0
    taken = run()
    # The attention's output and down projections still quantize their own inputs.
    assert calls["quantize"] == 2

    assert (taken - bf16).norm() < 1.01 * (stock - bf16).norm()


def test_triton_is_there():
    # An image without it would leave the kernel out without a word.
    assert fp8_per_token_ln_modulate.available()
