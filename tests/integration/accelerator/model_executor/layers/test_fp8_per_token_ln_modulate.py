"""The FLUX.3 blocks' one-kernel LayerNorm-modulate and FP8 quantization against the stock path, bit for bit.

The stock path is Inductor's LayerNorm-modulate as the runner compiles it, then AITER's per-token FP8 quantization
of its bf16 output, as each per-token FP8 linear runs it.
"""

import pytest
import torch
from diffusers.models.transformers.transformer_flux3 import Flux3ModeTransformerBlock, Flux3SingleTransformerBlock
from torch._inductor.utils import run_and_get_code

from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
from xfuser.model_executor.layers import fp8_per_token_linear
from xfuser.model_executor.layers import fp8_per_token_ln_modulate as ln_modulate
from xfuser.model_executor.models.transformers import transformer_flux3

pytestmark = pytest.mark.rocm

# FLUX.3 klein base: 3,072 wide, 24 heads of 128, LayerNorm eps 1e-6.
K, HEADS, EPS = 3072, 24, 1e-6


# The transformer's compile options without --ulysses_sdma_overlap_qkv, and with it (usp_sdma.compile_kwargs).
OPTIONS = [None, {"deterministic": True, "triton.persistent_reductions": False}]


@pytest.fixture(scope="module")
def quantize():
    """AITER's per-token quantization, as the per-token FP8 linear calls it. Skips unless per-token FP8 is
    selected here; asked when the test runs, since the check imports AITER."""
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(reason)
    from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows

    return lambda y: _quantize_rows()(y.reshape(-1, y.shape[-1]), quant_dtype=ln_modulate.FP8_DTYPE)


def _rows(n, seed, k=K):
    """[1, n, k] bf16 rows of several scales and offsets, 1 % of the channels 20 times larger, and four edge
    rows first: a constant row (variance 0), a row of variance near 1e-6, a row near 300 and a zero row."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(n, k, device="cuda", generator=generator)
    z[:, torch.randperm(k, device="cuda", generator=generator)[: k // 100]] *= 20.0
    spread = torch.exp(torch.empty(n, 1, device="cuda").uniform_(-2.0, 2.0, generator=generator))
    x = z * spread + torch.randn(n, 1, device="cuda", generator=generator) * 2.0
    noise = torch.randn(k, device="cuda", generator=generator)
    edges = [torch.full((k,), 1.5, device="cuda"), 1.0 + 1e-3 * noise, 300.0 + noise, torch.zeros(k, device="cuda")]
    for i, row in enumerate(edges[:n]):
        x[i] = row
    return x.to(torch.bfloat16).reshape(1, n, k)


def _modulation(n, seed, k=K):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    mod = torch.randn(1, 1, 3 * k, device="cuda", generator=generator) * 0.5
    return mod.to(torch.bfloat16).expand(-1, n, -1)


def _same_bits(codes, scales, expected_codes, expected_scales):
    return torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8)) and torch.equal(
        scales.reshape(-1).view(torch.int32), expected_scales.reshape(-1).view(torch.int32)
    )


def _row(t):
    return t[0, 0]


# Rows per GPU of FLUX.3 klein base at 2048x2048 under Ulysses 4 with an 80-token text window: the image-mode
# blocks (4,096), the text-mode blocks (80), the joint blocks of rank 0 (80 text and 4,036 content rows) and of the
# other ranks (4,116); then one row, and one text row with one content row.
@pytest.mark.parametrize("options", OPTIONS, ids=["default", "overlap"])
@pytest.mark.parametrize(("text_rows", "rows"), [(0, 4096), (0, 80), (80, 4036), (0, 4116), (0, 1), (1, 1)])
@torch.no_grad()
def test_codes_and_scales_are_the_stock_paths(quantize, text_rows, rows, options):
    torch._dynamo.reset()
    x, mod = _rows(rows, seed=rows), _modulation(rows, seed=1)
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    if text_rows:
        x_text, mod_text = _rows(text_rows, seed=text_rows + 7), _modulation(text_rows, seed=2)
        stock = ln_modulate.compiled_as_the_runner(ln_modulate._stock_joint, options)(x, mod, x_text, mod_text, EPS)
        shift_text, scale_text, _ = torch.chunk(mod_text, 3, dim=-1)
        text = (x_text, _row(shift_text), _row(scale_text))
    else:
        stock = ln_modulate.compiled_as_the_runner(ln_modulate._stock, options)(x, mod, EPS)
        text = None

    fp_fusion = ln_modulate.contracts(options)
    codes, scales = ln_modulate.ln_modulate_fp8(x, _row(shift), _row(scale), text, eps=EPS, fp_fusion=fp_fusion)

    assert codes.shape == (text_rows + rows, K) and scales.shape == (text_rows + rows, 1)
    assert _same_bits(codes, scales, *quantize(stock))


@torch.no_grad()
def test_a_row_modulated_to_zero_has_the_stock_codes_and_scale(quantize):
    """A modulation with scale -1 and shift 0 makes every row zero: scale 0, whose reciprocal is inf, so each
    product is NaN, which AITER's quantization maps to -448."""
    x = _rows(64, seed=64)
    mod = torch.cat([torch.zeros(1, 1, K), -torch.ones(1, 1, K), torch.ones(1, 1, K)], dim=-1)
    mod = mod.to("cuda", torch.bfloat16).expand(-1, 64, -1)
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    torch._dynamo.reset()
    stock = ln_modulate.compiled_as_the_runner(ln_modulate._stock)(x, mod, EPS)

    codes, scales = ln_modulate.ln_modulate_fp8(x, _row(shift), _row(scale), eps=EPS)

    assert not stock.any() and not scales.any()
    assert _same_bits(codes, scales, *quantize(stock))


@pytest.mark.parametrize("contracted", [True, False])
@torch.no_grad()
def test_the_probe_passes_here_and_fails_another_arithmetic(quantize, monkeypatch, contracted):
    """The probe passes with the stock path's contraction of multiply-adds, which torch 2.16.0 turns off under the
    overlap's options, and finds the few codes that differ with the other one."""
    from torch._inductor.codegen.triton import TritonKernel

    meta = {**TritonKernel.triton_meta_common(), "enable_fp_fusion": contracted}
    monkeypatch.setattr(TritonKernel, "triton_meta_common", classmethod(lambda cls: meta))
    device = torch.device("cuda")
    with torch._inductor.config.patch(fx_graph_cache=False):
        torch._dynamo.reset()
        assert ln_modulate.contracts() == contracted
        assert ln_modulate.probe_reason(K, EPS, device) is None

        kernel = ln_modulate.ln_modulate_fp8
        monkeypatch.setattr(
            ln_modulate, "ln_modulate_fp8", lambda *a, fp_fusion, **kw: kernel(*a, fp_fusion=not fp_fusion, **kw)
        )
        torch._dynamo.reset()
        reason = ln_modulate.probe_reason(K, EPS, device)
    assert reason is not None and reason.startswith("it differs from the stock path in "), reason


def _block(cls, seed):
    """A FLUX.3 block of klein base's size on per-token FP8 linears, xDiT's processor attending locally."""
    torch.manual_seed(seed)
    block = cls(dim=K, num_attention_heads=HEADS, attention_head_dim=K // HEADS).to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        for linear in block.modules():
            if isinstance(linear, torch.nn.Linear):
                linear.weight.normal_(0.0, linear.in_features**-0.5)
    assert quantize_linear_layers_to_fp8_per_token(block, device=torch.device("cuda")) == 6
    block.attn.processor = transformer_flux3.xFuserFlux3AttnProcessor()
    block.attn.processor.local = True
    return block


def _rotary(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    angles = torch.rand(rows, K // HEADS // 2, device="cuda", generator=generator).repeat_interleave(2, dim=-1) * 6.3
    return angles.cos(), angles.sin()


def _sdpa(query, key, value, **kwargs):
    # The attention itself is not under test: a fixed stand-in for the runtime's backend.
    return torch.nn.functional.scaled_dot_product_attention(query, key, value)


def _compiled(block, *args):
    torch._dynamo.reset()
    with torch._inductor.config.patch(ln_modulate._REDUCTION_SETTINGS):
        return torch.compile(block, fullgraph=True)(*args)


@torch.no_grad()
def test_a_block_recompiled_for_a_second_row_count_gives_the_stock_blocks_bits(quantize, monkeypatch):
    """Compiled as the runner compiles a block, with ``dynamic`` unset: a second row count recompiles it with the
    rows dynamic. Both calls take the kernel and give the stock block's bits."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(Flux3ModeTransformerBlock, seed=11)

    def run():
        torch._dynamo.reset()
        compiled = torch.compile(block, fullgraph=True)
        with torch._inductor.config.patch(ln_modulate._REDUCTION_SETTINGS):
            return [compiled(_rows(n, seed=n), _modulation(n, seed=5), _rotary(n, seed=3)) for n in (4096, 4036)]

    stock = run()
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    kernel, launches = ln_modulate.ln_modulate_fp8, []
    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", lambda *a, **kw: launches.append(1) or kernel(*a, **kw))
    taken = run()

    assert len(launches) == 2
    for expected, actual in zip(stock, taken):
        assert actual.shape == expected.shape and torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_a_block_on_a_shard_of_a_longer_sequence_gives_the_stock_blocks_bits_and_alignment(quantize, monkeypatch):
    """As on a sequence-parallel rank: the image-mode block's rows are the second 4,096 of 8,192, compiled after an
    80-row text call, so with the rows dynamic. Inductor cannot prove that input 16-byte aligned. The block takes the
    kernel and gives the stock block's bits, and Inductor's generated code assumes as many of its buffers unaligned
    as the stock block's: the kernels that read the projections keep their alignment hints."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(Flux3ModeTransformerBlock, seed=13)
    shard = _rows(2 * 4096, seed=8)[:, 4096:]

    def run():
        torch._dynamo.reset()
        compiled = torch.compile(block, fullgraph=True)

        def calls():
            compiled(_rows(80, seed=9), _modulation(80, seed=5), _rotary(80, seed=3))
            return compiled(shard, _modulation(4096, seed=5), _rotary(4096, seed=3))

        with torch._inductor.config.patch({**ln_modulate._REDUCTION_SETTINGS, "fx_graph_cache": False}):
            out, code = run_and_get_code(calls)
        return out, sum(c.count("is assumed to be not aligned") for c in code)

    stock, stock_unaligned = run()
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    kernel, launches = ln_modulate.ln_modulate_fp8, []
    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", lambda *a, **kw: launches.append(1) or kernel(*a, **kw))
    taken, taken_unaligned = run()

    assert len(launches) == 2
    assert torch.equal(taken.view(torch.int16), stock.view(torch.int16))
    assert taken_unaligned == stock_unaligned


@pytest.mark.parametrize(
    ("cls", "text_rows", "rows"),
    [
        (Flux3ModeTransformerBlock, 0, 4096),
        (Flux3SingleTransformerBlock, 80, 4036),
        (Flux3SingleTransformerBlock, 0, 4116),
    ],
)
@torch.no_grad()
def test_a_block_on_the_kernel_gives_the_stock_blocks_bits(quantize, monkeypatch, cls, text_rows, rows):
    """Compiled, a block that takes its FP8 input from the kernel returns the stock block's outputs bit for bit."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(cls, seed=rows)
    rotary = _rotary(text_rows + rows, seed=3)
    if cls is Flux3ModeTransformerBlock:
        args = (_rows(rows, seed=4), _modulation(rows, seed=5), rotary)
    else:
        args = (
            _rows(rows, seed=4),
            _rows(text_rows, seed=6),
            _modulation(rows, seed=5),
            _modulation(text_rows, seed=7),
            rotary,
        )
    calls = {"kernel": 0, "quantize": 0}
    kernel, quantize_rows = ln_modulate.ln_modulate_fp8, fp8_per_token_linear._quantize_rows

    def counted(name, fn):
        def call(*a, **kw):
            calls[name] += 1
            return fn(*a, **kw)

        return call

    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", counted("kernel", kernel))
    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: counted("quantize", quantize_rows()))
    stock = _compiled(block, *args)
    assert calls == {"kernel": 0, "quantize": 6}

    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    calls.update(kernel=0, quantize=0)
    taken = _compiled(block, *args)
    # The kernel once; the attention's output and down projections quantize their own inputs.
    assert calls == {"kernel": 1, "quantize": 2}

    for expected, actual in zip(torch.utils._pytree.tree_leaves(stock), torch.utils._pytree.tree_leaves(taken)):
        assert actual.shape == expected.shape and torch.equal(actual.view(torch.int16), expected.view(torch.int16))
