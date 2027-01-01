"""MHA v4 within an attention window agrees with masked reference attention, eager and compiled."""

import pytest
import torch
import torch._dynamo.testing

from xfuser.core.attention import registry
from xfuser.core.attention.numerics import hadamard
from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY, AttentionBackendType, AttentionWindow, AttnCall

pytestmark = pytest.mark.rocm

LINES, LENGTH, TEXT, HEADS = 96, 64, 80, 3
TOKENS = TEXT + LINES * LENGTH
BACKENDS = [(AttentionBackendType.AITER_BF16, "BF16", 0.01), (AttentionBackendType.AITER_FP8, "FP8", 0.12)]


def kernel_and_tile(backend, fmt):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    pytest.importorskip("aiter.ops.mha_v4", reason="needs AITER's MHA v4")
    spec = registry.get(backend)
    for reason in (spec.unavailable(), spec.windowed.unmet()):
        if reason:
            pytest.skip(reason)
    from xfuser.core.attention.backends.aiter_mha_v4.window import window_tile

    return spec.resolved(), window_tile(fmt)


def operands(batch=1):
    generator = torch.Generator("cuda").manual_seed(0)
    shape = (batch, HEADS, TOKENS, 128)
    return [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]


def reference(q, k, v, tile, half, text):
    """Masked attention over the tiles that hold an allowed pair of tokens."""
    position = torch.arange(TOKENS, device=q.device)
    allowed = (position[:, None] - position[None]).abs() <= half
    allowed |= (position[:, None] < text) | (position[None] < text)
    padded = torch.zeros(-(-TOKENS // tile[0]) * tile[0], -(-TOKENS // tile[1]) * tile[1], device=q.device)
    padded[:TOKENS, :TOKENS] = allowed
    tiles = torch.nn.functional.max_pool2d(padded[None, None], tile)[0, 0].bool()
    allowed = tiles.repeat_interleave(tile[0], 0)[:TOKENS].repeat_interleave(tile[1], 1)[:, :TOKENS]
    return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=allowed)


def error(output, expected):
    return ((output.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("compiler", [None, "counter", "inductor"])
@pytest.mark.parametrize("backend, fmt, tolerance", BACKENDS)
def test_window_follows_the_step_without_recompiling(backend, fmt, tolerance, compiler):
    kernel, tile = kernel_and_tile(backend, fmt)
    graphs = torch._dynamo.testing.CompileCounterWithBackend("inductor" if compiler == "inductor" else "eager")

    def attend(q, k, v, window):
        return kernel(q, k, v, AttnCall(attention_kwargs={ATTENTION_WINDOW_KEY: window}))[0]

    run = attend if compiler is None else torch.compile(attend, backend=graphs, dynamic=False)
    q, k, v = operands()
    dense = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    for lines in (8, 24, LINES):
        half = lines * LENGTH // 2
        output = run(q, k, v, AttentionWindow(torch.tensor(half), TEXT))
        expected = dense if lines == LINES else reference(q, k, v, tile, half, TEXT)
        assert error(output, expected) < tolerance
        if lines == 8:
            assert error(output, dense) > 2 * tolerance
    assert graphs.frame_count == int(compiler is not None)


@pytest.mark.parametrize("backend, fmt, tolerance", BACKENDS)
def test_a_batch_attends_within_the_window(backend, fmt, tolerance):
    kernel, tile = kernel_and_tile(backend, fmt)
    q, k, v = operands(batch=2)
    call = AttnCall(attention_kwargs={ATTENTION_WINDOW_KEY: AttentionWindow(torch.tensor(256), TEXT)})
    assert error(kernel(q, k, v, call)[0], reference(q, k, v, tile, 256, TEXT)) < tolerance


def test_pre_quantized_operands_attend_within_the_window():
    kernel, tile = kernel_and_tile(AttentionBackendType.AITER_FP8, "FP8")
    aiter = pytest.importorskip("aiter")
    q, k, v = operands()
    kwargs = {"pre_quantized": True, ATTENTION_WINDOW_KEY: AttentionWindow(torch.tensor(256), TEXT)}
    quantized = []
    for name, x in zip("qkv", (*hadamard.rotate_qk(q, k), v)):
        x, kwargs[f"{name}_descale"] = aiter.per_tensor_quant(x, quant_dtype=aiter.dtypes.fp8)
        quantized.append(x)
    output = kernel(*quantized, AttnCall(attention_kwargs=kwargs))[0]
    assert error(output, reference(q, k, v, tile, 256, TEXT)) < 0.12


def test_window_rejects_device_half_tensor():
    kernel, _ = kernel_and_tile(AttentionBackendType.AITER_BF16, "BF16")
    q, k, v = operands()
    call = AttnCall(attention_kwargs={ATTENTION_WINDOW_KEY: AttentionWindow(torch.tensor(256, device="cuda"), TEXT)})
    with pytest.raises(ValueError, match="must stay on CPU"):
        kernel(q, k, v, call)
