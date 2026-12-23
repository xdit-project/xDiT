"""The per-step attention window on MHA v4 agrees with masked reference attention, eager and compiled."""

import pytest
import torch
import torch._dynamo.testing

from xfuser.core.attention import registry
from xfuser.core.attention.sparsity.window import attention_window
from xfuser.core.attention.spec import AttentionBackendType, AttnCall

pytestmark = pytest.mark.rocm

SIDE, TEXT, HEADS = 64, 80, 3
TOKENS = TEXT + SIDE * SIDE


def operands():
    generator = torch.Generator("cuda").manual_seed(0)
    shape = (1, HEADS, TOKENS, 128)
    return [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]


def reference(q, k, v, window, tile):
    mask = window.block_mask(TOKENS, TOKENS, tile, q.device)
    allowed = mask.repeat_interleave(tile[0], 0)[:TOKENS].repeat_interleave(tile[1], 1)[:, :TOKENS]
    return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=allowed)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "backend, tile, tolerance",
    [(AttentionBackendType.AITER_BF16, (256, 64), 0.01), (AttentionBackendType.AITER_FP8, (256, 128), 0.12)],
)
def test_window_follows_the_step_without_recompiling(backend, tile, tolerance, compiled):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    pytest.importorskip("aiter.ops.mha_v4", reason="needs AITER's MHA v4")
    spec = registry.get(backend)
    if reason := spec.unavailable():
        pytest.skip(reason)
    kernel = spec.resolved()
    graphs = torch._dynamo.testing.CompileCounter()

    def attend(q, k, v):
        return kernel(q, k, v, AttnCall())[0]

    run = torch.compile(attend, backend=graphs, dynamic=False) if compiled else attend
    q, k, v = operands()
    with attention_window() as window:
        for rows in (8, 24):
            window.set(SIDE, rows)
            output = run(q, k, v).float()
            expected = reference(q, k, v, window, tile)
            assert (output - expected).norm() / expected.norm() < tolerance
    assert graphs.frame_count == int(compiled)
