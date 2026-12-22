"""Once a compiled block has seen a short and a long prompt, new prompt lengths compile nothing.

Models build an ``AttentionMaskWithMeta`` for a text key-padding mask once per prompt, outside
their compiled blocks (``make_attn_mask_with_meta`` and ``MaskMetaCache``, as the LTX-2 wrapper
does), and pass its varlen packing into every attention call inside them. Its ``max_seqlen_k`` is a Python int. Anything in the compiled path that
converts it to a concrete int (formatting it into a message, ``int()``) pins the exact value,
so every new prompt length compiles another graph until Dynamo's recompile limit sends the block
back to eager. AITER_BF16 exercises that (it refuses calls of 64 keys or fewer); SDPA, which reads
no key length, guards that the path stays recompile-free.
"""

import pytest
import torch

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.model_executor.layers.attention_mask import make_attn_mask_with_meta
from xfuser.model_executor.layers.usp import attention

HEADS, HEAD_DIM, QUERY_LEN, KEY_LEN = 4, 128, 96, 256
# The first length compiles static graphs, the second makes the lengths dynamic, and the third
# covers the other side of a backend's key-count threshold (MHA v4 hands calls of 64 keys or
# fewer to its fallback): a short, a long and a short prompt.
WARMUP_LENGTHS = (7, 180, 20)
# New lengths on both sides of the threshold, none repeated.
NEW_LENGTHS = (230, 41, 99, 3, 150, 64, 65)


@pytest.fixture
def backend(request):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    spec = registry.get(request.param)
    reason = spec.unavailable()
    if reason is not None:
        pytest.skip(f"{request.param.name}: {reason}")
    spec.resolved()  # as backend selection does, before any compile
    return request.param


def _mask(batch, valid_lengths):
    mask = torch.zeros(batch, KEY_LEN, dtype=torch.bool, device="cuda")
    for row, valid in enumerate(valid_lengths):
        mask[row, :valid] = True
    return make_attn_mask_with_meta(mask)


def _block(backend):
    def block(query, key, value, meta):
        kwargs = {
            "attn_mask": meta.attn_mask,
            "indices_k": meta.indices_k,
            "cu_seqlens_k": meta.cu_seqlens_k,
            "max_seqlen_k": meta.max_seqlen_k,
        }
        return attention(query, key, value, backend=backend, attention_kwargs=kwargs)

    return block


def _reference(query, key, value, meta):
    return torch.nn.functional.scaled_dot_product_attention(
        query.float(), key.float(), value.float(), attn_mask=meta.attn_mask
    )


@pytest.mark.parametrize(
    "backend",
    [
        # AITER exists only on ROCm; SDPA runs on any accelerator.
        pytest.param(AttentionBackendType.AITER_BF16, marks=pytest.mark.rocm, id="aiter_bf16"),
        pytest.param(AttentionBackendType.SDPA, id="sdpa"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("batch", [1, 2])
def test_new_prompt_lengths_compile_nothing(backend, batch):
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(_block(backend), backend=counter)
    generator = torch.Generator(device="cuda").manual_seed(0)
    query = torch.randn(batch, HEADS, QUERY_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
    key, value = (
        torch.randn(batch, HEADS, KEY_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(2)
    )
    lengths = WARMUP_LENGTHS + NEW_LENGTHS

    def run(index):
        # A batch of two holds prompts of different lengths, as a batched run does. The second is
        # shorter, so the longest row (the length a backend is judged by) is the first: the batch
        # crosses the threshold with it.
        valid = (lengths[index],) if batch == 1 else (lengths[index], max(1, lengths[index] // 2))
        meta = _mask(batch, valid)
        with torch.no_grad():
            output = compiled(query, key, value, meta)
        expected = _reference(query, key, value, meta)
        error = ((output.float() - expected).norm() / expected.norm()).item()
        assert error < 1e-2, f"valid keys {valid}: rel L2 {error:.3g}"

    for index in range(len(WARMUP_LENGTHS)):
        run(index)
    warmed = counter.frame_count
    for index in range(len(WARMUP_LENGTHS), len(lengths)):
        run(index)

    assert counter.frame_count == warmed, (
        f"{counter.frame_count - warmed} more graphs for {len(NEW_LENGTHS)} new prompt lengths; "
        "a mask length is pinned in the graph"
    )
