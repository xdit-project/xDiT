"""Prompts of different lengths in one batch: each dense backend's kernel leaves out every row's padding.

The parity tests of the model wrappers use heads of 16 and few tokens, which MHA v4 hands to its
fallback, so its kernels are reached here only.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.model_executor.layers import usp
from xfuser.model_executor.layers.attention_mask import MaskMetaCache

KEYS = 256
BACKENDS = [
    AttentionBackendType.FLASH,
    AttentionBackendType.FLASH_3,
    AttentionBackendType.FLASH_4,
    AttentionBackendType.SDPA_FLASH,
    AttentionBackendType.AITER,
    AttentionBackendType.AITER_BF16,
    AttentionBackendType.AITER_BF16FP8,
    AttentionBackendType.AITER_FP8,
    AttentionBackendType.AITER_MXFP6,
    AttentionBackendType.AITER_MXFP8,
    AttentionBackendType.AITER_FLYDSL,
    AttentionBackendType.NPU,
]


@pytest.fixture(params=BACKENDS, ids=lambda backend: backend.name)
def backend(request, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    spec = registry.get(request.param)
    reason = spec.unavailable()
    if reason is not None:
        pytest.skip(f"{request.param.name}: {reason}")
    spec.resolved()  # as backend selection does
    state = SimpleNamespace(fp8_comms=None, attention_backend=request.param)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: state)
    monkeypatch.setattr(usp, "get_ring_parallel_world_size", lambda: 1)
    return request.param


@pytest.mark.parametrize(
    "lengths, start",
    [
        pytest.param((200, 130), 0, id="leading"),
        # Z-Image's caption refiner, with a prompt of 96 tokens and an empty negative one.
        pytest.param((96, 32), 0, id="short-row"),
        # Qwen-Image's order: a prompt, its padding, then the image, which every row keeps.
        pytest.param((80, 20), 100, id="padding-before-the-image"),
    ],
)
def test_a_batch_with_padded_rows_matches_masked_sdpa(backend, lengths, start):
    positions = torch.arange(KEYS, device="cuda")
    mask = positions < torch.tensor(lengths, device="cuda")[:, None]
    if start:
        mask = mask | (positions >= start)
    generator = torch.Generator(device="cuda").manual_seed(0)
    query, key, value = (
        torch.randn(2, 8, KEYS, 128, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)
    )
    # A masked key that takes part changes the output far more than any backend's precision does.
    padding = ~mask[:, None, :, None]
    key, value = (torch.where(padding, 4 * x, x) for x in (key, value))

    kwargs = usp.key_padding_attention_kwargs(None, usp.key_padding_mask(MaskMetaCache(), mask, torch.Tensor.bool))
    output = usp.attention(query, key, value, backend=backend, attention_kwargs=kwargs)

    exact = (x.float() for x in (query, key, value))
    expected = F.scaled_dot_product_attention(*exact, attn_mask=mask[:, None, None, :])
    tolerance = 0.15 if registry.get(backend).low_precision else 0.05
    for row in range(2):
        assert (output[row].float() - expected[row]).norm() < tolerance * expected[row].norm(), row
