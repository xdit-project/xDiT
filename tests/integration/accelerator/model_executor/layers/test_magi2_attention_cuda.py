"""Check the MAGI-2 CUDA attention paths against a dense softmax with learned sinks."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.nvidia
@pytest.mark.parametrize("backend", ["SDPA_FLASH", "CUDNN"])
def test_attention_keeps_cfg_samples_and_alignment_padding_separate(monkeypatch, backend):
    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.layers.magi2_attention import packed_attention_with_sinks

    from xfuser.model_executor.layers.magi2_cudnn import segmented_cudnn_r1

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("MAGI-2 CUDA attention requires a device with BF16 support")
    if backend == "CUDNN" and (not torch.backends.cudnn.enabled or not torch.backends.cudnn.is_available()):
        pytest.skip("CUDNN attention requires an enabled cuDNN runtime")
    if backend == "SDPA_FLASH" and not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("The CUDA varlen FlashAttention kernel requires an Ampere or newer build and device")
    sp = SimpleNamespace(ulysses_world_size=1, ulysses_rank=0, ring_world_size=1, ring_rank=0)
    monkeypatch.setattr(parallel_state, "_SP", sp)
    generator = torch.Generator(device="cuda").manual_seed(49)
    shape = (1, 6, 48, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    offsets = torch.tensor([0, 13, 44, 48], device="cuda", dtype=torch.int32)
    sinks = torch.randn(2, 6, device="cuda", generator=generator) + 2

    if backend == "CUDNN":
        actual = segmented_cudnn_r1(*(t.transpose(1, 2) for t in (q, k, v)), offsets, sinks)
        actual = actual.transpose(0, 1).unsqueeze(0)
    else:
        actual = packed_attention_with_sinks(q, k, v, offsets, sinks)
    scores = q.float() @ k.float().transpose(-2, -1) * (128**-0.5)
    sample = torch.bucketize(torch.arange(48, device="cuda"), offsets[1:], right=True)
    scores.masked_fill_(sample[:, None] != sample[None, :], -torch.inf)
    extra = sinks.T[None, :, None, :].expand(1, 6, 48, -1)
    probs = torch.cat([scores, extra], dim=-1).softmax(-1)[..., :48]
    expected = probs @ v.float()
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.012)
