"""The SDMA Ulysses output unpack quantized for a per-token FP8 linear, on the device: AITER's codes and
scales for the rows the unpack assembles, bit for bit."""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.rocm

if importlib.util.find_spec("aiter") is None or not torch.cuda.is_available():
    pytest.skip("requires AITER on a ROCm device", allow_module_level=True)
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
    pytest.skip("the kernel writes gfx950's FP8 format", allow_module_level=True)

from xfuser.core.distributed.sdma import unpack, unpack_fp8  # noqa: E402
from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows  # noqa: E402


def _rows(P, b, s, heads, d, generator):
    """bf16 [P][b][s][H][d] whose rows span magnitudes, with rows of zeros, of bf16 denormals, of a
    value at bf16's limit, and with NaN and infinity among finite values."""
    x = torch.randn(P, b, s, heads, d, generator=generator, device="cuda")
    x = x * torch.logspace(-3, 3, b * s, device="cuda").view(1, b, s, 1, 1)
    x = x.to(torch.bfloat16)
    rows = x.view(P, b * s, heads * d)
    rows[:, 0] = 0
    rows[:, 1] = torch.randn(P, heads * d, generator=generator, device="cuda") * 1e-39
    rows[:, 2, 5] = 3.3e38
    rows[:, 3, 7] = float("nan")
    rows[:, 4, 9] = float("-inf")
    return x


# (ranks, batch, rows, heads per group, head dim): FLUX.3's shape at 4 Ulysses ranks with 2 head groups
# (a vector of 16 elements); rows of 8- and 32-element vectors; one group, and three of unequal size.
@pytest.mark.parametrize(
    "shape",
    [
        (4, 1, 4116, (3, 3), 128),
        (2, 2, 77, (3, 2), 64),
        (8, 1, 33, (3, 3), 128),
        (4, 1, 100, (6,), 128),
        (2, 1, 50, (2, 2, 1), 128),
    ],
)
@pytest.mark.parametrize("one_buffer", [True, False], ids=["out-inboxes", "rccl"])
def test_quantize_writes_aiters_codes_and_scales_of_the_unpacked_rows(shape, one_buffer):
    P, b, s, sizes, d = shape
    heads = sum(sizes)
    generator = torch.Generator(device="cuda").manual_seed(0)
    full = _rows(P, b, s, heads, d, generator)
    groups, first = [], 0
    for h in sizes:
        groups.append(full[:, :, :, first : first + h].contiguous())
        first += h
    if one_buffer:
        # As the out inboxes lie in one buffer, group after group.
        buffer = torch.cat([g.reshape(-1) for g in groups])
        offsets = [0]
        for g in groups:
            offsets.append(offsets[-1] + g.numel())
        groups = [buffer[o : o + g.numel()].view(g.shape) for o, g in zip(offsets, groups)]
    assembled = torch.empty(b, s, P, heads, d, dtype=torch.bfloat16, device="cuda")
    first = 0
    for g, h in zip(groups, sizes):
        unpack.place_heads(assembled, g, first)
        first += h
    want_codes, want_scales = _quantize_rows()(assembled.view(b * s, -1), quant_dtype=torch.float8_e4m3fn)
    codes, scales = unpack_fp8.quantize(groups, torch.float8_e4m3fn)
    assert codes.dtype == want_codes.dtype and codes.shape == want_codes.shape
    assert scales.shape == want_scales.shape
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.int32), want_scales.view(torch.int32))
