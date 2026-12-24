"""The SDMA Ulysses output unpack kernel on the device: a head group's out inbox into its heads of the output."""

import pytest
import torch

pytestmark = pytest.mark.rocm

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("requires a ROCm device", allow_module_level=True)

from xfuser.core.distributed.sdma import unpack  # noqa: E402


# (ranks, batch, rows, heads in the group, heads per rank, offset, head dim): Wan's groups, a batch of
# two, rows that are no multiple of the kernel's row block, and a group wider than one column block.
@pytest.mark.parametrize(
    "shape",
    [(8, 1, 9440, 3, 5, 0, 128), (8, 1, 9440, 2, 5, 3, 128), (2, 2, 77, 3, 6, 2, 64), (4, 1, 33, 12, 12, 0, 128)],
)
def test_place_heads_writes_what_the_permuted_copy_writes(shape):
    P, b, s, h, H, offset, d = shape
    src = torch.randn(P, b, s, h, d, device="cuda").to(torch.bfloat16)
    want = torch.randn(b, s, P, H, d, device="cuda").to(torch.bfloat16)
    got = want.clone()
    want[:, :, :, offset : offset + h].copy_(src.permute(1, 2, 0, 3, 4))
    unpack.place_heads(got, src, offset)
    assert torch.equal(got, want)
