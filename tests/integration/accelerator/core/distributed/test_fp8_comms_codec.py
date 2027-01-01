"""The FP8 communication codec on the device: the output quantization that runs inside an op."""

import pytest
import torch

pytestmark = pytest.mark.rocm

aiter = pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("requires a ROCm device", allow_module_level=True)

from xfuser.core.distributed import fp8_comms  # noqa: E402


@pytest.mark.parametrize("layout", ["bshd", "bhsd view", "gapped view"])
def test_eager_output_quantization_writes_what_the_torch_ops_write(layout):
    torch.manual_seed(0)
    scale = torch.tensor([0.02], device="cuda")
    limit = torch.finfo(aiter.dtypes.fp8).max * 0.02
    # About a third of the values lie beyond the format's range: they must saturate, not turn NaN.
    out = torch.randn(1, 256, 6, 128, device="cuda", dtype=torch.bfloat16) * limit
    out[0, 0, 0, :4] = torch.tensor([0.0, -0.0, 1e-9, -1e-9], dtype=torch.bfloat16)
    # The attention hands its [b, s, h, d] output over as a [b, h, s, d] view.
    out = {"bshd": out, "bhsd view": out.transpose(1, 2), "gapped view": out[..., ::2]}[layout]

    want = fp8_comms.quantize_output(out, scale)
    got = fp8_comms.quantize_output_eager(out, scale)

    assert got.dtype == want.dtype == aiter.dtypes.fp8
    assert got.shape == out.shape and got.stride() == want.stride()
    assert not torch.isnan(got.float()).any()
    assert torch.equal(got.float(), want.float())
