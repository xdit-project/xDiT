"""An MHA v4 backend whose kernel the installed AITER lacks refuses the call, naming the old AITER.

The spec admits a device by architecture, but a given AITER need not ship every kernel for it:
gfx942 BF16 and BF16/FP8 came after AITER v0.1.30 (ROCm/aiter#7394). Without the check, a dense
launch raised "no MHA v4 kernel" and a sparge call a KeyError.
"""

import pytest
import torch

from xfuser.core.attention import registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import SPECS, missing_kernel
from xfuser.core.attention.spec import AttnCall


@pytest.mark.parametrize("backend", [spec.type for spec in SPECS], ids=lambda backend: backend.name)
def test_a_backend_without_its_kernel_raises_that_aiter_is_too_old(backend):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    spec = registry.get(backend)
    reason = spec.unavailable()
    if reason is not None:
        pytest.skip(f"{backend.name}: {reason}")
    if missing_kernel(backend) is None:
        pytest.skip(f"{backend.name}: the installed AITER has this kernel")
    spec.resolved()  # as backend selection does
    query = torch.randn(1, 2, 256, 128, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match=rf"{backend.name}: .* too old"):
        spec.run(query, query, query, AttnCall())
