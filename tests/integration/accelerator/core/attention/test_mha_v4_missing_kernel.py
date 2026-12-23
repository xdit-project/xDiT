"""An MHA v4 backend whose kernel the installed AITER lacks is unavailable, so startup refuses it.

The spec admits a device by architecture, but a given AITER need not ship every kernel for it:
gfx942 BF16 and BF16/FP8 came after AITER v0.1.30 (ROCm/aiter#7394). Without the check, such a
backend passed the startup check, and only the first attention call, after the model had loaded,
raised "no MHA v4 kernel" (dense) or a KeyError (sparge).
"""

import pytest
import torch

from xfuser.core.attention import registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import SPECS


@pytest.mark.parametrize("backend", [spec.type for spec in SPECS], ids=lambda backend: backend.name)
def test_a_backend_without_its_kernel_is_unavailable(backend):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    kernel = pytest.importorskip("xfuser.core.attention.backends.aiter_mha_v4.kernel", reason="MHA v4 needs aiter")
    if backend.name not in kernel.MISSING_KERNEL:
        pytest.skip(f"{backend.name}: the installed AITER has this kernel")

    assert registry.available(backend) is not None
