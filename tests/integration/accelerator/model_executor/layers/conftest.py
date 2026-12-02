import pytest
import torch


@pytest.fixture
def require_flydsl(request):
    """Skip the test if the FlyDSL kernels of its module cannot run.

    The test module sets ``fused`` to the FlyDSL kernel module that it tests.
    The check occurs when the test runs, because has_flydsl() imports AITER,
    which must not occur during collection.
    """
    if not torch.cuda.is_available() or not request.module.fused.has_flydsl():
        pytest.skip("requires FlyDSL on a ROCm device")
