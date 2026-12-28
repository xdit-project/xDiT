"""Where --gemm_quantization fp8 runs AITER's per-token FP8 GEMM."""

import sys
from types import SimpleNamespace

import pytest

from xfuser.core.attention import requirements
from xfuser.core.utils import runner_utils

_APIS = {name: object() for name in runner_utils._AITER_FP8_PER_TOKEN_APIS}


@pytest.mark.parametrize(
    ("hip", "has_aiter", "arch", "apis", "reason"),
    [
        (True, True, "gfx950:sramecc+:xnack-", _APIS, None),
        (True, True, "gfx942:sramecc+:xnack-", _APIS, "not gfx942"),
        (True, True, "gfx1201", _APIS, "not gfx1201"),
        (True, True, "gfx950:sramecc+:xnack-", {k: v for k, v in _APIS.items() if k != "hipb_mm"}, "lacks hipb_mm"),
        (True, False, "gfx950:sramecc+:xnack-", _APIS, "not available"),
        (False, False, "", {}, "requires ROCm"),
    ],
)
def test_per_token_fp8_is_selected_on_gfx950_with_its_aiter_apis(monkeypatch, hip, has_aiter, arch, apis, reason):
    monkeypatch.setattr(runner_utils, "_is_hip", lambda: hip)
    monkeypatch.setattr(runner_utils.PACKAGES_CHECKER, "packages_info", {"has_aiter": has_aiter})
    monkeypatch.setattr(requirements, "device_arch", lambda: arch)
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(**apis))

    found = runner_utils.aiter_fp8_per_token_reason()

    if reason is None:
        assert found is None
    else:
        assert reason in found
