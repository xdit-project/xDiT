"""NVTE_FP8 makes FAv3 importable for TE before it imports TE.

Some TE versions import ``flash_attn_3.flash_attn_interface``, but many FAv3
wheels supply only ``flash_attn_interface``. The requirement probe is the first
import of TE, thus it must make the name importable first, with no change to
an installed ``flash_attn_3`` package.
"""

import importlib
import sys
import types
from unittest import mock

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.spec import AttentionBackendType

FA3_ALIAS = "flash_attn_3.flash_attn_interface"


def _probe_nvte(platform, has_fa3_package):
    """Probe NVTE_FP8 with an FAv3 wheel. Return the FAv3 module that each TE probe sees."""
    fa3_wheel = types.ModuleType("flash_attn_interface")
    seen = {}
    real_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name.split(".")[0] == "flash_attn_3" and not has_fa3_package:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    def probe(target):
        seen[target] = sys.modules.get(FA3_ALIAS)
        return object(), None

    with (
        mock.patch.dict(sys.modules, {"flash_attn_interface": fa3_wheel}),
        mock.patch.object(importlib, "import_module", import_module),
        mock.patch.object(requirements, "_platform", return_value=platform),
        mock.patch.object(requirements, "_resolve_with_reason", side_effect=probe),
    ):
        sys.modules.pop("flash_attn_3", None)
        sys.modules.pop(FA3_ALIAS, None)
        reason = registry.get(AttentionBackendType.NVTE_FP8).requires.unmet()
        alias = sys.modules.get(FA3_ALIAS)
    return reason, fa3_wheel, seen, alias


def test_without_the_fa3_package_te_is_probed_after_the_wheel_gets_its_name():
    reason, fa3_wheel, seen, _ = _probe_nvte("cuda", has_fa3_package=False)

    assert reason is None
    assert seen and all(module is fa3_wheel for module in seen.values())


def test_an_installed_fa3_package_is_kept(tmp_path, monkeypatch):
    package = tmp_path / "flash_attn_3"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "flash_attn_interface.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    reason, fa3_wheel, seen, _ = _probe_nvte("cuda", has_fa3_package=True)

    assert reason is None
    assert seen
    for module in seen.values():
        assert module is not fa3_wheel
        assert module.__file__ == str(package / "flash_attn_interface.py")


def test_off_cuda_fa3_is_not_touched():
    reason, _, seen, alias = _probe_nvte("rocm", has_fa3_package=False)

    assert reason is not None and "cuda" in reason
    assert seen == {} and alias is None
