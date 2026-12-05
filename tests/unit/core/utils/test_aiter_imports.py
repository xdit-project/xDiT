"""Optional modules load on first use, and a failed import keeps its error."""

import pytest

from xfuser.core.attention.requirements import SYMBOL
from xfuser.core.utils import aiter_imports

MISSING = "aiter.ops.module_that_does_not_load"


@pytest.fixture
def failing_import(monkeypatch):
    monkeypatch.setattr(aiter_imports, "_import_errors", {})
    attempts = []
    errors = {MISSING: RuntimeError("no GPU")}

    def import_module(name):
        attempts.append(name)
        raise errors.get(name) or ModuleNotFoundError("No module named 'dependency'", name="dependency")

    monkeypatch.setattr(aiter_imports.importlib, "import_module", import_module)
    return attempts


def test_a_failed_import_is_tried_once_and_keeps_its_error(failing_import):
    assert aiter_imports.load_aiter(MISSING) is None
    assert aiter_imports.load_aiter(MISSING) is None

    assert failing_import == [MISSING]
    assert str(aiter_imports.aiter_import_error(MISSING)) == "no GPU"


def test_require_aiter_raises_an_import_error_caused_by_the_failure(failing_import):
    with pytest.raises(ImportError, match=f"{MISSING} failed to import: RuntimeError: no GPU") as raised:
        aiter_imports.require_aiter(MISSING)

    assert isinstance(raised.value.__cause__, RuntimeError)


def test_the_reason_names_a_missing_dependency_of_an_installed_module(failing_import):
    assert aiter_imports.load_module("vendor_kernels") is None

    assert (
        aiter_imports.import_failure_reason("vendor_kernels")
        == "vendor_kernels needs dependency, which is not installed"
    )


def test_a_requirement_shares_the_import_and_its_reason(failing_import):
    assert aiter_imports.load_aiter(MISSING) is None

    reason = SYMBOL(f"{MISSING}:kernel").unmet()

    assert reason == f"{MISSING}.kernel is unavailable -- {MISSING} failed to import: RuntimeError: no GPU"
    assert failing_import == [MISSING]
