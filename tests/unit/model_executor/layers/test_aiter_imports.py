"""AITER modules load on first use, and a failed import keeps its error."""

import pytest

from xfuser.model_executor.layers import aiter_imports

MISSING = "aiter.ops.module_that_does_not_load"


@pytest.fixture
def failing_import(monkeypatch):
    monkeypatch.setattr(aiter_imports, "_import_errors", {})
    attempts = []

    def import_module(name):
        attempts.append(name)
        raise RuntimeError("no GPU")

    monkeypatch.setattr(aiter_imports.importlib, "import_module", import_module)
    return attempts


def test_a_failed_import_is_tried_once_and_keeps_its_error(failing_import):
    assert aiter_imports.load_aiter(MISSING) is None
    assert aiter_imports.load_aiter(MISSING) is None

    assert failing_import == [MISSING]
    assert str(aiter_imports.aiter_import_error(MISSING)) == "no GPU"


def test_require_aiter_raises_an_import_error_caused_by_the_failure(failing_import):
    with pytest.raises(ImportError, match=MISSING) as raised:
        aiter_imports.require_aiter(MISSING)

    assert isinstance(raised.value.__cause__, RuntimeError)
