"""Import optional modules, AITER among them, on first use.

The AITER import initializes the GPU runtime and can build a JIT module, so
modules do not import AITER when they load (#1043). They call these functions
when they first need AITER.

This is the one import cache of the code base: the attention requirements
(xfuser.core.attention.requirements) also use it. Thus a module that does not
load gets one import attempt, and each caller gets the same reason for it.

Dynamo does not keep the result of these functions: it traces their bodies,
including the import. Call them only from eager code or from a custom-op body.
In code that Dynamo traces, use a value that eager code got before.
"""

import importlib
import sys
from types import ModuleType
from typing import Optional

# The errors of the imports that failed. sys.modules keeps the modules that
# loaded. Thus a test can put a fake module into sys.modules, and the fake
# does not stay after the test removes it.
_import_errors: dict[str, Exception] = {}


def load_module(name: str) -> Optional[ModuleType]:
    """Return the module ``name``, or None if it does not load.

    Each error is absence: a vendor module can raise an error that is not
    ImportError, for example AITER without a visible GPU raises RuntimeError.
    Try a failed import only once. import_failure_reason() explains it.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    if name in _import_errors:
        return None
    try:
        return importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - absence is the answer
        _import_errors[name] = exc
        return None


def import_error(name: str) -> Optional[Exception]:
    """Return the error of the failed import of ``name``, or None."""
    return _import_errors.get(name)


def import_failure_reason(name: str) -> Optional[str]:
    """Return why ``name`` did not load, or None if it did not fail.

    "Not installed" and "installed, but it does not load" are different
    problems, so the reason tells which one it is.
    """
    error = import_error(name)
    if error is None:
        return None
    if isinstance(error, ModuleNotFoundError):
        if error.name and error.name.split(".")[0] != name.split(".")[0]:
            # The module is present, but a module that it imports is not.
            return f"{name} needs {error.name}, which is not installed"
        return f"{name} is not installed"
    return f"{name} failed to import: {type(error).__name__}: {error}"


def load_aiter(name: str = "aiter") -> Optional[ModuleType]:
    """Return the AITER module ``name``, or None if it does not load."""
    return load_module(name)


def aiter_import_error(name: str = "aiter") -> Optional[Exception]:
    """Return the error of the failed import of ``name``, or None."""
    return import_error(name)


def require_aiter(name: str = "aiter") -> ModuleType:
    """Return the AITER module ``name``. Raise ImportError if it does not load."""
    module = load_module(name)
    if module is None:
        raise ImportError(import_failure_reason(name)) from import_error(name)
    return module
