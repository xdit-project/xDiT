"""Import AITER modules on first use.

The AITER import initializes the GPU runtime and can build a JIT module, so the
layers do not import AITER when they load (#1043). They call these functions
when they first need AITER.

Dynamo does not keep the result of these functions: it traces their bodies,
including the import. Call them only from eager code or from a custom-op body.
In code that Dynamo traces, use a value that eager code got before.
"""

import importlib
import sys
from types import ModuleType
from typing import Optional

# The errors of the imports that failed. sys.modules keeps the modules that loaded.
_import_errors: dict[str, Exception] = {}


def load_aiter(name: str = "aiter") -> Optional[ModuleType]:
    """Return the AITER module ``name``, or None if it does not load.

    Try a failed import only once. aiter_import_error() gives its error.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    if name in _import_errors:
        return None
    try:
        return importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - without a visible GPU, aiter raises RuntimeError on import
        _import_errors[name] = exc
        return None


def aiter_import_error(name: str = "aiter") -> Optional[Exception]:
    """Return the error of the failed import of ``name``, or None."""
    return _import_errors.get(name)


def require_aiter(name: str = "aiter") -> ModuleType:
    """Return the AITER module ``name``. Raise ImportError if it does not load."""
    module = load_aiter(name)
    if module is None:
        raise ImportError(f"cannot import {name}") from aiter_import_error(name)
    return module
