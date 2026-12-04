"""Import an optional package in a test, and skip when the package is not available."""

import importlib

import pytest


def import_optional(name, reason=None):
    """Return the module ``name``. Skip when it is not installed, or when it cannot load without a GPU.

    ``pytest.importorskip`` catches only ImportError. An AITER install raises
    RuntimeError on import when it finds no GPU, and packages that import AITER,
    such as yunchang, then raise the same error. With a GPU, this error is a
    defect, so the helper raises it again.

    The helper also works at module level, before a module imports more names.
    """
    try:
        return importlib.import_module(name)
    except ImportError as error:
        pytest.skip(f"{reason or f'{name} is not installed'}: {error}", allow_module_level=True)
    except RuntimeError as error:
        import torch

        if torch.cuda.is_available():
            raise
        pytest.skip(f"{reason or f'{name} cannot load without a GPU'}: {error}", allow_module_level=True)
