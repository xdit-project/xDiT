"""xFuserLongContextAttention tells how to install yunchang when it is missing."""

import importlib
import sys

import pytest
import torch

_PACKAGE = "xfuser.core.long_ctx_attention"


def test_import_without_yunchang_names_the_extra(monkeypatch):
    # On an accelerator or NPU host, the module imports yunchang when it loads.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "yunchang", None)
    # Import new copies of the package. monkeypatch puts the loaded modules back.
    for name in [name for name in sys.modules if name == _PACKAGE or name.startswith(_PACKAGE + ".")]:
        monkeypatch.delitem(sys.modules, name)

    with pytest.raises(ImportError, match=r"pip install 'xfuser\[yunchang\]'"):
        importlib.import_module(f"{_PACKAGE}.hybrid.attn_layer")
