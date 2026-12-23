"""Transformer Engine FP8 attention."""

import importlib
import sys
import types
from dataclasses import dataclass
from typing import Optional

from xfuser.core.attention.constraints import NO_VARLEN
from xfuser.core.attention.requirements import NEVER, PLATFORM, SYMBOL, Requirement
from xfuser.core.attention.spec import AttentionBackendType, Impl, Spec

_FA3_ALIAS = "flash_attn_3.flash_attn_interface"


def install_flash_attn_3_alias() -> None:
    """Make FAv3 importable as ``flash_attn_3.flash_attn_interface``.

    Some TE versions import FAv3 by this name, but many FAv3 wheels supply only
    ``flash_attn_interface``. Call this before TE is imported. When the
    ``flash_attn_3`` package is installed, keep it: an alias would hide it.
    """
    if _FA3_ALIAS in sys.modules:
        return
    try:
        importlib.import_module(_FA3_ALIAS)
        return
    except Exception:  # noqa: BLE001 - then try the alias
        pass
    try:
        import flash_attn_interface
    except Exception:  # noqa: BLE001 - without FAv3, TE runs without it
        return
    sys.modules.setdefault("flash_attn_3", types.ModuleType("flash_attn_3"))
    sys.modules[_FA3_ALIAS] = flash_attn_interface


@dataclass(frozen=True)
class WITH_FA3_ALIAS(Requirement):
    """``inner``, probed after the FAv3 alias is installed.

    The probe imports TE, and TE looks for FAv3 when it is imported.
    """

    inner: Requirement

    def unmet(self) -> Optional[str]:
        install_flash_attn_3_alias()
        return self.inner.unmet()


SPECS = [
    Spec(
        AttentionBackendType.NVTE_FP8,
        impl=Impl("kernel:nvte_fp8"),
        ring=NEVER,
        low_precision=True,
        accepts=NO_VARLEN,
        requires=PLATFORM("cuda")
        & WITH_FA3_ALIAS(
            SYMBOL("transformer_engine.pytorch:DotProductAttention") & SYMBOL("transformer_engine.common:recipe")
        ),
    ),
]
