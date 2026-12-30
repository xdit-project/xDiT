"""The Ulysses all-to-all configuration.

Do not import torch or the runtime at module level. The argument parser
imports this module and must load without them, for example to show
``--help``. tests/integration/cpu/test_startup_imports.py checks this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

# default: the process group's all-to-all (NCCL / RCCL); sdma: the copy engines; flydsl: AITER's
# FlyDSL attention all-to-all; packed: the SDMA path's layout and head groups over the default
# all-to-all (internal: tests and diagnostics, to tell the transport's share of a gain from the layout's).
ULYSSES_A2A_MODES = ("default", "sdma", "flydsl", "packed")
# Who issues the SDMA sends (--ulysses_sdma_kernel_issue): auto, a kernel where every rank can
# (usp_sdma.resolve_kernel_issue), else the host; on, a kernel; off, the host.
KERNEL_ISSUE_SETTINGS = ("auto", "on", "off")


def kernel_issue_setting(value: Union[str, bool]) -> str:
    """`value` as one of KERNEL_ISSUE_SETTINGS. A bool, the option's type before auto, keeps its
    meaning: True is on, False off."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if value not in KERNEL_ISSUE_SETTINGS:
        raise ValueError(f"--ulysses_sdma_kernel_issue must be one of {KERNEL_ISSUE_SETTINGS}; got {value!r}")
    return value


@dataclass(frozen=True)
class UlyssesA2AConfig:
    """The Ulysses all-to-all (--ulysses_a2a) and its SDMA options (--ulysses_sdma_*), read by
    xfuser/model_executor/layers/usp_sdma.py and xfuser/core/distributed/flydsl_ulysses.py
    from the runtime config. `kernel_issue` is one of KERNEL_ISSUE_SETTINGS (a bool is taken as
    on or off)."""

    mode: str = "default"
    head_groups: Optional[int] = None
    overlap_qkv: bool = False
    kernel_issue: str = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ULYSSES_A2A_MODES:
            raise ValueError(f"Ulysses all-to-all mode must be one of {ULYSSES_A2A_MODES}; got {self.mode!r}")
        if self.head_groups is not None and self.head_groups < 1:
            raise ValueError(f"head_groups must be at least 1; got {self.head_groups}")
        object.__setattr__(self, "kernel_issue", kernel_issue_setting(self.kernel_issue))
