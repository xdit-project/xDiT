"""The Ulysses all-to-all configuration.

Do not import torch or the runtime at module level. The argument parser
imports this module and must load without them, for example to show
``--help``. tests/integration/cpu/test_startup_imports.py checks this.
"""

from __future__ import annotations

from dataclasses import dataclass

# default: the process group's all-to-all (NCCL / RCCL); sdma: the copy engines; packed: the
# SDMA path's layout and head groups over the default all-to-all (internal: tests and
# diagnostics, to tell the transport's share of a gain from the layout's).
ULYSSES_A2A_MODES = ("default", "sdma", "packed")
# rocr: xDiT's own SDMA library (sdma/transport.py), the default; mori: MoRI's SdmaAll2allvOp
# (sdma/mori_transport.py), opt-in, its copies always issued by a kernel.
ULYSSES_SDMA_TRANSPORTS = ("rocr", "mori")


@dataclass(frozen=True)
class UlyssesA2AConfig:
    """The Ulysses all-to-all (--ulysses_a2a) and its SDMA options (--ulysses_sdma_*), read by
    xfuser/model_executor/layers/usp_sdma.py from the runtime config."""

    mode: str = "default"
    head_groups: int = 2
    group_streams: bool = False
    overlap_qkv: bool = False
    kernel_issue: bool = False
    transport: str = "rocr"

    def __post_init__(self) -> None:
        if self.mode not in ULYSSES_A2A_MODES:
            raise ValueError(f"Ulysses all-to-all mode must be one of {ULYSSES_A2A_MODES}; got {self.mode!r}")
        if self.head_groups < 1:
            raise ValueError(f"head_groups must be at least 1; got {self.head_groups}")
        if self.transport not in ULYSSES_SDMA_TRANSPORTS:
            raise ValueError(f"SDMA transport must be one of {ULYSSES_SDMA_TRANSPORTS}; got {self.transport!r}")
