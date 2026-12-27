"""The MAGI-2 runtime options, filled once by the xDiT runner (runner_models/magi2.py) from xDiT's own
configuration, and read by the model and the ROCm stand-ins. No environment variables: every choice comes from
an xDiT CLI / config flag.

    xDiT flag                                        MAGI-2 option
    --attention_backend AITER | AITER_BF16           attention kernel (AITER = MHA v3, AITER_BF16 = MHA v4;
                                                     default AITER_BF16)
    --height / --width above the preview size        the 1080p-class refiner stage, to that size
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch

ATTENTION_BACKENDS = {
    "AITER": "v3",
    "AITER_BF16": "v4",
}


def rocm() -> bool:
    return torch.version.hip is not None and torch.cuda.is_available()


@dataclass(frozen=True)
class Magi2Options:
    # attention (--attention_backend)
    attn_backend: str = "v4"
    # refiner (--height / --width above the preview size)
    refiner_size: Optional[Tuple[int, int]] = None  # (width, height)
    # expert-parallel size for the multi-head MoE (picked from the world size, see runner)
    ep_size: int = 1


_OPTIONS = Magi2Options()


def get() -> Magi2Options:
    return _OPTIONS


def set_options(options: Magi2Options) -> None:
    global _OPTIONS
    _OPTIONS = options


def update(**changes) -> None:
    set_options(replace(_OPTIONS, **changes))
