"""Exact MAGI attention, independent of Hopper-only FlashAttention-3 imports."""

from xfuser.core.attention.backends.magi2.api import (
    preview_attention,
    preview_math_reference,
    preview_reference,
    refiner_attention,
    refiner_reference,
)
from xfuser.core.attention.backends.magi2.plan import AttentionPlan, full_union_plan, varlen_plan

__all__ = [
    "AttentionPlan",
    "full_union_plan",
    "preview_attention",
    "preview_math_reference",
    "preview_reference",
    "refiner_attention",
    "refiner_reference",
    "varlen_plan",
]
