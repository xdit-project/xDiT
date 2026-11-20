"""AITER MHA v4 Sol-Attn: one kernel, one routing algorithm, a table of recipes.

Sol-Attn (arXiv 2607.24027) computes the KV blocks its routing selects exactly
and recovers the rest from pooled K/V under the same softmax, so a skipped
block costs its higher-order terms rather than all of its mass. Every recipe
shares the routing, the pooled correction and the per-head cost; they differ
only in how Q/K/V are quantized, which is all a row of the table says.

Not to be confused with SOL_ATTN, the NVIDIA kernel from the sol_attn package.
"""

from dataclasses import dataclass
from typing import Optional

from xfuser.core.attention.constraints import (
    BF16,
    HEAD_DIM,
    NO_DROPOUT,
    NON_CAUSAL,
    TRAILING_PAD_KEYS,
)
from xfuser.core.attention.requirements import ARCH, NEVER, SYMBOL, Requirement
from xfuser.core.attention.spec import AttentionBackendType, Impl, Sparsity, Spec

GFX950 = ARCH("gfx950")
GFX950_OR_GFX942 = ARCH("gfx950", "gfx942")


@dataclass(frozen=True)
class SolRecipe:
    name: str  # AITER_<name>_SOL
    recipe: str  # the row's id in xfuser.core.attention.sparsity.sol
    archs: Requirement
    low_precision: bool
    head_dims: tuple  # as SOL_ATTN_HEAD_DIMS has them for `recipe`


HD128 = (128,)
HD128_256 = (128, 256)

# fmt: off
# Q/K format then V format, as the dense MHA v4 table names them: F8F6 is FP8
# Q/K with MXFP6 V, MXFP6 is MXFP6 Q/K with FP8 V, F6F6 MXFP6 throughout. The
# MX-V rows are gfx950's FP6-P kernels. gfx942 has no MX formats, so it serves the BF16 and FP8
# rows only.
RECIPES = [
    #          name       recipe     on                low precision  head dims
    SolRecipe("BF16",    "bf16",    GFX950_OR_GFX942, False,         HD128_256),
    SolRecipe("BF16FP8", "bf16fp8", GFX950_OR_GFX942, False,         HD128),
    SolRecipe("I8FP8",   "i8fp8",   GFX950_OR_GFX942, True,          HD128),
    SolRecipe("FP8",     "fp8",     GFX950_OR_GFX942, True,          HD128),
    SolRecipe("MXFP8",   "mxfp8",   GFX950,           True,          HD128_256),
    SolRecipe("F8F6",    "f8f6",    GFX950,           True,          HD128),
    SolRecipe("MXFP6",   "mxfp6",   GFX950,           True,          HD128),
    SolRecipe("F6F6",    "f6f6",    GFX950,           True,          HD128_256),
    SolRecipe("F6F4",    "f6f4",    GFX950,           True,          HD128),
    SolRecipe("MXFP4",   "mxfp4",   GFX950,           True,          HD128_256),
]
# fmt: on


@dataclass(frozen=True)
class _SolRow(Requirement):
    """The device has this recipe's mode-2 row. Whether it also has one at a
    --sparseattn_block_size the run asks for is checked by ``validates``."""

    recipe: str

    def unmet(self) -> Optional[str]:
        from xfuser.core.attention.sparsity.sol import SolAttnUnsupported, check_sol_attn_recipe

        try:
            check_sol_attn_recipe(self.recipe)
        except SolAttnUnsupported as error:
            return str(error)
        return None


# Sol-Attn has no mask, so a packed call's pad is dropped from K/V by length
# rather than attended, and the pooled blocks would straddle any other boundary.
CALLS = NO_DROPOUT & NON_CAUSAL & BF16 & TRAILING_PAD_KEYS


def _spec(row: SolRecipe) -> Spec:
    return Spec(
        AttentionBackendType[f"AITER_{row.name}_SOL"],
        impl=Impl("kernel:sol", {"recipe": row.recipe}),
        # The kernel's LSE is exact, but routing is not shard invariant: the
        # threshold is taken over the blocks one rank holds.
        ring=NEVER,
        sparsity=Sparsity.SOL,
        head_balanced=True,
        low_precision=row.low_precision,
        accepts=CALLS & HEAD_DIM(*row.head_dims),
        requires=(
            SYMBOL("aiter.ops.mha_v4:mha_v4_sol")
            & SYMBOL("aiter.ops.triton.attention.utils:sol_prepare")
            & row.archs
            & _SolRow(row.recipe)
        ),
        validates=Impl("kernel:check_run_config", {"recipe": row.recipe}),
        options=("solattn_beta", "solattn_beta_schedule", "solattn_tilt_rank", "sparseattn_block_size"),
        configures=Impl("kernel:configure_run"),
    )


SPECS = [_spec(row) for row in RECIPES]
