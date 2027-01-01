"""AITER MHA v4 Sol-Attn: one kernel, one routing algorithm, a table of recipes.

Sol-Attn (arXiv 2607.24027) computes the KV blocks its routing selects exactly
and recovers the rest from pooled K/V under the same softmax, so a skipped
block costs its higher-order terms rather than all of its mass. Every recipe
shares the routing, the pooled correction and the per-head cost; they differ
only in how Q/K/V are quantized, which is all a row of the table says.

Not to be confused with SOL_ATTN, the NVIDIA kernel from the sol_attn package.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from xfuser.core.attention.constraints import (
    BF16,
    CallConstraint,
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


# fmt: off
# Q/K format then V format, as the dense MHA v4 table names them: F8F6 is FP8
# Q/K with MXFP6 V, F6F8 is MXFP6 Q/K with FP8 V, MXFP6 and its alias F6F6 MXFP6 throughout. The
# MX-V rows are gfx950's FP6-P kernels. gfx942 has no MX formats, so it serves the BF16 and FP8
# rows only. The head dims each row serves are sol.SOL_ATTN_HEAD_DIMS's, as far as the installed
# aiter builds them.
RECIPES = [
    #          name       recipe     on                low precision
    SolRecipe("BF16",    "bf16",    GFX950_OR_GFX942, False),
    SolRecipe("BF16FP8", "bf16fp8", GFX950_OR_GFX942, False),
    SolRecipe("I8FP8",   "i8fp8",   GFX950_OR_GFX942, True),
    SolRecipe("FP8",     "fp8",     GFX950_OR_GFX942, True),
    SolRecipe("MXFP8",   "mxfp8",   GFX950,           True),
    SolRecipe("F8F6",    "f8f6",    GFX950,           True),
    SolRecipe("F6F8",    "f6f8",    GFX950,           True),
    SolRecipe("MXFP6",   "mxfp6",   GFX950,           True),
    SolRecipe("F6F6",    "mxfp6",   GFX950,           True),
    SolRecipe("F6F4",    "f6f4",    GFX950,           True),
    SolRecipe("MXFP4",   "mxfp4",   GFX950,           True),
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


# The head dims each recipe's rows are built at on this aiter and GPU, by recipe id. Filled by
# the kernel module on import, at backend selection.
SERVED_HEAD_DIMS: dict[str, Tuple[int, ...]] = {}


@dataclass(frozen=True)
class _SolHeadDims(CallConstraint):
    """HEAD_DIM over the head dims this aiter build has `recipe`'s rows at.

    The hd128 rows come with every Sol build, wider ones only with builds that ship them. The
    model gate reads head_dims() at selection, so a model whose head dim has no row here is
    refused before it loads rather than at its first attention call.

    Answering means reading aiter's manifest, which Dynamo cannot trace. The kernel module fills
    SERVED_HEAD_DIMS once when it is imported, at backend selection and outside any compiled
    region, so the per-call check is a dict read. Asked before that, as config validation does,
    the answer is computed directly.
    """

    recipe: str

    def _dims(self) -> Tuple[int, ...]:
        dims = SERVED_HEAD_DIMS.get(self.recipe)
        if dims is not None:
            return dims
        from xfuser.core.attention.sparsity.sol import sol_attn_head_dims_built

        return sol_attn_head_dims_built(self.recipe)

    def unmet(self, query, key, value, call) -> Optional[str]:
        dims = self._dims()
        found = query.shape[-1]
        if found in dims:
            return None
        allowed = ", ".join(str(d) for d in dims)
        return f"supports head dimension {allowed} only, got {found}"

    def head_dims(self) -> Tuple[int, ...]:
        return self._dims()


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
        accepts=CALLS & _SolHeadDims(row.recipe),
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
