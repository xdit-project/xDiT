"""AITER MHA v4: a quantisation-format table crossed with dense/sparge.

Eighteen enum members are one kernel, one sparsity strategy, and a ten-row
table of (Q/K format, V format). Adding a format is a row plus two enum
members; everything else is derived.

AITER_FP8's *dense* path is not here -- it predates MHA v4 and still carries a
Hadamard-rotation and varlen fallback, so it lives with those helpers. Its
sparge variant is pure table and is generated below.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from xfuser.core.attention.requirements import ALWAYS, ARCH, NEVER, PARAM, Requirement, SYMBOL
from xfuser.core.attention.constraints import (
    CallConstraint,
    HEAD_DIM,
    MHA_ONLY,
    MIN_KEY_LENGTH,
    NON_CAUSAL,
    NO_DROPOUT,
    NO_VARLEN,
    SELF_ATTENTION,
    PACKED_KEYS,
)
from xfuser.core.attention.spec import AttentionBackendType, Impl, Sparsity, Spec

_MHA_V4 = "aiter.ops.mha_v4:mha_v4"
_MHA_V4_PACKED = "aiter.ops.mha_v4:mha_v4_packed"

GFX950 = ARCH("gfx950")
GFX950_OR_GFX942 = ARCH("gfx950", "gfx942")

# When the dense rows may take part in ring attention.
#
# The lse output buffer rather than the return_lse argument: return_lse has
# always been accepted and always raised, so its presence proves nothing,
# whereas the buffer only exists once the kernels write one.
#
# Stated as gfx950 rather than "not gfx942" -- the same set, since requires
# already pins these rows to one of the two -- because AITER refuses the LSE on
# gfx942 until its value has been measured against a reference. Be conservative
# here: a wrong LSE is invisible to every output check, because O never reads
# it, so a new architecture should have to opt in rather than inherit this.
DENSE_RING = PARAM(_MHA_V4_PACKED, "lse") & GFX950


# ---------------------------------------------------------------------------
# formats
#
# Local, so the table is plain data that can be defined on a machine without
# AITER. Translated to AITER's own enums inside the launcher, which only runs
# once availability has been established.
# ---------------------------------------------------------------------------


class Fmt(Enum):
    """Names are resolved against AITER's AttentionFormat by name, so a member
    here must match one of its members or aliases. Note MXFP6 and MXFP4 are
    aliases (for FP6_E2M3 and FP4_E2M1) and do not appear when iterating that
    enum; if AITER drops them the resolution test below fails.

    NATIVE_FP8 is the exception: AITER exposes it as a function rather than a
    member, because the concrete type is architecture-dependent (FP8_E4M3 vs
    FP8_E4M3_FNUZ).
    """

    BF16 = auto()
    INT8 = auto()
    NATIVE_FP8 = auto()
    MXFP6 = auto()
    MXFP4 = auto()


class Scale(Enum):
    """Names must match AITER's AttentionScaleMode members."""

    E8M0_PER_1X32 = auto()
    F32_PER_CHANNEL = auto()
    F32_PER_TENSOR = auto()


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MhaV4Format:
    name: str
    qk: Fmt
    v: Fmt
    sparge_on: Optional[Requirement] = None  # None = no sparge variant
    qk_scale: Optional[Scale] = None
    v_scale: Optional[Scale] = None
    dense: bool = True  # False = sparge variant only
    dense_on: Requirement = GFX950_OR_GFX942
    # Fewest keys the dense kernel attends over correctly; shorter calls go to
    # the fallback.
    min_keys: int = 1

    @property
    def is_mxfp8(self) -> bool:
        """MXFP8 is the one row needing block-scaled Q/K, which AITER exposes
        through scale modes rather than a format."""
        return self.qk_scale is Scale.E8M0_PER_1X32


# fmt: off
# Hand-aligned: the point of this table is that a row reads across and a
# format reads down, against the header comment. ruff-format would collapse
# the columns and the header would index nothing.
FORMATS = [
    #            name        Q/K              V                sparge on
    # The BF16 kernel returns garbage for 64 keys or fewer, whatever the query
    # length (observed on gfx950; applied on gfx942 too, to be safe). Such calls,
    # e.g. a short prompt's text refiner, take the fallback.
    # TODO: AITER mainline fixes the kernel. Once the rocm/pytorch-xdit docker image ships an AITER
    # with the fix, drop min_keys here (and MIN_KEY_LENGTH if nothing else declares it).
    MhaV4Format("BF16",      Fmt.BF16,        Fmt.BF16,        GFX950_OR_GFX942,
                min_keys=65),
    MhaV4Format("BF16FP8",   Fmt.BF16,        Fmt.NATIVE_FP8,  GFX950_OR_GFX942),
    MhaV4Format("I8FP8",     Fmt.INT8,        Fmt.NATIVE_FP8,  GFX950_OR_GFX942),
    # MX formats need gfx950. The "sparge on" column limits only the sparge
    # variant, and dense_on defaults to gfx950 or gfx942, so each MX row also
    # sets dense_on: AITER has no gfx942 MX kernel and aborts the process there.
    MhaV4Format("F8F6",      Fmt.NATIVE_FP8,  Fmt.MXFP6,       GFX950, dense_on=GFX950),
    MhaV4Format("F6F8",      Fmt.MXFP6,       Fmt.NATIVE_FP8,  GFX950, dense_on=GFX950),
    MhaV4Format("MXFP6",     Fmt.MXFP6,       Fmt.MXFP6,       GFX950, dense_on=GFX950),
    # The same launch as MXFP6: kept because existing configurations name it.
    MhaV4Format("F6F6",      Fmt.MXFP6,       Fmt.MXFP6, dense_on=GFX950),
    MhaV4Format("F6F4",      Fmt.MXFP6,       Fmt.MXFP4,       GFX950, dense_on=GFX950),
    # MXFP4 Q/K with FP8 V is not a row AITER has; it rejects the combination.
    MhaV4Format("MXFP4",     Fmt.MXFP4,       Fmt.MXFP4,       GFX950, dense_on=GFX950),
    # The same launch as MXFP4 above, deliberately. AITER commented its
    # separate f4f4 row out -- mxfp4 covers it and claims the same v_pack=1
    # FP6-P V order -- so this resolves there until the row is reinstated.
    # Kept rather than removed because existing configurations name it.
    MhaV4Format("F4F4",      Fmt.MXFP4,       Fmt.MXFP4,       GFX950, dense_on=GFX950),
    MhaV4Format("MXFP8",     Fmt.NATIVE_FP8,  Fmt.NATIVE_FP8,  GFX950,
                qk_scale=Scale.E8M0_PER_1X32, v_scale=Scale.F32_PER_TENSOR, dense_on=GFX950),
    MhaV4Format("FP8",       Fmt.NATIVE_FP8,  Fmt.NATIVE_FP8,  GFX950_OR_GFX942,
                dense=False),
]
# fmt: on


# Dense serves packed keys by shortening K/V -- slicing a declared trailing pad
# or gathering the valid rows. Sparge cannot do either: it reorders and blocks Q
# and K as one sequence, so K cannot be shortened apart from Q, and the
# sorted-sparse launch takes no per-batch key lengths. A ragged length is fine;
# the launcher pads it only on the rows that cannot bound a short last block.
DENSE_CALLS = NO_DROPOUT & NON_CAUSAL & PACKED_KEYS
SPARGE_CALLS = NO_DROPOUT & NON_CAUSAL & NO_VARLEN & HEAD_DIM(128) & MHA_ONLY & SELF_ATTENTION


# ---------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------


def _scale_modes(fmt: MhaV4Format) -> Requirement:
    if fmt.qk_scale is None:
        return ALWAYS
    return PARAM(_MHA_V4, "q_scale_mode")


@dataclass(frozen=True)
class _KernelRow(Requirement):
    """The installed AITER has this backend's kernel row for this GPU.

    The architecture admits a device, but a given AITER need not have every row
    for it. Put this part last: All stops at the first unmet part, so the kernel
    module, and with it AITER, is imported only where the architecture admits.
    """

    backend: str

    def unmet(self) -> Optional[str]:
        from . import kernel

        return kernel.MISSING_KERNEL.get(self.backend)


# Head dims each dense row's kernel serves on this GPU, by backend name. The kernel module fills it
# from AITER's manifest when it is imported, at backend selection: AITER ships head dim 256 for some
# rows on some architectures only (gfx950 BF16, MXFP8, MXFP6 and MXFP4), and an older AITER
# for none. A row it has not answered for claims 128, which every row serves.
SERVED_HEAD_DIMS: dict[str, tuple[int, ...]] = {}
_BASE_HEAD_DIM = (128,)


@dataclass(frozen=True)
class _ServedHeadDim(CallConstraint):
    """HEAD_DIM for a dense row, at the widths its kernel serves here (SERVED_HEAD_DIMS).

    A dict read once the table is filled, so the per-call check stays traceable. The runner
    fills it at selection, when the backend resolves; a direct caller that skipped resolving
    fills it on its first, eager call.
    """

    backend: str

    def _dims(self) -> tuple[int, ...]:
        dims = SERVED_HEAD_DIMS.get(self.backend)
        if dims is None:
            # Asked before selection, as config validation does: load the table now.
            try:
                from . import kernel  # noqa: F401
            except ImportError:
                return _BASE_HEAD_DIM
            dims = SERVED_HEAD_DIMS.get(self.backend, _BASE_HEAD_DIM)
        return dims

    def unmet(self, query, key, value, call) -> Optional[str]:
        dims = self._dims()
        found = query.shape[-1]
        if found in dims:
            return None
        allowed = ", ".join(str(d) for d in dims)
        return f"supports head dimension {allowed} only on this GPU, got {found}"

    def head_dims(self) -> tuple[int, ...]:
        return self._dims()


@dataclass(frozen=True)
class _RowLengths(CallConstraint):
    """Several packed rows reach the kernel as a padded batch with a key length per row.

    Only the BF16 Q/K rows take those lengths here (``kernel._shorten_keys``), on an AITER that
    has them and without split keys.
    """

    qk: Fmt

    def unmet(self, query, key, value, call) -> Optional[str]:
        return None

    def attends_packed_rows(self, shortest: int) -> bool:
        if self.qk is not Fmt.BF16:
            return False
        from . import kernel

        return kernel.takes_row_lengths()


def _dense_spec(fmt: MhaV4Format) -> Spec:
    return Spec(
        AttentionBackendType[f"AITER_{fmt.name}"],
        impl=Impl("kernel:mha_v4_dense", {"fmt": fmt}),
        ring=DENSE_RING,
        low_precision=fmt.qk is not Fmt.BF16,
        accepts=(
            DENSE_CALLS & _ServedHeadDim(f"AITER_{fmt.name}") & MIN_KEY_LENGTH(fmt.min_keys)
            if fmt.min_keys > 1
            else DENSE_CALLS & _ServedHeadDim(f"AITER_{fmt.name}")
        )
        & _RowLengths(fmt.qk),
        # Every row serves head dim 128 and some also 256, which still leaves
        # the family unselectable for a model that mixes in other widths: LTX-2
        # runs 128-wide video blocks beside 64-wide audio ones under one backend
        # choice. The odd widths go to AITER v3, which covers all of them. Not
        # SDPA, which returns no LSE -- on a ring run that would hand the merge a
        # partial from the served blocks and nothing from the rest.
        fallback=AttentionBackendType.AITER,
        requires=SYMBOL(_MHA_V4) & fmt.dense_on & _scale_modes(fmt) & _KernelRow(f"AITER_{fmt.name}"),
    )


def _sparge_spec(fmt: MhaV4Format) -> Spec:
    return Spec(
        AttentionBackendType[f"AITER_{fmt.name}_SPARGE"],
        impl=Impl("kernel:mha_v4_sparge", {"fmt": fmt}),
        ring=NEVER,
        sparsity=Sparsity.SPARGE,
        head_balanced=True,
        # The same rule as the dense rows: this says the kernel quantises Q/K,
        # not that sparge approximates. True for every row that had a sparge
        # variant before BF16 gained one, which is why it used to be a literal.
        low_precision=fmt.qk is not Fmt.BF16,
        accepts=SPARGE_CALLS,
        requires=(
            SYMBOL(_MHA_V4)
            & PARAM(_MHA_V4, "block_mask")
            & _scale_modes(fmt)
            & fmt.sparge_on
            & _KernelRow(f"AITER_{fmt.name}_SPARGE")
        ),
        validates=Impl("kernel:check_sparse_block_size", {"fmt": fmt}),
        options=("sparseattn_block_size",),
    )


SPECS = [_dense_spec(f) for f in FORMATS if f.dense] + [_sparge_spec(f) for f in FORMATS if f.sparge_on is not None]

# Named for consumers that mean "the dense MHA v4 rows" rather than a set of
# call constraints -- MiniMax-H3 checks it before relying on the trailing-pad
# path. Derived from the table, so a new row joins by being added there.
DENSE_BACKENDS = frozenset(AttentionBackendType[f"AITER_{fmt.name}"] for fmt in FORMATS if fmt.dense)
