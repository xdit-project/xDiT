"""What a backend can be asked to do, per call.

Distinct from requirements: a requirement is about the machine and resolves
once at startup; these are about the call and can only be checked when it
arrives. They cover tensor geometry (HEAD_DIM, MHA_ONLY, SELF_ATTENTION) and
call parameters (NON_CAUSAL, NO_DROPOUT, NO_VARLEN, MASKED_VARLEN) alike.

One declaration serves two readers: the pre-call check, and the conformance
suite choosing which shapes to exercise. HALF_PRECISION, which limits the input
dtype, is checked the same way.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


def _shown(value) -> str:
    """``value`` for a reason message, or a placeholder while torch.compile traces.

    Lengths and shapes can be symbolic in a compiled block: a varlen packing's ``max_seqlen_k``
    changes with the prompt, a sequence length with the resolution. Formatting one would make it
    concrete, which guards the graph on that exact value (or breaks the graph), so every new
    length would compile again. Eager calls show the value.
    """
    if torch.compiler.is_compiling():
        return "(not shown under torch.compile)"
    return str(value)


class CallConstraint:
    """``unmet()`` returns a reason, or None when the call is acceptable."""

    def unmet(self, query, key, value, call) -> Optional[str]:
        raise NotImplementedError

    def __and__(self, other: "CallConstraint") -> "CallConstraint":
        return AllConstraints((self, other))

    def head_dims(self) -> Optional[Tuple[int, ...]]:
        """Head dims this constraint admits, when it restricts them."""
        return None

    def attends_packed_rows(self, shortest: int) -> bool:
        """Whether one call attends over the packed keys of several rows, the shortest of ``shortest`` keys.

        True unless refused, like every call a constraint does not restrict. A caller that knows its
        rows' lengths on the host asks before it packs them, and otherwise calls once per row.
        """
        return True


@dataclass(frozen=True)
class AllConstraints(CallConstraint):
    parts: Tuple[CallConstraint, ...]

    def unmet(self, query, key, value, call) -> Optional[str]:
        for part in self.parts:
            reason = part.unmet(query, key, value, call)
            if reason is not None:
                return reason
        return None

    def head_dims(self) -> Optional[Tuple[int, ...]]:
        for part in self.parts:
            dims = part.head_dims()
            if dims is not None:
                return dims
        return None

    def attends_packed_rows(self, shortest: int) -> bool:
        return all(part.attends_packed_rows(shortest) for part in self.parts)


@dataclass(frozen=True)
class _AnyCall(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        return None


ANY_CALL = _AnyCall()


@dataclass(frozen=True)
class HEAD_DIM(CallConstraint):
    allowed: Tuple[int, ...]

    def __init__(self, *allowed: int):
        object.__setattr__(self, "allowed", tuple(allowed))

    def unmet(self, query, key, value, call) -> Optional[str]:
        found = query.shape[-1]
        if found in self.allowed:
            return None
        allowed = ", ".join(str(d) for d in self.allowed)
        return f"supports head dimension {allowed} only, got {found}"

    def head_dims(self) -> Tuple[int, ...]:
        return self.allowed


@dataclass(frozen=True)
class MIN_KEY_LENGTH(CallConstraint):
    """Refuse calls that attend over fewer than ``minimum`` keys.

    A packed call counts its valid keys (the longest segment), which is what a
    kernel that shortens K/V to them is launched with; otherwise the key length.
    A batch of several packed rows is judged by its longest row, since the
    shortest one is only known on the device; a kernel that reads per-row
    lengths (seqlens_k) can still see a shorter row.
    """

    minimum: int

    def unmet(self, query, key, value, call) -> Optional[str]:
        length = key.shape[2] if call.varlen is None else call.varlen.max_seqlen_k
        if length >= self.minimum:
            return None
        return f"needs at least {self.minimum} keys, got {_shown(length)}"

    def attends_packed_rows(self, shortest: int) -> bool:
        return shortest >= self.minimum


@dataclass(frozen=True)
class _NonCausal(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        return "does not support causal masking" if call.is_causal else None


@dataclass(frozen=True)
class _MhaOnly(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        if query.shape[1] != key.shape[1] or query.shape[1] != value.shape[1]:
            return f"supports MHA only (equal query and key/value head counts), got {query.shape[1]} and {key.shape[1]}"
        return None


@dataclass(frozen=True)
class _SelfAttention(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        if query.shape[2] != key.shape[2]:
            return "supports self attention only (query and key lengths differ)"
        return None


@dataclass(frozen=True)
class _NoVarlen(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        return "does not support varlen packed keys" if call.varlen else None

    def attends_packed_rows(self, shortest: int) -> bool:
        return False


@dataclass(frozen=True)
class _MaskedVarlen(CallConstraint):
    """Packed keys are acceptable when the ``attn_mask`` they were derived from comes
    with them: a kernel that applies the mask excludes the same keys and can ignore the
    packing. Without a mask the call is refused, as NO_VARLEN does."""

    def unmet(self, query, key, value, call) -> Optional[str]:
        if call.varlen is None or call.attention_kwargs.get("attn_mask") is not None:
            return None
        return "does not support varlen packed keys without an attn_mask"

    def attends_packed_rows(self, shortest: int) -> bool:
        return False


class _PackedKeys(CallConstraint):
    """Packed keys are acceptable, however the kernel chooses to serve them.

    A kernel with no key-padding mask can still honour one: the valid keys are
    a shorter K/V, and gathering them attends over exactly those rows. What
    this checks is only that a pad the producer *declares* is described
    truthfully, because ``valid_kv_len`` licenses the cheaper route -- slicing
    a trailing block rather than gathering -- and a wrong length there would
    silently drop or invent keys.

    """

    def unmet(self, query, key, value, call) -> Optional[str]:
        if call.varlen is None:
            return None

        valid_kv_len = call.attention_kwargs.get("valid_kv_len")
        if valid_kv_len is None:
            return None
        if not 0 < valid_kv_len <= key.shape[2]:
            return f"needs valid_kv_len in [1, {_shown(key.shape[2])}], got {_shown(valid_kv_len)}"
        if call.varlen.max_seqlen_k != valid_kv_len:
            return (
                "needs a trailing pad, whose longest segment is its valid key "
                f"count: valid_kv_len={_shown(valid_kv_len)} but "
                f"max_seqlen_k={_shown(call.varlen.max_seqlen_k)}"
            )
        return None


class _TrailingPadKeys(CallConstraint):
    """Packed keys only as one sequence's declared trailing pad.

    For a kernel that can drop a pad by length but cannot gather: keys packed
    any other way -- several segments, a pad that is not a trailing block, or a
    batch one ``valid_kv_len`` cannot describe -- would be attended across
    their boundaries.
    """

    def attends_packed_rows(self, shortest: int) -> bool:
        return False

    def unmet(self, query, key, value, call) -> Optional[str]:
        if call.varlen is None:
            return None
        if call.attention_kwargs.get("valid_kv_len") is None:
            return "serves packed keys only as a trailing pad declared through valid_kv_len"
        if key.shape[0] != 1:
            return f"serves a trailing key pad on one sequence only, got batch size {key.shape[0]}"
        return PACKED_KEYS.unmet(query, key, value, call)


@dataclass(frozen=True)
class _NoDropout(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        if call.dropout_p not in (None, 0.0):
            return "does not support attention dropout"
        return None


@dataclass(frozen=True)
class _BFloat16(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        for name, tensor in (("query", query), ("key", key), ("value", value)):
            if tensor.dtype != torch.bfloat16:
                return f"supports bfloat16 only, got {name} dtype {tensor.dtype}"
        return None


@dataclass(frozen=True)
class _SameQKV(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        if query.shape == key.shape == value.shape:
            return None
        return (
            "supports equal query, key, and value shapes only, "
            f"got {_shown(tuple(query.shape))}, {_shown(tuple(key.shape))}, {_shown(tuple(value.shape))}"
        )


@dataclass(frozen=True)
class _SameQKVOrTrailingQueryPad(CallConstraint):
    """Equal Q, K, and V shapes, or K/V already cut to a declared trailing pad.

    USP slices the sequence-parallel pad off K/V by ``valid_kv_len`` but keeps
    every query row. A kernel that needs equal lengths can still serve that
    call by attending with the first ``valid_kv_len`` query rows only: the pad
    rows' output is discarded when the sequence is gathered.
    """

    def unmet(self, query, key, value, call) -> Optional[str]:
        if query.shape == key.shape == value.shape:
            return None
        valid_kv_len = call.attention_kwargs.get("valid_kv_len")
        if (
            key.shape == value.shape
            and valid_kv_len == key.shape[2] < query.shape[2]
            and query.shape[:2] == key.shape[:2]
            and query.shape[3] == key.shape[3]
        ):
            return None
        return SAME_QKV.unmet(query, key, value, call)


@dataclass(frozen=True)
class _HalfPrecision(CallConstraint):
    def unmet(self, query, key, value, call) -> Optional[str]:
        if query.dtype in (torch.float16, torch.bfloat16):
            return None
        return f"supports float16 and bfloat16 only, got {query.dtype}"


NON_CAUSAL = _NonCausal()
MHA_ONLY = _MhaOnly()
SELF_ATTENTION = _SelfAttention()
NO_VARLEN = _NoVarlen()
MASKED_VARLEN = _MaskedVarlen()
PACKED_KEYS = _PackedKeys()
TRAILING_PAD_KEYS = _TrailingPadKeys()
NO_DROPOUT = _NoDropout()
BF16 = _BFloat16()
SAME_QKV = _SameQKV()
SAME_QKV_OR_TRAILING_QUERY_PAD = _SameQKVOrTrailingQueryPad()
HALF_PRECISION = _HalfPrecision()
