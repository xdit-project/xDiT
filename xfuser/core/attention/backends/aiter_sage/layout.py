"""Q/K/V layouts that AITER's Sage v1 kernel reads correctly, by AITER version.

Before AITER 0.1.26, ``sage_quant`` (aiter/ops/triton/quant/sage_attention_quant_wrappers.py)
took K's strides, then replaced K by the smoothed ``K - mean(K)`` and read that new tensor --
and V -- through the strides it took; a sequence slice of Q came out as garbage too. Its
results were right only for dense K (contiguous BHSD, or BSHD viewed as BHSD) with V in the
same layout. USP's trailing-pad trim hands over K/V as sequence slices, and setup_sparge's
strip without a reorder hands over Q/K/V as sequence slices, so the kernel returned garbage
or faulted on them. ROCm/aiter#6400, first released in 0.1.26, reads each tensor through its
own strides.

No symbol or parameter shows the fix, so the installed version decides. This module does
not import AITER, so the decision can be tested without it.
"""

import functools
from importlib.metadata import PackageNotFoundError, version

from packaging.version import InvalidVersion, Version

_READS_OWN_STRIDES_SINCE = Version("0.1.26")


@functools.cache
def aiter_reads_own_strides() -> bool:
    """Whether the installed AITER's Sage v1 reads Q/K/V through their own strides.

    A strict comparison: a development build such as 0.1.26.dev30 sorts before 0.1.26 and
    can predate the fix, so it counts as unfixed. compat.version_at_least drops the
    pre-release suffix, which suits a feature floor but not a correctness fix. A missing
    or unparseable version also counts as unfixed, because a wrong guess there gives wrong
    attention output, while the copies cost only speed.
    """
    try:
        return Version(version("amd-aiter")) >= _READS_OWN_STRIDES_SINCE
    except (PackageNotFoundError, InvalidVersion):
        return False


def _same_strides(a, b) -> bool:
    # Size-1 dimensions are never stepped through, so their strides are arbitrary.
    return all(sa == sb for sa, sb, n in zip(a.stride(), b.stride(), a.shape) if n > 1)


def v1_readable(query, key, value):
    """Q/K/V in layouts the installed AITER's Sage v1 kernel reads correctly.

    With AITER 0.1.26 or later, every layout: the tensors are returned as they are. Before
    it, Q is copied unless dense, and K and V are copied unless K is dense and V has its
    strides. A None Q is not checked. Layouts that already work are returned as they are,
    so their results do not change.
    """
    if aiter_reads_own_strides():
        return query, key, value

    def dense(tensor):
        return tensor.is_contiguous() or tensor.transpose(1, 2).is_contiguous()

    if query is not None and not dense(query):
        query = query.contiguous()
    if not (_same_strides(key, value) and dense(key)):
        key, value = key.contiguous(), value.contiguous()
    return query, key, value
