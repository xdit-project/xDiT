"""Host copies of small device tensors that stay the same for a whole forward (cu_seqlens, CP split
sizes, modality group sizes). Each .tolist() / .item() on a device tensor blocks the host until the GPU
drains, and the denoising loop asked for the same values every layer (~175 syncs per step, ~48 ms/step
of idle GPU at 512x896). Cached per tensor object (weakly held, keyed by id: tensors define elementwise
==, so they cannot be dict keys) and its version counter, so an in-place change is seen."""

import weakref

import torch

_cache: dict = {}  # id(t) -> (weakref(t), version, values)


def host_list(t: torch.Tensor) -> list:
    """t.tolist(), read from the device once per (tensor, version)."""
    if not t.is_cuda:
        return t.tolist()
    try:
        ver = t._version
    except RuntimeError:  # inference tensors track no version: made fresh each forward, not changed in place
        ver = -1
    key = id(t)
    hit = _cache.get(key)
    if hit is not None and hit[0]() is t and hit[1] == ver:
        return hit[2]
    vals = t.tolist()
    try:
        _cache[key] = (weakref.ref(t, lambda _r, k=key: _cache.pop(k, None)), ver, vals)
    except TypeError:  # no weak references: do not cache
        pass
    return vals


def max_diff(t: torch.Tensor) -> int:
    """int((t[1:] - t[:-1]).max()) of a 1-D cumulative tensor, from the host copy."""
    v = host_list(t)
    return max((b - a for a, b in zip(v[:-1], v[1:])), default=0)
