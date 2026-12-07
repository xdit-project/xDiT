"""Environment requirements, as composable predicates.

A requirement answers one question: can this backend run on this machine?
Predicates are lazy -- nothing is probed until something asks -- and memoised,
so many backends naming the same symbol cause one import attempt.

Failure messages say what is missing and why, but never prescribe a remedy: a
vendor library moves in both directions, so a missing symbol means "too old"
as often as "too new".
"""

import functools
import inspect
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from xfuser.core.utils.aiter_imports import import_failure_reason, load_module


# ---------------------------------------------------------------------------
# probes (memoised)
# ---------------------------------------------------------------------------


def resolve(target: str):
    """Import "module:name" and return the object, or None when absent.

    Anything raised while importing means absent: vendor modules fail at
    import for reasons beyond ImportError, device probes among them.

    Not cached itself: it delegates to the memoised _resolve_with_reason, so
    one cache backs both this and the reasons the requirements report. The
    import itself goes through xfuser.core.utils.aiter_imports, which also
    loads AITER for the layers, so a module that fails is tried once.
    """
    return _resolve_with_reason(target)[0]


@functools.lru_cache(maxsize=None)
def _resolve_with_reason(target: str):
    """(object, why-it-is-missing). The reason matters: "not installed" and
    "installed but its extension will not load" are different problems, and a
    bare "not importable" sends people looking for the wrong one."""
    module_name, _, symbol = target.partition(":")
    module = load_module(module_name)
    if module is None:
        return None, import_failure_reason(module_name)

    if not symbol:
        return module, None
    obj = getattr(module, symbol, None)
    if obj is None:
        return None, f"{module_name} has no {symbol}"
    return obj, None


@functools.lru_cache(maxsize=None)
def _signature_params(target: str) -> Optional[frozenset]:
    """Parameter names of "module:name", or None when the signature cannot be
    read at all -- C extensions without argument clinic behave this way, and
    that is a different answer from "the parameter is absent"."""
    obj = resolve(target)
    if obj is None:
        return None
    try:
        return frozenset(inspect.signature(obj).parameters)
    except (TypeError, ValueError):
        return None


def device_arch() -> str:
    """gcnArchName of the device this process is using, or "" when there is none.

    The current device rather than device 0: a rank calls set_device during
    distributed init, and unless the launcher also pinned the visible devices
    per rank, device 0 is then a different GPU than the one this process runs
    on -- the wrong architecture to gate a backend on, on a mixed box.

    The cache is keyed on the index because the probe is about an index, not
    because ranks share one: each rank is its own process with its own cache.
    """
    from xfuser.envs import _is_npu

    # _is_npu() guard: NPU has no gcnArchName (transfer_to_npu aliases
    # get_device_properties to _NPUDeviceProperties, whose gcnArchName is
    # None), so report "no arch" and let arch-gated backends fall back instead
    # of reading a None field. Keyed on the effective device (a dual CUDA+NPU
    # host that actually runs CUDA must keep its real arch). This single
    # definition replaces the previous duplicate; the CUDA/ROCm branch below is
    # byte-for-byte the original.
    if _is_npu():
        return ""
    if not torch.cuda.is_available():
        return ""
    return _arch_of(torch.cuda.current_device())


@functools.lru_cache(maxsize=None)
def _arch_of(index: int) -> str:
    try:
        return torch.cuda.get_device_properties(index).gcnArchName
    except Exception:  # noqa: BLE001 - reporting only
        return ""


# ---------------------------------------------------------------------------
# predicates
# ---------------------------------------------------------------------------


class Requirement:
    """Base predicate. ``unmet()`` returns a reason, or None when satisfied.

    Backend modules subclass this for checks the generic predicates cannot
    express. Give the subclass a name that reads at the call site, and memoise
    inside it if the check is expensive.
    """

    def unmet(self) -> Optional[str]:
        raise NotImplementedError

    def __and__(self, other: "Requirement") -> "Requirement":
        return All((self, other))

    def __or__(self, other: "Requirement") -> "Requirement":
        return Any((self, other))

    def satisfied(self) -> bool:
        """Yes/no, for branching on a capability. Use unmet() when you want
        the reason -- that is what gating and error messages need."""
        return self.unmet() is None

    def __bool__(self):
        raise TypeError("Requirement is not a bool; call unmet()")


@dataclass(frozen=True)
class All(Requirement):
    parts: Tuple[Requirement, ...]

    def unmet(self) -> Optional[str]:
        for part in self._flat():
            reason = part.unmet()
            if reason is not None:
                return reason
        return None

    def _flat(self):
        for part in self.parts:
            if isinstance(part, All):
                yield from part._flat()
            else:
                yield part


@dataclass(frozen=True)
class Any(Requirement):
    """Satisfied when any part is. For alternatives that are genuinely
    different checks -- a symbol that moved between modules, say. For several
    architectures prefer ARCH("a", "b"), which reports one combined reason
    instead of one per branch."""

    parts: Tuple[Requirement, ...]

    def unmet(self) -> Optional[str]:
        reasons = []
        for part in self._flat():
            reason = part.unmet()
            if reason is None:
                return None
            reasons.append(reason)
        return "none of: " + "; ".join(reasons)

    def _flat(self):
        for part in self.parts:
            if isinstance(part, Any):
                yield from part._flat()
            else:
                yield part


@dataclass(frozen=True)
class _Always(Requirement):
    def unmet(self) -> Optional[str]:
        return None


ALWAYS = _Always()


@dataclass(frozen=True)
class _Never(Requirement):
    """Unsatisfiable, whatever the machine.

    For a capability a backend simply does not have, as against one it might:
    ``ring=NEVER`` says this kernel produces no log-sumexp anywhere, which is a
    different statement from a predicate that happens to be unmet here.
    """

    def unmet(self) -> Optional[str]:
        # Phrased to complete a sentence, as every reason here is: the caller
        # supplies "X cannot be used with Y: " and this finishes it.
        return "the backend does not provide it"


NEVER = _Never()


@dataclass(frozen=True)
class SYMBOL(Requirement):
    """ "module:name" must be importable."""

    target: str

    def unmet(self) -> Optional[str]:
        obj, reason = _resolve_with_reason(self.target)
        if obj is None:
            return f"{self.target.replace(':', '.')} is unavailable -- {reason}"
        return None


@dataclass(frozen=True)
class PARAM(Requirement):
    """ "module:name" must accept a given keyword parameter."""

    target: str
    parameter: str

    def unmet(self) -> Optional[str]:
        name = self.target.replace(":", ".")
        obj, reason = _resolve_with_reason(self.target)
        if obj is None:
            return f"{name} is unavailable -- {reason}"
        params = _signature_params(self.target)
        if params is None:
            # Refusing is the safe answer under a hard-fail policy, but say why:
            # silently treating this as "absent" would disable a working backend.
            return (
                f"{name} is unavailable -- its signature cannot be read, so "
                f"the {self.parameter!r} parameter cannot be confirmed"
            )
        if self.parameter not in params:
            # The function is here; this build's version of it differs. Say so,
            # because "not importable" would send people to the install.
            return f"{name} takes no {self.parameter!r} parameter in this build"
        return None


@dataclass(frozen=True)
class FIRST_OF(Requirement):
    """A symbol that lives at more than one path depending on the version.

    Gates on at least one path resolving, and ``resolve()`` returns the first
    that does. One declaration serves both, so the requirement and the import
    cannot drift -- adding a path is a single line.
    """

    targets: Tuple[str, ...]

    def __init__(self, *targets: str):
        object.__setattr__(self, "targets", tuple(targets))

    def _names(self) -> str:
        return ", ".join(t.replace(":", ".") for t in self.targets)

    def unmet(self) -> Optional[str]:
        if any(resolve(t) is not None for t in self.targets):
            return None
        why = "; ".join(f"{t.replace(':', '.')}: {_resolve_with_reason(t)[1]}" for t in self.targets)
        return f"none of these is available -- {why}"

    def resolve(self):
        for target in self.targets:
            obj = resolve(target)
            if obj is not None:
                return obj
        raise ImportError(self.unmet())


@dataclass(frozen=True)
class ARCH(Requirement):
    """Device arch must contain one of these fragments (e.g. "gfx950")."""

    names: Tuple[str, ...]

    def __init__(self, *names: str):
        object.__setattr__(self, "names", tuple(names))

    def unmet(self) -> Optional[str]:
        arch = device_arch()
        if not arch:
            return f"requires {' or '.join(self.names)}, no GPU detected"
        if any(name in arch for name in self.names):
            return None
        return f"requires {' or '.join(self.names)}, found {arch}"


@dataclass(frozen=True)
class PLATFORM(Requirement):
    """ "cuda" for an NVIDIA build, "rocm" for a HIP build, "npu" for Ascend."""

    name: str

    def unmet(self) -> Optional[str]:
        found = _platform()
        if found != self.name:
            return f"requires {self.name}, found {found}"
        return None


@functools.lru_cache(maxsize=1)
def _platform() -> str:
    """The accelerator this process can actually reach, or "cpu".

    Built-for and present-on are different questions, and this answers the
    second: a backend whose only requirement is the platform -- CUDNN, say --
    would otherwise report itself available on a machine with no GPU, because
    torch.version.hip is None on a CPU-only build just as it is on an NVIDIA
    one.

    Delegates to ``xfuser.envs.get_platform()`` so the platform a PLATFORM()
    gate reads agrees with the device ``get_device()`` selects and the arch
    ``device_arch()`` probes: GPU-first, NPU only when no CUDA/ROCm/MUSA/MPS
    device is effective. The probe is re-imported each call because tests
    patch ``xfuser.envs`` and clear this cache.
    """
    from xfuser import envs

    return envs.get_platform()


@dataclass(frozen=True)
class CUDA_CAPABILITY(Requirement):
    """Minimum NVIDIA compute capability, as (major, minor).

    Read from the current device, for the reason device_arch gives.
    """

    minimum: Tuple[int, int]

    def unmet(self) -> Optional[str]:
        if not torch.cuda.is_available():
            return f"requires compute capability >= {self.minimum}, no GPU detected"
        found = torch.cuda.get_device_capability(torch.cuda.current_device())
        if found is None:
            # NPU: transfer_to_npu aliases get_device_capability to torch.npu's,
            # which returns None (no compute-capability concept). Report the gate
            # unmet so capability-gated CUDA backends fall back on NPU.
            return f"requires compute capability >= {self.minimum}, unavailable on this device"
        if found < self.minimum:
            return f"requires compute capability >= {self.minimum}, found {found}"
        return None
