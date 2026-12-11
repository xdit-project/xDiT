"""The GEMM quantization targets of a model, and the plan that a run makes from them.

A model declares the modules that a run can quantize, and the subset to hold at the better
precision. It does not name a format. The run names the formats with ``--gemm_quantization``:
one format quantizes each target, and two formats divide the targets between them.

``GemmPlan.format_for`` gives the format of one module. Each part of the loader that quantizes
modules asks it, so all load routes give a module the same format.
"""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping, Optional, Tuple

from xfuser.config.gemm import GemmQuantizationSpec


def is_under(path: str, root: str) -> bool:
    """Whether ``path`` is ``root`` or a module below it. An empty root contains each path."""
    return not root or path == root or path.startswith(f"{root}.")


def paths_overlap(left: str, right: str) -> bool:
    """Whether one of the two module paths contains the other."""
    return is_under(left, right) or is_under(right, left)


def relative_to(component_name: str, paths: Iterable[str]) -> Tuple[str, ...]:
    """The paths in a pipeline component, written relative to it. The component itself becomes ""."""
    prefix = f"{component_name}."
    return tuple(
        "" if path == component_name else path[len(prefix) :]
        for path in paths
        if path == component_name or path.startswith(prefix)
    )


def _ends_with(path: str, suffix: str) -> bool:
    return path == suffix or path.endswith(f".{suffix}")


@dataclass(frozen=True)
class Select:
    """A set of module paths. Each match is on complete path segments.

    ``roots`` are module paths from the pipeline, such as ``transformer.blocks``. A root selects
    itself and the modules below it.
    ``suffixes`` select each module whose path ends with one of them.
    ``only`` limits the selection to the modules whose path ends with one of these names.
    ``GemmTargets`` tells when a run applies it.
    """

    roots: Tuple[str, ...] = ()
    suffixes: Tuple[str, ...] = ()
    only: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("roots", "suffixes", "only"):
            object.__setattr__(self, name, tuple(dict.fromkeys(getattr(self, name))))

    def __bool__(self) -> bool:
        return bool(self.roots or self.suffixes)

    def covers(self, path: str) -> bool:
        """Whether ``path`` is below a root or ends with a suffix. Ignores ``only``."""
        return any(is_under(path, root) for root in self.roots) or any(
            _ends_with(path, suffix) for suffix in self.suffixes
        )

    def matches(self, path: str) -> bool:
        if not self.covers(path):
            return False
        return not self.only or any(_ends_with(path, leaf) for leaf in self.only)


# The component kinds that a model can declare targets for.
COMPONENTS = ("transformer", "text_encoder")


@dataclass(frozen=True)
class GemmTargets:
    """The quantization targets of one model.

    ``transformer`` and ``text_encoder`` name the modules that a run can quantize. A component
    selection names subtrees, so it uses ``roots`` and optionally ``only``. ``only`` names the
    modules that are safe at one format: a run with one format quantizes no other module. A run
    with two formats quantizes each module below the roots, because it holds the others at the
    high format through ``keep_high``.

    ``keep_high`` names the modules that take the high format when the run has two formats.
    It has no effect when the run has one format. It selects modules below the component roots.

    ``short_sequence`` names the targets whose GEMMs can get only some tokens when sequence
    parallelism divides the sequence. A format whose implementation needs more rows does not
    quantize these targets. Each entry must be one of the component roots.
    """

    transformer: Select = Select()
    text_encoder: Select = Select()
    keep_high: Select = Select()
    short_sequence: Select = Select()

    @property
    def components(self) -> Mapping[str, Select]:
        """The component selections that are not empty, in ``COMPONENTS`` order."""
        found = ((name, getattr(self, name)) for name in COMPONENTS)
        return {name: select for name, select in found if select}

    def __post_init__(self) -> None:
        for name in COMPONENTS:
            if getattr(self, name).suffixes:
                raise ValueError(f"{name} selects subtrees, so it must use roots, not suffixes")
        if self.keep_high.only:
            raise ValueError("keep_high must use roots and suffixes, not only")

        targeted = [root for select in self.components.values() for root in select.roots]
        stray = [root for root in self.keep_high.roots if not any(is_under(root, target) for target in targeted)]
        if stray:
            raise ValueError(f"keep_high selects modules that are not in the target set: {stray}")

        if self.short_sequence.suffixes or self.short_sequence.only:
            raise ValueError("short_sequence must use roots only")
        outside = [root for root in self.short_sequence.roots if root not in targeted]
        if outside:
            raise ValueError(f"short_sequence selects modules that are not declared targets: {outside}")


@dataclass(frozen=True)
class GemmPlan:
    """The modules that this run quantizes, and the format of each.

    ``targeted`` maps each enabled component kind to its selection. ``pinned`` maps a component
    kind to the one format that all its targets take, for a component whose loader cannot place
    the format that the run named. ``hybrid`` is set when a per-step schedule switches each
    low-format module between the low format and the high format.
    """

    targeted: Mapping[str, Select]
    keep_high: Select
    low: Optional[str]
    high: Optional[str]
    pinned: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    hybrid: bool = False

    @property
    def quantizes(self) -> bool:
        return self.low is not None and bool(self.targeted)

    @property
    def hybrid_high(self) -> Optional[str]:
        """The format that a per-step schedule pairs with each low-format module, or None."""
        return self.high if self.hybrid and self.low is not None else None

    def format_for(self, path: str) -> Optional[str]:
        """The format that the module at ``path`` takes, or None when the run does not quantize it."""
        if self.low is None:
            return None
        for kind, select in self.targeted.items():
            if not any(is_under(path, root) for root in select.roots):
                continue
            pin = self.pinned.get(kind)
            if pin is None and self.high is not None:
                return self.high if self.keep_high.matches(path) else self.low
            return (pin or self.low) if select.matches(path) else None
        return None

    def roots(self, kind: Optional[str] = None) -> Tuple[str, ...]:
        """The declared target roots of one component kind, or of all enabled kinds."""
        if not self.quantizes:
            return ()
        selects = self.targeted.values() if kind is None else filter(None, [self.targeted.get(kind)])
        return tuple(dict.fromkeys(root for select in selects for root in select.roots))

    @property
    def formats(self) -> Tuple[str, ...]:
        """Each format that this run must be able to store, low first."""
        found = [name for root in self.roots() for name in self.formats_under(root)]
        return self._ordered(found)

    def formats_under(self, path: str) -> Tuple[str, ...]:
        """The formats that the modules at, below or above ``path`` can take, low first."""
        if not self.quantizes:
            return ()
        found = []
        for kind, select in self.targeted.items():
            for root in select.roots:
                if not paths_overlap(path, root):
                    continue
                # The deeper of the two paths is the subtree that they have in common.
                common = path if is_under(path, root) else root
                found.extend(self._formats_within(kind, common))
        return self._ordered(found)

    def whole_format(self, root: str) -> Optional[str]:
        """The one format that each linear layer below a declared root takes, or None.

        None when the layers below the root take more than one format, or when ``only`` limits
        the selection of the root to some layers.
        """
        if not self.quantizes:
            return None
        for kind, select in self.targeted.items():
            if root in select.roots:
                one_format = self.high is None or kind in self.pinned
                if select.only and one_format:
                    return None
                formats = self._formats_within(kind, root)
                return formats[0] if len(formats) == 1 else None
        return None

    def _formats_within(self, kind: str, subtree: str) -> Tuple[str, ...]:
        pin = self.pinned.get(kind)
        if pin is not None:
            return (pin,)
        if self.high is None:
            return (self.low,)
        if any(is_under(subtree, root) for root in self.keep_high.roots):
            return (self.high,)
        has_high = (
            self.hybrid
            or bool(self.keep_high.suffixes)
            or any(is_under(root, subtree) for root in self.keep_high.roots)
        )
        return (self.low, self.high) if has_high else (self.low,)

    def _ordered(self, formats: Iterable[str]) -> Tuple[str, ...]:
        order = [name for name in (self.low, self.high) if name is not None] + list(self.pinned.values())
        present = set(formats)
        return tuple(name for name in dict.fromkeys(order) if name in present)


def _component_format(select: Select, keep_high: Select, low: Optional[str], high: Optional[str]) -> Optional[str]:
    """The format of a component as a whole: high when ``keep_high`` holds each of its roots, else low."""
    if high is not None and select.roots and all(keep_high.matches(root) for root in select.roots):
        return high
    return low


def _pins(
    targeted: Mapping[str, Select],
    keep_high: Select,
    low: Optional[str],
    high: Optional[str],
    component_formats: Mapping[str, Iterable[str]],
) -> dict:
    """Pin each component whose loader cannot place the format that the plan gives it.

    The pin is the first format of the run that the loader can place. If the loader can place
    none of them, the pin is the first format that the loader supports.
    """
    if low is None:
        return {}
    pinned = {}
    for kind, allowed in component_formats.items():
        select = targeted.get(kind)
        allowed = tuple(allowed)
        if select is None or not allowed:
            continue
        if _component_format(select, keep_high, low, high) in allowed:
            continue
        pinned[kind] = next((name for name in (low, high) if name in allowed), allowed[0])
    return pinned


def resolve(
    targets: GemmTargets,
    spec: GemmQuantizationSpec,
    *,
    enable: Iterable[str] = ("transformer",),
    component_formats: Optional[Mapping[str, Iterable[str]]] = None,
    short_sequence_formats: Iterable[str] = (),
    hybrid: bool = False,
) -> GemmPlan:
    """Make the plan of a run from the targets of the model and the formats of the run.

    ``enable`` names the component kinds that the run quantizes.
    ``component_formats`` gives, for a component kind, the formats that its loader can place.
    ``short_sequence_formats`` are the formats that cannot quantize a ``short_sequence`` target
    in this run. The caller passes them only when sequence parallelism divides the sequence.
    ``hybrid`` is set when the run uses a per-step schedule between the low and the high format.
    """
    enable = tuple(enable)
    unknown = [name for name in enable if name not in COMPONENTS]
    if unknown:
        raise ValueError(f"unknown GEMM component(s) {unknown}; expected one of {', '.join(COMPONENTS)}")

    low = spec.low if spec.enabled else None
    high = spec.high if low is not None else None

    targeted = {name: select for name, select in targets.components.items() if name in enable}
    short_sequence_formats = frozenset(short_sequence_formats)
    dropped = tuple(
        root
        for root in targets.short_sequence.roots
        if (high if high is not None and targets.keep_high.matches(root) else low) in short_sequence_formats
    )
    if dropped:
        narrowed = {
            name: Select(roots=tuple(root for root in select.roots if root not in dropped), only=select.only)
            for name, select in targeted.items()
        }
        targeted = {name: select for name, select in narrowed.items() if select}

    return GemmPlan(
        targeted=MappingProxyType(targeted),
        keep_high=targets.keep_high,
        low=low,
        high=high,
        pinned=MappingProxyType(_pins(targeted, targets.keep_high, low, high, component_formats or {})),
        hybrid=hybrid,
    )
