"""Path checks at the rank, interception, counters, selection and call identifiers (component_paths_4.md: 4, component_paths_5.md: 5, and component_paths_6.md: 6).

The interception mechanisms (component_paths_5.md: 5.2-5.4) reach the tracker only through the call handler
(``_CallHandler``), so that they can be tested without the counters and the selection.

Benchmark scripts can reuse this module (requirements_HL.md: HL100): it reads and writes no rank logs and no data
files, and it does not use pytest (component_paths_1.md: 1.4).
"""

from collections import ChainMap
from collections.abc import Iterable, Iterator, Sequence, Sized
import contextlib
from dataclasses import dataclass, field
import enum
import functools
import re
import sys
import types
from typing import Any, Callable, Protocol

import torch

from harness.component_paths import PathElement, parse_component_path


_NOT_SELECTED = object()
"""The token that ``_CallHandler.start_call()`` returns for a call that no case selects.

It is a private object and not ``None``, because an observer can return ``None`` as its token (component_paths_5.md: 5.2.3).
"""


def _class_name(cls: type) -> str:
    """The ``__qualname__`` of ``cls``, for the text of a reason. It runs no code of the metaclass, which could raise and
    so end the checks of all paths."""
    return type.__dict__["__qualname__"].__get__(cls)


def _exception_text(exception: Exception) -> str:
    """The text ``<type>: <message>`` of ``exception``.

    The module keeps this text instead of the exception, because a stored exception keeps the frames of its
    traceback, and thus their objects, alive (_facts/stored-exception-keeps-locals.md).
    """
    try:
        message = str(exception)
    except Exception:
        # The exception comes from code of the model. Its __str__ must not hide the failure that the text describes.
        message = "(no message, because str() of the exception raised)"
    # The short name, read as in _class_name().
    name = type.__dict__["__name__"].__get__(type(exception))
    return f"{name}: {message}"


def _base_set(target: object, name: str, value: object) -> None:
    """Write the attribute ``name`` of ``target`` with the base setter (component_paths_5.md: 5.1.7).

    Raises ``TypeError`` for a target whose C type has its own setter, for example ``threading.local``.
    """
    # type(target), because an object can give another class as its __class__.
    base = type if issubclass(type(target), type) else object
    base.__setattr__(target, name, value)


def _base_delete(target: object, name: str) -> None:
    """Delete the attribute ``name`` of ``target`` with the base deleter (component_paths_5.md: 5.1.7)."""
    base = type if issubclass(type(target), type) else object
    base.__delattr__(target, name)


_NO_KEY = object()
"""Marks that the instance dictionary of an owner object has no key for the attribute."""


def _mro(cls: type) -> tuple[type, ...]:
    """The real method resolution order of ``cls``, also if its metaclass overrides the read of ``__mro__``."""
    return type.__dict__["__mro__"].__get__(cls)


def _namespace(cls: type) -> types.MappingProxyType:
    """The real ``__dict__`` of the class ``cls``, also if its metaclass overrides the read of ``__dict__``."""
    return type.__dict__["__dict__"].__get__(cls)


def _find_in_mro(cls: type, name: str) -> tuple[type, object] | None:
    """The first class in the MRO of ``cls`` that defines ``name``, and the object that it defines there.

    This is the definition that Python itself uses. ``hasattr()`` and ``getattr()`` are not used, because a metaclass
    can hide a definition from them (_facts/owner-probe-hidden-writes.md).
    """
    for base in _mro(cls):
        namespace = _namespace(base)
        if name in namespace:
            return base, namespace[name]
    return None


def _own_value(owner: object, name: str) -> object:
    """The value under the key ``name`` in the instance dictionary of ``owner``, or ``_NO_KEY``.

    It runs no code of the class of ``owner``, so it sees each write of ``_base_set()``, unless a key of the dictionary
    has its own ``__eq__`` (known_limitations.md: 50.6). ``vars(owner)`` is not used, because a ``__getattribute__`` or
    a ``__dict__`` of the class can make it give another dictionary (_facts/instance-dict-without-vars.md). Raises ``TypeError`` if it cannot find the instance dictionary.
    """
    if issubclass(type(owner), type):
        return _namespace(owner).get(name, _NO_KEY)
    found = _find_in_mro(type(owner), "__dict__")
    if found is None:
        raise TypeError(f"an object of the type {_class_name(type(owner))} has no instance dictionary")
    cls, descriptor = found
    # `is`, because `in` runs an __eq__ of the metaclass of the descriptor, which can accept a descriptor of Python
    # code (_facts/dict-type-equality.md).
    kind = type(descriptor)
    built_in = kind is types.GetSetDescriptorType or kind is types.MemberDescriptorType
    # The descriptor of a slot is also a member descriptor, and a class can define its __dict__ with it. Its name differs
    # (_facts/dict-slot-alias-hides-writes.md).
    if not built_in or descriptor.__name__ != "__dict__":
        raise TypeError(f"the class {_class_name(cls)} defines its own __dict__, which hides the instance dictionary")
    # dict.get, because the instance dictionary can be an object of a dict subclass that overrides get().
    return dict.get(descriptor.__get__(owner), name, _NO_KEY)


def _set_class(obj: object, cls: type) -> None:
    """Change the class of ``obj`` to ``cls`` with the class setter (component_paths_5.md: 5.1.8).

    Raises ``TypeError`` if Python does not permit the change.
    """
    object.__dict__["__class__"].__set__(obj, cls)


class _CallHandler(Protocol):
    """What the interception mechanisms need from the tracker (component_paths_5.md: 5.1.3, 5.3.3, 5.5)."""

    def counting_on(self) -> bool:
        """Whether the calls count now (component_paths_5.md: 5.1.3). If not, the mechanisms only pass the call through.

        The value at the end of each call must be the value at its start (plan/step_12.md: 6.3): the hooks read
        it at both points, the class swap and the attribute wrapper only at the start.
        """

    def element_of(self, obj: object) -> object | None:
        """The element whose interception point is the object ``obj``, or ``None`` if the tracker did not intercept
        ``obj``, for example for a copy of an intercepted object (component_paths_5.md: 5.3.3)."""

    def start_call(self, element: object, args: tuple, kwargs: dict) -> object:
        """Start a call of ``element`` with the arguments of the call (component_paths_5.md: 5.5.2).

        Returns the token of the observer for a selected call, or ``_NOT_SELECTED``. An exception passes to the
        caller of the element, and the mechanism then ends no call.
        """

    def end_call(self, token: object, result: object, exception: Exception | None) -> None:
        """End a selected call (component_paths_5.md: 5.5.3). The mechanisms call it exactly once for each token other than
        ``_NOT_SELECTED``, except when a ``BaseException`` that is not an ``Exception`` passes (component_paths_5.md: 5.5.6). It must
        not raise when the call raised: the hooks cannot pass such an exception on, because torch turns it into a
        warning. When the call returned, its exception becomes the exception of the call (component_paths_5.md: 5.5.5)."""


def _run_call(handler: _CallHandler, element: object, call: Callable, args: tuple, kwargs: dict) -> Any:
    """Make one counted call of ``call`` (component_paths_5.md: 5.3.4, 5.4.3).

    Only ``Exception`` is handled: another exception, for example ``KeyboardInterrupt``, passes without an end of
    the call (component_paths_5.md: 5.5.6).
    """
    token = handler.start_call(element, args, kwargs)
    if token is _NOT_SELECTED:
        return call(*args, **kwargs)
    try:
        result = call(*args, **kwargs)
    except Exception as exception:
        handler.end_call(token, None, exception)
        raise
    handler.end_call(token, result, None)
    return result


def _install_hooks(module: Any, element: object, handler: _CallHandler) -> Sized:
    """Intercept the calls of the ``nn.Module`` ``module``, the element ``element``, with hooks
    (component_paths_5.md: 5.2; requirements_CP.md: CP85.1).

    An exception of torch during the registration passes to the caller (component_paths_5.md: 5.1.5). The hooks stay registered
    until the process ends (component_paths_5.md: 5.1.4).

    Returns the entries of the open calls of ``module``, which is empty when no call is open. Only the harness tests use
    it, to check that a call leaves no entry.
    """
    # Entries [exception that sys.exc_info() returned in the pre-hook, token]. Calls of one module are properly
    # nested in one thread, so the stack pairs each forward hook with its pre-hook (component_paths_5.md: 5.2.3). A copy of the
    # module that code makes after this registration keeps these hooks (a shallow copy shares the hook dictionaries, a
    # deep copy has its own dictionaries with the same hooks), so they also run for the calls of the copy. A shallow
    # copy made before this registration shares the hook dictionaries, so the hooks of its own installation also run
    # for the calls of module. Thus both hooks handle only calls of module itself, and skip the others before they
    # push or pop (component_paths_5.md: 5.2.7).
    stack: list[list] = []

    def pre_hook(mod, args, kwargs):
        if mod is not module or not handler.counting_on():
            return None
        # The push comes before the start, so that the forward hook, which torch also calls when the start raises,
        # finds this entry. The token is not known before the start returns, so the entry is mutable.
        entry = [sys.exc_info()[1], _NOT_SELECTED]
        stack.append(entry)
        entry[1] = handler.start_call(element, args, kwargs)
        return None

    def forward_hook(mod, args, kwargs, output):
        # The guard for the empty stack: a global or later prepend=True pre-hook can raise before pre_hook pushes.
        if mod is not module or not stack or not handler.counting_on():
            return None
        exception_before, token = stack.pop()
        if token is _NOT_SELECTED:
            return None
        # torch calls an always_call hook for a raised call inside its `except Exception:` block, without the
        # exception object. The caller can itself handle an exception, so only another exception means that the
        # call raised (component_paths_5.md: 5.2.4; CP85.1.2).
        exception = sys.exc_info()[1]
        if exception is not None and exception is not exception_before:
            # No exception may leave the hook here: torch would turn it into a warning (CP85.1.3).
            handler.end_call(token, None, exception)
            return None
        handler.end_call(token, output, None)
        return None

    module.register_forward_pre_hook(pre_hook, prepend=True, with_kwargs=True)
    module.register_forward_hook(forward_hook, with_kwargs=True, always_call=True)
    return stack


class _SubclassTable:
    """The subclasses of the class swap, one for each original class (component_paths_4.md: 4.1.3.3 and component_paths_5.md: 5.3.2.5; CP85.2.2).

    ``resolve_paths()`` creates the table before a tracker exists, and the tracker takes it over. Thus the overrides
    of its subclasses find the call handler in ``handler`` at call time; while it is ``None``, they only call the
    original ``__call__``.
    """

    def __init__(self) -> None:
        self.handler: _CallHandler | None = None
        # id(cls) -> (cls, subclass or None, reason or None). The entry keeps a strong reference to cls, so that
        # Python cannot give its id to another object. The class is not the key, because a metaclass can override
        # __hash__ and __eq__ (component_paths_3.md: 3.3.3).
        self._entries: dict[int, tuple[type, type | None, str | None]] = {}

    def subclass_of(self, cls: type) -> type:
        """The subclass of the callable class ``cls`` for the class swap (component_paths_5.md: 5.3.2).

        Raises ``TypeError`` with the noted reason if the subclass cannot be made; the reason is noted at the first
        request and given again at each later request.
        """
        entry = self._entries.get(id(cls))
        if entry is None:
            try:
                entry = (cls, _make_subclass(cls, self), None)
            except Exception as exception:
                entry = (cls, None, _exception_text(exception))
            self._entries[id(cls)] = entry
        if entry[1] is None:
            raise TypeError(f"cannot make the class swap subclass of {_class_name(cls)}: {entry[2]}")
        return entry[1]


def _run_swapped_call(table: _SubclassTable, obj: object, call: Callable, args: tuple, kwargs: dict) -> Any:
    """Call ``call``, the original ``__call__`` bound to the class swap object ``obj``, and count the call if the call
    handler of ``table`` counts now and intercepted ``obj`` (component_paths_5.md: 5.3.3, 5.3.4)."""
    handler = table.handler
    element = handler.element_of(obj) if handler is not None and handler.counting_on() else None
    if element is None:
        return call(*args, **kwargs)
    return _run_call(handler, element, call, args, kwargs)


class _CallOverride:
    """The override of a class swap subclass whose original ``__call__`` is not a plain function, for example a static
    method, a class method or a callable object without ``__get__`` (component_paths_5.md: 5.3.2.4).

    A read on a class gives the original ``__call__`` bound without an object. A read on an object gives a function that
    calls the original ``__call__`` bound to the object, with the signature of that bound value, which is the signature
    of ``obj.__call__`` without the class swap. Limits: known_limitations.md: 49.
    """

    def __init__(self, cls: type, declaration: object, table: _SubclassTable) -> None:
        self._cls = cls
        self._declaration = declaration
        # The __get__ that a call uses, as (class, value), or None. The value can be None too, and the call then raises.
        self._binder = _find_in_mro(type(declaration), "__get__")
        self._table = table

    def __get__(self, obj: object, owner: type | None = None) -> Any:
        # This is how Python calls the first __call__ of the MRO without the swap: bound by the __get__ of its type,
        # with the type of the object, cls, as the owner, or, if that type has no __get__, as it is, without the
        # object (_facts/class-swap-call-descriptors.md).
        bound = self._declaration if self._binder is None else self._binder[1](self._declaration, obj, self._cls)
        if obj is None:
            return bound
        table = self._table

        # Each read makes a new function, because the function holds obj as the identity of the element (component_paths_5.md: 5.3.3). This holds also where the bound value is the same for all objects, as for a static method or a
        # callable object without __get__.
        def call(*args, **kwargs):
            return _run_swapped_call(table, obj, bound, args, kwargs)

        # inspect.signature follows __wrapped__ to the bound value (CP85.2.1). functools.wraps is not used: it copies
        # names that a function can refuse, for example a __name__ that is not a str, and the __signature__ of the
        # function of a bound method, which holds the receiver (_facts/wraps-metadata-pitfalls.md).
        call.__wrapped__ = bound
        return call


def _make_subclass(cls: type, table: _SubclassTable) -> type:
    """Make the class swap subclass of ``cls`` whose override finds the call handler in ``table``.

    Raises ``TypeError`` if the made class would not intercept the calls (component_paths_5.md: 5.3.2.6). Another
    exception of the creation passes to the caller.
    """
    # The declaration that a call of an object of cls uses. A read of cls.__call__ can give another object, because the
    # metaclass can override it, and isinstance() accepts an object that gives the function type as its __class__
    # (_facts/swap-call-lookup.md).
    _, declaration = _find_in_mro(cls, "__call__")
    if type(declaration) is types.FunctionType:
        # A plain function gets a function override, because the descriptor makes a new function at each call.
        # functools.wraps keeps the signature of the original __call__ for inspect.signature (CP85.2.1).
        @functools.wraps(declaration)
        # self is positional-only, so that a keyword argument named self still reaches the original __call__.
        def __call__(self, /, *args, **kwargs):
            # Each call looks up __call__ again, as Python does, because code can replace it on cls after the class swap.
            _, current = _find_in_mro(cls, "__call__")
            return _run_swapped_call(table, self, functools.partial(current, self), args, kwargs)

        override = __call__
    else:
        override = _CallOverride(cls, declaration, table)

    # The call of the metaclass of cls makes the subclass as a class statement with the base cls does, except that it
    # does not run __prepare__ (component_paths_5.md: 5.3.2.1). The names of cls keep the lookups of the class by name, and the
    # empty __slots__ keeps the memory layout of the original class (component_paths_5.md: 5.3.2.2-5.3.2.3).
    namespace = {
        "__module__": cls.__module__,
        "__qualname__": cls.__qualname__,
        "__slots__": (),
        "__call__": override,
    }
    subclass = type(cls)(cls.__name__, (cls,), namespace)
    # The metaclass or __init_subclass__ of cls can give another result than the requested class
    # (_facts/swap-missing-override.md). The comparison uses `is`, because a metaclass can override __eq__.
    if subclass is cls or not any(base is cls for base in _mro(subclass)):
        raise TypeError("the metaclass did not return a new subclass")
    found = _find_in_mro(subclass, "__call__")
    if found is None or found[1] is not override:
        raise TypeError("the calls of the new subclass do not reach its override of __call__")
    return subclass


def _install_class_swap(obj: object, table: _SubclassTable, handler: _CallHandler) -> None:
    """Intercept the calls of ``obj`` with a class swap (component_paths_5.md: 5.3; CP85.2).

    ``handler`` becomes the handler of ``table``; a table serves one handler only. An exception of the subclass
    creation or of the change of the class passes to the caller.
    """
    if table.handler is None:
        table.handler = handler
    elif table.handler is not handler:
        raise ValueError("the subclass table already serves another call handler")
    _set_class(obj, table.subclass_of(type(obj)))


def _make_attribute_wrapper(original: Callable, element: object, handler: _CallHandler | None = None) -> Callable:
    """Make the attribute wrapper of the original value ``original`` (component_paths_5.md: 5.4; CP85.3).

    With ``handler`` ``None``, for example for the attribute test of component_paths_4.md: 4.2.4.3, the wrapper only calls the
    original value.
    """

    # functools.wraps keeps the signature of the original value for inspect.signature, and its names and attributes
    # (component_paths_5.md: 5.4.2).
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if handler is None or not handler.counting_on():
            return original(*args, **kwargs)
        return _run_call(handler, element, original, args, kwargs)

    # A bound method passes on the attributes of its function, also a __signature__ that holds self, and
    # inspect.signature stops at a __signature__ before it follows __wrapped__. Without the copy, inspect.signature
    # finds the signature of the original value through __wrapped__ (_facts/wraps-metadata-pitfalls.md).
    wrapper.__dict__.pop("__signature__", None)
    return wrapper


def _ignores_the_reading_object(owner: object, name: str) -> bool:
    """Whether ``owner`` is a class that defines its attribute ``name`` so that a read through an object of the class
    does not pass this object to the call (component_paths_5.md: 5.4.2).

    A plain function there gets the object as one more argument, so the wrapper of such an attribute must be a static
    method. The limits of this rule are in known_limitations.md: 51.
    """
    if not issubclass(type(owner), type):
        return False
    found = _find_in_mro(owner, name)
    if found is None:
        # For example a method of the metaclass, which objects of the class do not have.
        return False
    kind = type(found[1])
    # A class method that a C type defines, for example dict.fromkeys, is no classmethod object
    # (_facts/class-owner-c-classmethod.md).
    binds_no_object = issubclass(kind, (staticmethod, classmethod, types.ClassMethodDescriptorType))
    return binds_no_object or _find_in_mro(kind, "__get__") is None


def _install_attribute_wrapper(
    owner: object, name: str, original: Callable, element: object, handler: _CallHandler
) -> Callable:
    """Write the attribute wrapper of ``original`` to the attribute ``name`` of ``owner``, and return the wrapper
    (component_paths_5.md: 5.4.2)."""
    wrapper = _make_attribute_wrapper(original, element, handler)
    _base_set(owner, name, staticmethod(wrapper) if _ignores_the_reading_object(owner, name) else wrapper)
    return wrapper


class Mechanism(enum.Enum):
    """The mechanism that intercepts the calls of a tracked element (component_paths_5.md: 5.2-5.4).

    It also gives the rule of the element (CP15): ``HOOKS`` and ``CLASS_SWAP`` belong to the object rule,
    ``ATTRIBUTE_WRAPPER`` belongs to the attribute rule.
    """

    HOOKS = "hooks"
    CLASS_SWAP = "class_swap"
    ATTRIBUTE_WRAPPER = "attribute_wrapper"


@dataclass(eq=False)
class TrackedElement:
    """A tracked element: one interception point, which several paths can reach (component_paths_3.md: 3.3; CP85.4).

    One ``PathResolution`` has one ``TrackedElement`` for each identity, so ``is`` compares elements by their
    identity. A ``TrackedElement`` compares and hashes by its own identity, so it can be a key, and no ``__eq__`` or
    ``__hash__`` of a model object runs.

    ``obj`` is the object of the element; for the attribute rule, it is the original value
    (component_paths_5.md: 5.4.1). ``owner`` and ``name`` are the owner object and the attribute name for the
    attribute rule, and ``None`` for the object rule. ``parent`` is the parent of the element, or ``None`` if it has
    none (component_paths_3.md: 3.4). The references keep the objects alive.
    """

    # The model objects are not in the repr, because the repr of a module can have thousands of lines.
    obj: Any = field(repr=False)
    mechanism: Mechanism
    owner: object | None = field(default=None, repr=False)
    name: str | None = None
    parent: "TrackedElement | None" = None


@dataclass(frozen=True)
class ResolvedElement:
    """One element of one resolved path: ``parsed`` as the path writes it, ``obj``, the object that this path reached,
    and ``tracked``, which is ``None`` if ``obj`` is not callable (component_paths_3.md: 3.1.4).

    For the attribute rule, ``obj`` can be another object than ``tracked.obj``: each read of a method gives a new bound
    method, and paths with the same identity share ``tracked``. The original value is ``tracked.obj``.
    """

    parsed: PathElement
    # Not in the repr, as the model objects of TrackedElement, and not in the comparison and the hash, which would run
    # __eq__ and __hash__ of a model object (CP85.4).
    obj: Any = field(repr=False, compare=False)
    tracked: TrackedElement | None


@dataclass(frozen=True)
class PathResolution:
    """The result of ``resolve_paths()`` (component_paths_4.md: 4.1.3).

    Each case is either in ``errors`` or in ``paths``. ``errors`` maps the case identifier of each case with a path
    error to the reason. ``paths`` maps each other case identifier to the elements of its path, in the order of the case
    identifiers.
    """

    errors: dict[str, str]
    paths: dict[str, tuple[ResolvedElement, ...]]
    _subclass_table: _SubclassTable = field(repr=False)


class _PathError(Exception):
    """A path error of one path. The message is the reason (component_paths_4.md: 4.5)."""


def _class_swap_refusal(obj: object, table: _SubclassTable) -> str | None:
    """Make the class swap test of the callable object ``obj`` (component_paths_4.md: 4.2.4.2).

    Returns ``None`` if the object rule applies, and otherwise why not. ``obj`` has its original class afterwards. An
    exception of the undo passes to the caller.
    """
    cls = type(obj)
    try:
        subclass = table.subclass_of(cls)
    except Exception as exception:
        # The message names the step and the exception that stopped it.
        return str(exception)
    try:
        _set_class(obj, subclass)
    except Exception as exception:
        return f"the change of the class raised {_exception_text(exception)}"
    finally:
        if type(obj) is not cls:
            _set_class(obj, cls)
    return None


def _attribute_wrapper_refusal(previous: object, owner: object, name: str, obj: Any) -> str | None:
    """Make the attribute test (component_paths_4.md: 4.2.4.3) of the object ``obj``, which the path reads as the
    attribute ``name`` of ``previous`` and whose owner object is ``owner``.

    Returns ``None`` if the attribute rule applies, and otherwise why not. The instance dictionary of ``owner`` has its
    original state under the key ``name`` afterwards (exceptions: known_limitations.md: 50). An exception of the undo
    passes to the caller.
    """
    try:
        noted = _own_value(owner, name)
    except Exception as exception:
        return (
            f"the owner object refuses the wrapper: the read of its instance dictionary raised "
            f"{_exception_text(exception)}"
        )
    # The first class that defines the name decides, as in the attribute lookup of Python. A write to a property, a
    # slot or a similar object would run its code and not go into the instance dictionary (CP85.3).
    found = _find_in_mro(type(owner), name)
    if found is not None:
        cls, kind = found[0], type(found[1])
        if _find_in_mro(kind, "__set__") is not None or _find_in_mro(kind, "__delete__") is not None:
            return (
                f"the owner object refuses the wrapper: its class {_class_name(cls)} defines the attribute with an "
                f"object of the type {_class_name(kind)}, which has __set__ or __delete__"
            )
    try:
        wrapper = _make_attribute_wrapper(obj, None)
    except Exception as exception:
        return f"the creation of the wrapper raised {_exception_text(exception)}"

    failures = []
    step = "the write of the wrapper"
    try:
        _base_set(owner, name, wrapper)
        step = "the check of the instance dictionary after the write"
        if _own_value(owner, name) is not wrapper:
            failures.append("after the write, the instance dictionary of the owner object does not hold the wrapper")
        # On previous and not on owner: only this read shows that the path leads to the wrapper
        # (component_paths_4.md: 4.2."Reason for the read through the path").
        step = "the read through the path"
        if getattr(previous, name) is not wrapper:
            failures.append("the read through the path does not return the wrapper")
    except Exception as exception:
        failures.append(f"{step} raised {_exception_text(exception)}")
    finally:
        # Also after an exception of the write, which can come after the change. The undo does not write into the
        # dictionary itself, because the dictionary of a class is read-only.
        if _own_value(owner, name) is not noted:
            if noted is _NO_KEY:
                _base_delete(owner, name)
            else:
                _base_set(owner, name, noted)
            if _own_value(owner, name) is not noted:
                raise RuntimeError(
                    f"the undo of the attribute test did not restore the attribute {name} of an object of the type "
                    f"{_class_name(type(owner))}"
                )
    return ", and ".join(failures) or None


def _object_of(element: PathElement, previous: object, *, first: bool) -> Any:
    """The object of ``element`` (component_paths_4.md: 4.2.1-4.2.2).

    ``previous`` is the object of the element before it, or the runner model object for the ``first`` element. Raises
    ``_PathError`` if there is no such object.
    """
    try:
        obj = getattr(previous, element.name)
    except Exception as exception:
        raise _PathError(
            f"CP140: element {element.text}: the read of the attribute {element.name} raised "
            f"{_exception_text(exception)}"
        )
    if first and obj is None:
        raise _PathError(
            f"CP40: element {element.text}: the attribute {element.name} of the runner model object holds None"
        )
    for index in element.indexes:
        # type(obj), because isinstance() also reads the __class__ that the object gives, which can name another class
        # or raise (_facts/moduledict-proxy-index.md).
        is_module_dict = issubclass(type(obj), torch.nn.ModuleDict)
        if not is_module_dict and not re.fullmatch("-?[0-9]+", index):
            raise _PathError(
                f"CP30: element {element.text}: [{index}] is not an integer, and it indexes an object of the type "
                f"{_class_name(type(obj))}, which is not an nn.ModuleDict"
            )
        try:
            # int() is inside the try, because it refuses a text with more digits than a limit of Python.
            obj = obj[index if is_module_dict else int(index)]
        except Exception as exception:
            raise _PathError(f"CP140: element {element.text}: the index [{index}] raised {_exception_text(exception)}")
    return obj


def _track(element: PathElement, previous: object, obj: Any, table: _SubclassTable) -> TrackedElement:
    """Find the rule of the callable object ``obj`` of ``element`` (component_paths_4.md: 4.2.4), and make its tracked
    element.

    Raises ``_PathError`` if no rule applies.
    """
    # Both type checks use type(obj), because isinstance() also accepts an object that gives another class as its
    # __class__. Hooks on such an object do not get its calls (_facts/module-proxy-misses-hooks.md).
    if issubclass(type(obj), torch.nn.Module):
        return TrackedElement(obj, Mechanism.HOOKS)
    class_swap_refusal = _class_swap_refusal(obj, table)
    if class_swap_refusal is None:
        return TrackedElement(obj, Mechanism.CLASS_SWAP)
    if element.indexes:
        attribute_refusal = "not possible, because the element ends with an index"
    else:
        # The owner object of component_paths_3.md: 3.2.
        owner = obj.__self__ if type(obj) is types.MethodType else previous
        attribute_refusal = _attribute_wrapper_refusal(previous, owner, element.name, obj)
        if attribute_refusal is None:
            return TrackedElement(obj, Mechanism.ATTRIBUTE_WRAPPER, owner, element.name)
    raise _PathError(
        f"CP15: element {element.text}: no rule applies to its object of the type {_class_name(type(obj))}; "
        f"class swap test: {class_swap_refusal}; attribute test: {attribute_refusal}"
    )


def _resolve_elements(
    root: object,
    elements: tuple[PathElement, ...],
    table: _SubclassTable,
    tracked_elements: dict[tuple[int, str | None], TrackedElement],
) -> tuple[ResolvedElement, ...]:
    """Go through the elements of one path from left to right (component_paths_4.md: 4.2).

    ``tracked_elements`` holds the tracked elements of the paths without a path error of this stage by their identity;
    the function adds the new ones. Raises ``_PathError`` at the first path error, and then adds none: an element of a
    wrong path can hold another original value than a valid path with the same identity reaches.
    """
    new_elements: dict[tuple[int, str | None], TrackedElement] = {}
    # ChainMap writes only into its first mapping.
    known_elements = ChainMap(new_elements, tracked_elements)
    resolved = []
    previous = root
    for position, element in enumerate(elements):
        obj = _object_of(element, previous, first=position == 0)
        tracked = None
        if callable(obj):
            tracked = _track(element, previous, obj, table)
            # The entry keeps the object of its id() alive (component_paths_3.md: 3.3.3). None is no attribute name,
            # so a key of the object rule never equals a key of the attribute rule.
            interception_object = tracked.owner if tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER else obj
            key = (id(interception_object), tracked.name)
            tracked = known_elements.setdefault(key, tracked)
        elif element.call_number is not None or position == len(elements) - 1:
            role = "it has a call number" if element.call_number is not None else "it is the last element"
            raise _PathError(
                f"CP50: element {element.text}: {role}, but its object of the type {_class_name(type(obj))} is not "
                f"callable"
            )
        resolved.append(ResolvedElement(element, obj, tracked))
        previous = obj
    tracked_elements.update(new_elements)
    return tuple(resolved)


def _fix_parents(
    case_id: str,
    elements: tuple[ResolvedElement, ...],
    fixed: dict[TrackedElement, tuple[TrackedElement | None, str]],
) -> None:
    """Fix the parents of the tracked elements of the path ``case_id`` that have no fixed parent yet
    (component_paths_4.md: 4.3; CP80.5).

    ``fixed`` maps each element with a fixed parent to this parent, or ``None`` for no parent, and to the case
    identifier of the path that fixed it. Raises ``_PathError`` if an element has another fixed parent, and then fixes
    no parent.
    """
    new: dict[TrackedElement, tuple[TrackedElement | None, str]] = {}
    # ChainMap writes only into its first mapping. The entries of this path must also be visible here: a path can reach
    # one element two times, and then gives it two parents.
    known = ChainMap(new, fixed)
    parent = None
    for element in elements:
        if element.tracked is None:
            continue
        fixed_parent, fixing_case_id = known.setdefault(element.tracked, (parent, case_id))
        if fixed_parent is not parent:
            # The last part of the reason is for a path that conflicts with itself: no configuration can test it.
            raise _PathError(
                f"CP80.5: element {element.parsed.text}: the path {fixing_case_id!r} already gave it another parent; "
                f"another configuration can test this path, unless the path itself gives the element two parents"
            )
        parent = element.tracked
    fixed.update(new)
    for tracked, (parent, _) in new.items():
        tracked.parent = parent


def _overlap(first: tuple[int | None, ...], second: tuple[int | None, ...]) -> bool:
    """Whether two paths with the same last element overlap (component_paths_4.md: 4.4.3; CP120).

    The arguments are the call numbers of the tracked elements of each path. Equal positions belong to the same element,
    because each element has one parent (component_paths_4.md: 4.4.2).
    """
    return all(a is None or b is None or a == b for a, b in zip(first, second, strict=True))


def _overlap_errors(paths: dict[str, tuple[ResolvedElement, ...]]) -> dict[str, str]:
    """The reasons of the paths of ``paths`` that overlap another one (component_paths_4.md: 4.4). The parents of
    all elements are fixed."""
    # The last element of a path is always tracked (component_paths_3.md: 3.1.5).
    groups: dict[TrackedElement, dict[str, tuple[int | None, ...]]] = {}
    for case_id, elements in paths.items():
        call_numbers = tuple(element.parsed.call_number for element in elements if element.tracked is not None)
        groups.setdefault(elements[-1].tracked, {})[case_id] = call_numbers

    errors = {}
    for group in groups.values():
        for case_id, call_numbers in group.items():
            others = [
                repr(other_id)
                for other_id, other_numbers in group.items()
                if other_id != case_id and _overlap(call_numbers, other_numbers)
            ]
            if others:
                errors[case_id] = (
                    f"CP120: element {paths[case_id][-1].parsed.text}: the path overlaps {', '.join(others)}; "
                    f"with each of them, no element has different call numbers in both paths"
                )
    return errors


def resolve_paths(root: object, case_ids: Sequence[str]) -> PathResolution:
    """Resolve the component paths ``case_ids`` on the runner model object ``root``: find the rule and the parent of
    each callable element, and the paths that overlap (component_paths_4.md: 4.1-4.4).

    ``case_ids`` are in the order of ``components``. The function changes objects of the model to test the rules, and
    undoes each change at once (exceptions: known_limitations.md: 50). An exception that is not a path error
    passes to the caller: the ``ValueError`` of ``parse_component_path()`` for a wrong case identifier, and an
    exception of an undo (component_paths_4.md: 4.1.6).
    """
    table = _SubclassTable()
    tracked_elements: dict[tuple[int, str | None], TrackedElement] = {}
    errors = {}
    resolved = {}
    for case_id in case_ids:
        elements = parse_component_path(case_id).elements
        try:
            resolved[case_id] = _resolve_elements(root, elements, table, tracked_elements)
        except _PathError as error:
            errors[case_id] = str(error)

    fixed: dict[TrackedElement, tuple[TrackedElement | None, str]] = {}
    with_parents = {}
    for case_id, elements in resolved.items():
        try:
            _fix_parents(case_id, elements, fixed)
        except _PathError as error:
            errors[case_id] = str(error)
        else:
            with_parents[case_id] = elements

    overlap_errors = _overlap_errors(with_parents)
    errors.update(overlap_errors)
    paths = {case_id: elements for case_id, elements in with_parents.items() if case_id not in overlap_errors}
    return PathResolution(errors, paths, table)


class CallObserver(Protocol):
    """What gets the selected calls of a ``CallTracker`` (component_paths_5.md: 5.5)."""

    def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) -> object:
        """A call that the case ``case_id`` selects starts, with the arguments ``args`` and ``kwargs``.

        Returns a token for ``call_ended()``, which can be ``None``. It must not raise.
        """

    def call_ended(self, token: object, result: object, exception: Exception | None) -> None:
        """The call for which ``call_started()`` returned ``token`` returned ``result``, or raised ``exception``.

        It must not raise when the call raised. When the call returned, an exception of this method becomes the
        exception of the call. There is no ``call_ended()`` for a call that ends with a ``BaseException`` that is not
        an ``Exception`` (component_paths_5.md: 5.5.6).
        """


@dataclass(frozen=True)
class InterceptionRecord:
    """How the tracker intercepts one element (component_paths_5.md: 5.6). The fields hold the texts of the rank log."""

    call_rule: str
    mechanism: str
    element: str
    cases: tuple[str, ...]


@dataclass(eq=False)
class _Counter:
    """The call counter of one tracked element (component_paths_6.md: 6.1)."""

    value: int = 0
    # The counters of the children of the element (component_paths_3.md: 3.4.3).
    children: list["_Counter"] = field(default_factory=list)
    # The cases whose last element this is, the only ones that can select its calls (component_paths_6.md: 6.2.2).
    cases: list["_Case"] = field(default_factory=list)

    def count_call(self) -> None:
        self.value += 1
        self._reset_descendants()

    def _reset_descendants(self) -> None:
        # The recursion ends, because the parents form no cycle (component_paths_4.md: 4.3.7).
        for child in self.children:
            child.value = 0
            child._reset_descendants()


@dataclass(frozen=True, eq=False)
class _Case:
    """One case, with each element of its path and the counter of the element, or ``None`` if it is not callable."""

    case_id: str
    elements: tuple[tuple[PathElement, _Counter | None], ...]

    def selects_call(self) -> bool:
        """Whether the case selects the current call of its last element (component_paths_6.md: 6.2.1)."""
        # An element that is not callable has no call number (CP50).
        return all(
            element.call_number is None or element.call_number == counter.value for element, counter in self.elements
        )

    def call_id(self) -> str:
        """The call identifier of the current call of the last element (component_paths_6.md: 6.3.1)."""
        return ".".join(
            element.text if counter is None else f"{element.text}:{counter.value}" for element, counter in self.elements
        )


class _CountingHandler:
    """The ``_CallHandler`` of a ``CallTracker``. The element that the mechanisms pass on is its ``_Counter``.

    It is not a part of ``CallTracker``, so that the users of the tracker do not see the operations of the mechanisms.
    """

    def __init__(self, observer: CallObserver) -> None:
        self.counting = False
        self._observer = observer
        # id(obj) -> (obj, counter). The entry keeps obj alive, so that Python cannot give its id to another object
        # (component_paths_3.md: 3.3.3).
        self._swapped_objects: dict[int, tuple[object, _Counter]] = {}

    def add_swapped_object(self, obj: object, counter: _Counter) -> None:
        """Make ``element_of()`` find ``obj``. The other mechanisms hold their counter and need no entry."""
        self._swapped_objects[id(obj)] = (obj, counter)

    def counting_on(self) -> bool:
        return self.counting

    def element_of(self, obj: object) -> _Counter | None:
        entry = self._swapped_objects.get(id(obj))
        return None if entry is None else entry[1]

    def start_call(self, element: _Counter, args: tuple, kwargs: dict) -> object:
        element.count_call()
        selecting = [case for case in element.cases if case.selects_call()]
        if not selecting:
            return _NOT_SELECTED
        if len(selecting) > 1:
            # The path checks exclude this (component_paths_4.md: 4.4.6).
            case_ids = ", ".join(repr(case.case_id) for case in selecting)
            raise RuntimeError(f"defect of the call tracker: several cases select one call: {case_ids}")
        case = selecting[0]
        return self._observer.call_started(case.case_id, case.call_id(), args, kwargs)

    def end_call(self, token: object, result: object, exception: Exception | None) -> None:
        self._observer.call_ended(token, result, exception)


def _installation_order(elements: Iterable[TrackedElement]) -> list[TrackedElement]:
    """``elements`` in an order in which an attribute wrapper on an original value, for example on a function, comes
    before the wrapper of this original value, because the latter gets a copy of the attributes
    (component_paths_5.md: 5.1.1).

    Wrappers of original values that hold each other have no such order; they come in any order among themselves.
    """
    elements = list(elements)
    by_owner: dict[int, list[TrackedElement]] = {}
    for element in elements:
        if element.mechanism is Mechanism.ATTRIBUTE_WRAPPER:
            by_owner.setdefault(id(element.owner), []).append(element)

    ordered = []
    visited = set()

    # A depth-first walk and not a sort by the position in the paths, because one object can be the original value of
    # several elements at different positions.
    def visit(element: TrackedElement) -> None:
        if element in visited:
            return
        visited.add(element)
        if element.mechanism is Mechanism.ATTRIBUTE_WRAPPER:
            for attribute in by_owner.get(id(element.obj), ()):
                visit(attribute)
        ordered.append(element)

    for element in elements:
        visit(element)
    return ordered


class CallTracker:
    """Intercepts the calls of the tracked elements of ``resolution``, counts them, and reports the calls that a case
    selects to ``observer`` (component_paths_5.md: 5 and component_paths_6.md: 6).

    The constructor installs the interceptions, and they stay until the process ends (component_paths_5.md: 5.1.4). A
    ``PathResolution`` serves one tracker only. All calls must come from one thread (component_paths_5.md: 5.1.6). An
    exception of torch during the registration of a hook passes to the caller.
    """

    def __init__(self, resolution: PathResolution, observer: CallObserver) -> None:
        self._paths = resolution.paths
        # In the order in which the elements first appear in the paths, so a parent comes before its children.
        counters: dict[TrackedElement, _Counter] = {}
        for case_id, elements in self._paths.items():
            for element in elements:
                tracked = element.tracked
                if tracked is None or tracked in counters:
                    continue
                counters[tracked] = _Counter()
                if tracked.parent is not None:
                    counters[tracked.parent].children.append(counters[tracked])
            # None is no key of counters, so an element that is not callable gets no counter.
            case = _Case(case_id, tuple((element.parsed, counters.get(element.tracked)) for element in elements))
            counters[elements[-1].tracked].cases.append(case)

        self._handler = _CountingHandler(observer)
        for tracked in _installation_order(counters):
            self._install(tracked, counters[tracked], resolution._subclass_table)

    def _install(self, tracked: TrackedElement, counter: _Counter, table: _SubclassTable) -> None:
        match tracked.mechanism:
            case Mechanism.HOOKS:
                _install_hooks(tracked.obj, counter, self._handler)
            case Mechanism.CLASS_SWAP:
                self._handler.add_swapped_object(tracked.obj, counter)
                _install_class_swap(tracked.obj, table, self._handler)
            case Mechanism.ATTRIBUTE_WRAPPER:
                _install_attribute_wrapper(tracked.owner, tracked.name, tracked.obj, counter, self._handler)

    @contextlib.contextmanager
    def counting(self) -> Iterator[None]:
        """Count and report the calls inside this context only (component_paths_5.md: 5.1.3).

        Use it only around the run of the runner. It must not start or end during a call of a tracked element, because
        the mechanisms need the same counting state at the start and at the end of each call. It must not be nested,
        because the end of the inner context turns counting off.
        """
        self._handler.counting = True
        try:
            yield
        finally:
            self._handler.counting = False

    def interception_records(self) -> list[InterceptionRecord]:
        """One record for each intercepted element, in the order in which the elements first appear in the paths
        (component_paths_5.md: 5.6)."""
        # The path up to the element, as the first path with the element writes it, and the cases of the element.
        found: dict[TrackedElement, tuple[str, list[str]]] = {}
        for case_id, elements in self._paths.items():
            for position, element in enumerate(elements):
                if element.tracked is not None:
                    path = ".".join(before.parsed.text for before in elements[: position + 1])
                    found.setdefault(element.tracked, (path, []))[1].append(case_id)
        return [
            InterceptionRecord(
                call_rule="attribute" if tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER else "object",
                mechanism=tracked.mechanism.value,
                element=path,
                cases=tuple(case_ids),
            )
            for tracked, (path, case_ids) in found.items()
        ]

    def replay_target(self, case_id: str) -> Callable:
        """What a replay of the case ``case_id`` calls with the saved arguments (component_paths_5.md: 5.7): the module,
        the object of the class swap, or the original value of the attribute. The case has no path error."""
        return self._paths[case_id][-1].tracked.obj
