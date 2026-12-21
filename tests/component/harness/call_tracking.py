"""Path checks at the rank, interception, counters, selection and call identifiers (component_paths_4.md: 4, component_paths_5.md: 5, and component_paths_6.md: 6).

The interception mechanisms (component_paths_5.md: 5.2-5.4) reach the tracker only through the call handler
(``_CallHandler``), so that they can be tested without the counters and the selection.

Benchmark scripts can reuse this module (HL100): it reads and writes no rank logs and no data files, and it does not
use pytest (component_paths_1.md: 1.4).
"""

import functools
import inspect
import sys
import types
from typing import Any, Callable, Protocol


_NOT_SELECTED = object()
"""The token that ``_CallHandler.start_call()`` returns for a call that no case selects.

It is a private object and not ``None``, because an observer can return ``None`` as its token (component_paths_5.md: 5.2.3).
"""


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


def _install_hooks(module: Any, element: object, handler: _CallHandler) -> None:
    """Intercept the calls of the ``nn.Module`` ``module``, the element ``element``, with hooks (component_paths_5.md: 5.2; CP85.1).

    An exception of torch during the registration passes to the caller (component_paths_5.md: 5.1.5). The hooks stay registered
    until the process ends (component_paths_5.md: 5.1.4).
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
        # __hash__ and __eq__ (component_paths_3.md: 3.3.3). Only the text of a failure is kept: a stored exception would keep the
        # frames of the failed creation alive (_facts/stored-exception-keeps-locals.md).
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
                entry = (cls, None, f"{type(exception).__name__}: {exception}")
            self._entries[id(cls)] = entry
        if entry[1] is None:
            raise TypeError(f"cannot make the class swap subclass of {cls.__qualname__}: {entry[2]}")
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

    A read on a class gives what a read of ``__call__`` on the original class gives. A read on an object gives a
    function that calls the original ``__call__`` bound to the object, with the signature of that bound value.
    """

    def __init__(self, cls: type, declaration: object, table: _SubclassTable) -> None:
        self._cls = cls
        self._declaration = declaration
        self._bind = getattr(type(declaration), "__get__", None)
        self._table = table

    def __get__(self, obj: object, owner: type | None = None) -> Any:
        # This is how Python calls the first __call__ of the MRO without the swap: bound by the __get__ of its type,
        # with the type of the object, cls, as the owner, or, if that type has no __get__, as it is, without the
        # object (_facts/class-swap-call-descriptors.md).
        bound = self._declaration if self._bind is None else self._bind(self._declaration, obj, self._cls)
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
    """Make the class swap subclass of ``cls`` whose override finds the call handler in ``table``."""
    declaration = inspect.getattr_static(cls, "__call__")
    if isinstance(declaration, types.FunctionType):
        # A plain function gets a function override, because the descriptor makes a new function at each call.
        # functools.wraps keeps the signature of the original __call__ for inspect.signature (CP85.2.1).
        @functools.wraps(cls.__call__)
        # self is positional-only, so that a keyword argument named self still reaches the original __call__.
        def __call__(self, /, *args, **kwargs):
            return _run_swapped_call(table, self, functools.partial(cls.__call__, self), args, kwargs)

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
    return type(cls)(cls.__name__, (cls,), namespace)


def _install_class_swap(obj: object, table: _SubclassTable, handler: _CallHandler) -> None:
    """Intercept the calls of ``obj`` with a class swap (component_paths_5.md: 5.3; CP85.2).

    ``handler`` becomes the handler of ``table``; a table serves one handler only. An exception of the subclass
    creation or of the assignment of ``__class__`` passes to the caller.
    """
    if table.handler is None:
        table.handler = handler
    elif table.handler is not handler:
        raise ValueError("the subclass table already serves another call handler")
    obj.__class__ = table.subclass_of(type(obj))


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


def _install_attribute_wrapper(
    owner: object, name: str, original: Callable, element: object, handler: _CallHandler
) -> Callable:
    """Set the attribute wrapper of ``original`` as the attribute ``name`` of ``owner``, and return the wrapper
    (component_paths_5.md: 5.4.2)."""
    wrapper = _make_attribute_wrapper(original, element, handler)
    setattr(owner, name, wrapper)
    return wrapper
