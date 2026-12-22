"""Fake runner model objects and fake owner objects for the tests of the path checks and of the call tracker.

Each function makes new objects and new classes where a test can change them, so that the tests do not share state. The
fakes hold no weights and need no model.
"""

import functools
import inspect
import types
from typing import Any, Callable

import torch


def function(x: Any = 1) -> Any:
    """A plain function: Python cannot make a subclass of its class, so it gets the attribute rule."""
    return x


class Block(torch.nn.Module):
    def forward(self, x):
        return x + 1


class Transformer(torch.nn.Module):
    """A module with an ``nn.ModuleList`` and an ``nn.ModuleDict``. The keys of the latter have only digits, except
    ``last``, and its key ``0`` is not at the position 0."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(3))
        self.keyed_blocks = torch.nn.ModuleDict({"1": Block(), "0": Block(), "last": Block()})

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class Vae(torch.nn.Module):
    """A module on which code replaced the method ``decode`` with a plain function, as xDiT does
    (component_paths_3.md: 3.2."Examples".1)."""

    def __init__(self) -> None:
        super().__init__()
        original = self.decode

        def decode_guard(x):
            return original(x)

        self.decode = decode_guard

    def encode(self, x):
        return x - 1

    def decode(self, x):
        return x + 1


class Scheduler:
    """An object that is not callable, with a method."""

    def step(self, x):
        return x + 1


class Pipeline:
    """A callable object that is not a module. ``components`` become its attributes."""

    def __init__(self, **components: Any) -> None:
        vars(self).update(components)

    def __call__(self, x):
        for _ in range(2):
            x = self.scheduler.step(self.transformer(x))
        return self.vae.decode(x)


def runner_model() -> types.SimpleNamespace:
    """A fake runner model object: ``pipe`` and ``second_pipe``, which hold the same transformer, and ``refiner_pipe``,
    which holds ``None``. Besides its components, ``pipe`` holds functions of several kinds and containers of them.
    """
    transformer = Transformer()
    pipe = Pipeline(
        transformer=transformer,
        vae=Vae(),
        scheduler=Scheduler(),
        callback=function,
        partial=functools.partial(function, 2),
        builtin=len,
        block_list=[Block(), Block()],
        block_tuple=(Block(), Block(), Block()),
        block_mapping={"first": Block()},
        block_mapping_list=[{"first": Block()}],
        functions=[function],
    )
    second_pipe = Pipeline(transformer=transformer, vae=Vae(), scheduler=Scheduler())
    return types.SimpleNamespace(pipe=pipe, second_pipe=second_pipe, refiner_pipe=None)


class GetattrForwarder:
    """A wrapper object that forwards the reads of unknown attributes to ``wrapped``, as an xDiT pipeline wrapper
    does (component_paths_3.md: 3.2."Examples".3)."""

    def __init__(self, wrapped: object) -> None:
        self.wrapped = wrapped

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


def slots_owner(value: Callable) -> object:
    """An owner whose attribute ``fn`` is a slot; it also has an instance dictionary."""

    class SlotsOwner:
        __slots__ = ("fn", "__dict__")

    owner = SlotsOwner()
    owner.fn = value
    return owner


def slots_only_owner(value: Callable) -> object:
    """An owner without an instance dictionary. Its attribute ``fn`` is an attribute of the class."""

    class SlotsOnlyOwner:
        __slots__ = ()
        fn = staticmethod(value)

    return SlotsOnlyOwner()


def descriptor_owner(value: Callable, method: str) -> object:
    """An owner whose class defines the attribute ``fn`` with an object that has ``__get__`` and only ``method`` of
    ``__set__`` and ``__delete__``."""

    def refuse(self, *args):
        raise AssertionError(f"{method} called")

    descriptor_class = type("Descriptor", (), {"__get__": lambda self, obj, cls=None: value, method: refuse})
    return type("DescriptorOwner", (), {"fn": descriptor_class()})()


def property_owner(value: Callable) -> object:
    """An owner whose attribute ``fn`` is a property with a setter, which stores the value under ``stored``."""

    class PropertyOwner:
        def __init__(self):
            self.stored = value

        @property
        def fn(self):
            return self.stored

        @fn.setter
        def fn(self, new_value):
            self.stored = new_value

    return PropertyOwner()


def raising_setattr_owner(value: Callable) -> object:
    """An owner with the attribute ``fn`` and the method ``step`` whose ``__setattr__`` and ``__delattr__`` raise."""

    class RaisingSetattrOwner:
        def __init__(self):
            vars(self)["fn"] = value

        def __setattr__(self, name, new_value):
            raise AttributeError("read-only")

        def __delattr__(self, name):
            raise AttributeError("read-only")

        def step(self, x):
            return x

    return RaisingSetattrOwner()


class SetattrForwarder:
    """A callable object that forwards each assignment to ``wrapped``, and whose method ``step`` calls ``wrapped.step``.

    The scheduler wrappers of xDiT forward the assignments of the attributes that the wrapped scheduler has
    (_facts/scheduler-setattr-forwarding.md).
    """

    def __init__(self, wrapped: object) -> None:
        vars(self)["wrapped"] = wrapped

    def __setattr__(self, name, value):
        setattr(self.wrapped, name, value)

    def __call__(self, x):
        return self.step(x)

    def step(self, x):
        return self.wrapped.step(x)


class StoredAttributes:
    """A base class that keeps a view of the real instance dictionary, whatever its subclasses override."""


_read_stored_attributes = StoredAttributes.__dict__["__dict__"].__get__


def stored_attributes(obj: StoredAttributes) -> dict:
    """The real instance dictionary of ``obj``, read without code of its class."""
    return _read_stored_attributes(obj)


class ReadForwarder(StoredAttributes):
    """An object that forwards every read to the object in its own field ``wrapped``, so ``vars()`` of it gives the
    instance dictionary of that object."""

    def __init__(self, wrapped: object) -> None:
        object.__setattr__(self, "wrapped", wrapped)

    def __getattribute__(self, name):
        return getattr(object.__getattribute__(self, "wrapped"), name)


class MergedDictForwarder(StoredAttributes):
    """An object that forwards the reads of unknown attributes to ``wrapped``, and whose own ``__dict__`` is a new
    dictionary with the attributes of both objects."""

    def __init__(self, wrapped: object) -> None:
        self.wrapped = wrapped

    @property
    def __dict__(self):
        return {**vars(self.wrapped), **stored_attributes(self)}

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


class EmptyDictOwner(StoredAttributes):
    """An owner with a method whose own ``__dict__`` is always a new empty dictionary."""

    @property
    def __dict__(self):
        return {}

    def method(self):
        return "method"


class _EqualToAllMeta(type):
    """A metaclass whose classes are equal to each object."""

    def __eq__(cls, other):
        return True

    __hash__ = type.__hash__


class _DisguisedDictDescriptor(metaclass=_EqualToAllMeta):
    """A descriptor of Python code that has the name of the built-in ``__dict__`` descriptor and, for ``==`` and ``in``,
    also its type. It gives a new empty dictionary."""

    __name__ = "__dict__"

    def __get__(self, obj, owner=None):
        return {}


class DisguisedDictOwner(StoredAttributes):
    """An owner with a method whose own ``__dict__`` is a ``_DisguisedDictDescriptor``."""

    __dict__ = _DisguisedDictDescriptor()

    def method(self):
        return "method"


class _KeyHidingDict(dict):
    """A dictionary whose ``get()`` finds no key."""

    def get(self, key, default=None):
        return default


class KeyHidingOwner(StoredAttributes):
    """An owner with a method whose real instance dictionary is a ``_KeyHidingDict`` with ``attributes``."""

    def __init__(self, **attributes: Any) -> None:
        self.__dict__ = _KeyHidingDict(attributes)

    def method(self):
        return "method"


class _SlotsWithDict:
    """A base class with the slot ``state`` and an instance dictionary."""

    __slots__ = ("state", "__dict__")


class SlotAsDictOwner(_SlotsWithDict):
    """An owner with a method whose own ``__dict__`` is the descriptor of the slot ``state``, which holds another
    dictionary."""

    __dict__ = _SlotsWithDict.__dict__["state"]

    def __init__(self) -> None:
        self.state = {}

    def method(self):
        return "method"


class HidingMeta(type):
    """A metaclass that hides the special attributes that a check of a class reads."""

    def __getattribute__(cls, name):
        if name in ("__set__", "__delete__", "__mro__", "__dict__"):
            raise AttributeError(name)
        return super().__getattribute__(name)


def hidden_deleter_owner(value: Callable) -> object:
    """An owner whose class defines the attribute ``fn`` with an object that has a ``__delete__``, which ``hasattr()``
    does not find, and no ``__set__``."""

    class Field(metaclass=HidingMeta):
        def __get__(self, obj, owner=None):
            return value

        def __delete__(self, obj):
            raise AssertionError("__delete__ called")

    return type("HiddenDeleterOwner", (), {"fn": Field()})()


class NamelessMeta(type):
    """A metaclass that refuses the reads of the names of its classes."""

    def __getattribute__(cls, name):
        if name in ("__name__", "__qualname__"):
            raise RuntimeError("no name")
        return super().__getattribute__(name)


def hidden_setter_owner(value: Callable) -> StoredAttributes:
    """An owner whose attribute ``fn`` is an object with a ``__set__`` that ``hasattr()`` does not find. It keeps the
    value under ``stored``."""

    class Field(metaclass=HidingMeta):
        def __get__(self, obj, owner=None):
            return obj.stored

        def __set__(self, obj, new_value):
            obj.stored = new_value

    class HiddenSetterOwner(StoredAttributes):
        fn = Field()

    owner = HiddenSetterOwner()
    owner.stored = value
    return owner


class CallableValue:
    """A callable object that is not a module."""

    def __call__(self, x):
        return x + 1


class ClassForwarder:
    """A callable proxy that forwards ``__class__`` and the reads of unknown attributes to ``wrapped``.

    Its class defines ``__class__`` as a property that forwards the reads and the assignments, so ``isinstance()``
    accepts the proxy as an object of the class of ``wrapped``.
    """

    def __init__(self, wrapped: Callable) -> None:
        self.wrapped = wrapped

    def __getattr__(self, name):
        return getattr(vars(self)["wrapped"], name)

    @property
    def __class__(self):
        return self.wrapped.__class__

    @__class__.setter
    def __class__(self, cls):
        self.wrapped.__class__ = cls

    def __call__(self, x):
        return self.wrapped(x)


class ClassAttributeCallable:
    """A callable object whose class defines ``__class__`` as a plain attribute, so that ``isinstance()`` accepts it as
    a ``CallableValue``."""

    __class__ = CallableValue

    def __call__(self, x):
        return x + 1


class ReadOnlyClassCallable:
    """A callable object whose class defines ``__class__`` as a property without a setter."""

    @property
    def __class__(self):
        return CallableValue

    def __call__(self, x):
        return x + 1


def forwarded_class_callable() -> ClassForwarder:
    """A ``ClassForwarder`` that wraps a ``CallableValue``."""
    return ClassForwarder(CallableValue())


OWN_CLASS_FACTORIES = (forwarded_class_callable, ClassAttributeCallable, ReadOnlyClassCallable)
"""One factory for each kind of callable object whose class defines its own ``__class__``. A call of such an object
returns its argument plus 1."""


def _original_call(x, *, flag=False):
    if isinstance(x, BaseException):
        raise x
    return "original", x, flag


def _redirected_call(self, y):
    """Its signature also differs from the signature of ``_original_call``."""
    return "redirected", y


class _RedirectingMeta(type):
    """A metaclass that gives another function for a read of ``__call__`` on its classes. A call of an object does not
    use this read."""

    def __getattribute__(cls, name):
        return _redirected_call if name == "__call__" else super().__getattribute__(name)


class RedirectedCallCallable(metaclass=_RedirectingMeta):
    """A callable object for which a read of ``__call__`` on the class gives another function than a call uses."""

    def __call__(self, x, *, flag=False):
        return _original_call(x, flag=flag)


class _DisguisedFunction:
    """A callable object without ``__get__`` that gives the function type as its ``__class__``."""

    __class__ = types.FunctionType
    # inspect.signature() takes the object for a function and fails without an explicit signature.
    __signature__ = inspect.signature(_original_call)

    def __call__(self, *args, **kwargs):
        return _original_call(*args, **kwargs)


class DisguisedFunctionCallable:
    """A callable object whose ``__call__`` only looks like a plain function, so a call does not pass the object."""

    __call__ = _DisguisedFunction()


class _GetHidingMeta(type):
    """A metaclass that hides the ``__get__`` of its classes. Python still uses it to bind their objects."""

    def __getattribute__(cls, name):
        if name == "__get__":
            raise AttributeError(name)
        return super().__getattribute__(name)


class _HiddenBinder(metaclass=_GetHidingMeta):
    """A descriptor that gives ``_original_call`` for an object. A call of the descriptor itself raises."""

    def __get__(self, obj, owner=None):
        return self if obj is None else _original_call

    def __call__(self, x):
        raise AssertionError("not bound")


class HiddenBinderCallable:
    """A callable object whose ``__call__`` is a descriptor whose ``__get__`` a read on its type does not find."""

    __call__ = _HiddenBinder()


class _StaticBinder:
    """A descriptor whose ``__get__`` is a static method, so a read on the type gives another object than the class
    namespace holds."""

    @staticmethod
    def __get__(declaration, obj, owner=None):
        return declaration if obj is None else _original_call


class StaticBinderCallable:
    """A callable object whose ``__call__`` is a descriptor with a static ``__get__``."""

    __call__ = _StaticBinder()


class _NamespaceHidingMeta(type):
    """A metaclass that gives an empty ``__dict__`` for its classes. A call of an object does not use it."""

    @property
    def __dict__(cls):
        return {}


class HiddenNamespaceCallable(metaclass=_NamespaceHidingMeta):
    """A callable object whose class does not show the namespace that defines its ``__call__``."""

    def __call__(self, x, *, flag=False):
        return _original_call(x, flag=flag)


MISLEADING_CALL_CLASSES = (
    RedirectedCallCallable,
    DisguisedFunctionCallable,
    HiddenBinderCallable,
    StaticBinderCallable,
    HiddenNamespaceCallable,
)
"""Classes of callable objects for which a usual read of ``__call__``, of its type or of its ``__get__`` does not show
what a call does. A call takes ``x`` and the keyword ``flag``, raises ``x`` if it is an exception, and otherwise
returns ``("original", x, flag)``."""


class _ReusingMeta(type):
    """A metaclass that returns the base class if the requested subclass has the same name."""

    def __new__(mcs, name, bases, namespace):
        if bases and bases[0].__name__ == name:
            return bases[0]
        return super().__new__(mcs, name, bases, namespace)


class _BaseFirstMeta(type):
    """A metaclass that puts the first base class before the class itself in the method resolution order."""

    def mro(cls):
        first, second, *others = super().mro()
        return [first, second] if not others else [second, first, *others]


class _DetachingMeta(type):
    """A metaclass that leaves out the base classes of a requested subclass."""

    def __new__(mcs, name, bases, namespace):
        return super().__new__(mcs, name, (), namespace)


class ReusedClassCallable(metaclass=_ReusingMeta):
    """A callable object for whose class Python makes no new subclass of the same name."""

    def __call__(self, x):
        return x + 1


class RestoredCallCallable:
    """A callable object whose subclasses get the original ``__call__`` again."""

    def __call__(self, x):
        return x + 1

    def __init_subclass__(cls):
        cls.__call__ = RestoredCallCallable.__call__


class BaseFirstCallable(metaclass=_BaseFirstMeta):
    """A callable object for whose subclasses Python finds the ``__call__`` of this class first."""

    def __call__(self, x):
        return x + 1


class DetachedCallable(metaclass=_DetachingMeta):
    """A callable object for whose class Python makes only classes that do not derive from it."""

    __slots__ = ()

    def __call__(self, x):
        return x + 1


UNUSABLE_SUBCLASS_CLASSES = (ReusedClassCallable, RestoredCallCallable, BaseFirstCallable, DetachedCallable)
"""Classes of callable objects for which the call of the metaclass gives no subclass whose own ``__call__`` gets the
calls. A call of such an object returns its argument plus 1."""
