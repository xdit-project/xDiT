"""Fake runner model objects and fake owner objects for the tests of the path checks and of the call tracker.

Each function makes new objects and new classes where a test can change them, so that the tests do not share state. The
fakes hold no weights and need no model.
"""

import functools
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
        block_tuple=(Block(), Block()),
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


def dict_failing_owner(value: Callable, *, fail_at: int, error: Exception) -> tuple[object, Callable[[], dict]]:
    """An owner with the attribute ``fn`` whose read of ``__dict__``, for example by ``vars()``, can raise ``error``,
    and a function that returns its instance dictionary without such a read.

    ``fail_at`` 0: each read raises while ``fn`` holds ``value``. ``fail_at`` N: the read number N raises, counted
    from the time at which ``fn`` holds another value.
    """

    class Base:
        pass

    read_dict = Base.__dict__["__dict__"].__get__
    reads = 0

    class DictFailingOwner(Base):
        @property
        def __dict__(self):
            nonlocal reads
            attributes = read_dict(self)
            if attributes["fn"] is not value:
                reads += 1
            if reads == fail_at:
                raise error
            return attributes

    owner = DictFailingOwner()
    owner.fn = value
    return owner, lambda: read_dict(owner)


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
