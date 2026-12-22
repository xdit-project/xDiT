"""Tests of the interception mechanisms of component_paths_5.md: 5.2-5.5, with a stub call handler."""

import abc
import collections
import copy
import functools
import gc
import inspect
import types
import weakref

import pytest
import torch
from torch.nn.modules import module as torch_module

from harness import call_tracking as ct
from harness.testing import path_fakes


# torch turns an exception of an always_call hook in its except path into a warning; it must fail the test.
pytestmark = pytest.mark.filterwarnings("error")


class StubHandler:
    """A call handler that records its calls; the attributes choose its answers."""

    def __init__(self, *, select=True, token_none=False):
        self.counting = True
        self.select = select
        self.token_none = token_none
        self.start_error = None  # raised by start_call(); a callable gets the number of the start first
        self.end_error = None  # raised by end_call() when the call returned
        self.events = []
        self.tokens = []  # of the selected starts
        self._elements = {}
        self._starts = 0

    def intercept(self, obj, element):
        self._elements[id(obj)] = (obj, element)

    def counting_on(self):
        return self.counting

    def element_of(self, obj):
        entry = self._elements.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None

    def start_call(self, element, args, kwargs):
        self._starts += 1
        number = self._starts
        self.events.append(("start", element, args, dict(kwargs)))
        error = self.start_error(number) if callable(self.start_error) else self.start_error
        if error is not None:
            raise error
        if not self.select:
            return ct._NOT_SELECTED
        token = None if self.token_none else f"{element}#{number}"
        self.tokens.append(token)
        return token

    def end_call(self, token, result, exception):
        self.events.append(("end", token, result, exception))
        if exception is None and self.end_error is not None:
            raise self.end_error

    def ends(self):
        return [event[1:] for event in self.events if event[0] == "end"]

    def starts(self):
        return [event[1:] for event in self.events if event[0] == "start"]


# ---------------------------------------------------------------------------------------------------------------
# Hooks (component_paths_5.md: 5.2)


class Recursive(torch.nn.Module):
    """Calls itself ``depth`` times; raises ``error`` at the innermost call if set."""

    def __init__(self):
        super().__init__()
        self.error = None
        self.inner = None  # a callable to call at depth 0 instead of returning

    def forward(self, depth, scale=1):
        if depth > 0:
            return self(depth - 1, scale=scale) + 1
        if self.error is not None:
            raise self.error
        if self.inner is not None:
            return self.inner()
        return 10 * scale


def hooked_with_open_calls(module=None):
    """A module with the hooks, their handler, and the entries of the open calls (component_paths_5.md: 5.2.3).

    Only the tests for which plan/step_09.md: 8.1, requires a check of the stack use the entries; the other tests check a
    call after their scenario with ``assert_next_call_counts()``.
    """
    module = Recursive() if module is None else module
    handler = StubHandler()
    handler.intercept(module, "m")
    open_calls = ct._install_hooks(module, "m", handler)
    return module, handler, open_calls


def hooked(module=None):
    return hooked_with_open_calls(module)[:2]


def assert_next_call_counts(module, handler):
    """Check that a plain call of the ``Recursive`` module ``module`` after the scenario of a test gets one start, and
    one end with the token of that start and the result of the call.

    The check does not see an entry that the scenario left at the bottom of the stack, because a plain call pushes and
    pops only its own entry; the tests with ``hooked_with_open_calls()`` check the stack.
    """
    vars(module).pop("forward", None)
    module.inner = None
    module.error = None
    handler.counting, handler.select, handler.start_error = True, True, None
    starts, ends = len(handler.starts()), len(handler.ends())
    assert module(0) == 10
    assert handler.starts()[starts:] == [("m", (0,), {})]
    assert handler.ends()[ends:] == [(f"m#{len(handler.starts())}", 10, None)]


def test_hooks_registration_flags():
    module, _ = hooked()
    assert len(module._forward_pre_hooks) == 1 and len(module._forward_hooks) == 1
    (pre_id,) = module._forward_pre_hooks
    (fwd_id,) = module._forward_hooks
    assert pre_id in module._forward_pre_hooks_with_kwargs
    assert fwd_id in module._forward_hooks_with_kwargs and fwd_id in module._forward_hooks_always_called


def test_hooks_nested_calls_pair_with_their_entries():
    module, handler = hooked()
    assert module(2, scale=3) == 32
    assert handler.starts() == [("m", (2,), {"scale": 3}), ("m", (1,), {"scale": 3}), ("m", (0,), {"scale": 3})]
    assert handler.ends() == [("m#3", 30, None), ("m#2", 31, None), ("m#1", 32, None)]
    assert_next_call_counts(module, handler)


def test_hooks_module_raises():
    module, handler = hooked()
    error = ValueError("boom")
    module.error = error
    with pytest.raises(ValueError) as caught:  # pytestmark makes a warning of a raising hook an error
        module(0)
    assert caught.value is error
    assert handler.ends() == [("m#1", None, error)]
    assert_next_call_counts(module, handler)


def test_hooks_call_while_caller_handles_another_exception():
    module, handler = hooked()
    try:
        raise KeyError("handled")
    except KeyError:
        assert module(0) == 10
    assert handler.ends() == [("m#1", 10, None)]


def test_hooks_end_error_after_return_reaches_caller():
    module, handler = hooked()
    handler.end_error = RuntimeError("sync")
    with pytest.raises(RuntimeError) as caught:
        module(0)
    assert caught.value is handler.end_error
    assert handler.ends() == [("m#1", 10, None)]


def assert_each_selected_start_has_one_end(handler):
    """Check that ``handler`` got exactly one end for each token that it gave (component_paths_5.md: 5.5.3)."""
    assert collections.Counter(end[0] for end in handler.ends()) == collections.Counter(handler.tokens)


@pytest.mark.parametrize(
    "register",
    [
        lambda module, hook: torch_module.register_module_forward_pre_hook(hook),
        lambda module, hook: module.register_forward_pre_hook(hook, prepend=True),
    ],
    ids=["global pre-hook", "later prepend pre-hook"],
)
def test_hooks_pre_hook_raises_before_push(register):
    # The guard for the empty stack (component_paths_5.md: 5.2.3). The test does not require that the failed call
    # has no start: known_limitations.md: 48, describes this loss of version 1 (plan/step_09.md: 8.1).
    module, handler = hooked()
    error = ValueError("pre")

    def failing(mod, args):
        raise error

    removable = register(module, failing)
    try:
        with pytest.raises(ValueError) as caught:
            module(0)
    finally:
        removable.remove()
    assert caught.value is error
    assert_each_selected_start_has_one_end(handler)
    assert_next_call_counts(module, handler)


def test_hooks_start_raises():
    module, handler = hooked()
    handler.start_error = RuntimeError("start")
    with pytest.raises(RuntimeError) as caught:
        module(0)
    assert caught.value is handler.start_error
    assert handler.ends() == []
    assert_next_call_counts(module, handler)


def test_hooks_start_raises_inside_nested_call():
    module, handler = hooked()
    error = RuntimeError("start 2")
    handler.start_error = lambda number: error if number == 2 else None

    def call_inner():
        try:
            module(0)
        except RuntimeError:
            return 7

    module.inner = call_inner
    module.forward = lambda depth: module.inner()
    # The inner entry is on the stack before the inner start raises, so the inner forward hook pops it and leaves
    # the entry of the outer call to the outer forward hook.
    assert module(1) == 7
    assert handler.ends() == [("m#1", 7, None)]
    assert_next_call_counts(module, handler)


def test_hooks_get_caller_arguments_when_earlier_pre_hook_replaces_them():
    module = Recursive()
    module.register_forward_pre_hook(lambda mod, args, kwargs: ((0,), {"scale": 5}), with_kwargs=True)
    module, handler = hooked(module)
    assert module(4, scale=2) == 50
    assert handler.starts() == [("m", (4,), {"scale": 2})]


def test_hooks_open_calls_have_one_entry_each():
    # The other tests only check that no entry stays, so this one shows that the entries follow the calls.
    module, _, open_calls = hooked_with_open_calls()
    module.inner = lambda: 100 * len(open_calls)
    assert module(0) == 100
    assert module(1) == 201
    assert len(open_calls) == 0


def test_hooks_counting_off():
    module, handler, open_calls = hooked_with_open_calls()
    handler.counting = False
    # An entry that a call pushes and pops again must also not occur, so the check runs inside the call.
    module.inner = lambda: len(open_calls)
    assert module(0) == 0
    assert module(1) == 1
    assert handler.events == [] and len(open_calls) == 0


def test_hooks_inner_call_with_counting_off():
    # The inner call does not count and does not disturb the entry of the open outer call.
    module, handler = hooked()

    def inner():
        handler.counting = False
        value = module(0)
        handler.counting = True
        return value

    module.inner = inner
    module.forward = lambda depth: module.inner() + 1 if depth else 10
    assert module(1) == 11
    assert handler.starts() == [("m", (1,), {})]
    assert handler.ends() == [("m#1", 11, None)]
    assert_next_call_counts(module, handler)


def test_hooks_call_not_selected():
    module, handler = hooked()
    handler.select = False
    assert module(1) == 11
    assert len(handler.starts()) == 2 and handler.ends() == []
    assert_next_call_counts(module, handler)


def test_hooks_module_raises_the_handled_exception_again():
    # component_paths_5.md: 5.2.6, describes the wrong report of version 1 for this situation. The test asserts
    # only what stays true after any valid fix, not the report (plan/step_09.md: 8.1).
    module, handler, open_calls = hooked_with_open_calls()
    try:
        raise KeyError("handled")
    except KeyError as handled:
        module.error = handled
        with pytest.raises(KeyError) as caught:
            module(0)
        assert caught.value is handled
    assert handler.starts() == [("m", (0,), {})]
    assert_each_selected_start_has_one_end(handler)
    assert len(open_calls) == 0


def test_hooks_earlier_pre_hook_fails_in_recursive_call():
    # component_paths_5.md: 5.2.6, describes the wrong report of version 1 for this situation: the forward hook
    # of the failed inner call pops the entry of the outer call. The test asserts only what stays true after any valid
    # fix, not the report and not whether the failed inner call has a start (plan/step_09.md: 8.1).
    module, handler, open_calls = hooked_with_open_calls()
    error = ValueError("inner pre-hook")

    def failing(mod, args, kwargs):
        if args[0] == 0:
            raise error

    module.register_forward_pre_hook(failing, prepend=True, with_kwargs=True)

    def call_inner():
        try:
            module(0)
        except ValueError as caught:
            assert caught is error
            return 7

    module.inner = call_inner
    module.forward = lambda depth: module.inner()
    assert module(1) == 7
    assert ("m", (1,), {}) in handler.starts()
    assert_each_selected_start_has_one_end(handler)
    assert len(open_calls) == 0


@pytest.mark.parametrize("make_copy", [copy.copy, copy.deepcopy])
def test_hooks_ignore_copies_of_the_module(make_copy):
    # component_paths_5.md: 5.2.7.
    module, handler = hooked()
    duplicate = make_copy(module)
    assert duplicate(1) == 11
    assert handler.events == []
    module.inner = lambda: duplicate(1)
    assert module(0) == 11
    assert handler.starts() == [("m", (0,), {})]
    assert handler.ends() == [("m#1", 11, None)]


def test_hooks_of_module_and_its_earlier_copy_count_each_call_once():
    # component_paths_5.md: 5.2.7: a shallow copy made before the registration shares the hook dictionaries.
    module = Recursive()
    duplicate = copy.copy(module)
    handler = StubHandler()
    handler.intercept(module, "m")
    handler.intercept(duplicate, "c")
    ct._install_hooks(module, "m", handler)
    ct._install_hooks(duplicate, "c", handler)
    assert module._forward_pre_hooks is duplicate._forward_pre_hooks
    assert module(0) == 10
    assert duplicate(1) == 11
    assert handler.starts() == [("m", (0,), {}), ("c", (1,), {}), ("c", (0,), {"scale": 1})]
    assert handler.ends() == [("m#1", 10, None), ("c#3", 10, None), ("c#2", 11, None)]


def test_hooks_token_none_gets_its_end():
    module, handler = hooked()
    handler.token_none = True
    module(0)
    assert handler.ends() == [(None, 10, None)]


# Other hooks of the module (component_paths_5.md: 5.2.2). Each function registers one hook on the module, or one global hook of
# torch, and returns its handle; error is the exception that a raising hook or the module raises. Each hook appends to
# the list ran when it runs, so that a test can check that it ran.


def _recorded(ran, hook=None):
    """A hook that appends to ``ran`` and then returns what ``hook`` returns, or ``None`` without ``hook``."""

    def recording(*args):
        ran.append(1)
        return None if hook is None else hook(*args)

    return recording


def _raising(error):
    def hook(*args):
        raise error

    return hook


def _add_one(mod, args, output):
    return output + 1


def _module_raises_while_later_forward_hook_observes(module, error, ran):
    module.error = error
    # always_call=True, because torch runs other forward hooks only when the module returns.
    return [module.register_forward_hook(_recorded(ran), always_call=True)]


# These hooks run inside the hooks of the harness or change no value, so the handler gets what the caller passes and
# gets.
HOOKS_THAT_KEEP_THE_VALUES = {
    "global pre-hook observes": lambda module, error, ran: [
        torch_module.register_module_forward_pre_hook(_recorded(ran))
    ],
    "later prepend pre-hook observes": lambda module, error, ran: [
        module.register_forward_pre_hook(_recorded(ran), prepend=True)
    ],
    "later forward hook observes": lambda module, error, ran: [module.register_forward_hook(_recorded(ran))],
    "later prepend forward hook replaces the result": lambda module, error, ran: [
        module.register_forward_hook(_recorded(ran, _add_one), prepend=True)
    ],
    "later prepend forward hook raises": lambda module, error, ran: [
        module.register_forward_hook(_recorded(ran, _raising(error)), prepend=True)
    ],
    "global forward hook replaces the result": lambda module, error, ran: [
        torch_module.register_module_forward_hook(_recorded(ran, _add_one))
    ],
    "global forward hook raises": lambda module, error, ran: [
        torch_module.register_module_forward_hook(_recorded(ran, _raising(error)))
    ],
    "module raises, later forward hook observes": _module_raises_while_later_forward_hook_observes,
}

# These hooks run outside the hooks of the harness and change a value (known_limitations.md: 48).
HOOKS_THAT_CHANGE_THE_VALUES = {
    "global pre-hook replaces the arguments": lambda module, error, ran: [
        torch_module.register_module_forward_pre_hook(_recorded(ran, lambda mod, args: (args[0], args[1] + 1)))
    ],
    "later prepend pre-hook replaces the arguments": lambda module, error, ran: [
        module.register_forward_pre_hook(_recorded(ran, lambda mod, args: (args[0], args[1] * 10)), prepend=True)
    ],
    "later forward hook replaces the result": lambda module, error, ran: [
        module.register_forward_hook(_recorded(ran, _add_one))
    ],
    "later forward hook raises": lambda module, error, ran: [
        module.register_forward_hook(_recorded(ran, _raising(error)))
    ],
}


def call_with_hooks(module, add_hooks, error):
    """Call ``module(0, 2)`` with the hook of ``add_hooks``, remove it, and return the result or the exception, and the
    number of runs of the hook."""
    ran = []
    handles = add_hooks(module, error, ran)
    try:
        return module(0, 2), len(ran)
    except Exception as exception:
        return exception, len(ran)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("add_hooks", HOOKS_THAT_KEEP_THE_VALUES.values(), ids=list(HOOKS_THAT_KEEP_THE_VALUES))
def test_hooks_with_other_hooks_that_keep_the_values(add_hooks):
    error = ValueError("other hook")
    expected, runs_without_harness = call_with_hooks(Recursive(), add_hooks, error)
    module, handler = hooked()
    outcome, runs = call_with_hooks(module, add_hooks, error)
    assert runs == runs_without_harness == 1
    assert handler.starts() == [("m", (0, 2), {})]
    if isinstance(expected, Exception):
        assert outcome is expected
        assert handler.ends() == [("m#1", None, expected)]
    else:
        assert outcome == expected
        assert handler.ends() == [("m#1", expected, None)]
    assert_next_call_counts(module, handler)


@pytest.mark.parametrize("add_hooks", HOOKS_THAT_CHANGE_THE_VALUES.values(), ids=list(HOOKS_THAT_CHANGE_THE_VALUES))
def test_hooks_with_other_hooks_that_change_the_values(add_hooks):
    # The handler can get other values than the caller here. The test does not check them, so that it holds for the
    # current capture boundary and for any boundary that gives the values of the caller (plan/step_09.md: 8.1).
    error = ValueError("other hook")
    expected, runs_without_harness = call_with_hooks(Recursive(), add_hooks, error)
    module, handler = hooked()
    outcome, runs = call_with_hooks(module, add_hooks, error)
    assert runs == runs_without_harness == 1
    if isinstance(expected, Exception):
        assert outcome is expected
    else:
        assert outcome == expected
    assert len(handler.starts()) == 1
    assert [end[0] for end in handler.ends()] == ["m#1"]
    assert_next_call_counts(module, handler)


# ---------------------------------------------------------------------------------------------------------------
# Subclass factory and class swap (component_paths_5.md: 5.3)


class Plain:
    """A plain callable."""

    def __init__(self):
        self.value = 1

    def __call__(self, x, *, flag=False):
        if isinstance(x, BaseException):
            raise x
        return (x, flag, self.value)


class Slotted:
    __slots__ = ("value",)

    def __init__(self):
        self.value = 2

    def __call__(self, x):
        return x * self.value


class Abstract(abc.ABC):
    @abc.abstractmethod
    def run(self): ...


class Concrete(Abstract):
    def run(self):
        return "run"

    def __call__(self, x):
        return x


def swapped(obj, table=None):
    table = ct._SubclassTable() if table is None else table
    handler = table.handler or StubHandler()
    handler.intercept(obj, "o")
    original = type(obj)
    ct._install_class_swap(obj, table, handler)
    return obj, handler, table, original


@pytest.mark.parametrize("make", [Plain, Slotted, Concrete])
def test_class_swap_kinds_of_classes(make):
    obj, handler, table, original = swapped(make())
    assert type(obj) is table.subclass_of(original) and type(obj) is not original
    assert type(type(obj)) is type(original)
    assert isinstance(obj, original)
    assert obj.__call__.__func__ is not original.__call__
    expected = make()(3)
    assert obj(3) == expected
    assert handler.starts() == [("o", (3,), {})]
    assert handler.ends() == [("o#1", expected, None)]


def test_class_swap_keeps_layout_of_slots():
    obj, _, _, _ = swapped(Slotted())
    assert type(obj).__slots__ == ()
    assert not hasattr(obj, "__dict__")
    assert obj.value == 2


def test_class_swap_passes_caller_arguments():
    obj, handler, _, _ = swapped(Plain())
    assert obj(3, flag=True) == (3, True, 1)
    assert handler.starts() == [("o", (3,), {"flag": True})]


def test_class_swap_keyword_named_self():
    class Varargs:
        def __call__(*args, **kwargs):
            return kwargs

    obj, handler, _, _ = swapped(Varargs())
    assert obj(self=1) == {"self": 1}
    assert handler.starts() == [("o", (), {"self": 1})]


def test_class_swap_keeps_signature_and_names():
    class Local(Plain):
        pass

    obj, _, _, original = swapped(Local())
    assert original.__qualname__.endswith("<locals>.Local")
    assert inspect.signature(obj) == inspect.signature(Local())
    assert str(inspect.signature(obj)) == "(x, *, flag=False)"
    subclass = type(obj)
    assert subclass.__name__ == original.__name__
    assert subclass.__qualname__ == original.__qualname__
    assert subclass.__module__ == original.__module__
    # The subclass overrides only __call__ (component_paths_5.md: 5.3.2.4): no other entry of its namespace is callable or a
    # descriptor.
    overrides = [name for name, value in vars(subclass).items() if callable(value) or hasattr(type(value), "__get__")]
    assert overrides == ["__call__"]


def test_class_swap_one_subclass_per_class_in_one_table():
    table = ct._SubclassTable()
    first, _, _, _ = swapped(Plain(), table)
    second, _, _, _ = swapped(Plain(), table)
    assert type(first) is type(second)
    other_table = ct._SubclassTable()
    assert other_table.subclass_of(Plain) is not table.subclass_of(Plain)


def test_no_subclass_table_at_module_level():
    # Q09.1: only the table keeps its subclasses, so nothing keeps them after the table is gone.
    table = ct._SubclassTable()
    subclass = weakref.ref(table.subclass_of(Plain))
    del table
    gc.collect()
    assert subclass() is None


def test_class_swap_subclass_made_by_call_of_metaclass():
    # component_paths_5.md: 5.3.2.1: the metaclass is called as a class statement calls it, so a __call__ of the
    # metaclass of the metaclass runs.
    made = []

    class MetaMeta(type):
        def __call__(cls, *args, **kwargs):
            made.append(args[0])
            return super().__call__(*args, **kwargs)

    class Meta(type, metaclass=MetaMeta):
        pass

    class Base(metaclass=Meta):
        def __call__(self):
            return 1

    made.clear()
    subclass = ct._SubclassTable().subclass_of(Base)
    assert type(subclass) is Meta
    assert made == ["Base"]


def test_class_swap_subclass_made_before_handler_counts():
    # The path checks make the subclass before a tracker exists (plan/step_09.md: 6.6), so the override must find
    # the call handler at call time.
    table = ct._SubclassTable()
    obj = Plain()
    obj.__class__ = table.subclass_of(Plain)
    obj.__class__ = Plain
    handler = StubHandler()
    handler.intercept(obj, "o")
    ct._install_class_swap(obj, table, handler)
    assert obj(1) == (1, False, 1)
    assert handler.ends() == [("o#1", (1, False, 1), None)]


def test_subclass_table_keys_classes_by_identity():
    # Q09.1: keys are id(cls), because a metaclass can override __eq__ and __hash__.
    class AllEqual(type):
        def __eq__(cls, other):
            return isinstance(other, AllEqual)

        def __hash__(cls):
            return 0

    class A(metaclass=AllEqual):
        def __call__(self):
            return "a"

    class B(metaclass=AllEqual):
        def __call__(self):
            return "b"

    table = ct._SubclassTable()
    assert table.subclass_of(A).__mro__[1] is A
    assert table.subclass_of(B).__mro__[1] is B


def test_subclass_table_keeps_classes_it_cannot_subclass():
    # Q09.1: the table keeps a strong reference to each class, so that its id stays unique.
    class Refusing:
        def __init_subclass__(cls, **kwargs):
            raise RuntimeError("no subclasses")

        def __call__(self):
            return None

    table = ct._SubclassTable()
    with pytest.raises(TypeError):
        table.subclass_of(Refusing)
    reference = weakref.ref(Refusing)
    del Refusing
    gc.collect()
    assert reference() is not None


def test_subclass_cannot_be_made_is_noted():
    table = ct._SubclassTable()
    with pytest.raises(TypeError, match="function") as first:
        table.subclass_of(types.FunctionType)
    with pytest.raises(TypeError) as second:
        table.subclass_of(types.FunctionType)
    assert str(first.value) == str(second.value)

    attempts = []

    class Refusing:
        def __init_subclass__(cls, **kwargs):
            attempts.append(cls)
            raise RuntimeError("no subclasses")

        def __call__(self):
            return None

    for _ in range(2):
        with pytest.raises(TypeError, match="RuntimeError: no subclasses"):
            table.subclass_of(Refusing)
    assert len(attempts) == 1


def test_class_swap_copy_only_calls_original():
    obj, handler, _, _ = swapped(Plain())
    duplicate = copy.copy(obj)
    assert duplicate(5) == (5, False, 1)
    assert handler.events == []


def test_class_swap_object_not_intercepted_only_calls_original():
    # An object can get the subclass without an interception, for example through copy.copy() (component_paths_5.md: 5.3.3).
    obj, handler, _, _ = swapped(Plain())
    other = Plain()
    other.__class__ = type(obj)
    assert other(5) == (5, False, 1)
    assert handler.events == []


def test_class_swap_counting_off_only_calls_original():
    obj, handler, _, _ = swapped(Plain())
    handler.counting = False
    assert obj(5, flag=True) == (5, True, 1)
    assert handler.events == []


def test_class_swap_without_handler_only_calls_original():
    table = ct._SubclassTable()
    obj = Plain()
    obj.__class__ = table.subclass_of(Plain)
    assert obj(1) == (1, False, 1)


def test_class_swap_table_serves_one_handler():
    table = ct._SubclassTable()
    swapped(Plain(), table)
    with pytest.raises(ValueError):
        ct._install_class_swap(Plain(), table, StubHandler())


def test_class_swap_exception_reaches_end_and_caller():
    obj, handler, _, _ = swapped(Plain())
    error = ValueError("call")
    with pytest.raises(ValueError) as caught:
        obj(error)
    assert caught.value is error
    assert handler.ends() == [("o#1", None, error)]


def test_class_swap_base_exception_passes_without_end():
    class Stop(BaseException):
        pass

    obj, handler, _, _ = swapped(Plain())
    with pytest.raises(Stop):
        obj(Stop())
    assert len(handler.starts()) == 1 and handler.ends() == []


def test_class_swap_end_error_after_return_reaches_caller():
    obj, handler, _, _ = swapped(Plain())
    handler.end_error = RuntimeError("sync")
    with pytest.raises(RuntimeError) as caught:
        obj(1)
    assert caught.value is handler.end_error


def test_class_swap_not_selected_and_start_error():
    obj, handler, _, _ = swapped(Plain())
    handler.select = False
    assert obj(1) == (1, False, 1)
    assert handler.ends() == []
    handler.start_error = RuntimeError("start")
    with pytest.raises(RuntimeError):
        obj(1)
    assert handler.ends() == []


def test_class_swap_token_none_gets_its_end():
    obj, handler, _, _ = swapped(Plain())
    handler.token_none = True
    obj(1)
    assert handler.ends() == [(None, (1, False, 1), None)]


# A __call__ that is not a plain function, or whose usual reads mislead (component_paths_5.md: 5.3.2.4). Each one takes a
# keyword-only argument, and raises an exception that it gets as x.


class StaticCall:
    @staticmethod
    def __call__(x, *, flag=False):
        if isinstance(x, BaseException):
            raise x
        return (x, flag)


class ClassCall:
    @classmethod
    def __call__(cls, x, *, flag=False):
        if isinstance(x, BaseException):
            raise x
        return (cls.__name__, x, flag)


class InheritedClassCall(ClassCall):
    pass


class CallableValue:
    """A callable object without __get__."""

    def __call__(self, x, *, flag=False):
        if isinstance(x, BaseException):
            raise x
        return (x, flag)


class ValueCall:
    __call__ = CallableValue()


class NamelessCallable(CallableValue):
    """A callable object without __get__ whose __name__ a function does not accept."""

    __name__ = None


class NamelessValueCall:
    __call__ = NamelessCallable()


class SignedClassCall:
    """A class method whose function has an explicit __signature__, which holds the receiver cls."""

    @classmethod
    def __call__(cls, x, *, flag=False):
        if isinstance(x, BaseException):
            raise x
        return (cls.__name__, x, flag)

    __call__.__func__.__signature__ = inspect.signature(__call__.__func__)


SPECIAL_CALLS = [
    StaticCall,
    ClassCall,
    InheritedClassCall,
    ValueCall,
    NamelessValueCall,
    SignedClassCall,
    path_fakes.RedirectedCallCallable,
    path_fakes.DisguisedFunctionCallable,
]

# The modes of a class swap object: its call counts, or it only calls the original __call__ (component_paths_5.md: 5.3.3).
SWAP_MODES = ["counted", "counting off", "copy", "no handler"]


def call_signatures(obj):
    return [inspect.signature(obj), inspect.signature(obj.__call__), inspect.signature(type(obj).__call__)]


def swapped_in_mode(make, mode):
    """An object of the class ``make`` with the class swap subclass in the mode ``mode``, and the handler of the
    interception; in the modes other than "counted", a call of the object must not reach the handler."""
    obj, handler, _, _ = swapped(make())
    if mode == "counting off":
        handler.counting = False
    elif mode == "copy":
        obj = copy.copy(obj)
    elif mode == "no handler":
        obj = make()
        obj.__class__ = ct._SubclassTable().subclass_of(make)
    return obj, handler


@pytest.mark.parametrize("mode", SWAP_MODES)
@pytest.mark.parametrize("make", SPECIAL_CALLS)
def test_class_swap_special_call_behaves_as_without_swap(make, mode):
    # The result, the exception and the signatures do not depend on the mode
    # (component_paths_5.md: 5.3.2.4; requirements_CP.md: CP85.2.1).
    plain = make()
    obj, _ = swapped_in_mode(make, mode)
    assert call_signatures(obj) == call_signatures(plain)
    assert type(obj).__call__ == make.__call__
    assert obj(3, flag=True) == plain(3, flag=True)
    error = ValueError("call")
    with pytest.raises(ValueError) as caught:
        obj(error)
    assert caught.value is error


@pytest.mark.parametrize("mode", SWAP_MODES)
@pytest.mark.parametrize("make", SPECIAL_CALLS)
def test_class_swap_special_call_reaches_handler_only_when_counted(make, mode):
    expected = make()(3, flag=True)
    obj, handler = swapped_in_mode(make, mode)
    obj(3, flag=True)
    error = ValueError("call")
    with pytest.raises(ValueError):
        obj(error)
    if mode == "counted":
        assert handler.starts() == [("o", (3,), {"flag": True}), ("o", (error,), {})]
        assert handler.ends() == [("o#1", expected, None), ("o#2", None, error)]
    else:
        assert handler.events == []


@pytest.mark.parametrize("make", SPECIAL_CALLS)
def test_class_swap_special_call_objects_share_subclass(make):
    table = ct._SubclassTable()
    first, handler, _, _ = swapped(make(), table)
    second = make()
    handler.intercept(second, "p")
    ct._install_class_swap(second, table, handler)
    assert type(first) is type(second)
    first(1)
    second(2)
    assert handler.starts() == [("o", (1,), {}), ("p", (2,), {})]


class NoParameterCall:
    @staticmethod
    def __call__():
        return "none"


class SelfKeywordCall:
    @classmethod
    def __call__(cls, **kwargs):
        return kwargs


@pytest.mark.parametrize("mode", SWAP_MODES)
def test_class_swap_follows_a_later_function_of_the_class(mode):
    class Base:
        def __call__(self, x):
            return x + 1

    class Component(Base):
        pass

    obj, handler = swapped_in_mode(Component, mode)
    assert obj(3) == 4
    Base.__call__ = lambda self, x: x + 10
    assert obj(3) == Component()(3) == 13
    Component.__call__ = lambda self, x: x + 100
    assert obj(3) == Component()(3) == 103
    assert [end[1] for end in handler.ends()] == ([4, 13, 103] if mode == "counted" else [])


@pytest.mark.parametrize("mode", SWAP_MODES)
@pytest.mark.parametrize("first", [lambda self, x: x, staticmethod(lambda x: x)], ids=["function", "static method"])
@pytest.mark.parametrize(
    "later",
    [lambda self, x: ("function", x), staticmethod(lambda x: ("static", x)), classmethod(lambda cls, x: (cls, x))],
    ids=["function", "static method", "class method"],
)
def test_class_swap_follows_a_later_call_of_another_kind(first, later, mode):
    class Component:
        __call__ = first

    obj, handler = swapped_in_mode(Component, mode)
    Component.__call__ = later
    expected = Component()(3)
    assert obj(3) == expected
    assert [end[1] for end in handler.ends()] == ([expected] if mode == "counted" else [])


def test_class_swap_keeps_the_error_of_a_call_with_get_none():
    # Python then calls None to bind the object. A missing __get__ would give the declaration itself.
    class Unbindable:
        __get__ = None

        def __call__(self):
            return 1

    class Component:
        __call__ = Unbindable()

    for obj in (Component(), swapped(Component())[0]):
        with pytest.raises(TypeError, match="NoneType"):
            obj()


@pytest.mark.parametrize("mode", SWAP_MODES)
def test_class_swap_special_call_without_parameters_and_keyword_named_self(mode):
    obj, handler = swapped_in_mode(NoParameterCall, mode)
    assert call_signatures(obj) == call_signatures(NoParameterCall())
    assert obj() == "none"
    keyword, keyword_handler = swapped_in_mode(SelfKeywordCall, mode)
    assert call_signatures(keyword) == call_signatures(SelfKeywordCall())
    assert keyword(self=1) == {"self": 1}
    if mode == "counted":
        assert handler.starts() == [("o", (), {})]
        assert keyword_handler.starts() == [("o", (), {"self": 1})]
    else:
        assert handler.events == [] and keyword_handler.events == []


# ---------------------------------------------------------------------------------------------------------------
# Attribute wrapper (component_paths_5.md: 5.4)


class Owner:
    def method(self, x, y=2):
        return x + y


def function(x, y=2):
    return x * y


def original_values():
    owner = Owner()
    return [
        ("bound_method", owner, owner.method),
        ("function", types.SimpleNamespace(), function),
        ("partial", types.SimpleNamespace(), functools.partial(function, y=5)),
    ]


@pytest.mark.parametrize("kind", ["bound_method", "function", "partial"])
def test_attribute_wrapper_kinds(kind):
    (owner, original) = {k: (o, v) for k, o, v in original_values()}[kind]
    handler = StubHandler()
    wrapper = ct._install_attribute_wrapper(owner, "method", original, "a", handler)
    assert vars(owner)["method"] is wrapper
    assert inspect.signature(wrapper) == inspect.signature(original)
    expected = original(3, y=4)
    assert owner.method(3, y=4) == expected
    assert handler.starts() == [("a", (3,), {"y": 4})]
    assert handler.ends() == [("a#1", expected, None)]


def test_attribute_wrapper_of_method_with_explicit_signature():
    # A bound method passes on the attributes of its function, also a __signature__ that holds self (component_paths_5.md: 5.4.2).
    class Signed:
        def method(self, x, *, k=2):
            return x + k

        method.__signature__ = inspect.signature(method)
        method.custom = "kept"

    owner = Signed()
    original = owner.method
    handler = StubHandler()
    wrapper = ct._install_attribute_wrapper(owner, "method", original, "a", handler)
    assert str(inspect.signature(wrapper)) == str(inspect.signature(original)) == "(x, *, k=2)"
    assert inspect.signature(owner.method).bind(3, k=1).arguments == {"x": 3, "k": 1}
    assert owner.method(3, k=1) == 4
    assert wrapper.custom == "kept"
    assert handler.starts() == [("a", (3,), {"k": 1})]


def test_attribute_wrapper_saved_reference_does_not_count():
    owner = Owner()
    saved = owner.method
    handler = StubHandler()
    ct._install_attribute_wrapper(owner, "method", owner.method, "a", handler)
    assert saved(1) == 3
    assert handler.events == []


def test_attribute_wrapper_method_forwarded_by_getattr_wrapper():
    # component_paths_3.md: 3.2."Examples".3: the owner of the forwarded method is the wrapped object.
    class Inner:
        def step(self, x):
            return x + 1

        def run(self, x):
            return self.step(x)

    class Forwarder:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

    inner = Inner()
    outer = Forwarder(inner)
    original = outer.step
    handler = StubHandler()
    ct._install_attribute_wrapper(original.__self__, "step", original, "a", handler)
    assert outer.step(1) == 2
    assert outer.run(5) == 6
    assert handler.starts() == [("a", (1,), {}), ("a", (5,), {})]
    assert len(handler.ends()) == 2


def test_attribute_wrapper_counting_off_and_no_handler():
    owner = Owner()
    handler = StubHandler()
    handler.counting = False
    ct._install_attribute_wrapper(owner, "method", owner.method, "a", handler)
    assert owner.method(1) == 3
    assert handler.events == []
    test_wrapper = ct._make_attribute_wrapper(function, "a", None)
    assert test_wrapper(2) == 4


def test_attribute_wrapper_exceptions():
    class Stop(BaseException):
        pass

    def raising(error):
        raise error

    owner = types.SimpleNamespace()
    handler = StubHandler()
    ct._install_attribute_wrapper(owner, "f", raising, "a", handler)
    error = ValueError("call")
    with pytest.raises(ValueError) as caught:
        owner.f(error)
    assert caught.value is error
    assert handler.ends() == [("a#1", None, error)]
    with pytest.raises(Stop):
        owner.f(Stop())
    assert len(handler.ends()) == 1
    handler.end_error = RuntimeError("sync")
    ct._install_attribute_wrapper(owner, "g", function, "b", handler)
    with pytest.raises(RuntimeError) as caught:
        owner.g(1)
    assert caught.value is handler.end_error


def test_attribute_wrapper_token_none_and_not_selected():
    owner = types.SimpleNamespace()
    handler = StubHandler(token_none=True)
    ct._install_attribute_wrapper(owner, "f", function, "a", handler)
    owner.f(1)
    assert handler.ends() == [(None, 2, None)]
    handler.select = False
    owner.f(1)
    assert len(handler.starts()) == 2 and len(handler.ends()) == 1


# ---------------------------------------------------------------------------------------------------------------
# Base setter and class setter (component_paths_5.md: 5.1.7-5.1.8)


def test_class_swap_of_object_that_forwards_assignments():
    wrapped = path_fakes.Pipeline()
    obj, handler, table, original = swapped(path_fakes.SetattrForwarder(wrapped))
    assert type(obj) is table.subclass_of(original)
    assert type(wrapped) is path_fakes.Pipeline and vars(wrapped) == {}
    wrapped.step = function
    assert obj(3) == 6
    assert handler.starts() == [("o", (3,), {})]
    assert handler.ends() == [("o#1", 6, None)]


@pytest.mark.parametrize("make", path_fakes.OWN_CLASS_FACTORIES)
def test_class_swap_of_object_whose_class_defines_its_own_class_attribute(make):
    obj = make()
    before = dict(vars(obj))
    _, handler, table, original = swapped(obj)
    assert type(obj) is table.subclass_of(original)
    assert vars(obj) == before
    for value in before.values():
        assert type(value) is path_fakes.CallableValue
    assert obj(3) == 4
    assert handler.starts() == [("o", (3,), {})]
    assert handler.ends() == [("o#1", 4, None)]


def test_attribute_wrapper_on_owner_that_forwards_assignments():
    wrapped = path_fakes.Scheduler()
    owner = path_fakes.SetattrForwarder(wrapped)
    handler = StubHandler()
    wrapper = ct._install_attribute_wrapper(owner, "step", owner.step, "a", handler)
    assert vars(owner) == {"wrapped": wrapped, "step": wrapper}
    assert vars(wrapped) == {}
    # step of the owner calls step of the wrapped object, so a wrapper there would call itself.
    assert owner.step(3) == 4
    assert handler.starts() == [("a", (3,), {})]
    assert handler.ends() == [("a#1", 4, None)]


def test_attribute_wrapper_on_class_whose_metaclass_refuses_assignments():
    class Meta(type):
        def __setattr__(cls, name, value):
            raise AttributeError("read-only")

    class Holder(metaclass=Meta):
        @classmethod
        def make(cls, x):
            return x

    handler = StubHandler()
    wrapper = ct._install_attribute_wrapper(Holder, "make", Holder.make, "a", handler)
    assert Holder.make is wrapper
    assert Holder.make(3) == 3
    assert handler.starts() == [("a", (3,), {})]


# ---------------------------------------------------------------------------------------------------------------
# Contract (component_paths_5.md: 5.5)


def test_exception_through_open_calls_of_several_elements():
    # component_paths_5.md: 5.5.7: each open selected call gets its own end with the exception.
    error = ValueError("deep")

    def raising():
        raise error

    holder = types.SimpleNamespace()
    handler = StubHandler()
    ct._install_attribute_wrapper(holder, "f", raising, "f", handler)

    class Middle:
        def __call__(self):
            return holder.f()

    middle = Middle()
    handler.intercept(middle, "o")
    ct._install_class_swap(middle, ct._SubclassTable(), handler)

    module = Recursive()
    module.inner = middle
    handler.intercept(module, "m")
    ct._install_hooks(module, "m", handler)

    with pytest.raises(ValueError) as caught:
        module(0)
    assert caught.value is error
    assert handler.ends() == [("f#3", None, error), ("o#2", None, error), ("m#1", None, error)]


# ---------------------------------------------------------------------------------------------------------------
# Path checks and installation together


@pytest.mark.parametrize("make", [*path_fakes.UNUSABLE_SUBCLASS_CLASSES, *path_fakes.OWN_CLASS_FACTORIES])
def test_calls_reach_the_handler_with_the_mechanism_of_the_path_checks(make):
    # The path checks must not accept a mechanism that the calls bypass (requirements_CP.md: CP15).
    root = types.SimpleNamespace(obj=make())
    original_class = type(root.obj)
    resolution = ct.resolve_paths(root, ["obj"])
    tracked = resolution.paths["obj"][0].tracked
    handler = StubHandler()
    if tracked.mechanism is ct.Mechanism.CLASS_SWAP:
        handler.intercept(tracked.obj, "e")
        ct._install_class_swap(tracked.obj, resolution._subclass_table, handler)
    else:
        assert tracked.mechanism is ct.Mechanism.ATTRIBUTE_WRAPPER
        ct._install_attribute_wrapper(tracked.owner, tracked.name, tracked.obj, "e", handler)
    assert root.obj(1) == 2
    assert handler.starts() == [("e", (1,), {})]
    assert handler.ends() == [("e#1", 2, None)]
    # The object keeps the other methods and attributes of its class.
    assert issubclass(type(tracked.obj), original_class)
