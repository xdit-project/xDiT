"""Tests of ``resolve_paths()`` (component_paths_4.md: 4) with the fakes of ``path_fakes``."""

import functools
import gc
import itertools
import threading
import types
import weakref

import pytest
import torch

from harness import call_tracking as ct
from harness.call_tracking import Mechanism, PathResolution, resolve_paths
from harness.testing import path_fakes


def resolved(root, path):
    """The elements of the one path ``path``, which must have no path error."""
    resolution = resolve_paths(root, [path])
    assert resolution.errors == {}
    assert list(resolution.paths) == [path]
    return resolution.paths[path]


def last_tracked(root, path):
    """The tracked element of the last element of ``path``."""
    return resolved(root, path)[-1].tracked


def path_error(root, path):
    """The reason of the path error of ``path``."""
    resolution = resolve_paths(root, [path])
    assert resolution.paths == {}
    assert list(resolution.errors) == [path]
    return resolution.errors[path]


def assert_same_state(attributes, before):
    """Check that the instance dictionary ``attributes`` has the keys of ``before`` with the same value objects."""
    assert list(attributes) == list(before)
    for name, value in before.items():
        assert attributes[name] is value


def fail_helper(monkeypatch, name, error, *, fail_at, after_change=False):
    """Make the call number ``fail_at`` of the helper ``name`` of ``call_tracking`` raise ``error``, before the action
    of the helper or after it.

    The helpers run no code of the model objects, so a fake object cannot make them fail in this way.
    """
    original = getattr(ct, name)
    calls = 0

    def failing(*args):
        nonlocal calls
        calls += 1
        if calls == fail_at and not after_change:
            raise error
        result = original(*args)
        if calls == fail_at:
            raise error
        return result

    monkeypatch.setattr(ct, name, failing)


class Holder:
    """An owner with a bound method and a classmethod."""

    def method(self, x):
        return x

    @classmethod
    def make(cls, x):
        return x


# ---------------------------------------------------------------------------------------------------------------
# Result and walk (component_paths_4.md: 4.1.3, 4.2)


def test_result_holds_errors_and_paths_in_the_order_of_the_cases():
    model = path_fakes.runner_model()
    case_ids = ["pipe.vae.decode", "pipe.missing", "pipe:2.scheduler.step:7", "refiner_pipe", "pipe"]
    resolution = resolve_paths(model, case_ids)
    assert isinstance(resolution, PathResolution)
    assert list(resolution.paths) == ["pipe.vae.decode", "pipe:2.scheduler.step:7", "pipe"]
    assert resolution.errors.keys() == {"pipe.missing", "refiner_pipe"}
    pipe, scheduler, step = resolution.paths["pipe:2.scheduler.step:7"]
    assert [element.parsed.text for element in (pipe, scheduler, step)] == ["pipe", "scheduler", "step"]
    assert [element.parsed.call_number for element in (pipe, scheduler, step)] == [2, None, 7]
    assert pipe.tracked.obj is model.pipe
    assert scheduler.tracked is None
    assert step.tracked.owner is model.pipe.scheduler


def test_each_resolution_has_its_own_subclass_table():
    # component_paths_4.md: 4.1.3.3
    model = path_fakes.runner_model()
    first, second = (resolve_paths(model, ["pipe"])._subclass_table for _ in range(2))
    assert first.subclass_of(type(model.pipe)) is not second.subclass_of(type(model.pipe))


def test_resolution_holds_the_subclass_table_of_the_class_swap_tests():
    # requirements_CP.md: CP85.2.2: the installation must get the subclass that the path checks made.
    subclasses = []

    class Counted:
        def __init_subclass__(cls):
            subclasses.append(cls)

        def __call__(self):
            return 1

    root = types.SimpleNamespace(first=Counted(), second=Counted())
    resolution = resolve_paths(root, ["first", "second"])
    assert [resolution._subclass_table.subclass_of(Counted)] == subclasses


def test_no_cases():
    resolution = resolve_paths(path_fakes.runner_model(), [])
    assert resolution.errors == {} and resolution.paths == {}


def test_invalid_case_identifier_raises():
    with pytest.raises(ValueError, match="CP30"):
        resolve_paths(path_fakes.runner_model(), ["pipe..vae"])


@pytest.mark.parametrize(
    ("path", "get"),
    [
        ("pipe.transformer.blocks[1]", lambda pipe: pipe.transformer.blocks[1]),
        ("pipe.transformer.blocks[-1]", lambda pipe: pipe.transformer.blocks[2]),
        ("pipe.transformer.keyed_blocks[0]", lambda pipe: pipe.transformer.keyed_blocks["0"]),
        ("pipe.transformer.keyed_blocks[last]", lambda pipe: pipe.transformer.keyed_blocks["last"]),
        ("pipe.block_list[1]", lambda pipe: pipe.block_list[1]),
        ("pipe.block_list[-2]", lambda pipe: pipe.block_list[0]),
        ("pipe.block_tuple[0]", lambda pipe: pipe.block_tuple[0]),
        ("pipe.block_tuple[1]", lambda pipe: pipe.block_tuple[1]),
        ("pipe.block_tuple[-1]", lambda pipe: pipe.block_tuple[2]),
    ],
)
def test_indexes(path, get):
    model = path_fakes.runner_model()
    assert last_tracked(model, path).obj is get(model.pipe)


def test_several_indexes_on_one_element():
    block = path_fakes.Block()
    root = types.SimpleNamespace(grid=[torch.nn.ModuleDict({"7": block})])
    (element,) = resolved(root, "grid[0][7]")
    assert element.tracked.obj is block


class ModuleDictLike(dict):
    """A dictionary that ``isinstance()`` accepts as an ``nn.ModuleDict``."""

    __class__ = torch.nn.ModuleDict


def test_index_of_a_mapping_that_isinstance_accepts_as_a_module_dict():
    by_number, by_text = path_fakes.Block(), path_fakes.Block()
    root = types.SimpleNamespace(blocks=ModuleDictLike({0: by_number, "0": by_text, "last": by_text}))
    assert last_tracked(root, "blocks[0]").obj is by_number
    assert path_error(root, "blocks[last]").startswith("CP30: element blocks[last]: ")


def test_index_of_a_container_whose_class_attribute_raises():
    class Container(list):
        @property
        def __class__(self):
            raise RuntimeError("no class")

    block, other = path_fakes.Block(), path_fakes.Block()
    root = types.SimpleNamespace(blocks=Container([block]), other=other)
    paths = resolve_paths(root, ["blocks[0]", "other"]).paths
    assert paths["blocks[0]"][0].tracked.obj is block
    assert paths["other"][0].tracked.obj is other


def test_index_of_a_subclass_of_module_dict():
    class Blocks(torch.nn.ModuleDict):
        pass

    block = path_fakes.Block()
    root = types.SimpleNamespace(blocks=Blocks({"0": block, "last": path_fakes.Block()}))
    assert last_tracked(root, "blocks[0]").obj is block
    assert last_tracked(root, "blocks[last]").obj is root.blocks["last"]


def test_elements_hold_the_objects_of_the_path():
    # component_paths_4.md: 4.1.3.2: also the objects that are not callable.
    model = path_fakes.runner_model()
    model.stages = [{"first": 1}, types.SimpleNamespace(pipe=model.pipe)]
    stage, pipe, scheduler, step = resolved(model, "stages[1].pipe.scheduler.step")
    assert stage.obj is model.stages[1] and stage.tracked is None
    assert pipe.obj is model.pipe
    assert scheduler.obj is model.pipe.scheduler and scheduler.tracked is None
    assert step.obj == model.pipe.scheduler.step


# ---------------------------------------------------------------------------------------------------------------
# Path errors (component_paths_4.md: 4.5)


@pytest.mark.parametrize(
    ("path", "requirement", "element", "parts"),
    [
        ("missing.vae", "CP140", "missing", ["AttributeError"]),
        ("pipe.missing[0]:2.vae", "CP140", "missing[0]", ["AttributeError"]),
        ("refiner_pipe", "CP40", "refiner_pipe", ["None"]),
        ("refiner_pipe.vae", "CP40", "refiner_pipe", ["None"]),
        ("refiner_pipe[0]", "CP40", "refiner_pipe[0]", ["None"]),
        ("pipe.transformer.blocks[last]", "CP30", "blocks[last]", ["[last]", "ModuleList"]),
        ("pipe.block_list[1-1]", "CP30", "block_list[1-1]", ["[1-1]", "list"]),
        ("pipe.block_list[1_0]", "CP30", "block_list[1_0]", ["[1_0]", "list"]),
        ("pipe.block_list[--1]", "CP30", "block_list[--1]", ["[--1]", "list"]),
        ("pipe.block_list[\u0661]", "CP30", "block_list[\u0661]", ["[\u0661]", "list"]),  # int("\u0661") is 1
        ("pipe.block_mapping[first]", "CP30", "block_mapping[first]", ["[first]", "dict"]),
        ("pipe.block_list[2]", "CP140", "block_list[2]", ["[2]", "IndexError"]),
        ("pipe.block_tuple[-4]", "CP140", "block_tuple[-4]", ["[-4]", "IndexError"]),
        ("pipe.transformer.keyed_blocks[5]", "CP140", "keyed_blocks[5]", ["[5]", "KeyError"]),
        ("pipe.scheduler[0]", "CP140", "scheduler[0]", ["[0]", "TypeError"]),
        (f"pipe.block_list[{'9' * 5000}]", "CP140", f"block_list[{'9' * 5000}]", ["raised"]),
        ("pipe.scheduler", "CP50", "scheduler", ["last element", "Scheduler"]),
        ("pipe.scheduler:1.step", "CP50", "scheduler", ["call number", "Scheduler"]),
        ("pipe.scheduler:0.step", "CP50", "scheduler", ["call number", "Scheduler"]),
        ("pipe.block_mapping_list[0]", "CP50", "block_mapping_list[0]", ["last element", "dict"]),
        ("pipe.block_mapping_list[0]:1.x", "CP50", "block_mapping_list[0]", ["call number", "dict"]),
        ("pipe.functions[0]", "CP15", "functions[0]", ["class swap test", "TypeError", "attribute test", "index"]),
    ],
)
def test_path_errors(path, requirement, element, parts):
    reason = path_error(path_fakes.runner_model(), path)
    assert reason.startswith(f"{requirement}: element {element}: ")
    for part in parts:
        assert part in reason


def test_object_that_only_forwards_the_read_of_call_is_not_callable():
    # callable(obj) decides (CP10): the attribute __call__ of the wrapped object does not make the wrapper callable.
    root = types.SimpleNamespace(pipe=path_fakes.GetattrForwarder(path_fakes.CallableValue()))
    assert path_error(root, "pipe").startswith("CP50: element pipe: ")


def test_callable_element_without_a_rule_before_the_last_element():
    root = types.SimpleNamespace(fns=[functools.partial(path_fakes.function)])
    assert path_error(root, "fns[0].func").startswith("CP15: element fns[0]: ")


def test_any_exception_of_the_indexing_is_a_path_error():
    class Container:
        def __getitem__(self, index):
            raise RuntimeError("no items")

    reason = path_error(types.SimpleNamespace(container=Container()), "container[0]")
    assert reason.startswith("CP140: element container[0]: ")
    assert "RuntimeError: no items" in reason


def test_exception_without_a_message_is_a_path_error():
    class NoMessage(Exception):
        def __str__(self):
            raise RuntimeError("no message")

    class Raising:
        @property
        def fn(self):
            raise NoMessage()

    reason = path_error(types.SimpleNamespace(pipe=Raising()), "pipe.fn")
    assert reason.startswith("CP140: element fn: ") and "NoMessage" in reason


class NamelessError(Exception, metaclass=path_fakes.NamelessMeta):
    pass


class Nameless(metaclass=path_fakes.NamelessMeta):
    """An object that is not callable. The names of its class cannot be read, and its attribute ``error`` raises."""

    fn = property(lambda self: path_fakes.function, lambda self, value: None)

    @property
    def error(self):
        raise NamelessError("no value")


@pytest.mark.parametrize(
    ("path", "requirement"),
    [("x", "CP50"), ("x[key]", "CP30"), ("x[1]", "CP140"), ("x.fn", "CP15"), ("x.error", "CP140"), ("c[0]", "CP15")],
)
def test_class_whose_name_cannot_be_read_does_not_stop_the_other_paths(path, requirement):
    class NamelessCallable(metaclass=path_fakes.NamelessMeta):
        def __init_subclass__(cls):
            raise ValueError("refused")

        def __call__(self):
            return 1

    root = types.SimpleNamespace(x=Nameless(), c=[NamelessCallable()], good=path_fakes.Block())
    resolution = None
    try:
        resolution = resolve_paths(root, [path, "good"])
    except Exception:
        pass  # pytest cannot show an exception whose class has no readable name, so the next line fails instead.
    assert resolution is not None
    assert list(resolution.paths) == ["good"]
    assert resolution.errors[path].startswith(f"{requirement}: element ")


def test_none_after_the_first_element_is_an_object_that_is_not_callable():
    root = types.SimpleNamespace(pipe=types.SimpleNamespace(vae=None))
    assert path_error(root, "pipe.vae").startswith("CP50: element vae: ")


@pytest.mark.parametrize(
    "case_ids", [["target.step"], ["view.step.missing", "target.step"], ["target.step", "view.step.missing"]]
)
def test_path_with_a_path_error_does_not_change_another_path(case_ids):
    class Target:
        def step(self):
            return "requested"

        def alternate(self):
            return "wrong"

    target = Target()

    class View:
        # The first read gives another method of target. During the attribute test, the read gives the wrapper.
        @property
        def step(self):
            return vars(target).get("step", target.alternate)

    resolution = resolve_paths(types.SimpleNamespace(view=View(), target=target), case_ids)
    assert list(resolution.paths) == ["target.step"]
    tracked = resolution.paths["target.step"][-1].tracked
    assert tracked.owner is target and tracked.obj() == "requested"


# ---------------------------------------------------------------------------------------------------------------
# Rules (component_paths_4.md: 4.2.4)


@pytest.mark.parametrize(
    ("path", "mechanism"),
    [
        ("pipe", Mechanism.CLASS_SWAP),
        ("pipe.transformer", Mechanism.HOOKS),
        ("pipe.transformer.blocks", Mechanism.HOOKS),
        ("pipe.block_list[0]", Mechanism.HOOKS),
        ("pipe.vae.encode", Mechanism.ATTRIBUTE_WRAPPER),
        ("pipe.vae.decode", Mechanism.ATTRIBUTE_WRAPPER),
        ("pipe.scheduler.step", Mechanism.ATTRIBUTE_WRAPPER),
        ("pipe.callback", Mechanism.ATTRIBUTE_WRAPPER),
        ("pipe.partial", Mechanism.ATTRIBUTE_WRAPPER),
        ("pipe.builtin", Mechanism.ATTRIBUTE_WRAPPER),
    ],
)
def test_rules(path, mechanism):
    model = path_fakes.runner_model()
    *container_names, name = path.split(".")
    owner = functools.reduce(getattr, container_names, model)
    tracked = last_tracked(model, path)
    assert tracked.mechanism is mechanism
    if mechanism is Mechanism.ATTRIBUTE_WRAPPER:
        assert (tracked.owner, tracked.name) == (owner, name)
        assert tracked.obj == getattr(owner, name)
    else:
        assert tracked.owner is None and tracked.name is None


def test_class_swap_of_an_element_that_ends_with_an_index():
    processor = path_fakes.Pipeline()
    tracked = last_tracked(types.SimpleNamespace(processors=[processor]), "processors[0]")
    assert tracked.obj is processor and tracked.mechanism is Mechanism.CLASS_SWAP


def test_proxy_that_isinstance_accepts_as_a_module_gets_the_class_swap():
    block = path_fakes.Block()
    proxy = path_fakes.ClassForwarder(block)
    assert isinstance(proxy, torch.nn.Module)
    tracked = last_tracked(types.SimpleNamespace(pipe=proxy), "pipe")
    assert tracked.obj is proxy and tracked.mechanism is Mechanism.CLASS_SWAP
    assert type(proxy) is path_fakes.ClassForwarder and type(block) is path_fakes.Block


def test_owner_of_an_object_that_isinstance_accepts_as_a_bound_method():
    # The object has no __self__, so its owner is the object before it.
    class MethodLike:
        __class__ = types.MethodType

        # Without a subclass there is no class swap, so the attribute test runs.
        def __init_subclass__(cls):
            raise TypeError("final")

        def __call__(self):
            return 1

    owner = types.SimpleNamespace(fn=MethodLike())
    tracked = last_tracked(types.SimpleNamespace(owner=owner), "owner.fn")
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER


def test_function_on_the_runner_model_object():
    root = types.SimpleNamespace(fn=path_fakes.function)
    tracked = last_tracked(root, "fn")
    assert tracked.owner is root and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER


def test_attribute_rule_for_method_that_a_getattr_wrapper_forwards():
    model = path_fakes.runner_model()
    scheduler = model.pipe.scheduler
    model.pipe.scheduler = path_fakes.GetattrForwarder(scheduler)
    tracked = last_tracked(model, "pipe.scheduler.step")
    assert tracked.owner is scheduler and tracked.name == "step"
    assert vars(scheduler) == {}
    assert vars(model.pipe.scheduler) == {"wrapped": scheduler}


# ---------------------------------------------------------------------------------------------------------------
# Owner objects (component_paths_4.md: 4.2.4.3.1; CP85.3)


@pytest.mark.parametrize(
    ("make_owner", "part"),
    [
        (path_fakes.slots_owner, "member_descriptor"),
        (path_fakes.slots_only_owner, "TypeError"),
        (path_fakes.property_owner, "property"),
        (functools.partial(path_fakes.descriptor_owner, method="__set__"), "Descriptor"),
        (functools.partial(path_fakes.descriptor_owner, method="__delete__"), "Descriptor"),
        (path_fakes.hidden_deleter_owner, "Field"),
    ],
)
def test_owner_refuses_the_wrapper(make_owner, part):
    value = lambda: 1  # noqa: E731
    owner = make_owner(value)
    before = dict(getattr(owner, "__dict__", {}))
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.fn")
    assert reason.startswith("CP15: element fn: ")
    assert "attribute test: the owner object refuses the wrapper" in reason
    assert part in reason
    assert owner.fn is value
    assert_same_state(getattr(owner, "__dict__", {}), before)


def test_owner_refuses_the_wrapper_for_a_property_of_a_base_class():
    owner = path_fakes.property_owner(path_fakes.function)
    owner.__class__ = type("Derived", (type(owner),), {})
    before = dict(vars(owner))
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.fn")
    assert "attribute test: the owner object refuses the wrapper" in reason
    assert_same_state(vars(owner), before)


def test_owner_that_gives_another_class_refuses_the_wrapper_for_a_property():
    # The class of the owner is type(owner), not owner.__class__.
    owner = path_fakes.property_owner(path_fakes.function)
    owner.__class__ = type("Derived", (type(owner),), {"__class__": path_fakes.Scheduler})
    before = dict(vars(owner))
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.fn")
    assert "attribute test: the owner object refuses the wrapper" in reason
    assert_same_state(vars(owner), before)


def test_first_class_of_the_mro_that_defines_the_name_decides():
    # The property of the base class has no effect on an object of the derived class, which defines a plain function.
    class Base:
        @property
        def fn(self):
            raise AssertionError("not read")

    class Derived(Base):
        def fn(self):
            return 1

    owner = Derived()
    tracked = last_tracked(types.SimpleNamespace(owner=owner), "owner.fn")
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert vars(owner) == {}


@pytest.mark.parametrize("path", ["owner.fn", "owner.step"])
def test_attribute_rule_for_owner_whose_setattr_and_delattr_raise(path):
    # The undo writes the attribute fn, which is in vars(owner), and deletes the attribute step, which is not.
    owner = path_fakes.raising_setattr_owner(path_fakes.function)
    tracked = last_tracked(types.SimpleNamespace(owner=owner), path)
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert_same_state(vars(owner), {"fn": path_fakes.function})


@pytest.mark.parametrize("path", ["owner.fn", "owner.step"])
def test_attribute_rule_for_owner_that_gives_another_class(path):
    # The undo writes the attribute fn and deletes the attribute step.
    class Owner(path_fakes.Scheduler):
        __class__ = type

    owner = Owner()
    owner.fn = path_fakes.function
    tracked = last_tracked(types.SimpleNamespace(owner=owner), path)
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert_same_state(vars(owner), {"fn": path_fakes.function})


def test_attribute_rule_for_owner_whose_setattr_forwards():
    scheduler = path_fakes.Scheduler()
    owner = path_fakes.SetattrForwarder(scheduler)
    tracked = last_tracked(types.SimpleNamespace(owner=owner), "owner.step")
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert_same_state(vars(owner), {"wrapped": scheduler})
    assert vars(scheduler) == {}
    assert owner.step(1) == 2


def test_attribute_rule_for_owner_whose_dictionary_hides_its_keys():
    owner = path_fakes.KeyHidingOwner(fn=path_fakes.function)
    tracked = last_tracked(types.SimpleNamespace(owner=owner), "owner.fn")
    assert tracked.owner is owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert_same_state(path_fakes.stored_attributes(owner), {"fn": path_fakes.function})


@pytest.mark.parametrize("metaclass", [type, path_fakes.HidingMeta])
@pytest.mark.parametrize("name", ["own", "inherited"])
def test_attribute_rule_for_a_class_as_the_owner(metaclass, name):
    class Base:
        def inherited(self):
            return 1

    class Owner(Base, metaclass=metaclass):
        def own(self):
            return 2

    # Python 3.12 adds the key __annotations__ to a class at the first read, for example by functools.wraps. This read
    # adds it before the comparison.
    Owner.__annotations__
    namespace = type.__dict__["__dict__"].__get__(Owner)
    before = dict(namespace)
    tracked = last_tracked(types.SimpleNamespace(owner=Owner), f"owner.{name}")
    assert tracked.owner is Owner and tracked.mechanism is Mechanism.ATTRIBUTE_WRAPPER
    assert_same_state(namespace, before)


# ---------------------------------------------------------------------------------------------------------------
# Read through the path (component_paths_4.md: 4.2."Reason for the read through the path")


def test_classmethod_is_a_path_error():
    holder = Holder()
    declaration = vars(Holder)["make"]
    reason = path_error(types.SimpleNamespace(holder=holder), "holder.make")
    assert reason.startswith("CP15: element make: ")
    assert "the read through the path does not return the wrapper" in reason
    assert vars(Holder)["make"] is declaration
    assert vars(holder) == {}


def test_inherited_classmethod_is_a_path_error():
    # The class of the object has no key for the method, so the undo deletes the attribute of a class.
    class Derived(Holder):
        pass

    before = dict(vars(Derived))
    reason = path_error(types.SimpleNamespace(holder=Derived()), "holder.make")
    assert reason.startswith("CP15: element make: ")
    assert_same_state(vars(Derived), before)


def test_bound_method_stored_on_another_object_is_a_path_error():
    holder, other = Holder(), Holder()
    holder.cb = other.method
    before = dict(vars(holder))
    reason = path_error(types.SimpleNamespace(holder=holder), "holder.cb")
    assert reason.startswith("CP15: element cb: ")
    assert "the read through the path does not return the wrapper" in reason
    assert_same_state(vars(holder), before)
    assert vars(other) == {}


def test_attribute_test_restores_an_attribute_that_holds_none():
    # None is a value that the owner had, not a missing attribute.
    holder, other = Holder(), Holder()
    holder.cb = other.method
    other.cb = None
    path_error(types.SimpleNamespace(holder=holder), "holder.cb")
    assert_same_state(vars(other), {"cb": None})


class EqualToAll:
    """A value that is equal to each object, so only a comparison with ``is`` tells it from another object."""

    def __eq__(self, other):
        return True


def test_attribute_test_restores_a_value_that_is_equal_to_the_wrapper():
    holder, other = Holder(), Holder()
    holder.cb = other.method
    other.cb = value = EqualToAll()
    path_error(types.SimpleNamespace(holder=holder), "holder.cb")
    assert_same_state(vars(other), {"cb": value})


def test_read_through_the_path_that_gives_an_object_equal_to_the_wrapper_is_a_path_error():
    other = Holder()

    class Reader:
        @property
        def cb(self):
            return EqualToAll() if "cb" in vars(other) else other.method

    reason = path_error(types.SimpleNamespace(holder=Reader()), "holder.cb")
    assert "the read through the path does not return the wrapper" in reason


def test_attribute_test_restores_an_attribute_that_the_read_through_the_path_changes():
    other = Holder()

    class ChangesOwner:
        @property
        def cb(self):
            if "cb" in vars(other):
                other.cb = "changed"
            return other.method

    path_error(types.SimpleNamespace(holder=ChangesOwner()), "holder.cb")
    assert vars(other) == {}


def test_bound_method_stored_under_another_name_on_its_object():
    holder = Holder()
    holder.cb = holder.method
    before = dict(vars(holder))
    tracked = last_tracked(types.SimpleNamespace(holder=holder), "holder.cb")
    assert tracked.owner is holder and tracked.name == "cb"
    assert tracked.obj is before["cb"]
    assert_same_state(vars(holder), before)


# ---------------------------------------------------------------------------------------------------------------
# Undo of the tests (component_paths_4.md: 4.2.4.2, 4.2.4.3.5)


def test_class_swap_test_restores_the_class():
    model = path_fakes.runner_model()
    before = dict(vars(model.pipe))
    resolved(model, "pipe")
    assert type(model.pipe) is path_fakes.Pipeline
    assert_same_state(vars(model.pipe), before)


def test_class_swap_test_of_object_that_forwards_assignments_restores_both_classes():
    wrapped = path_fakes.Pipeline()
    obj = path_fakes.SetattrForwarder(wrapped)
    tracked = last_tracked(types.SimpleNamespace(pipe=obj), "pipe")
    assert tracked.obj is obj and tracked.mechanism is Mechanism.CLASS_SWAP
    assert type(obj) is path_fakes.SetattrForwarder
    assert type(wrapped) is path_fakes.Pipeline
    assert_same_state(vars(obj), {"wrapped": wrapped})
    assert vars(wrapped) == {}


@pytest.mark.parametrize("make", path_fakes.OWN_CLASS_FACTORIES)
def test_class_swap_test_of_object_whose_class_defines_its_own_class_attribute(make):
    obj = make()
    cls, before = type(obj), dict(vars(obj))
    tracked = last_tracked(types.SimpleNamespace(pipe=obj), "pipe")
    assert tracked.obj is obj and tracked.mechanism is Mechanism.CLASS_SWAP
    assert type(obj) is cls
    assert_same_state(vars(obj), before)
    for value in before.values():
        assert type(value) is path_fakes.CallableValue
        assert vars(value) == {}


def test_class_swap_test_of_thread_local_object():
    # Its C type has its own setter, which the base setter does not accept.
    class ThreadLocal(threading.local):
        def __call__(self):
            return 1

    obj = ThreadLocal()
    assert last_tracked(types.SimpleNamespace(pipe=obj), "pipe").mechanism is Mechanism.CLASS_SWAP
    assert type(obj) is ThreadLocal


@pytest.mark.parametrize("path", ["pipe.vae.encode", "pipe.vae.decode", "pipe.scheduler.step", "pipe.partial"])
def test_attribute_test_restores_the_owner(path):
    model = path_fakes.runner_model()
    owner = functools.reduce(getattr, path.split(".")[:-1], model)
    before = dict(vars(owner))
    resolved(model, path)
    assert_same_state(vars(owner), before)


def forwarded_field():
    owner = path_fakes.ReadForwarder(types.SimpleNamespace(wrapped=path_fakes.function, fn=lambda: "original"))
    return owner, owner, "owner.wrapped", lambda: owner.fn()


def forwarded_function():
    owner = path_fakes.ReadForwarder(types.SimpleNamespace(fn=lambda: "original"))
    return owner, owner, "owner.fn", lambda: owner.fn()


def merged_dictionary():
    owner = path_fakes.MergedDictForwarder(types.SimpleNamespace(fn=lambda: "original"))
    return owner, owner, "owner.fn", lambda: owner.fn()


def hidden_setter():
    owner = path_fakes.hidden_setter_owner(lambda: "original")
    return owner, owner, "owner.fn", lambda: owner.fn()


def other_owner_with_empty_dictionary():
    other = path_fakes.EmptyDictOwner()
    other.fn = lambda: "original"
    return other, types.SimpleNamespace(fn=other.method), "owner.fn", lambda: other.fn()


def other_owner_with_disguised_dictionary():
    other = path_fakes.DisguisedDictOwner()
    other.fn = lambda: "original"
    return other, types.SimpleNamespace(fn=other.method), "owner.fn", lambda: other.fn()


def other_owner_with_key_hiding_dictionary():
    other = path_fakes.KeyHidingOwner(fn=lambda: "original")
    return other, types.SimpleNamespace(fn=other.method), "owner.fn", lambda: other.fn()


@pytest.mark.parametrize(
    "make",
    [
        forwarded_field,
        forwarded_function,
        merged_dictionary,
        hidden_setter,
        other_owner_with_empty_dictionary,
        other_owner_with_disguised_dictionary,
        other_owner_with_key_hiding_dictionary,
    ],
)
def test_path_checks_keep_the_state_of_an_owner_that_hides_writes(make):
    # Only the state is required here, not whether the path has a path error.
    owner, holder, path, call = make()
    before = dict(path_fakes.stored_attributes(owner))
    assert call() == "original"
    resolve_paths(types.SimpleNamespace(owner=holder), [path])
    assert_same_state(path_fakes.stored_attributes(owner), before)
    assert call() == "original"


@pytest.mark.parametrize("case_ids", itertools.permutations(["holder.fn", "reader.fn"]))
@pytest.mark.parametrize(
    "make",
    [
        other_owner_with_empty_dictionary,
        other_owner_with_disguised_dictionary,
        other_owner_with_key_hiding_dictionary,
    ],
)
def test_path_check_of_an_owner_that_hides_writes_does_not_change_another_path(make, case_ids):
    # holder.fn is a method of the owner, so its attribute test concerns the attribute fn of the owner. reader.fn reads
    # this attribute through another object.
    owner, holder, _, call = make()
    original = path_fakes.stored_attributes(owner)["fn"]
    root = types.SimpleNamespace(holder=holder, reader=path_fakes.GetattrForwarder(owner))
    resolution = resolve_paths(root, case_ids)
    assert resolution.paths["reader.fn"][-1].tracked.obj is original
    assert path_fakes.stored_attributes(owner)["fn"] is original
    assert call() == "original"


def test_attribute_test_reads_through_the_path_between_the_write_and_the_undo():
    other = Holder()
    wrapper_there = []

    class Recording:
        @property
        def cb(self):
            wrapper_there.append("cb" in vars(other))
            return other.method

    path_error(types.SimpleNamespace(holder=Recording()), "holder.cb")
    assert wrapper_there == [False, True]
    assert vars(other) == {}


def test_exception_of_the_undo_of_the_class_swap_test_passes(monkeypatch):
    error = RuntimeError("no way back")
    fail_helper(monkeypatch, "_set_class", error, fail_at=2, after_change=False)
    root = types.SimpleNamespace(pipe=path_fakes.CallableValue())
    with pytest.raises(RuntimeError) as caught:
        resolve_paths(root, ["pipe"])
    assert caught.value is error


@pytest.mark.parametrize(
    ("path", "helper", "fail_at"),
    [
        ("pipe.callback", "_own_value", 3),  # the first two reads note the state and check the write
        ("pipe.scheduler.step", "_base_delete", 1),  # the owner had no such key, so the undo deletes
        ("pipe.callback", "_base_set", 2),  # the owner had the key; the first call writes the wrapper
    ],
)
def test_exception_of_the_undo_of_the_attribute_test_passes(monkeypatch, path, helper, fail_at):
    error = RuntimeError("no undo")
    fail_helper(monkeypatch, helper, error, fail_at=fail_at)
    with pytest.raises(RuntimeError) as caught:
        resolve_paths(path_fakes.runner_model(), [path])
    assert caught.value is error


def test_path_checks_keep_the_state_of_an_owner_whose_dictionary_is_a_slot():
    other = path_fakes.SlotAsDictOwner()
    other.cb = lambda: "original"
    resolve_paths(types.SimpleNamespace(holder=types.SimpleNamespace(cb=other.method)), ["holder.cb"])
    assert other.cb() == "original"
    assert other.state == {}


def test_undo_that_leaves_a_value_equal_to_the_original_raises(monkeypatch):
    # The first call writes the wrapper. The undo does nothing, and the noted value is equal to the wrapper.
    holder, other = Holder(), Holder()
    holder.cb = other.method
    other.cb = EqualToAll()
    base_set, calls = ct._base_set, []

    def first_only(*args):
        calls.append(args)
        if len(calls) == 1:
            base_set(*args)

    monkeypatch.setattr(ct, "_base_set", first_only)
    with pytest.raises(RuntimeError):
        resolve_paths(types.SimpleNamespace(holder=holder), ["holder.cb"])


def test_undo_without_effect_raises(monkeypatch):
    # The model holds the test wrapper then, so the rank must not go on.
    monkeypatch.setattr(ct, "_base_delete", lambda target, name: None)
    with pytest.raises(RuntimeError):
        resolve_paths(path_fakes.runner_model(), ["pipe.scheduler.step"])


# ---------------------------------------------------------------------------------------------------------------
# Exceptions of the steps of the tests (plan/step_10.md: 5.1)


@pytest.mark.parametrize(("fail_at", "step"), [(1, "refuses the wrapper"), (2, "after the write")])
def test_exception_of_a_read_of_the_instance_dictionary(monkeypatch, fail_at, step):
    fail_helper(monkeypatch, "_own_value", LookupError("no dictionary"), fail_at=fail_at)
    owner = types.SimpleNamespace(fn=path_fakes.function)
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.fn")
    assert reason.startswith("CP15: element fn: ")
    assert step in reason and "LookupError: no dictionary" in reason
    assert_same_state(vars(owner), {"fn": path_fakes.function})


def test_exception_of_the_creation_of_the_wrapper(monkeypatch):
    # A value that functools.wraps refuses is a limitation of the wrapper, so the test does not depend on one.
    def failing(*args):
        raise ValueError("no wrapper")

    monkeypatch.setattr(ct, "_make_attribute_wrapper", failing)
    owner = types.SimpleNamespace(fn=path_fakes.function)
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.fn")
    assert "attribute test: the creation of the wrapper raised ValueError: no wrapper" in reason
    assert_same_state(vars(owner), {"fn": path_fakes.function})


@pytest.mark.parametrize("owner", [int, bool])
def test_exception_of_the_write_of_the_wrapper(owner):
    # Python permits no write to an attribute of an immutable class. int defines from_bytes and bool inherits it, so the
    # undo must find in both cases that the write changed nothing.
    reason = path_error(types.SimpleNamespace(owner=owner), "owner.from_bytes")
    assert "attribute test: the write of the wrapper raised TypeError: " in reason


@pytest.mark.parametrize("path", ["pipe.scheduler.step", "pipe.callback"])
def test_exception_after_the_change_of_the_attribute(monkeypatch, path):
    # The owner has no key step and a key callback.
    model = path_fakes.runner_model()
    owner = functools.reduce(getattr, path.split(".")[:-1], model)
    before = dict(vars(owner))
    fail_helper(monkeypatch, "_base_set", ValueError("late"), fail_at=1, after_change=True)
    reason = path_error(model, path)
    assert reason.startswith("CP15: element ")
    assert "attribute test: the write of the wrapper raised ValueError: late" in reason
    assert_same_state(vars(owner), before)


NOT_HELD = "after the write, the instance dictionary of the owner object does not hold the wrapper"


def test_instance_dictionary_without_the_wrapper_after_the_write(monkeypatch):
    # CP85.3 permits the wrapper only in the instance dictionary of the owner.
    monkeypatch.setattr(ct, "_base_set", lambda target, name, value: None)
    reason = path_error(types.SimpleNamespace(owner=types.SimpleNamespace(fn=path_fakes.function)), "owner.fn")
    assert NOT_HELD in reason
    assert "the read through the path does not return the wrapper" in reason


def test_exception_of_the_read_through_the_path_after_a_failed_check(monkeypatch):
    monkeypatch.setattr(ct, "_base_set", lambda target, name, value: None)
    root = types.SimpleNamespace(holder=SecondReadFails(Holder().method, LookupError("second read")))
    reason = path_error(root, "holder.cb")
    assert NOT_HELD in reason
    assert "the read through the path raised LookupError: second read" in reason


def test_instance_dictionary_with_a_value_equal_to_the_wrapper_after_the_write(monkeypatch):
    monkeypatch.setattr(ct, "_base_set", lambda target, name, value: None)
    holder, other = Holder(), Holder()
    holder.cb = other.method
    other.cb = EqualToAll()
    assert NOT_HELD in path_error(types.SimpleNamespace(holder=holder), "holder.cb")


class SecondReadFails:
    """An object whose attribute ``cb`` gives ``value`` at the first read and raises ``error`` at the second read."""

    def __init__(self, value, error):
        self._results = iter([value])
        self._error = error

    @property
    def cb(self):
        for value in self._results:
            return value
        raise self._error


def test_exception_of_the_read_through_the_path():
    other = Holder()
    root = types.SimpleNamespace(holder=SecondReadFails(other.method, LookupError("second read")))
    reason = path_error(root, "holder.cb")
    assert "attribute test: the read through the path raised LookupError: second read" in reason
    assert vars(other) == {}


def test_base_exception_passes_after_the_undo():
    other = Holder()
    root = types.SimpleNamespace(holder=SecondReadFails(other.method, KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        resolve_paths(root, ["holder.cb"])
    assert vars(other) == {}


def test_exception_of_the_creation_of_the_subclass():
    class Refusing(path_fakes.CallableValue):
        def __init_subclass__(cls):
            raise ValueError("refused")

    # The element ends with an index, so the class swap test alone decides.
    reason = path_error(types.SimpleNamespace(objs=[Refusing()]), "objs[0]")
    assert reason.startswith("CP15: element objs[0]: ")
    assert "class swap test: cannot make the class swap subclass" in reason and "ValueError: refused" in reason


@pytest.mark.parametrize("after_change", [False, True])
def test_any_exception_of_the_change_of_the_class(monkeypatch, after_change):
    fail_helper(monkeypatch, "_set_class", ValueError("no swap"), fail_at=1, after_change=after_change)
    obj = path_fakes.CallableValue()
    reason = path_error(types.SimpleNamespace(objs=[obj]), "objs[0]")
    assert "class swap test: the change of the class raised ValueError: no swap" in reason
    assert type(obj) is path_fakes.CallableValue


def test_caught_exceptions_do_not_keep_objects_alive():
    class Local:
        pass

    references = []

    class Raising:
        @property
        def fn(self):
            local = Local()
            references.append(weakref.ref(local))
            raise ValueError("no attribute")

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        resolution = resolve_paths(types.SimpleNamespace(pipe=Raising()), ["pipe.fn"])
        assert resolution.errors and references[0]() is None
    finally:
        if was_enabled:
            gc.enable()


# ---------------------------------------------------------------------------------------------------------------
# Identity (component_paths_3.md: 3.3; CP85.4)


def test_paths_to_one_object_share_the_tracked_element():
    model = path_fakes.runner_model()
    case_ids = ["pipe.transformer.blocks[0]:1", "pipe.transformer.blocks[-3]:2", "pipe.transformer.blocks[1]"]
    paths = resolve_paths(model, case_ids).paths
    first, second, other = (paths[case_id] for case_id in case_ids)
    assert first[2].tracked is second[2].tracked
    assert first[1].tracked is second[1].tracked is other[1].tracked
    assert first[0].tracked is second[0].tracked is other[0].tracked
    assert first[2].tracked is not other[2].tracked


def test_paths_to_one_attribute_share_the_tracked_element():
    model = path_fakes.runner_model()
    model.pipe.other = path_fakes.GetattrForwarder(model.pipe.scheduler)
    case_ids = ["pipe.scheduler.step:1", "pipe.other.step:2"]
    paths = resolve_paths(model, case_ids).paths
    assert paths[case_ids[0]][-1].tracked is paths[case_ids[1]][-1].tracked


def test_elements_with_one_identity_hold_the_object_of_their_own_path():
    # Each read of a method gives a new bound method.
    model = path_fakes.runner_model()
    seen = []

    class Recording:
        @property
        def step(self):
            seen.append(vars(model.pipe.scheduler).get("step", model.pipe.scheduler.step))
            return seen[-1]

    model.pipe.recording = Recording()
    case_ids = ["pipe.scheduler.step:1", "pipe.recording.step:2"]
    paths = resolve_paths(model, case_ids).paths
    first, second = (paths[case_id][-1] for case_id in case_ids)
    assert first.tracked is second.tracked
    assert second.obj is seen[0] and second.obj is not first.obj


def test_one_function_under_two_names_gives_two_tracked_elements():
    owner = types.SimpleNamespace(first=path_fakes.function, second=path_fakes.function)
    case_ids = ["owner.first", "owner.second"]
    paths = resolve_paths(types.SimpleNamespace(owner=owner), case_ids).paths
    assert paths[case_ids[0]][-1].tracked is not paths[case_ids[1]][-1].tracked


def test_one_function_on_two_owners_gives_two_tracked_elements():
    first, second = (types.SimpleNamespace(fn=path_fakes.function) for _ in range(2))
    case_ids = ["first.fn", "second.fn"]
    paths = resolve_paths(types.SimpleNamespace(first=first, second=second), case_ids).paths
    assert paths["first.fn"][-1].tracked.owner is first
    assert paths["second.fn"][-1].tracked.owner is second


def test_no_hash_and_no_eq_of_model_objects():
    class NoHashNoEq:
        def __call__(self):
            return 1

        def method(self):
            return 2

        def __eq__(self, other):
            raise AssertionError("__eq__ called")

        def __hash__(self):
            raise AssertionError("__hash__ called")

    obj = NoHashNoEq()
    root = types.SimpleNamespace(objs=[obj, obj], obj=obj)
    case_ids = ["objs[0]:1", "objs[-1]:2", "obj:3.method"]
    paths = resolve_paths(root, case_ids).paths
    (first,), (second,), (obj_element, method) = (paths[case_id] for case_id in case_ids)
    assert first.tracked is second.tracked is obj_element.tracked
    assert method.tracked.owner is obj
    assert first.tracked != method.tracked
    assert len({first.tracked, second.tracked, method.tracked}) == 2
    assert first != second and len({first, second, method}) == 3  # the resolved elements, which also hold the objects


def test_tracked_element_keeps_its_owner_alive():
    # Without a strong reference, Python could give the id() of the owner to another object. Only the tracked element is
    # left here, because the other elements of the path also hold the owner. The function does not refer to the owner.
    root = types.SimpleNamespace(owner=Holder())
    root.owner.fn = path_fakes.function
    reference = weakref.ref(root.owner)
    tracked = last_tracked(root, "owner.fn")
    del root
    gc.collect()
    assert reference() is not None
    assert tracked.owner is reference()


def test_objects_that_a_path_makes_at_each_read_get_their_own_tracked_elements():
    class Maker:
        @property
        def fresh(self):
            return path_fakes.Pipeline()

    case_ids = ["maker.fresh", "maker.fresh:1", "maker.fresh:2"]
    paths = resolve_paths(types.SimpleNamespace(maker=Maker()), case_ids).paths
    assert len({id(paths[case_id][-1].tracked) for case_id in case_ids}) == 3


def test_repr_of_the_resolution_does_not_contain_the_model_objects():
    class NoRepr(path_fakes.Pipeline):
        def __repr__(self):
            raise AssertionError("__repr__ called")

    root = types.SimpleNamespace(pipe=NoRepr(callback=path_fakes.function))
    # The stage is not callable, and its own repr contains the repr of the pipeline.
    root.pipe.stage = types.SimpleNamespace(pipe=root.pipe, callback=path_fakes.function)
    resolution = resolve_paths(root, ["pipe.callback", "pipe.stage.callback"])
    assert len(resolution.paths) == 2
    repr(resolution)


# ---------------------------------------------------------------------------------------------------------------
# Parents (component_paths_4.md: 4.3; CP80.5)


def assert_parent_error(reason, element, fixing_path):
    """Check the reason of a path whose ``element`` got another parent from the path ``fixing_path``."""
    assert reason.startswith(f"CP80.5: element {element}: ")
    assert repr(fixing_path) in reason
    assert "another configuration can test this path" in reason


def shared_component_model():
    """A runner model object that holds the same callable object ``a`` as its ``pipe``. ``a`` holds the function ``f``
    and the object ``b``, which is not callable and holds a reference back to ``a``."""
    a = path_fakes.Pipeline(f=path_fakes.function)
    a.b = types.SimpleNamespace(a=a)
    return types.SimpleNamespace(a=a, pipe=path_fakes.Pipeline(a=a))


def test_parent_is_the_nearest_tracked_element_before_the_element():
    model = path_fakes.runner_model()
    case_ids = ["pipe.scheduler.step", "pipe.transformer.blocks[0]", "pipe.transformer.blocks[1]"]
    paths = resolve_paths(model, case_ids).paths
    pipe, scheduler, step = paths["pipe.scheduler.step"]
    assert pipe.tracked.parent is None
    assert scheduler.tracked is None
    assert step.tracked.parent is pipe.tracked
    for case_id in case_ids[1:]:
        _, transformer, block = paths[case_id]
        assert transformer.tracked.parent is pipe.tracked
        assert block.tracked.parent is transformer.tracked


def test_parent_of_an_element_after_elements_that_are_not_callable_is_none():
    root = types.SimpleNamespace(stage=types.SimpleNamespace(block=path_fakes.Block()))
    assert last_tracked(root, "stage.block").parent is None


@pytest.mark.parametrize(
    ("make_model", "first", "second", "element"),
    [
        (path_fakes.runner_model, "pipe.transformer:1", "second_pipe.transformer:2", "transformer"),
        (path_fakes.runner_model, "pipe.transformer.blocks[0]", "second_pipe.transformer.blocks[1]", "transformer"),
        (shared_component_model, "a.f", "pipe.a.f", "a"),  # the parent none
    ],
)
def test_first_path_fixes_the_parent(make_model, first, second, element):
    for fixing_path, later_path in [(first, second), (second, first)]:
        resolution = resolve_paths(make_model(), [fixing_path, later_path])
        assert list(resolution.paths) == [fixing_path]
        assert list(resolution.errors) == [later_path]
        assert_parent_error(resolution.errors[later_path], element, fixing_path)


def test_element_of_the_attribute_rule_has_one_parent():
    # Each read of a method gives a new bound method, so only the owner and the name show that it is the same element.
    model = path_fakes.runner_model()
    model.second_pipe.scheduler = model.pipe.scheduler
    resolution = resolve_paths(model, ["pipe.scheduler.step", "second_pipe.scheduler.step"])
    assert list(resolution.paths) == ["pipe.scheduler.step"]
    assert_parent_error(resolution.errors["second_pipe.scheduler.step"], "step", "pipe.scheduler.step")


def test_parent_error_names_the_element_as_its_own_path_writes_it():
    block = path_fakes.Block()
    root = types.SimpleNamespace(
        pipe=path_fakes.Pipeline(blocks=[block]), second_pipe=path_fakes.Pipeline(layers=[None, block])
    )
    resolution = resolve_paths(root, ["pipe.blocks[0]", "second_pipe.layers[-1]:3"])
    assert_parent_error(resolution.errors["second_pipe.layers[-1]:3"], "layers[-1]", "pipe.blocks[0]")


def test_element_two_times_in_one_path_has_two_parents():
    resolution = resolve_paths(shared_component_model(), ["pipe.a.b.a", "a.f"])
    assert list(resolution.errors) == ["pipe.a.b.a"]
    assert_parent_error(resolution.errors["pipe.a.b.a"], "a", "pipe.a.b.a")
    # The first path fixed no parent, so a can have the parent none here.
    assert resolution.paths["a.f"][0].tracked.parent is None


def test_path_with_a_parent_error_fixes_no_parent():
    model = path_fakes.runner_model()
    # The second path has its parent error at transformer. The elements before and after it are in no earlier path.
    model.stage = path_fakes.Pipeline(pipe=model.second_pipe)
    model.block = model.pipe.transformer.blocks[0]
    case_ids = ["pipe.transformer", "second_pipe.transformer.blocks[0]", "stage.pipe.vae", "block"]
    resolution = resolve_paths(model, case_ids)
    assert_parent_error(resolution.errors.pop(case_ids[1]), "transformer", "pipe.transformer")
    assert resolution.errors == {}
    stage, second_pipe, _ = resolution.paths["stage.pipe.vae"]
    assert second_pipe.tracked.parent is stage.tracked
    assert resolution.paths["block"][0].tracked.parent is None


def test_path_with_an_overlap_keeps_the_parents_that_it_fixed():
    case_ids = ["pipe.transformer", "pipe.transformer:1", "second_pipe.transformer.blocks[0]"]
    resolution = resolve_paths(path_fakes.runner_model(), case_ids)
    assert resolution.paths == {}
    assert resolution.errors[case_ids[0]].startswith("CP120: ")
    assert resolution.errors[case_ids[1]].startswith("CP120: ")
    assert_parent_error(resolution.errors[case_ids[2]], "transformer", case_ids[0])


def test_valid_path_has_the_parents_that_an_overlapping_path_fixed():
    case_ids = ["pipe.transformer", "pipe.transformer:1", "pipe.transformer.blocks[0]"]
    resolution = resolve_paths(path_fakes.runner_model(), case_ids)
    assert list(resolution.paths) == case_ids[2:]
    pipe, transformer, block = resolution.paths[case_ids[2]]
    assert transformer.tracked.parent is pipe.tracked
    assert block.tracked.parent is transformer.tracked


# ---------------------------------------------------------------------------------------------------------------
# Overlap (component_paths_4.md: 4.4; CP120)


@pytest.mark.parametrize(
    "case_ids",
    [
        ["pipe.transformer:1", "pipe.transformer:2"],
        ["pipe:1.transformer:1", "pipe:2.transformer:1"],
        ["pipe:1.transformer", "pipe:2.transformer:1"],
        ["pipe.transformer.blocks[0]:1", "pipe.transformer.blocks[-3]:2"],
        ["pipe:1.scheduler.step", "pipe:2.scheduler.step"],
        ["pipe.vae:0.decode", "pipe.vae:1.decode"],
        ["pipe", "pipe.transformer", "pipe.transformer.blocks[0]", "pipe.transformer.blocks[1]"],  # other components
    ],
)
def test_disjoint_paths(case_ids):
    resolution = resolve_paths(path_fakes.runner_model(), case_ids)
    assert resolution.errors == {}
    assert list(resolution.paths) == case_ids


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("pipe.transformer.blocks[0]", "pipe.transformer.blocks[-3]"),
        ("pipe.transformer.blocks[0]:1", "pipe.transformer:1.blocks[0]"),
        ("pipe.vae:0.decode", "pipe.vae.decode"),
        ("pipe.transformer:3", "pipe.transformer:03"),
        ("pipe:1.transformer:2", "pipe.transformer:2"),
    ],
)
def test_overlapping_paths(first, second):
    resolution = resolve_paths(path_fakes.runner_model(), [first, second])
    assert resolution.paths == {}
    assert resolution.errors.keys() == {first, second}
    for path, other in [(first, second), (second, first)]:
        reason = resolution.errors[path]
        last_element = path.split(".")[-1].split(":")[0]
        assert reason.startswith(f"CP120: element {last_element}: ")
        assert repr(other) in reason
        assert repr(path) not in reason


def test_overlap_ignores_elements_that_are_not_callable():
    # Both paths have the tracked elements pipe and step, but not the same number of other elements before step.
    model = path_fakes.runner_model()
    model.pipe.group = types.SimpleNamespace(scheduler=model.pipe.scheduler)
    disjoint = ["pipe.scheduler.step:1", "pipe.group.scheduler.step:2"]
    assert list(resolve_paths(model, disjoint).paths) == disjoint
    overlapping = ["pipe:1.scheduler.step", "pipe.group.scheduler.step"]
    errors = resolve_paths(model, overlapping).errors
    assert errors.keys() == set(overlapping)
    assert all(reason.startswith("CP120: element step: ") for reason in errors.values())


def test_overlap_names_every_overlapping_path_and_no_other_path():
    case_ids = ["pipe.transformer:1", "pipe.transformer", "pipe.vae", "pipe.transformer:2", "pipe:1.transformer:2"]
    resolution = resolve_paths(path_fakes.runner_model(), case_ids)
    named = {path: {other for other in case_ids if repr(other) in reason} for path, reason in resolution.errors.items()}
    assert named == {
        "pipe.transformer:1": {"pipe.transformer"},
        "pipe.transformer": {"pipe.transformer:1", "pipe.transformer:2", "pipe:1.transformer:2"},
        "pipe.transformer:2": {"pipe.transformer", "pipe:1.transformer:2"},
        "pipe:1.transformer:2": {"pipe.transformer", "pipe.transformer:2"},
    }
    assert list(resolution.paths) == ["pipe.vae"]


# ---------------------------------------------------------------------------------------------------------------
# Order of the stages (component_paths_4.md: 4.1.2)


def test_path_with_an_element_error_does_not_take_part_in_the_later_stages():
    # Both wrong paths contain transformer with the parent second_pipe, which would block pipe.transformer.
    case_ids = ["second_pipe.transformer.missing", "second_pipe.transformer.blocks[9]", "pipe.transformer"]
    resolution = resolve_paths(path_fakes.runner_model(), case_ids)
    assert list(resolution.paths) == ["pipe.transformer"]
    assert all(resolution.errors[case_id].startswith("CP140: ") for case_id in case_ids[:2])


def test_path_with_a_parent_error_does_not_take_part_in_the_overlap():
    resolution = resolve_paths(path_fakes.runner_model(), ["pipe.transformer", "second_pipe.transformer"])
    assert list(resolution.paths) == ["pipe.transformer"]
    assert resolution.errors["second_pipe.transformer"].startswith("CP80.5: ")
