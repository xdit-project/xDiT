"""Tests of ``CallTracker`` (component_paths_5.md: 5 and component_paths_6.md: 6) with real path resolutions."""

import collections
import copy
import functools
import inspect
import itertools
import types

import pytest
import torch

from harness.call_tracking import CallTracker, InterceptionRecord, resolve_paths
from harness.testing import path_fakes


# torch turns an exception of an always_call hook in its except path into a warning; it must fail the test.
pytestmark = pytest.mark.filterwarnings("error")


class RecordingObserver:
    """An observer that records its calls. Its token of a call is the pair of the case and the call identifier."""

    def __init__(self):
        self.started = []  # (case_id, call_id, args, kwargs)
        self.ended = []  # (call_id, result, exception)
        self.end_error = None  # raised by call_ended() when the call returned

    def call_started(self, case_id, call_id, args, kwargs):
        self.started.append((case_id, call_id, args, kwargs))
        return case_id, call_id

    def call_ended(self, token, result, exception):
        self.ended.append((token[1], result, exception))
        if exception is None and self.end_error is not None:
            raise self.end_error

    def call_ids(self, case_id=None):
        """The call identifiers of the started calls, of all cases or of ``case_id``."""
        return [call_id for case, call_id, *_ in self.started if case_id in (None, case)]


def track(root, *case_ids):
    """A tracker for the paths ``case_ids``, which must have no path error, and its observer."""
    resolution = resolve_paths(root, case_ids)
    assert resolution.errors == {}
    observer = RecordingObserver()
    return CallTracker(resolution, observer), observer


def namespace(**attributes):
    return types.SimpleNamespace(**attributes)


class Component:
    """A callable object that is not a module. A call runs ``body`` with the arguments, if it is set. The keyword
    arguments of the constructor become attributes."""

    def __init__(self, body=None, **attributes):
        self.body = body
        vars(self).update(attributes)

    def __call__(self, *args, **kwargs):
        return None if self.body is None else self.body(*args, **kwargs)

    def method(self, *args, **kwargs):
        return "method", args, kwargs


# ---------------------------------------------------------------------------------------------------------------
# Counters and selection (component_paths_6.md: 6.1-6.2)


def test_call_resets_the_counters_of_all_descendants():
    c = Component()
    b = Component(c=c)
    a = Component(b=b)
    tracker, observer = track(namespace(a=a), "a.b.c", "a.b")
    with tracker.counting():
        a(), b(), c(), c(), b(), c(), a(), c(), b(), c()
    assert observer.call_ids() == [
        "a:1.b:1",
        "a:1.b:1.c:1",
        "a:1.b:1.c:2",
        "a:1.b:2",
        "a:1.b:2.c:1",
        "a:2.b:0.c:1",
        "a:2.b:1",
        "a:2.b:1.c:1",
    ]


def test_call_resets_all_children_and_no_other_counter():
    a = Component(b=Component(), c=Component())
    other = Component()
    tracker, observer = track(namespace(a=a, other=other), "a.b", "a.c", "other")
    with tracker.counting():
        a(), a.b(), a.c(), other(), a.b(), a(), a.b(), a.c(), other()
    assert observer.call_ids("a.b") == ["a:1.b:1", "a:1.b:2", "a:2.b:1"]
    assert observer.call_ids("a.c") == ["a:1.c:1", "a:2.c:1"]
    assert observer.call_ids("other") == ["other:1", "other:2"]


def test_call_number_zero_selects_the_calls_before_the_first_call_of_the_element():
    model = path_fakes.runner_model()
    tracker, observer = track(model, "pipe.vae:0.decode")
    with tracker.counting():
        model.pipe(1.0)
        model.pipe.vae.decode(5.0)
    assert observer.call_ids() == ["pipe:1.vae:0.decode:1", "pipe:1.vae:0.decode:2"]


def test_call_number_zero_does_not_select_calls_after_a_call_of_the_element():
    a = Component(b=Component())
    tracker, observer = track(namespace(a=a), "a:0.b")
    with tracker.counting():
        a.b(), a(), a.b()
    assert observer.call_ids() == ["a:0.b:1"]


def test_calls_from_outside_the_call_of_the_parent_count():
    # requirements_CP.md: CP110
    model = path_fakes.runner_model()
    tracker, observer = track(model, "pipe.transformer")
    with tracker.counting():
        model.pipe.transformer(1.0)
        model.pipe(1.0)
        model.second_pipe(1.0)
    assert observer.call_ids() == ["pipe:0.transformer:1"] + [f"pipe:1.transformer:{n}" for n in (1, 2, 3, 4)]


def test_call_during_an_open_call_of_the_same_element_counts():
    b = Component()

    def body(depth):
        b()
        if depth:
            a(depth - 1)
        b()

    a = Component(body, b=b)
    tracker, observer = track(namespace(a=a), "a", "a.b")
    with tracker.counting():
        a(1)
    assert observer.call_ids() == ["a:1", "a:1.b:1", "a:2", "a:2.b:1", "a:2.b:2", "a:2.b:3"]
    assert [call_id for call_id, *_ in observer.ended if "b" not in call_id] == ["a:2", "a:1"]


def test_cases_that_share_elements():
    a = Component(b=Component())
    case_ids = ("a:1.b:1", "a:2.b", "a:1.b:3", "a:2")
    tracker, observer = track(namespace(a=a), *case_ids)
    with tracker.counting():
        a(), a.b(), a.b(), a.b(), a(), a.b()
    assert [started[:2] for started in observer.started] == [
        ("a:1.b:1", "a:1.b:1"),
        ("a:1.b:3", "a:1.b:3"),
        ("a:2", "a:2"),
        ("a:2.b", "a:2.b:1"),
    ]


def test_paths_with_one_identity_share_the_counter():
    # component_paths_3.md: 3.3.2
    transformer = path_fakes.Transformer()
    tracker, observer = track(namespace(m=transformer), "m.blocks[0]:1", "m.blocks[-3]:2")
    with tracker.counting():
        transformer.blocks[0](1.0)
        transformer.blocks[0](1.0)
    assert observer.call_ids() == ["m:0.blocks[0]:1", "m:0.blocks[-3]:2"]


def test_path_without_call_numbers_selects_every_call():
    model = path_fakes.runner_model()
    tracker, observer = track(model, "pipe.transformer.blocks[1]")
    with tracker.counting():
        model.pipe(1.0)
        model.pipe(1.0)
    expected = [f"pipe:{p}.transformer:{t}.blocks[1]:1" for p in (1, 2) for t in (1, 2)]
    assert observer.call_ids() == expected
    assert [call_id for call_id, *_ in observer.ended] == expected


def test_call_that_no_case_selects_does_not_reach_the_observer():
    model = path_fakes.runner_model()
    tracker, observer = track(model, "pipe:2.transformer:1", "pipe.scheduler.step:9", "pipe.vae:1.decode")
    with tracker.counting():
        assert model.pipe(1.0) == 10.0
    assert observer.started == [] and observer.ended == []


def test_two_cases_that_select_one_call_raise():
    # The path checks exclude this (component_paths_4.md: 4.4), so the test copies a case under another identifier.
    model = path_fakes.runner_model()
    for path in ("pipe", "pipe.transformer", "pipe.vae.decode"):
        resolution = resolve_paths(model, [path])
        resolution.paths["duplicate"] = resolution.paths[path]
        observer = RecordingObserver()
        tracker = CallTracker(resolution, observer)
        call = tracker.replay_target(path) if path != "pipe.vae.decode" else model.pipe.vae.decode
        with tracker.counting(), pytest.raises(RuntimeError, match="duplicate"):
            call(1.0)
        assert observer.started == [] and observer.ended == []


# ---------------------------------------------------------------------------------------------------------------
# Call identifiers (component_paths_6.md: 6.3)


def test_call_identifier_of_an_element_that_is_not_callable():
    model = path_fakes.runner_model()
    tracker, observer = track(model, "pipe.scheduler.step")
    with tracker.counting():
        model.pipe(1.0)
    assert observer.call_ids() == ["pipe:1.scheduler.step:1", "pipe:1.scheduler.step:2"]


def test_call_identifier_of_an_element_with_an_index_that_is_not_callable():
    model = namespace(schedulers=[path_fakes.Scheduler(), path_fakes.Scheduler()])
    tracker, observer = track(model, "schedulers[-1].step")
    with tracker.counting():
        model.schedulers[0].step(1.0)
        model.schedulers[1].step(1.0)
    assert observer.call_ids() == ["schedulers[-1].step:1"]


def test_call_identifier_keeps_names_and_indexes_as_written():
    model = path_fakes.runner_model()
    transformer = model.pipe.transformer
    setattr(model, "é", transformer)
    case_ids = ["é.blocks[-1]", "é.keyed_blocks[last]", "é.keyed_blocks[0]:01"]
    tracker, observer = track(model, *case_ids)
    with tracker.counting():
        transformer(1.0)
        transformer.keyed_blocks["last"](1.0)
        transformer.keyed_blocks["0"](1.0)
    assert [started[:2] for started in observer.started] == [
        ("é.blocks[-1]", "é:1.blocks[-1]:1"),
        ("é.keyed_blocks[last]", "é:1.keyed_blocks[last]:1"),
        ("é.keyed_blocks[0]:01", "é:1.keyed_blocks[0]:1"),
    ]


def run_of_all_kinds(model):
    """Calls of the components of ``path_fakes.runner_model()`` from the pipeline and from outside it."""
    model.pipe.transformer(1.0)
    model.pipe(1.0)
    model.second_pipe(1.0)
    model.pipe.vae.decode(1.0)
    model.pipe(1.0)
    model.pipe.transformer.blocks[0](1.0)


ALL_KINDS = ("pipe", "pipe.transformer", "pipe.transformer.blocks[0]", "pipe.scheduler.step", "pipe.vae.decode")


def call_ids_of_run(*case_ids):
    model = path_fakes.runner_model()
    tracker, observer = track(model, *case_ids)
    with tracker.counting():
        run_of_all_kinds(model)
    return observer.call_ids()


def test_call_identifiers_are_unique_and_select_exactly_their_call():
    call_ids = call_ids_of_run(*ALL_KINDS)
    # 2 calls of pipe, 7 of the transformer, 8 of its block, 4 of step and 3 of decode.
    assert len(call_ids) == len(set(call_ids)) == 24
    for call_id in call_ids:
        assert call_ids_of_run(call_id) == [call_id]


# ---------------------------------------------------------------------------------------------------------------
# counting() (component_paths_5.md: 5.1.3)


def call_each_kind(model):
    model.pipe(1.0)
    model.pipe.transformer.blocks[0](1.0)
    model.pipe.vae.decode(1.0)


def test_calls_outside_the_context_do_not_count():
    model = path_fakes.runner_model()
    tracker, observer = track(model, *ALL_KINDS)
    call_each_kind(model)
    assert observer.started == []
    with tracker.counting():
        model.pipe(1.0)
    inside = list(observer.started)
    assert observer.call_ids("pipe") == ["pipe:1"]
    assert observer.call_ids("pipe.vae.decode") == ["pipe:1.vae:0.decode:1"]
    call_each_kind(model)
    assert observer.started == inside and len(observer.ended) == len(inside)
    # The counters did not change after the context, so the next counted call continues them.
    with tracker.counting():
        model.pipe.vae.decode(1.0)
    assert observer.call_ids()[len(inside) :] == ["pipe:1.vae:0.decode:2"]


def test_replays_do_not_count():
    model = path_fakes.runner_model()
    tracker, observer = track(model, *ALL_KINDS)
    with tracker.counting():
        model.pipe(1.0)
    started = list(observer.started)
    for case_id, result in zip(ALL_KINDS, (10.0, 4.0, 2.0, 2.0, 2.0), strict=True):
        assert tracker.replay_target(case_id)(1.0) == result
    assert observer.started == started
    with tracker.counting():
        model.pipe.vae.decode(1.0)
    assert observer.call_ids()[len(started) :] == ["pipe:1.vae:0.decode:2"]


# For each mechanism, a function that makes a model whose component ``target`` runs ``body``.
MODELS_BY_MECHANISM = {
    "hooks": lambda body: namespace(target=BodyModule(body)),
    "class_swap": lambda body: namespace(target=Component(body)),
    "attribute_wrapper": lambda body: namespace(target=body),
}


class BodyModule(torch.nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, *args, **kwargs):
        return self.body(*args, **kwargs)


@pytest.mark.parametrize("mechanism", MODELS_BY_MECHANISM)
def test_exception_that_leaves_the_context_ends_the_open_call(mechanism):
    error = ValueError("boom")

    def body(fail):
        if fail:
            raise error
        return "result"

    model = MODELS_BY_MECHANISM[mechanism](body)
    tracker, observer = track(model, "target")
    assert [record.mechanism for record in tracker.interception_records()] == [mechanism]
    with pytest.raises(ValueError) as caught:
        with tracker.counting():
            model.target(True)
    assert caught.value is error
    assert observer.ended == [("target:1", None, error)]
    assert model.target(False) == "result"
    assert observer.call_ids() == ["target:1"] and len(observer.ended) == 1
    with tracker.counting():
        model.target(False)
    assert observer.call_ids() == ["target:1", "target:2"]


# ---------------------------------------------------------------------------------------------------------------
# Contract with the observer (component_paths_5.md: 5.5)


@pytest.mark.parametrize("mechanism", MODELS_BY_MECHANISM)
def test_observer_gets_the_arguments_and_the_result(mechanism):
    result = object()
    model = MODELS_BY_MECHANISM[mechanism](lambda *args, **kwargs: result)
    tracker, observer = track(model, "target")
    first, second = object(), object()
    with tracker.counting():
        assert model.target(first, 2, key=second) is result
        assert model.target() is result
    (_, _, args, kwargs), without_arguments = observer.started
    assert args[0] is first and args[1:] == (2,)
    assert list(kwargs) == ["key"] and kwargs["key"] is second
    assert without_arguments == ("target", "target:2", (), {})
    assert [(call_id, value is result, exception) for call_id, value, exception in observer.ended] == [
        ("target:1", True, None),
        ("target:2", True, None),
    ]


@pytest.mark.parametrize("mechanism", MODELS_BY_MECHANISM)
def test_exception_of_call_ended_reaches_the_caller(mechanism):
    model = MODELS_BY_MECHANISM[mechanism](lambda: 1)
    tracker, observer = track(model, "target")
    observer.end_error = RuntimeError("sync")
    with tracker.counting(), pytest.raises(RuntimeError) as caught:
        model.target()
    assert caught.value is observer.end_error
    assert observer.ended == [("target:1", 1, None)]


def test_exception_through_open_calls_of_several_cases():
    error = ValueError("deep")
    model = path_fakes.runner_model()

    def raising(x):
        raise error

    model.pipe.transformer.blocks[2].forward = raising
    tracker, observer = track(model, "pipe", "pipe.transformer", "pipe.transformer.blocks[2]")
    with tracker.counting(), pytest.raises(ValueError) as caught:
        model.pipe(1.0)
    assert caught.value is error
    assert observer.call_ids() == ["pipe:1", "pipe:1.transformer:1", "pipe:1.transformer:1.blocks[2]:1"]
    assert observer.ended == [(call_id, None, error) for call_id in reversed(observer.call_ids())]


# ---------------------------------------------------------------------------------------------------------------
# Interception records and replay targets (component_paths_5.md: 5.6-5.7)


def test_interception_records():
    # The example of component_paths_5.md: 5.6.3, with a path error in addition.
    pipe = path_fakes.Pipeline(
        transformer=path_fakes.Transformer(), transformer_2=path_fakes.Transformer(), vae=path_fakes.Vae()
    )
    cases = ("pipe.transformer", "pipe.transformer.blocks[0]", "pipe.transformer_2:5", "pipe.vae.decode")
    resolution = resolve_paths(namespace(pipe=pipe), ["pipe.missing", *cases])
    assert list(resolution.errors) == ["pipe.missing"]
    assert CallTracker(resolution, RecordingObserver()).interception_records() == [
        InterceptionRecord("object", "class_swap", "pipe", cases),
        InterceptionRecord("object", "hooks", "pipe.transformer", cases[:2]),
        InterceptionRecord("object", "hooks", "pipe.transformer.blocks[0]", cases[1:2]),
        InterceptionRecord("object", "hooks", "pipe.transformer_2", cases[2:3]),
        InterceptionRecord("object", "hooks", "pipe.vae", cases[3:]),
        InterceptionRecord("attribute", "attribute_wrapper", "pipe.vae.decode", cases[3:]),
    ]


def test_interception_record_names_the_element_as_the_first_path_writes_it():
    model = path_fakes.runner_model()
    # The scheduler is not callable, so it has no record, but the path of step contains it.
    case_ids = ("pipe:2.transformer.blocks[-3]:1", "pipe.transformer:1.blocks[0]:2", "pipe:1.scheduler.step")
    tracker, _ = track(model, *case_ids)
    assert [(record.element, record.cases) for record in tracker.interception_records()] == [
        ("pipe", case_ids),
        ("pipe.transformer", case_ids[:2]),
        ("pipe.transformer.blocks[-3]", case_ids[:2]),
        ("pipe.scheduler.step", case_ids[2:]),
    ]


def test_replay_target():
    model = path_fakes.runner_model()
    decode = model.pipe.vae.decode
    tracker, observer = track(model, "pipe", "pipe.transformer:2", "pipe.vae.decode")
    assert tracker.replay_target("pipe") is model.pipe
    assert tracker.replay_target("pipe.transformer:2") is model.pipe.transformer
    assert tracker.replay_target("pipe.vae.decode") is decode
    # Other code wraps the attribute again after the installation.
    installed = model.pipe.vae.decode
    model.pipe.vae.decode = lambda x: installed(x) * 100
    assert tracker.replay_target("pipe.vae.decode") is decode
    with tracker.counting():
        assert model.pipe.vae.decode(1.0) == 200.0
    assert observer.call_ids() == ["pipe:0.vae:0.decode:1"]


@pytest.mark.parametrize("make", path_fakes.MISLEADING_CALL_CLASSES)
def test_class_swap_keeps_the_calls_of_a_misleading_callable(make):
    # The control call comes before the installation: a comparison of the capture with the replay cannot show a result
    # that the interception changes in both. The call through `saved` counts only with the object rule, which CP15
    # requires, because the calls of these objects can be intercepted.
    root = namespace(objs=[make()])
    saved = root.objs[0]
    expected = saved(1, flag=True)
    signature = inspect.signature(saved.__call__)
    tracker, observer = track(root, "objs[0]")
    assert inspect.signature(saved.__call__) == signature
    assert saved(1, flag=True) == expected
    assert observer.started == []
    with tracker.counting():
        assert saved(1, flag=True) == expected
    assert observer.started == [("objs[0]", "objs[0]:1", (1,), {"flag": True})]
    assert observer.ended == [("objs[0]:1", expected, None)]
    assert tracker.replay_target("objs[0]")(1, flag=True) == expected


def test_path_through_a_class_swap_object_reaches_a_child_of_its_class():
    # The attribute rule would put a function without the attributes of the class in place of the parent.
    class Parent(path_fakes.StaticBinderCallable):
        child = staticmethod(lambda x: x + 1)

    root = namespace(parent=Parent())
    tracker, observer = track(root, "parent", "parent.child")
    with tracker.counting():
        assert root.parent.child(2) == 3
    assert observer.call_ids() == ["parent:0.child:1"]


def test_cases_of_one_method_share_the_replay_target():
    # CP85.5: the target is the value that the wrapper calls. Each read of a method gives another
    # object, so the two paths reached different ones.
    model = path_fakes.runner_model()
    tracker, _ = track(model, "pipe.scheduler.step:1", "pipe.scheduler.step:2")
    target = tracker.replay_target("pipe.scheduler.step:1")
    assert target is tracker.replay_target("pipe.scheduler.step:2")
    assert target(1.0) == 2.0


# ---------------------------------------------------------------------------------------------------------------
# Attribute wrappers: owner objects and order


def test_method_that_a_wrapper_object_forwards():
    # component_paths_3.md: 3.2."Examples".3
    class Wrapped:
        def step(self, x):
            return x + 1

        def run(self, x):
            return self.step(x)

    wrapper_object = path_fakes.GetattrForwarder(Wrapped())
    tracker, observer = track(namespace(pipe=wrapper_object), "pipe.step")
    with tracker.counting():
        assert wrapper_object.run(1) == 2
        assert wrapper_object.step(5) == 6
    assert [started[1:3] for started in observer.started] == [("pipe.step:1", (1,)), ("pipe.step:2", (5,))]


def test_bound_method_stored_under_another_name():
    # CP15; component_paths_4.md: 4.2."Reason for the read through the path"
    holder = Component()
    holder.cb = holder.method
    tracker, observer = track(namespace(holder=holder), "holder.cb")
    with tracker.counting():
        assert holder.method(1) == ("method", (1,), {})
        assert observer.started == []
        assert holder.cb(2) == ("method", (2,), {})
    assert observer.started == [("holder.cb", "holder:0.cb:1", (2,), {})]


@pytest.mark.parametrize("case_ids", itertools.permutations(["a.f", "a.f.g", "a.f.g.h", "b.f"]))
def test_functions_stored_on_functions(case_ids):
    # component_paths_5.md: 5.1.1. The function f is the original value of two elements.
    def f(x):
        return "f", x

    def g(x):
        return "g", x

    def h(x):
        return "h", x

    f.g, g.h = g, h
    model = namespace(a=namespace(f=f), b=namespace(f=f))
    tracker, observer = track(model, *case_ids)
    with tracker.counting():
        assert model.a.f(1) == ("f", 1)
        assert model.a.f.g(2) == ("g", 2)
        assert model.a.f.g.h(3) == ("h", 3)
        assert model.b.f(4) == ("f", 4)
        assert model.b.f.g(5) == ("g", 5)
    assert observer.call_ids() == ["a.f:1", "a.f:1.g:1", "a.f:1.g:1.h:1", "b.f:1", "a.f:1.g:2"]


def test_functions_that_hold_each_other():
    # The test does not specify which calls reach the observer (known_limitations.md: 51.5).
    def f(x):
        return "f", x

    def g(x):
        return "g", x

    f.g, g.f = g, f
    model = namespace(f=f)
    tracker, _ = track(model, "f.g.f")
    with tracker.counting():
        assert model.f(1) == ("f", 1)
        assert model.f.g(2) == ("g", 2)
        assert model.f.g.f(3) == ("f", 3)


class Nested:
    def __init__(self, *args):
        self.args = args

    def __eq__(self, other):
        return type(other) is Nested and self.args == other.args


def class_and_subclass():
    """A new class with an attribute of each kind, and a subclass of it."""

    def arguments(*args):
        return args

    class C(dict):
        def plain(self, x):
            return "plain", x

        static = staticmethod(lambda x: ("static", x))
        class_method = classmethod(lambda cls, x: ("class_method", cls.__name__, x))
        partial_method = functools.partialmethod(lambda self, y, x: ("partial_method", y, x), 7)
        partial = functools.partial(arguments, 1)
        builtin = len
        nested = Nested

    class D(C):
        pass

    return C, D


def results_on_class(C, D, name):
    """The results of the calls of the attribute ``name`` through ``C``, an object of ``C`` and an object of ``D``."""
    # Through the class, these two get the object as an argument.
    receiver = (C(),) if name in ("plain", "partial_method") else ()
    results = {"C": getattr(C, name)(*receiver, "ab"), "object of C": getattr(C(), name)("ab")}
    if name != "class_method":  # known_limitations.md: 51.2
        results["object of D"] = getattr(D(), name)("ab")
    return results


@pytest.mark.parametrize(
    "name",
    ["plain", "static", "class_method", "fromkeys", "partial_method", "partial", "builtin", "nested"],
)
def test_owner_object_is_a_class(name):
    # component_paths_5.md: 5.4.2. The test does not specify whether the calls through an object count
    # (known_limitations.md: 51.1).
    expected = results_on_class(*class_and_subclass(), name)
    C, D = class_and_subclass()
    root = namespace(c=C)
    tracker, observer = track(root, f"c.{name}")
    assert results_on_class(C, D, name) == expected
    with tracker.counting():
        assert results_on_class(C, D, name) == expected
    receiver = (C(),) if name in ("plain", "partial_method") else ()
    for owner in (C, root.c):
        started = len(observer.started)
        with tracker.counting():
            assert getattr(owner, name)(*receiver, "ab") == expected["C"]
        assert [call[2] for call in observer.started[started:]] == [(*receiver, "ab")]


def test_inherited_attribute_of_a_class():
    C, D = class_and_subclass()
    tracker, observer = track(namespace(d=D), "d.static")
    with tracker.counting():
        assert D.static(1) == D().static(1) == ("static", 1)
        assert "static" in vars(D)
        started = len(observer.started)
        assert C.static(1) == ("static", 1)
    # The wrapper is on the owner object only, so the calls through the base class are not calls of the element.
    assert len(observer.started) == started >= 1


def test_method_of_the_metaclass():
    class Meta(type):
        def who(cls, x):
            return cls.__name__, x

    class C(metaclass=Meta):
        pass

    tracker, observer = track(namespace(c=C), "c.who")
    with tracker.counting():
        assert C.who(1) == ("C", 1)
    assert [started[2] for started in observer.started] == [(1,)]


def test_copy_of_a_class_swap_object_is_not_the_element():
    # component_paths_5.md: 5.3.3
    original = Component(lambda x: x + 1)
    tracker, observer = track(namespace(target=original), "target")
    duplicate = copy.copy(original)
    with tracker.counting():
        assert duplicate(4) == 5
        assert observer.started == []
        assert original(1) == 2
    assert observer.call_ids() == ["target:1"]


def test_objects_of_one_class_have_their_own_counters():
    first, second, third = Component(), Component(), Component()
    tracker, observer = track(namespace(first=first, second=second), "first", "second")
    with tracker.counting():
        first(), second(), third(), first()
    assert collections.Counter(started[0] for started in observer.started) == {"first": 2, "second": 1}
