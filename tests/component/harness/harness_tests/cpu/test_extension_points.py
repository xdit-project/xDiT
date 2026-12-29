import dataclasses
import os

import pytest

from harness.extension_points import AuditIssues, ExtensionPoints
from harness.rank_input import RankInput
from harness.replay_lists import ListsOfA
from harness.support import BackendFacts, SupportFacts
from harness.testing.import_probe import probe_imports


HARNESS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BACKEND_VALUES = {"name": "TRITON_VSA_H3", "sparsity": "H3", "fallback": "SDPA_EFFICIENT", "unavailable": "no triton"}
# Synthetic: `sparsity`, `fallback` and `unavailable` each give B a reason for UNSUPPORTED. A must ignore all of them.
FACTS = SupportFacts(self_attention_backend=BackendFacts(**BACKEND_VALUES), cross_attention_backend=None)


@pytest.fixture
def rank_input():
    return RankInput(
        instance="A",
        config_dir="/data/config",
        flags=["--model", "m"],
        expected_flags=["--model", "m"],
        expected_fields=[],
        cases=["pipe.vae"],
    )


@pytest.fixture
def points(rank_input):
    return ExtensionPoints(rank_input)


def test_subclass_methods_can_read_the_rank_input(rank_input):
    class Subclass(ExtensionPoints):
        def after_run_shared(self, rank):
            return self._rank_input, None

    assert Subclass(rank_input).after_run_shared(0)[0] is rank_input


# The behavior of A.


def test_methods_without_a_result_accept_their_arguments(points):
    assert points.process_setup() is None
    assert points.after_load(object()) is None
    assert points.dumped_call_settled("pipe.vae:1", ("/data/config/inputs.pt", "/data/config/outputs.pt")) is None


def test_dumped_call_settled_keeps_the_files(points, tmp_path):
    path = tmp_path / "inputs.pt"
    path.write_bytes(b"data")

    points.dumped_call_settled("pipe.vae:1", (str(path),))

    assert path.read_bytes() == b"data"


def test_support_checks_give_no_reasons(points):
    assert points.pre_build_support_reasons({"attention_backend": "TRITON_VSA_H3"}, FACTS) == []
    assert points.support_reasons(object(), FACTS) == []


def test_after_run_shares_nothing(points):
    assert points.after_run_shared(0) == (None, None)


def test_lists_of_a_are_empty(points):
    lists = points.lists_of_a(["pipe.vae:1"], [None, None], None, {"pipe.vae:1"}, {"pipe.transformer"})

    assert lists == ListsOfA(calls=[], not_appropriate={}, not_found=[])


def test_cast_inputs_of_a_returns_the_same_objects(points):
    args, kwargs = ([1],), {"x": [2]}

    result_args, result_kwargs = points.cast_inputs_of_a(args, kwargs)

    assert result_args is args
    assert result_kwargs is kwargs
    assert (args, kwargs) == (([1],), {"x": [2]})


def test_contexts_enter_exit_and_pass_exceptions(points):
    for context in (points.model_execution_context, points.pause_audit):
        entered = False
        with context():
            entered = True
        assert entered
        with pytest.raises(KeyError, match="from the body"):
            with context():
                raise KeyError("from the body")


def test_pause_audit_is_reentrant(points):
    pause = points.pause_audit()
    steps = []

    with points.model_execution_context():
        # One object inside itself, and a second object of the method.
        with pause:
            with pause:
                with points.pause_audit():
                    steps.append("inner")
            steps.append("outer")

    assert steps == ["inner", "outer"]


def test_each_open_gives_new_empty_audit_issues(points):
    first, second = points.open_audit_issues("outside of the captured calls"), points.open_audit_issues("call pipe:1")

    assert first is not second
    for issues in (second, first):
        assert points.close_audit_issues(issues) is None
        assert (issues.count, issues.first, issues.first_traceback) == (0, None, None)


# `AuditIssues`.


ISSUE = ("aten::add: AssertionError: no dtype", "Traceback of the issue")
PROBLEM = ("OSError: disk full", "Traceback of the problem")


def test_audit_issues_keep_the_first_issue_and_count_all():
    issues = AuditIssues()

    issues.add(*ISSUE)
    issues.add("aten::mul: ValueError: later", "Traceback of a later issue")

    assert (issues.count, issues.first, issues.first_traceback) == (2, *ISSUE)


def test_combine_without_issues_returns_the_problem():
    assert AuditIssues().combine(None) is None
    assert AuditIssues().combine(PROBLEM) == PROBLEM


@pytest.mark.parametrize("traceback_text", ["Traceback of the issue", None])
def test_combine_of_issues_without_a_problem(traceback_text):
    issues = AuditIssues()
    issues.add(ISSUE[0], traceback_text)
    issues.add("aten::mul: ValueError: later", "Traceback of a later issue")

    text = "dtype audit: 2 issue(s), first: aten::add: AssertionError: no dtype"
    assert issues.combine(None) == (text, traceback_text)


@pytest.mark.parametrize("traceback_text", ["Traceback of the problem", None])
def test_combine_names_both_and_keeps_the_traceback_of_the_problem(traceback_text):
    issues = AuditIssues()
    issues.add(*ISSUE)

    text = "OSError: disk full; dtype audit: 1 issue(s), first: aten::add: AssertionError: no dtype"
    assert issues.combine((PROBLEM[0], traceback_text)) == (text, traceback_text)


def test_empty_audit_issues_are_not_equal():
    # The open objects are in a list, and `list.remove()` uses the equality.
    issues = [AuditIssues(), AuditIssues()]
    last = issues[1]

    issues.remove(last)

    assert issues[0] is not last


# The dataclasses of support.py.


@pytest.mark.parametrize(
    ("cls", "values"),
    [
        (BackendFacts, BACKEND_VALUES),
        (SupportFacts, {"self_attention_backend": BackendFacts(**BACKEND_VALUES), "cross_attention_backend": None}),
    ],
)
def test_facts_have_the_specified_fields_and_are_frozen(cls, values):
    facts = cls(**values)

    assert {field.name: getattr(facts, field.name) for field in dataclasses.fields(cls)} == values
    for name in values:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(facts, name, None)


# Import isolation.


def test_import_extension_points_loads_no_torch_or_xfuser():
    probe = probe_imports("harness.extension_points")

    assert probe.files["harness.extension_points"] == os.path.join(HARNESS_DIR, "extension_points.py")
    assert probe.loaded("torch", "xfuser") == []


def test_import_support_loads_no_torch_xfuser_pytest_or_harness_module():
    probe = probe_imports("harness.support")

    assert probe.files["harness.support"] == os.path.join(HARNESS_DIR, "support.py")
    assert probe.loaded("torch", "xfuser", "pytest") == []
    # No other harness module: this also excludes the rank log code (instance_a_2_3.md: 2.3).
    assert probe.submodules("harness") == ["harness.support"]
