"""Tests of `run_phase()` and `Capture` of `capture.py` (instance_a_5.md: 5), in the test process on CPU.

The paths, the interceptions, the writer and the saves are the real ones. Only the runner, the extension points, the
functions of `device` and the ends of the process are stand-ins.
"""

from contextlib import contextmanager
import gc
import json
import os
import types
import weakref

import pytest
import torch

from harness import capture as capture_module
from harness import device, rank_log
from harness.capture import Capture, run_phase
from harness.data_files import UnsupportedData, read_inputs, read_outputs
from harness.extension_points import ExtensionPoints
from harness.rank_input import RankInput
from harness.rank_log import RankLogWriter
from harness.testing.import_probe import probe_imports


# torch turns an exception of the capture in a raised call into a warning; it must fail the test.
pytestmark = pytest.mark.filterwarnings("error")

INPUT_ARGS = {"prompt": "p"}
# The data files of the call `a:1`.
INPUTS_FILE = "A_0_a@1_inputs.pt"
OUTPUTS_FILE = "A_0_a@1_outputs.pt"
ISSUE = ("aten::add: AssertionError: no dtype", "Traceback of the issue")
ISSUE_TEXT = f"dtype audit: 1 issue(s), first: {ISSUE[0]}"


class RankEnd(BaseException):
    """What the stand-in of `end_with_exception()` raises, so that the code after its call does not run."""


class Component(torch.nn.Module):
    """A module that runs `body` with the arguments of the call. `children` become its submodules."""

    def __init__(self, body=lambda x: x + 1, **children):
        super().__init__()
        self.body = body
        for name, child in children.items():
            setattr(self, name, child)

    def forward(self, *args, **kwargs):
        return self.body(*args, **kwargs)


class RecordingPoints(ExtensionPoints):
    """Extension points that write their calls to `events` and collect audit issues as requirements_IB.md: IB35.2 says."""

    def __init__(self, rank_input, events):
        super().__init__(rank_input)
        self.events = events
        self.names = {}  # AuditIssues -> what
        self.open_issues = []

    @contextmanager
    def _context(self, name):
        self.events.append(f"enter {name}")
        try:
            yield
        finally:
            self.events.append(f"exit {name}")

    def model_execution_context(self):
        return self._context("model")

    def pause_audit(self):
        return self._context("pause")

    def open_audit_issues(self, what):
        issues = super().open_audit_issues(what)
        self.names[issues] = what
        self.open_issues.append(issues)
        self.events.append(f"open {what}")
        return issues

    def close_audit_issues(self, issues):
        self.open_issues.remove(issues)  # raises for an object that is not open
        self.events.append(f"close {self.names[issues]}")

    def add_issue(self):
        for issues in self.open_issues[1:] or self.open_issues:
            issues.add(*ISSUE)


class Rank:
    """The parts of a rank around `run_phase()`, with everything that the tests observe."""

    def __init__(self, directory):
        self.directory = directory
        self.config_dir = str(directory)
        self.events = []
        self.sync_errors = {}  # the number of the synchronization, from 1 -> its exception
        self.syncs = 0
        self.ended_with = []  # the arguments of end_with_exception()
        self.writer = RankLogWriter(self.config_dir, "A", 0)
        self.writer.write_started(1)
        self.writer.start_phase("run")
        self.points = self.new_points()
        self.runs = []  # the arguments of runner.run()

    def new_points(self):
        rank_input = RankInput(
            instance="A", config_dir=self.config_dir, flags=[], expected_flags=[], expected_fields=[], cases=["a"]
        )
        return RecordingPoints(rank_input, self.events)

    def synchronize(self):
        self.syncs += 1
        self.events.append("sync")
        if self.syncs in self.sync_errors:
            raise self.sync_errors[self.syncs]

    def end_with_exception(self, exception, writer=None):
        self.ended_with.append((exception, writer))
        raise RankEnd

    def run(self, run, cases, instance="A", rank=0, **components):
        """Call `run_phase()` with a runner whose model has `components` and whose pipeline is `run(model)`."""
        model = types.SimpleNamespace(**components)

        def run_pipeline(input_args):
            self.runs.append(input_args)
            self.events.append("run")
            run(model)
            return "output", []

        runner = types.SimpleNamespace(model=model, run=run_pipeline)
        self.capture, self.tracker, self.unresolvable = run_phase(
            runner, INPUT_ARGS, cases, self.points, self.writer, instance, self.config_dir, rank
        )

    def records(self):
        """The records after `phase=run`, without the fields that each record has and without `duration`."""
        lines = (self.directory / "A_rank_0.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines[2:]]
        for record in records:
            del record["since_start"], record["duration_excluded"]
            # The tests of `duration` read it from the file.
            record.pop("duration", None)
        return records

    def statuses(self):
        return [(record["status"], record["call"]) for record in self.records() if "call" in record]

    def end_record(self):
        """The record that ends the only call."""
        [start, end] = [record for record in self.records() if "call" in record]
        assert start["status"] == "ABOUT_TO_START"
        assert end["call"] == start["call"]
        return end

    def data_files(self):
        return sorted(path.name for path in self.directory.glob("*.pt"))


@pytest.fixture
def rank(tmp_path, monkeypatch):
    rank = Rank(tmp_path)
    monkeypatch.setattr(device, "synchronize", rank.synchronize)
    monkeypatch.setattr(device, "get_rng_states", lambda: (torch.get_rng_state(), None))
    monkeypatch.setattr(capture_module, "end_with_exception", rank.end_with_exception)

    # Without this, a record that the writer cannot write ends pytest itself.
    def end_rank(code, writer=None):
        raise RankEnd(f"end_rank({code})")

    monkeypatch.setattr(rank_log, "end_rank", end_rank)
    yield rank
    rank.writer.close()


@pytest.fixture
def taking(rank, monkeypatch):
    """`taking(seconds, function)`: a function that moves the clock of the writer by `seconds` and calls `function`.

    Nothing else moves this clock.
    """
    now_ns = 0

    def taking(seconds, function):
        def timed(*args):
            nonlocal now_ns
            now_ns += round(seconds * 10**9)
            return function(*args)

        return timed

    monkeypatch.setattr(rank_log, "time", types.SimpleNamespace(monotonic_ns=lambda: now_ns))
    return taking


def raising(error):
    def body(*args, **kwargs):
        raise error

    return body


def call_a(model):
    model.a(torch.ones(2))


# A captured call


def test_captured_call_has_its_records_files_and_state(rank):
    rng_state = torch.get_rng_state()

    rank.run(lambda model: model.a(torch.ones(2), y=3), ["a", "b"], a=Component(lambda x, y: x + y), b=Component())

    files = [[INPUTS_FILE], [OUTPUTS_FILE]]
    assert [record for record in rank.records() if "status" in record] == [
        {"status": "ABOUT_TO_START", "case": "a", "call": "a:1", "files": files},
        {"status": "DUMPED", "case": "a", "call": "a:1", "files": files},
    ]
    paths = tuple(os.path.join(rank.config_dir, name) for [name] in files)
    assert rank.capture.dumped_paths("a:1") == paths
    assert rank.capture.replay_list == ["a:1"]
    assert rank.capture.call_to_case == {"a:1": "a"}
    assert rank.capture.unseen_cases == ["b"]

    inputs = read_inputs(paths[0])
    assert torch.equal(inputs.args[0], torch.ones(2))
    assert inputs.kwargs == {"y": 3}
    assert torch.equal(inputs.rng_states[0], rng_state)
    [output] = read_outputs(paths[1]).values()
    assert torch.equal(output, torch.full((2,), 4.0))


def test_state_keeps_the_orders_of_the_cases_and_of_the_dumped_records(rank):
    a = Component(lambda x: b(x))
    b = Component()

    def run(model):
        model.a(torch.ones(1))
        model.b(torch.ones(1))

    rank.run(run, ["d", "a", "c", "b"], a=a, b=b, c=Component(), d=Component())

    assert rank.capture.unseen_cases == ["d", "c"]
    # The inner call ends first.
    assert rank.capture.replay_list == ["b:1", "a:1", "b:2"]
    assert rank.capture.call_to_case == {"a:1": "a", "b:1": "b", "b:2": "b"}


def test_data_files_have_the_names_of_the_instance_and_the_rank(rank):
    rank.run(call_a, ["a"], instance="B", rank=3, a=Component())

    assert rank.data_files() == ["B_3_a@1_inputs.pt", "B_3_a@1_outputs.pt"]


def test_call_that_no_case_selects_has_no_record_and_no_file(rank):
    def run(model):
        call_a(model)
        call_a(model)
        model.b(torch.ones(1))

    rank.run(run, ["a:2"], a=Component(), b=Component())

    assert rank.statuses() == [("ABOUT_TO_START", "a:2"), ("DUMPED", "a:2")]
    assert rank.data_files() == ["A_0_a@2_inputs.pt", "A_0_a@2_outputs.pt"]


def test_map_has_the_call_when_its_first_record_is_written(rank, monkeypatch):
    capture = Capture(["a"], rank.points, rank.writer, "A", rank.config_dir, 0)
    maps = []
    write = rank.writer.write

    def recording_write(fields):
        maps.append((fields["status"], dict(capture.call_to_case)))
        write(fields)

    monkeypatch.setattr(rank.writer, "write", recording_write)

    capture.call_started("a", "a:1", (), {})

    assert maps == [("ABOUT_TO_START", {"a:1": "a"})]


# The steps of the phase


def test_path_errors_and_interception_records_come_before_the_calls(rank, capsys):
    a = Component(block=Component())
    cases = ["missing", "a", "a.block", "absent"]

    rank.run(call_a, cases, a=a)

    records = rank.records()
    assert [(record["status"], record["case"]) for record in records[:2]] == [
        ("UNRESOLVABLE_PATH", "missing"),
        ("UNRESOLVABLE_PATH", "absent"),
    ]
    assert all(record.keys() == {"status", "case", "reason"} and record["reason"] for record in records[:2])
    assert records[2:4] == [
        {"call_rule": "object", "mechanism": "hooks", "element": "a", "cases": ["a", "a.block"]},
        {"call_rule": "object", "mechanism": "hooks", "element": "a.block", "cases": ["a.block"]},
    ]
    assert records[4]["status"] == "ABOUT_TO_START"
    assert rank.unresolvable == {"missing", "absent"}
    assert rank.capture.unseen_cases == ["a.block"]
    assert rank.tracker.replay_target("a") is a
    assert capsys.readouterr().out == (
        'call_rule=object mechanism=hooks element=a cases=["a", "a.block"]\n'
        'call_rule=object mechanism=hooks element=a.block cases=["a.block"]\n'
    )


def test_only_rank_0_prints_the_interception_records(rank, capsys):
    rank.run(call_a, ["a"], rank=1, a=Component())

    assert rank.records()[0]["element"] == "a"
    assert capsys.readouterr().out == ""


def test_pipeline_runs_once_also_if_each_case_has_a_path_error(rank):
    rank.run(lambda model: None, ["missing", "absent"])

    assert len(rank.runs) == 1
    assert rank.runs[0] is INPUT_ARGS
    assert rank.unresolvable == {"missing", "absent"}
    assert [record["status"] for record in rank.records()] == ["UNRESOLVABLE_PATH"] * 2


def test_order_of_the_contexts_and_the_synchronizations(rank, monkeypatch):
    for name in ("save_inputs", "save_outputs"):
        save = getattr(capture_module, name)

        def recording_save(*args, name=name, save=save):
            rank.events.append(name)
            return save(*args)

        monkeypatch.setattr(capture_module, name, recording_save)

    rank.run(call_a, ["a"], a=Component(lambda x: rank.events.append("call")))

    assert rank.events == [
        "open outside of the captured calls",
        "enter model",
        "run",
        *("enter pause", "sync", "save_inputs", "open call a:1", "exit pause"),
        "call",
        *("enter pause", "sync", "close call a:1", "save_outputs", "exit pause"),
        "exit model",
        "close outside of the captured calls",
    ]


# CALL_EXCEPTION


def test_exception_through_nested_calls_gives_each_call_a_record_and_a_synchronization(rank):
    error = ValueError("broken")
    b = Component(raising(error))
    caught = []

    def run(model):
        try:
            call_a(model)
        except ValueError as e:
            caught.append(e)
        rank.events.append("caught")

    rank.run(run, ["a", "b"], a=Component(lambda x: b(x)), b=b)

    assert caught == [error]
    assert rank.statuses() == [
        ("ABOUT_TO_START", "a:1"),
        ("ABOUT_TO_START", "b:1"),
        ("CALL_EXCEPTION", "b:1"),
        ("CALL_EXCEPTION", "a:1"),
    ]
    for record in rank.records()[-2:]:
        assert record.keys() == {"status", "case", "call", "reason", "traceback"}
        assert record["reason"] == "ValueError: broken"
        assert record["traceback"].startswith("Traceback (most recent call last):\n")
        assert record["traceback"].endswith("ValueError: broken\n")
    # Before each of the two calls, and after each of the two records.
    assert rank.syncs == 4
    assert rank.capture.replay_list == []
    assert not any("outputs" in name for name in rank.data_files())


@pytest.mark.parametrize(
    "body, sync_errors, steps",
    [
        (raising(ValueError("broken")), {}, ["sync", "ABOUT_TO_START", "CALL_EXCEPTION", "sync"]),
        # The second synchronization is the one after the return of the call (RL65.1).
        (lambda x: x, {2: ValueError("broken")}, ["sync", "ABOUT_TO_START", "sync", "CALL_EXCEPTION", "sync"]),
    ],
    ids=["call_raises", "synchronization_raises"],
)
def test_last_synchronization_follows_the_record_of_the_exception(rank, monkeypatch, body, sync_errors, steps):
    rank.sync_errors = sync_errors
    write = rank.writer.write

    def recording_write(fields):
        rank.events.append(fields.get("status"))
        write(fields)

    monkeypatch.setattr(rank.writer, "write", recording_write)

    with pytest.raises(ValueError):
        rank.run(call_a, ["a"], a=Component(body))

    assert [event for event in rank.events if event in ("sync", "ABOUT_TO_START", "CALL_EXCEPTION")] == steps


def test_exception_that_the_pipeline_does_not_handle_leaves_run_phase(rank):
    error = ValueError("broken")

    with pytest.raises(ValueError) as caught:
        rank.run(call_a, ["a"], a=Component(raising(error)))

    assert caught.value is error
    assert rank.end_record()["status"] == "CALL_EXCEPTION"
    assert rank.ended_with == []


def save_that_raises(error):
    def problem_of_the_save(*args):
        raise error

    return problem_of_the_save


def test_exception_of_a_call_with_unsaved_inputs_names_both(rank, monkeypatch):
    monkeypatch.setattr(capture_module, "save_inputs", save_that_raises(OSError("disk full")))

    with pytest.raises(ValueError):
        rank.run(call_a, ["a"], a=Component(raising(ValueError("broken"))))

    record = rank.end_record()
    assert record["status"] == "CALL_EXCEPTION"
    assert record["reason"] == "ValueError: broken; inputs not saved: OSError: disk full"
    assert record["traceback"].endswith("ValueError: broken\n")
    assert "problem_of_the_save" not in record["traceback"]
    assert "disk full" not in record["traceback"]


def test_failed_synchronization_after_a_return_is_the_exception_of_the_call(rank):
    error = RuntimeError("device error")
    rank.sync_errors = {2: error}
    caught = []

    def run(model):
        try:
            call_a(model)
        except RuntimeError as e:
            caught.append(e)

    rank.run(run, ["a"], a=Component())

    assert caught == [error]
    record = rank.end_record()
    assert (record["status"], record["reason"]) == ("CALL_EXCEPTION", "RuntimeError: device error")
    assert "device error" in record["traceback"]
    assert rank.syncs == 3
    assert rank.data_files() == [INPUTS_FILE]
    assert rank.capture.replay_list == []
    assert rank.ended_with == []


def test_failed_synchronization_after_a_return_does_not_keep_the_result(rank):
    rank.sync_errors = {2: RuntimeError("device error")}
    capture = Capture(["a"], rank.points, rank.writer, "A", rank.config_dir, 0)
    result = torch.ones(2)
    reference = weakref.ref(result)
    token = capture.call_started("a", "a:1", (), {})

    gc.disable()
    try:
        try:
            capture.call_ended(token, result, None)
        except RuntimeError:
            pass
        rank.sync_errors.clear()  # The test itself keeps the exception until here.
        del result
        assert reference() is None
    finally:
        gc.enable()


# The ends of the rank


def test_failed_synchronization_after_call_exception_ends_the_rank(rank):
    error = RuntimeError("device error")
    rank.sync_errors = {2: error}

    with pytest.raises(RankEnd):
        rank.run(call_a, ["a"], a=Component(raising(ValueError("broken"))))

    assert rank.ended_with == [(error, rank.writer)]
    assert rank.end_record()["status"] == "CALL_EXCEPTION"


def test_failed_synchronization_before_a_call_ends_the_rank_without_a_record_of_the_call(rank):
    error = RuntimeError("device error")
    rank.sync_errors = {1: error}
    called = []

    with pytest.raises(RankEnd):
        rank.run(call_a, ["a"], a=Component(called.append))

    assert rank.ended_with == [(error, rank.writer)]
    assert error.__notes__ == ["before the call a:1 of the case a (RL65.3)"]
    assert rank.statuses() == []
    assert called == []


@pytest.mark.parametrize(
    "module, name, statuses",
    [
        (capture_module, "data_file_name", []),
        (device, "get_rng_states", ["ABOUT_TO_START"]),
    ],
)
def test_defect_in_the_start_of_a_call_ends_the_rank(rank, monkeypatch, module, name, statuses):
    error = ValueError("defect")
    monkeypatch.setattr(module, name, raising(error))

    with pytest.raises(RankEnd):
        rank.run(call_a, ["a"], a=Component())

    assert rank.ended_with == [(error, rank.writer)]
    assert [status for status, _ in rank.statuses()] == statuses


@pytest.mark.parametrize("method", ["pause_audit", "open_audit_issues", "close_audit_issues"])
def test_exception_of_an_extension_point_in_a_call_ends_the_rank(rank, monkeypatch, method):
    error = ValueError("defect")

    def run(model):
        # Only during the call, because run_phase() also uses the methods.
        with monkeypatch.context() as patch:
            patch.setattr(rank.points, method, raising(error))
            call_a(model)

    with pytest.raises(RankEnd):
        rank.run(run, ["a"], a=Component())

    assert rank.ended_with == [(error, rank.writer)]


def test_exception_of_pause_audit_at_the_end_of_a_call_ends_the_rank(rank, monkeypatch):
    error = ValueError("defect")

    with monkeypatch.context() as patch:

        def body(x):
            patch.setattr(rank.points, "pause_audit", raising(error))

        with pytest.raises(RankEnd):
            rank.run(call_a, ["a"], a=Component(body))

    assert rank.ended_with == [(error, rank.writer)]
    assert rank.statuses() == [("ABOUT_TO_START", "a:1")]


@pytest.mark.parametrize("name", ["save_inputs", "save_outputs"])
def test_keyboard_interrupt_during_a_save_leaves_run_phase(rank, monkeypatch, name):
    monkeypatch.setattr(capture_module, name, save_that_raises(KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        rank.run(call_a, ["a"], a=Component())

    assert rank.ended_with == []
    assert rank.statuses() == [("ABOUT_TO_START", "a:1")]


# UNSUPPORTED


def test_too_long_basename(rank):
    name = "x" * 250
    outputs = []

    rank.run(lambda model: outputs.append(getattr(model, name)(1)), [name], **{name: Component()})

    record = rank.end_record()
    assert record.keys() == {"status", "case", "call", "reason"}
    assert record["status"] == "UNSUPPORTED"
    assert record["reason"].startswith("basename is longer than 255 bytes: ")
    assert outputs == [2]
    assert rank.data_files() == []


def test_basename_of_the_outputs_file_only_is_too_long(rank):
    # `A_0_<name>@1_inputs.pt` has exactly 255 bytes, and the name of the outputs file has one byte more.
    name = "x" * (255 - len("A_0_@1_inputs.pt"))

    rank.run(lambda model: getattr(model, name)(1), [name], **{name: Component()})

    assert "outputs.pt" in rank.end_record()["reason"]
    assert rank.data_files() == []


def test_input_that_the_harness_cannot_save(rank):
    outputs = []

    rank.run(lambda model: outputs.append(model.a(object())), ["a"], a=Component(lambda x: "result"))

    record = rank.end_record()
    assert record.keys() == {"status", "case", "call", "reason"}
    assert record["status"] == "UNSUPPORTED"
    assert record["reason"].startswith("input args[0]: ")
    assert outputs == ["result"]
    assert rank.data_files() == []
    assert rank.capture.replay_list == []
    assert rank.capture.unseen_cases == []


@pytest.mark.parametrize("result", [{1: "x"}, object()], ids=["key_that_is_no_str", "object"])
def test_output_that_the_harness_cannot_save(rank, result):
    results = []

    rank.run(lambda model: results.append(model.a(1)), ["a"], a=Component(lambda x: result))

    record = rank.end_record()
    assert record.keys() == {"status", "case", "call", "reason"}
    assert record["status"] == "UNSUPPORTED"
    assert record["reason"].startswith("output ")
    assert results[0] is result
    assert rank.data_files() == [INPUTS_FILE]
    assert rank.capture.replay_list == []


@pytest.mark.parametrize("name", [INPUTS_FILE, OUTPUTS_FILE])
def test_existing_data_file(rank, name):
    path = rank.directory / name
    path.write_bytes(b"content of another writer")

    rank.run(call_a, ["a"], a=Component())

    record = rank.end_record()
    assert record["status"] == "UNSUPPORTED"
    assert record["reason"].startswith("FileExistsError: ")
    assert record["traceback"].startswith("Traceback (most recent call last):\n")
    assert path.read_bytes() == b"content of another writer"
    assert rank.capture.replay_list == []


@pytest.mark.parametrize("name", ["save_inputs", "save_outputs"])
def test_value_error_of_a_save_has_its_type_and_its_traceback(rank, monkeypatch, name):
    # Only the ValueError of check_basename_length() gives its message alone (instance_a_5_5.md: 5.5.2).
    monkeypatch.setattr(capture_module, name, save_that_raises(ValueError("bad value")))

    rank.run(call_a, ["a"], a=Component())

    record = rank.end_record()
    assert (record["status"], record["reason"]) == ("UNSUPPORTED", "ValueError: bad value")
    assert record["traceback"].endswith("ValueError: bad value\n")


class Unformattable(Exception):
    @property
    def __cause__(self):
        raise RuntimeError


@pytest.mark.parametrize("name", ["save_inputs", "save_outputs"])
def test_unsupported_has_the_stack_of_an_exception_that_cannot_be_formatted(rank, monkeypatch, name):
    monkeypatch.setattr(capture_module, name, save_that_raises(Unformattable("message")))

    rank.run(call_a, ["a"], a=Component())

    record = rank.end_record()
    assert (record["status"], record["reason"]) == ("UNSUPPORTED", "Unformattable: message")
    assert "in problem_of_the_save\n" in record["traceback"]


def test_call_exception_has_the_stack_of_an_exception_that_cannot_be_formatted(rank):
    with pytest.raises(Unformattable):
        rank.run(call_a, ["a"], a=Component(raising(Unformattable("message"))))

    record = rank.end_record()
    assert (record["status"], record["reason"]) == ("CALL_EXCEPTION", "Unformattable: message")
    assert "in body\n" in record["traceback"]


@pytest.mark.parametrize("error", [OSError("disk full"), UnsupportedData("no")])
def test_problem_of_the_inputs_does_not_keep_the_exception(rank, monkeypatch, error):
    monkeypatch.setattr(capture_module, "save_inputs", save_that_raises(error))
    capture = Capture(["a"], rank.points, rank.writer, "A", rank.config_dir, 0)

    token = capture.call_started("a", "a:1", (), {})

    reason, traceback_text = token.inputs_problem
    assert type(reason) is str
    assert traceback_text is None or type(traceback_text) is str
    assert not any(isinstance(value, BaseException) for value in vars(token).values())


# duration_excluded and the warnings


@pytest.mark.parametrize("result, status", [(1, "DUMPED"), (object(), "UNSUPPORTED")], ids=["dumped", "unsupported"])
def test_only_the_saves_count_for_duration_excluded(rank, monkeypatch, taking, result, status):
    monkeypatch.setattr(device, "synchronize", taking(100.0, rank.synchronize))
    monkeypatch.setattr(device, "get_rng_states", taking(1.0, device.get_rng_states))
    monkeypatch.setattr(capture_module, "save_inputs", taking(2.0, capture_module.save_inputs))
    monkeypatch.setattr(capture_module, "save_outputs", taking(4.0, capture_module.save_outputs))

    rank.run(call_a, ["a"], a=Component(taking(1000.0, lambda x: result)))

    lines = (rank.directory / "A_rank_0.jsonl").read_text(encoding="utf-8").splitlines()
    durations = {record.get("status"): record["duration_excluded"] for record in map(json.loads, lines[1:])}
    assert durations == {None: 0.0, "ABOUT_TO_START": 0.0, status: 7.0}


# duration


@pytest.fixture
def slow_harness(rank, monkeypatch, taking):
    """Give each step of the harness around a call its own time."""
    monkeypatch.setattr(device, "synchronize", taking(100.0, rank.synchronize))
    monkeypatch.setattr(device, "get_rng_states", taking(1.0, device.get_rng_states))
    monkeypatch.setattr(capture_module, "save_inputs", taking(2.0, capture_module.save_inputs))
    monkeypatch.setattr(capture_module, "save_outputs", taking(4.0, capture_module.save_outputs))
    monkeypatch.setattr(rank.points, "open_audit_issues", taking(10.0, rank.points.open_audit_issues))
    monkeypatch.setattr(rank.points, "close_audit_issues", taking(20.0, rank.points.close_audit_issues))
    end_of_pause = taking(40.0, lambda: None)

    @contextmanager
    def pause_audit():
        yield
        end_of_pause()

    monkeypatch.setattr(rank.points, "pause_audit", pause_audit)


def durations(rank):
    """Return `(status, call, duration)` for each record of a call. The duration is `None` if the key is missing."""
    lines = (rank.directory / "A_rank_0.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert not any("duration" in record for record in records if "call" not in record)
    return [(record["status"], record["call"], record.get("duration")) for record in records if "call" in record]


@pytest.mark.parametrize(
    "problem, status",
    [(None, "DUMPED"), ("inputs", "UNSUPPORTED"), ("outputs", "UNSUPPORTED"), ("audit", "UNSUPPORTED")],
)
def test_duration_has_only_the_call_and_the_synchronization_after_it(
    rank, monkeypatch, taking, slow_harness, problem, status
):
    if problem == "inputs":
        monkeypatch.setattr(capture_module, "save_inputs", save_that_raises(OSError("disk full")))

    def body(x):
        if problem == "audit":
            rank.points.add_issue()
        return object() if problem == "outputs" else x

    rank.run(call_a, ["a"], a=Component(taking(1000.0, body)))

    assert durations(rank) == [("ABOUT_TO_START", "a:1", None), (status, "a:1", 1100.0)]


@pytest.mark.parametrize("failure", ["call", "synchronization"])
def test_call_exception_has_no_duration_and_closes_the_audit_issues(rank, slow_harness, failure):
    error = ValueError("broken")
    if failure == "call":
        component = Component(raising(error))
    else:
        component = Component()
        rank.sync_errors = {2: error}

    with pytest.raises(ValueError, match="broken"):
        rank.run(call_a, ["a"], a=component)

    assert durations(rank) == [("ABOUT_TO_START", "a:1", None), ("CALL_EXCEPTION", "a:1", None)]
    # close_audit_issues() of the stand-in raises for an object that is not open.
    assert rank.points.open_issues == []


def test_duration_of_the_outer_call_does_not_have_the_saves_of_the_inner_call(rank, monkeypatch, taking):
    # Only the saves and the components take time: the other work of the harness for the inner call is in the duration
    # of the outer call only as a limitation (known_limitations.md: 75).
    monkeypatch.setattr(capture_module, "save_inputs", taking(2.0, capture_module.save_inputs))
    monkeypatch.setattr(capture_module, "save_outputs", taking(4.0, capture_module.save_outputs))
    b = Component(taking(3000.0, lambda x: x))

    rank.run(call_a, ["a", "b"], a=Component(taking(1000.0, lambda x: b(x))), b=b)

    assert [item for item in durations(rank) if item[0] == "DUMPED"] == [
        ("DUMPED", "b:1", 3000.0),
        ("DUMPED", "a:1", 4000.0),
    ]


@pytest.mark.parametrize("status", ["DUMPED", "UNSUPPORTED", "CALL_EXCEPTION"])
def test_warnings_are_in_the_record_that_ends_the_call(rank, monkeypatch, status):
    monkeypatch.setattr(capture_module, "save_inputs", lambda *args: ["first", "second"])
    results = {"DUMPED": lambda x: x, "UNSUPPORTED": lambda x: object(), "CALL_EXCEPTION": raising(ValueError())}

    def run(model):
        try:
            call_a(model)
        except ValueError:
            pass

    rank.run(run, ["a"], a=Component(results[status]))

    [start, end] = [record for record in rank.records() if "call" in record]
    assert "warnings" not in start
    assert (end["status"], end["warnings"]) == (status, ["first", "second"])


def test_list_of_the_warnings_is_empty_after_the_record(rank, monkeypatch):
    monkeypatch.setattr(capture_module, "save_inputs", lambda *args: ["first"])
    capture = Capture(["a"], rank.points, rank.writer, "A", rank.config_dir, 0)
    token = capture.call_started("a", "a:1", (), {})
    assert token.warnings == ["first"]

    capture.call_ended(token, None, None)

    assert token.warnings == []


# Audit issues


def with_issue(rank, body=lambda x: x):
    def body_with_issue(x):
        rank.points.add_issue()
        return body(x)

    return body_with_issue


def test_call_with_an_audit_issue_is_unsupported(rank):
    outputs = []

    rank.run(lambda model: outputs.append(model.a(1)), ["a"], a=Component(with_issue(rank, lambda x: x + 1)))

    assert rank.end_record() == {
        "status": "UNSUPPORTED",
        "case": "a",
        "call": "a:1",
        "reason": ISSUE_TEXT,
        "traceback": ISSUE[1],
    }
    assert outputs == [2]
    assert rank.data_files() == [INPUTS_FILE]
    assert rank.capture.replay_list == []


def test_audit_issue_and_unsaved_inputs_give_one_record_that_names_both(rank, monkeypatch):
    monkeypatch.setattr(capture_module, "save_inputs", save_that_raises(OSError("disk full")))

    rank.run(call_a, ["a"], a=Component(with_issue(rank)))

    record = rank.end_record()
    assert (record["status"], record["reason"]) == ("UNSUPPORTED", f"OSError: disk full; {ISSUE_TEXT}")
    assert record["traceback"].endswith("OSError: disk full\n")


@pytest.mark.parametrize("inputs_saved", [True, False])
def test_exception_of_a_call_with_an_audit_issue(rank, monkeypatch, inputs_saved):
    if not inputs_saved:
        monkeypatch.setattr(capture_module, "save_inputs", save_that_raises(OSError("disk full")))

    with pytest.raises(ValueError):
        rank.run(call_a, ["a"], a=Component(with_issue(rank, raising(ValueError("broken")))))

    record = rank.end_record()
    problem = "" if inputs_saved else "; inputs not saved: OSError: disk full"
    assert (record["status"], record["reason"]) == ("CALL_EXCEPTION", f"ValueError: broken{problem}; {ISSUE_TEXT}")
    assert record["traceback"].endswith("ValueError: broken\n")


def test_audit_issue_of_an_inner_call_is_in_the_records_of_both_calls(rank):
    b = Component(with_issue(rank))

    rank.run(call_a, ["a", "b"], a=Component(lambda x: b(x)), b=b)

    ends = [record for record in rank.records() if record.get("status") == "UNSUPPORTED"]
    assert [(record["call"], record["reason"]) for record in ends] == [("b:1", ISSUE_TEXT), ("a:1", ISSUE_TEXT)]
    assert not any("audit_issues" in record for record in rank.records())


@pytest.mark.parametrize("raises", [False, True])
def test_audit_issue_outside_of_the_calls_has_its_own_record_after_the_run(rank, raises):
    def run(model):
        call_a(model)
        rank.points.add_issue()
        call_a(model)
        if raises:
            raise KeyError("not handled")

    if raises:
        with pytest.raises(KeyError, match="not handled"):
            rank.run(run, ["a"], a=Component())
    else:
        rank.run(run, ["a"], a=Component())

    assert [status for status, _ in rank.statuses()] == ["ABOUT_TO_START", "DUMPED"] * 2
    assert rank.records()[-1] == {"audit_issues": ISSUE_TEXT, "traceback": ISSUE[1]}


def test_record_of_the_audit_issues_without_a_traceback(rank):
    def run(model):
        rank.points.open_issues[0].add(ISSUE[0], None)

    rank.run(run, ["a"], a=Component())

    assert rank.records()[-1] == {"audit_issues": ISSUE_TEXT}


def test_no_record_without_an_audit_issue(rank):
    rank.run(call_a, ["a"], a=Component())

    assert not any("audit_issues" in record for record in rank.records())


def test_each_opened_object_is_closed_once(rank):
    b = Component(raising(ValueError("broken")))

    def run(model):
        try:
            call_a(model)
        except ValueError:
            pass
        model.c(1)

    rank.run(run, ["a", "b", "c"], a=Component(lambda x: b(x)), b=b, c=Component())

    # close_audit_issues() of the stand-in raises for an object that is not open.
    assert [event for event in rank.events if event.startswith(("open", "close"))] == [
        "open outside of the captured calls",
        "open call a:1",
        "open call b:1",
        "close call b:1",
        "close call a:1",
        "open call c:1",
        "close call c:1",
        "close outside of the captured calls",
    ]
    assert rank.points.open_issues == []


# Imports


def test_import_loads_no_xfuser_and_no_pytest():
    assert probe_imports("harness.capture").loaded("xfuser", "pytest") == []
