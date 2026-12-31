"""Tests of `replay_phase()` of `replay.py` (instance_a_7.md: 7), in the test process on CPU.

The writer, the data files and the comparison are the real ones. The capture, the tracker, the extension points, the
barrier, the functions of `device` and the ends of the process are stand-ins.
"""

from contextlib import contextmanager
import gc
import json
import os
import types
import weakref

import pytest
import torch

from harness import device, rank_log
from harness import replay as replay_module
from harness.data_files import read_inputs, read_outputs, rebuild_inputs, save_inputs, save_outputs
from harness.extension_points import ExtensionPoints
from harness.rank_input import RankInput
from harness.rank_log import RankLogWriter
from harness.replay import replay_phase
from harness.testing.import_probe import probe_imports


# Not rank 0, so that the use of another rank number shows.
RANK = 1
# Different seeds, so that the random-number states of the tested rank and of A are never equal.
SEED, SEED_OF_A = 1, 2
ISSUE = ("aten::add: AssertionError: no dtype", "Traceback of the issue")
ISSUE_TEXT = f"dtype audit: 1 issue(s), first: {ISSUE[0]}"
FIDELITY = "fidelity"
OF_A = "of_a"
EXCEPTION_STATUS = {FIDELITY: "FIDELITY_EXCEPTION", OF_A: "REPLAY_EXCEPTION"}
READ_FAILED_STATUS = {FIDELITY: "FIDELITY_READ_FAILED", OF_A: "REPLAY_READ_FAILED"}
WHAT = {FIDELITY: "fidelity check", OF_A: "replay of the inputs of A"}

both_kinds = pytest.mark.parametrize("kind", [FIDELITY, OF_A])


class RankEnd(BaseException):
    """What the stand-in of `end_with_exception()` raises, so that the code after its call does not run."""


class Unformattable(Exception):
    @property
    def __cause__(self):
        raise RuntimeError


class RecordingPoints(ExtensionPoints):
    """Extension points that write their calls to `events` and collect audit issues in the open object."""

    def __init__(self, rank_input, events):
        super().__init__(rank_input)
        self.events = events
        self.names = {}  # AuditIssues -> what
        self.open_issues = []
        self.cast = lambda args, kwargs: (args, kwargs)
        self.context_errors = {}  # "start" or "end" -> the exception of the context manager

    @contextmanager
    def model_execution_context(self):
        if "start" in self.context_errors:
            raise self.context_errors["start"]
        self.events.append("enter model")
        try:
            yield
        finally:
            self.events.append("exit model")
        if "end" in self.context_errors:
            raise self.context_errors["end"]

    def open_audit_issues(self, what):
        issues = super().open_audit_issues(what)
        self.names[issues] = what
        self.open_issues.append(issues)
        self.events.append(f"open {what}")
        return issues

    def close_audit_issues(self, issues):
        self.open_issues.remove(issues)  # raises for an object that is not open
        self.events.append(f"close {self.names[issues]}")

    def cast_inputs_of_a(self, args, kwargs):
        self.events.append("cast")
        return self.cast(args, kwargs)

    def dumped_call_settled(self, call_id, paths):
        self.events.append(("settled", call_id, paths))

    def add_issue(self):
        [issues] = self.open_issues
        issues.add(*ISSUE)


class Rank:
    """The tested rank. `events` holds its steps in their order; a record is there as `(status, call_id)`."""

    def __init__(self, directory, instance):
        self.directory = directory
        self.config_dir = str(directory)
        self.instance = instance
        self.events = []
        self.targets = {}  # case_id -> callable
        self.call_to_case = {}
        self.sync_errors = {}  # the number of the synchronization, from 1 -> its exception
        self.syncs = 0
        self.barrier_error = None
        self.ended_with = []  # the arguments of end_with_exception()
        rank_input = RankInput(
            instance=instance,
            config_dir=self.config_dir,
            flags=[],
            expected_flags=[],
            expected_fields=[],
            cases=["a"],
            reference={} if instance == "B" else None,
        )
        self.points = RecordingPoints(rank_input, self.events)
        self.writer = RankLogWriter(self.config_dir, instance, RANK)
        self.writer.write_started(2)
        self.writer.start_phase("replay")
        write = self.writer.write

        def recording_write(fields):
            write(fields)
            self.events.append((fields.get("status"), fields.get("call")))

        self.writer.write = recording_write

    def path(self, instance, call_id, kind):
        return str(self.directory / f"{instance}_{RANK}_{call_id.replace(':', '@')}_{kind}.pt")

    def dumped_paths(self, call_id):
        return tuple(self.path(self.instance, call_id, kind) for kind in ("inputs", "outputs"))

    def replay_target(self, case_id):
        self.events.append("target")
        return self.targets[case_id]

    def synchronize(self):
        self.syncs += 1
        self.events.append("sync")
        if self.syncs in self.sync_errors:
            raise self.sync_errors[self.syncs]

    # Without a parameter for the group: the barrier must use the default process group.
    def barrier(self):
        self.events.append("barrier")
        if self.barrier_error is not None:
            raise self.barrier_error

    def set_rng_states(self, states):
        self.events.append("set rng")
        torch.set_rng_state(states[0])

    def end_with_exception(self, exception, writer=None):
        self.ended_with.append((exception, writer))
        raise RankEnd

    def dump(self, call_id, target, args=None, kwargs=None, output=None, args_of_a=None):
        """Write the files of a captured call of this rank, and the inputs of the same call of A.

        By default, the output is the result of `target`, which draws from the saved random-number states. The file of A
        has other states, so that a test can see from which file a replay takes them.
        """
        case_id = call_id.split(":")[0]
        self.targets[case_id] = target
        self.call_to_case[call_id] = case_id
        args = (torch.ones(2),) if args is None else args
        kwargs = kwargs or {}
        states = (torch.get_rng_state(), None)
        save_inputs(self.path(self.instance, call_id, "inputs"), args, kwargs, states)
        save_outputs(
            self.path(self.instance, call_id, "outputs"), target(*args, **kwargs) if output is None else output
        )
        if self.instance == "B":
            states_of_a = (torch.Generator().manual_seed(SEED_OF_A).get_state(), None)
            save_inputs(
                self.path("A", call_id, "inputs"), args if args_of_a is None else args_of_a, kwargs, states_of_a
            )

    def replay(self, final=(), calls=(), not_appropriate=None):
        lists = (list(final), list(calls), not_appropriate or {})
        capture = types.SimpleNamespace(call_to_case=self.call_to_case, dumped_paths=self.dumped_paths)
        self.events.clear()
        replay_phase(lists, capture, self, self.points, self.writer, self.instance, self.config_dir, RANK)

    def replay_as(self, kind, *call_ids):
        self.replay(**{"final" if kind == FIDELITY else "calls": call_ids})

    def records(self):
        """The records after `phase=replay`, without `since_start` and `duration`."""
        lines = (self.directory / f"{self.instance}_rank_{RANK}.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines[2:]]
        for record in records:
            del record["since_start"]
            # test_duration_has_only_the_call_and_the_synchronization_after_it() reads it from the file.
            record.pop("duration", None)
        return records

    def statuses(self):
        return [(record["status"], record["call"]) for record in self.records()]

    def settled(self):
        return [event for event in self.events if event[0] == "settled"]

    def settled_event(self, call_id):
        return ("settled", call_id, self.dumped_paths(call_id))


@pytest.fixture
def make_rank(tmp_path, monkeypatch):
    ranks = []

    def make(instance="B"):
        rank = Rank(tmp_path, instance)
        ranks.append(rank)
        monkeypatch.setattr(device, "synchronize", rank.synchronize)
        monkeypatch.setattr(device, "get_rng_states", lambda: (torch.get_rng_state(), None))
        monkeypatch.setattr(device, "set_rng_states", rank.set_rng_states)
        monkeypatch.setattr(torch.distributed, "barrier", rank.barrier)
        monkeypatch.setattr(replay_module, "end_with_exception", rank.end_with_exception)
        return rank

    # Without this, a record that the writer cannot write ends pytest itself.
    def end_rank(code, writer=None):
        raise RankEnd(f"end_rank({code})")

    monkeypatch.setattr(rank_log, "end_rank", end_rank)
    rng_state = torch.get_rng_state()
    # Not torch.manual_seed(), which also changes the seeds of the CUDA devices.
    torch.default_generator.manual_seed(SEED)
    yield make
    torch.set_rng_state(rng_state)
    for rank in ranks:
        rank.writer.close()


@pytest.fixture
def rank(make_rank):
    return make_rank()


def add_one(x):
    return x + 1


def raising(error):
    def function(*args, **kwargs):
        raise error

    return function


def assert_failure(record, status, reason):
    """Check a failure record without warnings, whose traceback is the one of its exception."""
    assert record.keys() == {"status", "case", "call", "reason", "traceback"}
    assert (record["status"], record["reason"]) == (status, reason)
    assert record["traceback"].startswith("Traceback (most recent call last):\n")
    assert reason in record["traceback"]


# The steps without a failure


@pytest.mark.parametrize("instance", ["A", "B"])
def test_steps_of_a_fidelity_check(make_rank, instance):
    rank = make_rank(instance)
    rank.dump("a:2", lambda x, y: rank.events.append("call") or x + y, kwargs={"y": 3})

    rank.replay(final=["a:2"])

    assert rank.records() == [
        {"status": "PRE_FIDELITY", "case": "a", "call": "a:2"},
        {"status": "FIDELITY_PASSED", "case": "a", "call": "a:2"},
    ]
    what = "fidelity check of the call a:2"
    assert rank.events == [
        ("PRE_FIDELITY", "a:2"),
        *("sync", "barrier"),
        *("target", "set rng", f"open {what}", "enter model", "call", "exit model", "sync", f"close {what}", "set rng"),
        *("sync", "barrier"),
        ("FIDELITY_PASSED", "a:2"),
    ]


def test_steps_of_a_replay_of_the_inputs_of_a(rank, monkeypatch):
    rank.dump("a:2", lambda x: rank.events.append("call") or x + 1, args_of_a=(torch.full((2,), 5.0),))
    save = replay_module.save_outputs
    monkeypatch.setattr(replay_module, "save_outputs", lambda *args: rank.events.append("save") or save(*args))

    rank.replay(calls=["a:2"])

    name = f"B_{RANK}_a@2_replay.pt"
    assert rank.records() == [
        {"status": "PRE_REPLAY", "case": "a", "call": "a:2", "file": name},
        {"status": "REPLAYED", "case": "a", "call": "a:2", "file": name},
    ]
    what = "replay of the inputs of A of the call a:2"
    assert rank.events == [
        ("PRE_REPLAY", "a:2"),
        "cast",
        *("sync", "barrier"),
        *("target", "set rng", f"open {what}", "enter model", "call", "exit model", "sync", f"close {what}"),
        *("save", "set rng"),
        *("sync", "barrier"),
        ("REPLAYED", "a:2"),
        rank.settled_event("a:2"),
    ]
    # The inputs of A, and not those of B.
    [output] = read_outputs(os.path.join(rank.config_dir, name)).values()
    assert torch.equal(output, torch.full((2,), 6.0))


def test_fidelity_check_of_b_reads_the_files_of_b(rank):
    rank.dump("a:1", add_one, args_of_a=(torch.full((2,), 5.0),))

    rank.replay(final=["a:1"])

    assert rank.statuses()[-1] == ("FIDELITY_PASSED", "a:1")
    assert not os.path.exists(rank.path("B", "a:1", "replay"))


def test_replay_uses_the_result_of_the_cast(rank):
    rank.dump("a:1", lambda x, y: x + y, kwargs={"y": torch.ones(2)})
    rank.points.cast = lambda args, kwargs: ((args[0].double(),), {"y": kwargs["y"].double() * 2})

    rank.replay(calls=["a:1"])

    [output] = read_outputs(rank.path("B", "a:1", "replay")).values()
    assert output.dtype == torch.float64
    assert output.tolist() == [3.0, 3.0]


@both_kinds
def test_component_that_returns_none(rank, kind):
    rank.dump("a:1", lambda x: None)

    rank.replay_as(kind, "a:1")

    assert rank.statuses()[-1][0] == ("FIDELITY_PASSED" if kind == FIDELITY else "REPLAYED")


def test_fidelity_failed_has_all_differences(rank, monkeypatch):
    rank.dump("a:1", lambda x: x, output=torch.zeros(2))
    compared = []

    def differences(expected, result):
        compared.append((expected[""].tolist(), result.tolist()))
        return ["first", "second"]

    monkeypatch.setattr(replay_module, "compare_outputs", differences)

    rank.replay(final=["a:1"])

    assert rank.records()[-1] == {
        "status": "FIDELITY_FAILED",
        "case": "a",
        "call": "a:1",
        "reason": "first; second",
    }
    assert compared == [([0.0, 0.0], [1.0, 1.0])]
    assert rank.settled() == []


def test_different_output_fails_the_fidelity_check(rank):
    rank.dump("a:1", lambda x: x, output=torch.zeros(2))

    rank.replay(final=["a:1"])

    assert rank.statuses()[-1] == ("FIDELITY_FAILED", "a:1")


@both_kinds
@pytest.mark.parametrize("raises", [False, True])
def test_random_number_states_of_the_read_apply_only_to_the_call(rank, kind, raises):
    drawn = []

    def target(x):
        drawn.append(torch.rand(3))
        if raises and len(drawn) > 1:
            raise ValueError("broken")
        return drawn[-1]

    rank.dump("a:1", target)
    torch.rand(5)
    before = torch.get_rng_state()

    rank.replay_as(kind, "a:1")

    # A fidelity check uses the inputs file of the rank, and a replay of the inputs of A uses the file of A (RL100.2).
    inputs_file = rank.path("B" if kind == FIDELITY else "A", "a:1", "inputs")
    generator = torch.Generator()
    generator.set_state(read_inputs(inputs_file).rng_states[0])
    [_, in_replay] = drawn
    assert torch.equal(in_replay, torch.rand(3, generator=generator))
    assert torch.equal(torch.get_rng_state(), before)


# The order of the calls


def test_order_of_the_records_and_of_the_settled_calls(rank):
    for call_id in ("a:1", "b:1", "c:1", "d:1"):
        rank.dump(call_id, add_one)
    rank.targets["c"] = raising(ValueError("broken"))
    not_appropriate = {"b:1": ([0], []), "c:1": ([], [1])}

    rank.replay(["a:1", "b:1", "c:1", "d:1"], ["a:1", "d:1"], not_appropriate)

    assert [event for event in rank.events if event[0] == "settled" or event[0].isupper()] == [
        ("PRE_FIDELITY", "a:1"),
        ("FIDELITY_PASSED", "a:1"),
        ("PRE_FIDELITY", "b:1"),
        ("FIDELITY_PASSED", "b:1"),
        ("CALL_A_NOT_APPROPRIATE", "b:1"),
        rank.settled_event("b:1"),
        ("PRE_FIDELITY", "c:1"),
        ("FIDELITY_EXCEPTION", "c:1"),
        ("CALL_A_NOT_APPROPRIATE", "c:1"),
        rank.settled_event("c:1"),
        ("PRE_FIDELITY", "d:1"),
        ("FIDELITY_PASSED", "d:1"),
        ("PRE_REPLAY", "a:1"),
        ("REPLAYED", "a:1"),
        rank.settled_event("a:1"),
        ("PRE_REPLAY", "d:1"),
        ("REPLAYED", "d:1"),
        rank.settled_event("d:1"),
    ]
    # The barrier of step 5 comes before the record that follows a failure status.
    failed = rank.events.index(("FIDELITY_EXCEPTION", "c:1"))
    assert rank.events[failed + 1 : failed + 6] == [
        *("sync", "set rng", "sync", "barrier"),
        ("CALL_A_NOT_APPROPRIATE", "c:1"),
    ]


@pytest.mark.parametrize(
    "ranks, reason",
    [
        (([0, 2], []), "RL100: ranks of A without DUMPED: 0, 2"),
        (([], [1]), "RL100: ranks of A with CASE_CALLS_MISMATCH: 1"),
        (([0, 2], [1]), "RL100: ranks of A without DUMPED: 0, 2; ranks of A with CASE_CALLS_MISMATCH: 1"),
    ],
)
def test_reason_of_call_a_not_appropriate(rank, ranks, reason):
    rank.dump("a:1", add_one)

    rank.replay(final=["a:1"], not_appropriate={"a:1": ranks})

    assert rank.records()[-1] == {"status": "CALL_A_NOT_APPROPRIATE", "case": "a", "call": "a:1", "reason": reason}


def test_empty_lists_of_a_give_only_fidelity_checks(make_rank):
    rank = make_rank("A")
    rank.dump("a:1", add_one)
    rank.dump("a:2", add_one)

    rank.replay(final=["a:2", "a:1"])

    assert rank.statuses() == [
        ("PRE_FIDELITY", "a:2"),
        ("FIDELITY_PASSED", "a:2"),
        ("PRE_FIDELITY", "a:1"),
        ("FIDELITY_PASSED", "a:1"),
    ]
    assert rank.settled() == []


# Failures of step 2


def remove(path):
    os.unlink(path)


def cut(path):
    os.truncate(path, 10)


@pytest.mark.parametrize("damage", [remove, cut])
@pytest.mark.parametrize(
    "kind, instance, file", [(FIDELITY, "B", "inputs"), (FIDELITY, "B", "outputs"), (OF_A, "A", "inputs")]
)
def test_failed_read(rank, damage, kind, instance, file):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)
    damage(rank.path(instance, "a:1", file))

    rank.replay_as(kind, "a:1", "b:1")

    record = rank.records()[1]
    assert record.keys() == {"status", "case", "call", "reason", "traceback"}
    assert record["status"] == READ_FAILED_STATUS[kind]
    if damage is remove:
        assert record["reason"].startswith("FileNotFoundError: ")
    assert record["reason"] in record["traceback"]
    # Without step 4, and with steps 3 and 5.
    end = rank.events.index((record["status"], "a:1"))
    settled = [rank.settled_event("a:1")] if kind == OF_A else []
    assert rank.events[1 : end + 1] == [(record["status"], "a:1")]
    next_start = rank.events.index((rank.records()[2]["status"], "b:1"))
    assert rank.events[end + 1 : next_start] == ["sync", *settled, "sync", "barrier", "sync", "barrier"]
    assert rank.statuses()[-1] == ("FIDELITY_PASSED" if kind == FIDELITY else "REPLAYED", "b:1")


def test_failed_cast(rank):
    rank.dump("a:1", add_one)
    rank.points.cast = raising(ValueError("broken cast"))

    rank.replay(calls=["a:1"])

    assert_failure(rank.records()[-1], "REPLAY_CAST_FAILED", "ValueError: broken cast")
    assert rank.events[1:] == [
        "cast",
        ("REPLAY_CAST_FAILED", "a:1"),
        "sync",
        rank.settled_event("a:1"),
        *("sync", "barrier", "sync", "barrier"),
    ]


@both_kinds
def test_failed_read_with_forced_weights_only_names_the_variable(rank, monkeypatch, kind):
    # The weights-only unpickler rejects a generator (_facts/weights-only-env-override.md: fact 3).
    rank.dump("a:1", lambda generator: 1, args=(torch.Generator(),))
    # Of the caller of pytest: torch rejects each load if both variables are set.
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")

    rank.replay_as(kind, "a:1")

    record = rank.records()[-1]
    assert record["status"] == READ_FAILED_STATUS[kind]
    assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD" in record["reason"]
    assert "UnpicklingError" in record["reason"]


# Failures of step 4


@both_kinds
@pytest.mark.parametrize("source", ["call", "synchronization", "start of the context", "end of the context"])
def test_exception_of_the_call(rank, kind, source):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)
    error = ValueError("broken")
    if source == "call":
        rank.targets["a"] = raising(error)
    elif source == "synchronization":
        rank.sync_errors = {2: error}  # The first one is in step 3.
    else:
        rank.points.context_errors = {source.split()[0]: error}
        # The next call has a context without an error.
        settle = rank.points.close_audit_issues
        rank.points.close_audit_issues = lambda issues: rank.points.context_errors.clear() or settle(issues)

    rank.replay_as(kind, "a:1", "b:1")

    assert_failure(rank.records()[1], EXCEPTION_STATUS[kind], "ValueError: broken")
    end = rank.events.index((EXCEPTION_STATUS[kind], "a:1"))
    next_start = rank.events.index((rank.records()[2]["status"], "b:1"))
    settled = [rank.settled_event("a:1")] if kind == OF_A else []
    # requirements_RL.md: RL65.2, the restore of the states, and step 5.
    assert rank.events[end + 1 : next_start] == ["sync", "set rng", *settled, "sync", "barrier"]
    assert rank.statuses()[-1] == ("FIDELITY_PASSED" if kind == FIDELITY else "REPLAYED", "b:1")
    assert not os.path.exists(rank.path("B", "a:1", "replay"))


@pytest.mark.parametrize("problem", ["existing file", "unsupported result"])
def test_failed_save(rank, problem):
    rank.dump("a:1", add_one)
    path = rank.path("B", "a:1", "replay")
    if problem == "existing file":
        with open(path, "wb") as file:
            file.write(b"content of another writer")
    else:
        rank.targets["a"] = lambda x: object()

    rank.replay(calls=["a:1"])

    record = rank.records()[-1]
    prefix = "FileExistsError: " if problem == "existing file" else "UnsupportedData: "
    assert record["reason"].startswith(prefix)
    assert_failure(record, "REPLAY_WRITE_FAILED", record["reason"])
    end = rank.events.index(("REPLAY_WRITE_FAILED", "a:1"))
    assert rank.events[end + 1 :] == ["sync", "set rng", rank.settled_event("a:1"), "sync", "barrier"]


@both_kinds
def test_failure_has_the_stack_of_an_exception_that_cannot_be_formatted(rank, kind):
    rank.dump("a:1", add_one)
    rank.targets["a"] = raising(Unformattable("message"))

    rank.replay_as(kind, "a:1")

    record = rank.records()[-1]
    assert (record["status"], record["reason"]) == (EXCEPTION_STATUS[kind], "Unformattable: message")
    assert "in function\n" in record["traceback"]
    assert rank.events[-2:] == ["sync", "barrier"]


# Audit issues


@both_kinds
@pytest.mark.parametrize("raises", [False, True])
def test_audit_issue(rank, kind, raises):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)

    def target(x):
        rank.points.add_issue()
        if raises:
            raise ValueError("broken")
        return x + 1

    rank.targets["a"] = target

    rank.replay_as(kind, "a:1", "b:1")

    record = rank.records()[1]
    assert record["status"] == EXCEPTION_STATUS[kind]
    if raises:
        assert record["reason"] == f"ValueError: broken; {ISSUE_TEXT}"
        assert record["traceback"].endswith("ValueError: broken\n")
    else:
        assert (record["reason"], record["traceback"]) == (ISSUE_TEXT, ISSUE[1])
    assert not os.path.exists(rank.path("B", "a:1", "replay"))
    # The next call has its own object without issues. close_audit_issues() of the stand-in raises for an object that is
    # not open.
    assert rank.statuses()[-1] == ("FIDELITY_PASSED" if kind == FIDELITY else "REPLAYED", "b:1")
    assert [event for event in rank.events if event[:4] in ("open", "clos")] == [
        f"{action} {WHAT[kind]} of the call {call_id}" for call_id in ("a:1", "b:1") for action in ("open", "close")
    ]
    assert rank.points.open_issues == []


# duration


@pytest.mark.parametrize(
    "kind, outcome, status",
    [
        (FIDELITY, "good", "FIDELITY_PASSED"),
        (FIDELITY, "different", "FIDELITY_FAILED"),
        (OF_A, "good", "REPLAYED"),
        (OF_A, "not saved", "REPLAY_WRITE_FAILED"),
        (FIDELITY, "exception", "FIDELITY_EXCEPTION"),
        (OF_A, "exception", "REPLAY_EXCEPTION"),
        (FIDELITY, "not read", "FIDELITY_READ_FAILED"),
        (OF_A, "not read", "REPLAY_READ_FAILED"),
        (OF_A, "not cast", "REPLAY_CAST_FAILED"),
    ],
)
def test_duration_has_only_the_call_and_the_synchronization_after_it(rank, monkeypatch, kind, outcome, status):
    now_ns = 0

    def taking(seconds, function):
        def timed(*args):
            nonlocal now_ns
            now_ns += round(seconds * 10**9)
            return function(*args)

        return timed

    rank.dump("a:1", add_one)
    target = {"different": lambda x: x, "not saved": lambda x: object(), "exception": raising(ValueError("broken"))}
    rank.targets["a"] = taking(1000.0, target.get(outcome, add_one))
    if outcome == "not cast":
        rank.points.cast = raising(ValueError("broken"))
    monkeypatch.setattr(rank_log, "time", types.SimpleNamespace(monotonic_ns=lambda: now_ns))
    monkeypatch.setattr(device, "synchronize", taking(100.0, rank.synchronize))
    monkeypatch.setattr(torch.distributed, "barrier", taking(1.0, rank.barrier))
    read = raising(OSError("broken")) if outcome == "not read" else replay_module.read_inputs
    monkeypatch.setattr(replay_module, "read_inputs", taking(2.0, read))
    for seconds, name in ((4.0, "read_outputs"), (8.0, "save_outputs"), (16.0, "compare_outputs")):
        monkeypatch.setattr(replay_module, name, taking(seconds, getattr(replay_module, name)))
    monkeypatch.setattr(device, "set_rng_states", taking(32.0, rank.set_rng_states))
    for seconds, name in ((64.0, "cast_inputs_of_a"), (128.0, "open_audit_issues"), (256.0, "close_audit_issues")):
        monkeypatch.setattr(rank.points, name, taking(seconds, getattr(rank.points, name)))
    context = rank.points.model_execution_context
    monkeypatch.setattr(rank.points, "model_execution_context", taking(512.0, context))

    rank.replay_as(kind, "a:1")

    lines = (rank.directory / f"B_rank_{RANK}.jsonl").read_text(encoding="utf-8").splitlines()
    [start, end] = [record for record in map(json.loads, lines) if "call" in record]
    assert "duration" not in start
    assert end["status"] == status
    has_duration = outcome in ("good", "different", "not saved")
    assert end.get("duration") == (1100.0 if has_duration else None)
    assert ("duration" in end) == has_duration


# Warnings


@pytest.mark.parametrize("outcome", ["passed", "failed", "exception", "not saved"])
@both_kinds
def test_warnings_are_only_in_the_record_that_ends_the_procedure(rank, monkeypatch, kind, outcome):
    rank.dump("a:1", add_one)
    if outcome == "failed":
        rank.targets["a"] = lambda x: x
    elif outcome == "exception":
        rank.targets["a"] = raising(ValueError("broken"))
    elif outcome == "not saved":
        rank.targets["a"] = lambda x: object()
    checked = []

    def warnings(read, args, kwargs):
        checked.append((read.args is args, read.kwargs is kwargs))
        return ["first", "second"]

    monkeypatch.setattr(replay_module, "alignment_warnings", warnings)

    rank.replay_as(kind, "a:1")

    [start, end] = rank.records()
    assert "warnings" not in start
    assert end["warnings"] == ["first", "second"]
    assert checked == [(True, True)]


def test_next_records_of_the_call_have_no_warnings(rank, monkeypatch):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)
    results = iter([["first"], [], []])
    monkeypatch.setattr(replay_module, "alignment_warnings", lambda *args: next(results))

    rank.replay(["a:1", "b:1"], ["b:1"], {"a:1": ([0], [])})

    assert [(record["status"], record.get("warnings")) for record in rank.records()] == [
        ("PRE_FIDELITY", None),
        ("FIDELITY_PASSED", ["first"]),
        ("CALL_A_NOT_APPROPRIATE", None),
        ("PRE_FIDELITY", None),
        ("FIDELITY_PASSED", None),
        ("PRE_REPLAY", None),
        ("REPLAYED", None),
    ]


def test_alignment_check_gets_the_read_and_the_arguments_of_the_cast(rank, monkeypatch):
    rank.dump("a:1", add_one)
    cast = ((torch.zeros(2),), {})
    rank.points.cast = lambda args, kwargs: cast
    calls = []
    monkeypatch.setattr(replay_module, "alignment_warnings", lambda *args: calls.append(args) or [])

    rank.replay(calls=["a:1"])

    [(read, args, kwargs)] = calls
    assert torch.equal(read.args[0], torch.ones(2))
    assert args is cast[0] and kwargs is cast[1]


# The ends of the rank


@both_kinds
@pytest.mark.parametrize("step, sync", [(3, 1), (5, 3)])
def test_failed_synchronization_of_the_lock_step_ends_the_rank(rank, kind, step, sync):
    rank.dump("a:1", add_one)
    error = RuntimeError("device error")
    rank.sync_errors = {sync: error}

    with pytest.raises(RankEnd):
        rank.replay_as(kind, "a:1")

    assert rank.ended_with == [(error, rank.writer)]
    assert error.__notes__ == [f"in step {step} of the {WHAT[kind]} of the call a:1 of the case a (RL65.4)"]
    # The call stays open, and the rank does not enter the barrier.
    assert len(rank.records()) == 1
    assert rank.events[-1] == "sync"


@both_kinds
@pytest.mark.parametrize("failed_step, sync", [(2, 1), (4, 2)])
def test_failed_synchronization_after_a_failure_status_ends_the_rank(rank, kind, failed_step, sync):
    rank.dump("a:1", add_one)
    if failed_step == 2:
        os.unlink(rank.path("B" if kind == FIDELITY else "A", "a:1", "inputs"))
        status = READ_FAILED_STATUS[kind]
    else:
        rank.targets["a"] = raising(ValueError("broken"))
        status = EXCEPTION_STATUS[kind]
    error = RuntimeError("device error")
    rank.sync_errors = {sync: error}

    with pytest.raises(RankEnd):
        rank.replay_as(kind, "a:1")

    assert rank.ended_with == [(error, rank.writer)]
    assert rank.statuses()[-1] == (status, "a:1")
    assert rank.settled() == []


@both_kinds
@pytest.mark.parametrize(
    "defect",
    [
        "barrier",
        "replay_target",
        "data_file_name",
        "alignment_warnings",
        "get_rng_states",
        "set_rng_states",
        "open_audit_issues",
        "close_audit_issues",
    ],
)
def test_defect_leaves_the_phase_without_a_failure_status(rank, monkeypatch, kind, defect):
    rank.dump("a:1", add_one)
    error = ValueError("defect")
    if defect == "barrier":
        rank.barrier_error = error
    else:
        owner = {
            "replay_target": rank,
            "data_file_name": replay_module,
            "alignment_warnings": replay_module,
            "get_rng_states": device,
            "set_rng_states": device,
        }.get(defect, rank.points)
        monkeypatch.setattr(owner, defect, raising(error))

    with pytest.raises(ValueError) as caught:
        rank.replay_as(kind, "a:1")

    assert caught.value is error
    assert rank.ended_with == []
    assert all(status.startswith("PRE_") for status, _ in rank.statuses())


def test_exception_of_the_comparison_leaves_the_phase(rank, monkeypatch):
    rank.dump("a:1", add_one)
    error = ValueError("defect")
    monkeypatch.setattr(replay_module, "compare_outputs", raising(error))

    with pytest.raises(ValueError) as caught:
        rank.replay(final=["a:1"])

    assert caught.value is error
    assert rank.statuses() == [("PRE_FIDELITY", "a:1")]


def test_exception_of_dumped_call_settled_leaves_the_phase(rank, monkeypatch):
    rank.dump("a:1", add_one)
    error = OSError("unlink")
    monkeypatch.setattr(rank.points, "dumped_call_settled", raising(error))

    with pytest.raises(OSError) as caught:
        rank.replay(calls=["a:1"])

    assert caught.value is error
    assert rank.statuses()[-1] == ("REPLAYED", "a:1")


@both_kinds
def test_keyboard_interrupt_of_the_call_leaves_the_phase_with_the_states_restored(rank, kind):
    rank.dump("a:1", add_one)
    rank.targets["a"] = raising(KeyboardInterrupt())
    torch.rand(5)
    before = torch.get_rng_state()

    with pytest.raises(KeyboardInterrupt):
        rank.replay_as(kind, "a:1")

    assert len(rank.records()) == 1
    assert rank.points.open_issues == []
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    "place, statuses",
    [
        ("read", ["PRE_REPLAY"]),
        ("cast", ["PRE_REPLAY"]),
        ("save", ["PRE_REPLAY"]),
        ("synchronization of step 3", ["PRE_REPLAY"]),
        ("synchronization after a failure status", ["PRE_REPLAY", "REPLAY_EXCEPTION"]),
    ],
)
def test_keyboard_interrupt_of_the_harness_leaves_the_phase(rank, monkeypatch, place, statuses):
    rank.dump("a:1", add_one)
    interrupt = KeyboardInterrupt()
    if place == "read":
        monkeypatch.setattr(replay_module, "read_inputs", raising(interrupt))
    elif place == "cast":
        rank.points.cast = raising(interrupt)
    elif place == "save":
        monkeypatch.setattr(replay_module, "save_outputs", raising(interrupt))
    elif place == "synchronization of step 3":
        rank.sync_errors = {1: interrupt}
    else:
        rank.targets["a"] = raising(ValueError("broken"))
        rank.sync_errors = {2: interrupt}

    with pytest.raises(KeyboardInterrupt):
        rank.replay(calls=["a:1"])

    assert [status for status, _ in rank.statuses()] == statuses
    assert rank.ended_with == []


# Memory


@pytest.fixture
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@both_kinds
@pytest.mark.parametrize("raises", [False, True])
def test_no_tensor_of_a_call_is_alive_after_its_procedure(rank, no_gc, kind, raises):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)
    references = []
    alive = []

    def first(x):
        result = x + 1
        references.extend([weakref.ref(x), weakref.ref(result)])
        if raises:
            raise ValueError("broken")
        return result

    def second(x):
        alive.extend(reference() is not None for reference in references)
        return x + 1

    rank.targets.update(a=first, b=second)

    rank.replay_as(kind, "a:1", "b:1")

    assert alive == [False, False]


@pytest.mark.parametrize("failure", ["outputs", "cast"])
def test_inputs_are_free_before_the_barriers_after_a_failure_of_step_2(rank, monkeypatch, no_gc, failure):
    rank.dump("a:1", add_one)
    references = []
    read_inputs = replay_module.read_inputs

    def recording_read(path):
        read = read_inputs(path)
        references.append(weakref.ref(read.args[0]))
        return read

    alive = []
    monkeypatch.setattr(replay_module, "read_inputs", recording_read)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: alive.append(references[0]() is not None))
    if failure == "outputs":
        os.unlink(rank.path("B", "a:1", "outputs"))
    else:
        # Not `raising()`: it would keep the exception, and thus its traceback and the inputs.
        rank.points.cast = lambda args, kwargs: args[0].no_such_attribute

    rank.replay_as(FIDELITY if failure == "outputs" else OF_A, "a:1")

    assert alive == [False, False]


class RecordingCast:
    """A cast with `rebuild_inputs()`, as in B, that keeps weak references to the tensors.

    `failing_call` is the number of the replacement that raises, from 1.
    """

    def __init__(self, failing_call=None):
        self.originals = []
        self.replacements = []
        self.failing_call = failing_call

    def __call__(self, args, kwargs):
        return rebuild_inputs(args, kwargs, self.replace)

    def replace(self, tensor):
        self.originals.append(weakref.ref(tensor))
        if len(self.originals) == self.failing_call:
            raise ValueError("broken cast")
        replacement = tensor.double()
        self.replacements.append(weakref.ref(replacement))
        return replacement


def are_alive(references):
    return [reference() is not None for reference in references]


def test_tensors_of_the_cast_are_free_as_soon_as_they_are_not_needed(rank, no_gc):
    rank.dump("a:1", add_one)
    rank.dump("b:1", add_one)
    cast = RecordingCast()
    rank.points.cast = cast
    alive = {}

    def first(x):
        alive["originals in the call"] = are_alive(cast.originals)
        return x + 1

    def second(x):
        alive["replacements in the next call"] = are_alive(cast.replacements)
        return x + 1

    rank.targets.update(a=first, b=second)

    rank.replay(calls=["a:1", "b:1"])

    # The second replacement is the argument of the second call.
    assert alive == {"originals in the call": [False], "replacements in the next call": [False, True]}


def test_tensors_of_a_cast_that_fails_midway_are_free_before_the_barriers(rank, monkeypatch, no_gc):
    rank.dump("a:1", lambda x, y: x, args=(torch.ones(2), torch.ones(3)))
    cast = RecordingCast(failing_call=2)
    rank.points.cast = cast
    alive = []
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda: alive.append(are_alive(cast.originals + cast.replacements))
    )

    rank.replay(calls=["a:1"])

    assert rank.statuses()[-1] == ("REPLAY_CAST_FAILED", "a:1")
    assert alive == [[False, False, False]] * 2


# Imports


def test_import_loads_no_xfuser_and_no_pytest():
    assert probe_imports("harness.replay").loaded("xfuser", "pytest") == []
