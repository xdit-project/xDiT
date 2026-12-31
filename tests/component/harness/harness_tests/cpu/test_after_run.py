"""Tests of `after_run_phase()` of `after_run.py` (instance_a_6_1.md: 6.1), in the test process on CPU.

The capture, the writer and the comparison are the real ones. The tested rank is one of two ranks: the stand-in of the
gather gives the pair of the other rank.
"""

import json
import os

import pytest
import torch

from harness import device, rank_log
from harness.after_run import after_run_phase
from harness.capture import Capture
from harness.extension_points import ExtensionPoints
from harness.rank_input import RankInput
from harness.rank_log import RankLogWriter
from harness.replay_lists import ListsOfA
from harness.testing.import_probe import probe_imports


# The tested rank is not rank 0, so that the use of the data of another rank shows.
RANK = 1
REASON = "RL80: the current calls of the ranks differ: rank 0: {}; rank 1: {}"


class RankEnd(BaseException):
    """What the stand-in of `end_rank()` raises. It is no `Exception`, so no code of the harness hides it."""


class RecordingPoints(ExtensionPoints):
    """Extension points that return what the test gives, and write their calls to `events`."""

    def __init__(self, rank_input, events):
        super().__init__(rank_input)
        self.events = events
        self.shared = (None, None)
        self.lists = ListsOfA([], {}, [])
        self.settle_error = None

    def after_run_shared(self, rank):
        self.events.append(("after_run_shared", rank))
        return self.shared

    # The parameters have the names of the base class, because the caller can pass them by name.
    def lists_of_a(self, final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases):
        self.events.append(
            ("lists_of_a", final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)
        )
        return self.lists

    def dumped_call_settled(self, call_id, paths):
        self.events.append(("dumped_call_settled", call_id, paths))
        if self.settle_error is not None:
            raise self.settle_error


class Rank:
    """The tested rank. `events` holds its records, gathers and calls of extension points in their order."""

    def __init__(self, directory, cases):
        self.config_dir = str(directory)
        self.log = directory / f"A_rank_{RANK}.jsonl"
        self.events = []
        self.other = ([], None)  # the pair of the other rank
        self.gather_error = None
        rank_input = RankInput(
            instance="A", config_dir=self.config_dir, flags=[], expected_flags=[], expected_fields=[], cases=cases
        )
        self.points = RecordingPoints(rank_input, self.events)
        self.writer = RankLogWriter(self.config_dir, "A", RANK)
        self.writer.write_started(2)
        self.capture = Capture(cases, self.points, self.writer, "A", self.config_dir, RANK)

    def call(self, case_id, call_id, exception=None):
        """Capture one call: it gets DUMPED, or CALL_EXCEPTION if it has an `exception`."""
        token = self.capture.call_started(case_id, call_id, (), {})
        self.capture.call_ended(token, torch.ones(1), exception)

    # Without a parameter for the group: the gather must use the default process group.
    def all_gather_object(self, object_list, obj):
        self.events.append(("gather", obj))
        if self.gather_error is not None:
            raise self.gather_error
        # Raises if the list does not have one item for each rank.
        [_, _] = object_list
        object_list[:] = [self.other, obj]

    def after_run(self, unresolvable_cases=frozenset()):
        self.writer.start_phase("after_run")
        self.events.clear()
        write = self.writer.write

        def recording_write(fields):
            write(fields)
            # From the file, so that the event has the content that a reader of the log gets.
            record = json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])
            del record["since_start"]
            self.events.append(record)

        self.writer.write = recording_write
        return after_run_phase(self.capture, set(unresolvable_cases), self.points, self.writer, RANK, 2)

    def records(self):
        return [event for event in self.events if isinstance(event, dict)]

    def calls_of(self, name):
        return [event[1:] for event in self.events if isinstance(event, tuple) and event[0] == name]

    def paths(self, call_id):
        """The absolute paths of the data files of a call."""
        name = f"A_{RANK}_{call_id.replace(':', '@')}"
        return tuple(os.path.join(self.config_dir, f"{name}_{kind}.pt") for kind in ("inputs", "outputs"))


@pytest.fixture
def make_rank(tmp_path, monkeypatch):
    ranks = []

    def make(*cases):
        rank = Rank(tmp_path, list(cases))
        ranks.append(rank)
        monkeypatch.setattr(torch.distributed, "all_gather_object", rank.all_gather_object)
        return rank

    # Without this, a record that the writer cannot write ends pytest itself.
    def end_rank(code, writer=None):
        raise RankEnd(f"end_rank({code})")

    monkeypatch.setattr(rank_log, "end_rank", end_rank)
    monkeypatch.setattr(device, "synchronize", lambda: None)
    monkeypatch.setattr(device, "get_rng_states", lambda: (torch.get_rng_state(), None))
    yield make
    for rank in ranks:
        rank.writer.close()


def test_equal_replay_lists_give_the_final_list_and_no_record(make_rank):
    rank = make_rank("a", "b")
    rank.call("b", "b:1")
    rank.call("a", "a:1")
    rank.other = ([("b:1", "b"), ("a:1", "a")], None)

    assert rank.after_run() == (["b:1", "a:1"], [], {})
    assert rank.records() == []
    assert rank.calls_of("dumped_call_settled") == []


def test_steps_and_records_have_their_order(make_rank):
    rank = make_rank("d", "a", "c", "b")
    rank.call("a", "a:1")
    rank.call("b", "b:1")
    rank.call("a", "a:2")
    rank.other = ([("a:1", "a"), ("a:2", "a")], "shared 0")
    rank.points.shared = ("shared 1", "local")
    rank.points.lists = ListsOfA([], {}, [("z:2", "z"), ("y:1", "y")])

    final, _, _ = rank.after_run()

    assert rank.events == [
        # The order of `cases`.
        {"status": "NOT_REACHED", "case": "d"},
        {"status": "NOT_REACHED", "case": "c"},
        ("after_run_shared", RANK),
        ("gather", ([("a:1", "a"), ("b:1", "b"), ("a:2", "a")], "shared 1")),
        {"status": "CASE_CALLS_MISMATCH", "case": "b", "call": "b:1", "reason": REASON.format("a:2", "b:1")},
        ("dumped_call_settled", "b:1", rank.paths("b:1")),
        {"status": "CASE_CALLS_MISMATCH", "case": "a", "call": "a:2"},
        ("dumped_call_settled", "a:2", rank.paths("a:2")),
        ("lists_of_a", ["a:1"], ["shared 0", "shared 1"], "local", {"a:1", "b:1", "a:2"}, {"d", "c"}),
        # The order of `not_found`, and no `dumped_call_settled()`.
        {"status": "CALL_A_NOT_FOUND", "case": "z", "call": "z:2"},
        {"status": "CALL_A_NOT_FOUND", "case": "y", "call": "y:1"},
    ]
    # Without the calls that have CASE_CALLS_MISMATCH.
    assert final == ["a:1"]


def test_calls_that_only_the_other_rank_dumped_give_no_record(make_rank):
    rank = make_rank("a")
    rank.call("a", "a:1")
    rank.other = ([("a:1", "a"), ("a:2", "a")], None)

    assert rank.after_run() == (["a:1"], [], {})
    assert rank.records() == []


def test_lists_of_a_gets_all_recorded_calls_and_the_cases_with_a_case_level_status(make_rank):
    rank = make_rank("a", "unseen")
    rank.call("a", "a:1")
    rank.call("a", "a:2", exception=RuntimeError("failed"))
    rank.other = ([("a:1", "a")], None)

    rank.after_run(unresolvable_cases={"unresolvable"})

    [(final, _, _, recorded_calls, case_level_cases)] = rank.calls_of("lists_of_a")
    assert final == ["a:1"]
    # The call that raised is not in the replay list, but it has a record.
    assert recorded_calls == {"a:1", "a:2"}
    assert case_level_cases == {"unresolvable", "unseen"}
    # The case with UNRESOLVABLE_PATH has its record from phase=run.
    assert rank.records() == [{"status": "NOT_REACHED", "case": "unseen"}]


def test_result_has_the_lists_of_the_extension_point(make_rank):
    rank = make_rank("a")
    rank.call("a", "a:1")
    rank.call("a", "a:2")
    rank.other = ([("a:1", "a"), ("a:2", "a")], None)
    rank.points.lists = ListsOfA(["a:1"], {"a:2": ([0], [1])}, [])

    assert rank.after_run() == (["a:1", "a:2"], ["a:1"], {"a:2": ([0], [1])})


def test_exception_of_the_gather_leaves_the_phase(make_rank):
    rank = make_rank("a")
    rank.gather_error = RuntimeError("gather")

    with pytest.raises(RuntimeError) as info:
        rank.after_run()
    assert info.value is rank.gather_error


def test_exception_of_dumped_call_settled_leaves_the_phase(make_rank):
    rank = make_rank("a")
    rank.call("a", "a:1")
    rank.points.settle_error = OSError("unlink")

    with pytest.raises(OSError) as info:
        rank.after_run()
    assert info.value is rank.points.settle_error
    # The record exists although the reaction to it failed.
    assert [record["status"] for record in rank.records()] == ["CASE_CALLS_MISMATCH"]


def test_import_loads_no_pytest_and_no_xfuser():
    assert probe_imports("harness.after_run").loaded("pytest", "xfuser") == []
