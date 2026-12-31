"""Tests of the RL80 and RL120 hooks of B (instance_a_6_4.md: 6.4, instance_b_new.md: 8)."""

import pickle

import pytest

from harness.instance_b import InstanceB
from harness.names import rank_log_name
from harness.rank_input import RankInput
from harness.rank_log import RankLogWriter
from harness.rank_log_reader import append_records
from harness.replay_lists import ListsOfA


# Not 0, so that a method that ignores its argument `rank` fails the tests.
RANK = 1


@pytest.fixture
def points(tmp_path):
    return InstanceB(
        RankInput(
            instance="B",
            config_dir=str(tmp_path),
            flags=[],
            expected_flags=[],
            expected_fields=[],
            cases=["vae", "block"],
            reference={"dtype": "float32"},
        )
    )


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / rank_log_name("A", RANK)


def call_record(status, call, case, **fields):
    return {"status": status, "case": case, "call": call, **fields}


def write_log(directory, records):
    """Write the log of rank `RANK` of A as the rank does."""
    writer = RankLogWriter(str(directory), "A", RANK)
    writer.write({"started": True, "world_size": 2})
    writer.start_phase("run")
    for record in records:
        writer.write(record)
    writer.close()


# after_run_shared()


def test_dumped_calls_of_all_cases_are_in_file_order(points, tmp_path):
    write_log(
        tmp_path,
        [
            {"status": "UNRESOLVABLE_PATH", "case": "other"},
            call_record("ABOUT_TO_START", "vae:2", "vae"),
            call_record("DUMPED", "vae:2", "vae", files=[["i"], ["o"]]),
            call_record("DUMPED", "block:1", "block", files=[["i"], ["o"]]),
            call_record("CALL_EXCEPTION", "block:2", "block"),
            call_record("DUMPED", "vae:1", "vae", files=[["i"], ["o"]]),
        ],
    )

    assert points.after_run_shared(RANK) == (
        (["vae:2", "block:1", "vae:1"], []),
        [("vae:2", "vae"), ("block:1", "block"), ("vae:1", "vae")],
    )


def test_call_with_dumped_and_then_mismatch_is_in_all_lists(points, tmp_path):
    write_log(
        tmp_path,
        [
            call_record("DUMPED", "vae:1", "vae"),
            call_record("DUMPED", "block:1", "block"),
            call_record("CASE_CALLS_MISMATCH", "vae:1", "vae"),
        ],
    )

    assert points.after_run_shared(RANK) == (
        (["vae:1", "block:1"], ["vae:1"]),
        [("vae:1", "vae"), ("block:1", "block")],
    )


def test_truncated_line_before_records_of_the_launcher_is_skipped(points, tmp_path, log_path):
    write_log(tmp_path, [call_record("DUMPED", "vae:1", "vae")])
    with open(log_path, "ab") as file:
        file.write(b'{"timestamp": "2026-12-31T10:00:00Z", "status": "DUMP')
    append_records(log_path, [{"status": "CRASHED"}, {"status": "FAILED_TO_START", "case": "vae"}])
    assert b"[truncated]\n" in log_path.read_bytes()

    assert points.after_run_shared(RANK) == ((["vae:1"], []), [("vae:1", "vae")])


def test_log_that_the_launcher_created_gives_empty_lists(points, log_path):
    append_records(log_path, [{"started": False, "world_size": 2}])

    assert points.after_run_shared(RANK) == (([], []), [])


def test_two_dumped_records_of_one_call_raise(points, tmp_path):
    # The cases differ, so a check of the pairs instead of the calls fails the test.
    write_log(tmp_path, [call_record("DUMPED", "vae:1", "vae"), call_record("DUMPED", "vae:1", "block")])

    with pytest.raises(ValueError, match="'vae:1'"):
        points.after_run_shared(RANK)


ABSENT = object()


@pytest.mark.parametrize("value", [ABSENT, ["vae"], 1], ids=["absent", "list", "int"])
@pytest.mark.parametrize("key", ["call", "case"])
@pytest.mark.parametrize("status", ["DUMPED", "CASE_CALLS_MISMATCH"])
def test_call_or_case_that_is_no_str_raises(points, tmp_path, log_path, status, key, value):
    record = {**call_record(status, "vae:1", "vae"), key: value}
    write_log(tmp_path, [{name: item for name, item in record.items() if item is not ABSENT}])

    with pytest.raises(ValueError) as caught:
        points.after_run_shared(RANK)

    assert str(log_path) in str(caught.value)
    assert status in str(caught.value)


def test_log_that_does_not_exist_raises(points, tmp_path):
    # The log of another rank of A exists.
    append_records(tmp_path / rank_log_name("A", RANK + 1), [{"started": False, "world_size": 3}])

    with pytest.raises(FileNotFoundError):
        points.after_run_shared(RANK)


def test_shared_value_survives_pickle(points, tmp_path):
    write_log(tmp_path, [call_record("DUMPED", "vae:1", "vae"), call_record("CASE_CALLS_MISMATCH", "vae:1", "vae")])

    shared_value, _ = points.after_run_shared(RANK)

    assert shared_value == (["vae:1"], ["vae:1"])
    assert pickle.loads(pickle.dumps(shared_value)) == shared_value


# lists_of_a()


def test_lists_of_a(points):
    # Rank 1 of A did not dump b:1, and rank 0 of A marked c:1.
    shared_0 = (["a:1", "b:1", "c:1", "a:2", "d:1"], ["c:1"])
    shared_1 = (["a:1", "c:1", "a:2", "d:1"], [])
    # B did not make a:2 and d:1. The case d has a case-level status in B. B made e:1, but it is not in the final replay
    # list, for example because the call raised.
    local_state = [("a:1", "a"), ("c:1", "c"), ("a:2", "a"), ("d:1", "d"), ("e:1", "e")]

    lists = points.lists_of_a(
        ["b:1", "a:1", "c:1"], [shared_0, shared_1], local_state, {"a:1", "b:1", "c:1", "e:1"}, {"d"}
    )

    assert lists == ListsOfA(
        calls=["a:1"],
        not_appropriate={"b:1": ([1], []), "c:1": ([], [0])},
        not_found=[("a:2", "a")],
    )


# dumped_call_settled()


def make_files(directory, *names):
    paths = [directory / name for name in names]
    for path in paths:
        path.touch()
    return paths


def test_settled_call_loses_its_files_and_no_other_file(points, tmp_path, capsys):
    inputs, outputs, other = make_files(tmp_path, "inputs.pt", "outputs.pt", "other.pt")

    points.dumped_call_settled("vae:1", (str(inputs), str(outputs)))

    assert list(tmp_path.iterdir()) == [other]
    assert capsys.readouterr().err == ""


def test_missing_file_gives_a_warning_and_the_other_files_are_deleted(points, tmp_path, capsys):
    first, last = make_files(tmp_path, "first.pt", "last.pt")
    missing = tmp_path / "missing.pt"

    points.dumped_call_settled("vae:1", (str(first), str(missing), str(last)))

    assert list(tmp_path.iterdir()) == []
    captured = capsys.readouterr()
    [warning] = captured.err.splitlines()
    assert "vae:1" in warning
    assert str(missing) in warning
    assert captured.out == ""


def test_other_os_error_leaves_the_method(points, tmp_path):
    # A directory and not a file without permissions, because the tests can run as root.
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(OSError):
        points.dumped_call_settled("vae:1", (str(directory),))

    assert directory.is_dir()
