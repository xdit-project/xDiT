from datetime import datetime, timedelta, timezone
import json

import pytest

from harness.rank_log_model import CallClass, RankLog, StatusRecord, call_class, read_rank_log, read_rank_logs
from harness.rank_log_reader import append_records
from harness.testing.import_probe import probe_imports


START = datetime(2026, 12, 31, 10, 0, 0, 123_456, tzinfo=timezone.utc)
FILES = [["inputs.pt"], ["outputs.pt"]]
STARTED = {"started": True, "world_size": 2}


def at(position):
    """Return the time that `write_log()` gives the record at `position`."""
    return START + timedelta(seconds=position)


def stamped(records):
    """Return `records` with the time fields of a rank log whose first record is at `START`."""
    timestamp = {"timestamp": "2026-12-31T10:00:00.123456000Z"}
    return [
        {"since_start": float(i), **(timestamp if "started" in record else {}), **record}
        for i, record in enumerate(records)
    ]


def write_log(directory, records, instance="A", rank=0):
    """Write a rank log. If `records` is not empty, the first one must have `started`."""
    path = directory / f"{instance}_rank_{rank}.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in stamped(records)), encoding="utf-8")
    return path


def call_record(status, call="vae@1", case="vae", **fields):
    return {"status": status, "case": case, "call": call, **fields}


def status_record(status, position, reason=None, files=None, file=None, warnings=()):
    return StatusRecord(status, at(position), position, reason, files, file, list(warnings))


# Classes of the statuses. The lists are copies of requirements_HLS.md: HLS16.

OPEN = ["ABOUT_TO_START", "PRE_FIDELITY", "PRE_REPLAY"]
SETTLED = ["UNSUPPORTED", "CALL_EXCEPTION", "CASE_CALLS_MISMATCH", "CRASHED", "HANGED"]
FIDELITY = ["FIDELITY_PASSED", "FIDELITY_FAILED", "FIDELITY_READ_FAILED", "FIDELITY_EXCEPTION"]
SETTLED_IN_B = [
    "CALL_A_NOT_FOUND",
    "CALL_A_NOT_APPROPRIATE",
    "REPLAY_READ_FAILED",
    "REPLAY_CAST_FAILED",
    "REPLAY_EXCEPTION",
    "REPLAY_WRITE_FAILED",
    "REPLAYED",
]


@pytest.mark.parametrize(
    "instance, statuses, expected",
    [
        ("A", OPEN, CallClass.OPEN),
        ("A", SETTLED + FIDELITY, CallClass.SETTLED),
        ("A", ["DUMPED", "UNKNOWN_NAME"], CallClass.PENDING),
        ("B", OPEN, CallClass.OPEN),
        ("B", SETTLED + SETTLED_IN_B, CallClass.SETTLED),
        ("B", ["DUMPED", *FIDELITY, "UNKNOWN_NAME"], CallClass.PENDING),
    ],
)
def test_call_class(instance, statuses, expected):
    assert {status: call_class(instance, status) for status in statuses} == dict.fromkeys(statuses, expected)


# The state of a log


def test_log_that_does_not_exist_has_no_records(tmp_path):
    assert read_rank_log(tmp_path, "B", 3) == RankLog(
        path=tmp_path / "B_rank_3.jsonl",
        started=False,
        world_size=None,
        finished=False,
        phase=None,
        phase_time=None,
        duration_excluded=0.0,
        last_time=None,
        cases={},
        instance_statuses=[],
        audit_issues=None,
        invalid_records=[],
    )


def test_corrupt_log_and_io_error_raise(tmp_path):
    (tmp_path / "A_rank_0.jsonl").write_bytes(b"null\n")
    (tmp_path / "A_rank_1.jsonl").mkdir()

    with pytest.raises(ValueError, match="line 1"):
        read_rank_log(tmp_path, "A", 0)
    with pytest.raises(IsADirectoryError):
        read_rank_log(tmp_path, "A", 1)


def test_fields_of_the_rank(tmp_path):
    path = write_log(
        tmp_path,
        [
            STARTED,
            {"runner_factory": ""},
            {"phase": "loading"},
            {"phase": "run", "duration_excluded": 0.0},
            {"cases": ["vae"], "element": "vae", "duration_excluded": 1.5},
            {"audit_issues": "the issues", "traceback": "x", "duration_excluded": 2.5},
        ],
    )

    log = read_rank_log(str(tmp_path), "A", 0)

    assert (log.path, log.started, log.world_size, log.finished) == (path, True, 2, False)
    assert (log.phase, log.phase_time, log.duration_excluded) == ("run", at(3), 2.5)
    assert (log.last_time, log.audit_issues) == (at(5), "the issues")
    assert (log.cases, log.instance_statuses, log.invalid_records) == ({}, [], [])


def test_finished_log_without_audit_issues(tmp_path):
    write_log(tmp_path, [STARTED, {"phase": "cleanup"}, {"finished": True}])

    log = read_rank_log(tmp_path, "A", 0)

    assert log.finished
    assert (log.phase, log.phase_time, log.last_time) == ("cleanup", at(1), at(2))
    assert (log.duration_excluded, log.audit_issues) == (0.0, None)


def test_nested_open_calls_and_the_records_of_the_launcher(tmp_path):
    outer, inner = {"call": "pipe@1", "case": "pipe"}, {"call": "pipe@1.vae@1", "case": "vae"}
    path = write_log(
        tmp_path,
        [
            STARTED,
            call_record("ABOUT_TO_START", "pipe@1.vae@2", files=FILES),
            call_record("DUMPED", "pipe@1.vae@2", files=FILES),
            call_record("ABOUT_TO_START", **outer, files=FILES),
            call_record("ABOUT_TO_START", **inner, files=FILES),
        ],
    )

    log = read_rank_log(tmp_path, "A", 0)
    assert {call.call_id: call.statuses[-1].time for call in log.open_calls} == {"pipe@1": at(3), "pipe@1.vae@1": at(4)}

    append_records(
        path,
        [{"status": "CRASHED", "reason": "signal 9"}, call_record("CRASHED", **outer), call_record("CRASHED", **inner)],
    )
    log = read_rank_log(tmp_path, "A", 0)
    assert log.open_calls == []
    assert [(record.status, record.reason, record.position) for record in log.instance_statuses] == [
        ("CRASHED", "signal 9", 5)
    ]
    call = log.cases["pipe"].calls["pipe@1"]
    assert (call.case_id, call.call_id, call.call_class) == ("pipe", "pipe@1", CallClass.SETTLED)
    assert [record.status for record in call.statuses] == ["ABOUT_TO_START", "CRASHED"]
    assert list(log.cases["vae"].calls) == ["pipe@1.vae@2", "pipe@1.vae@1"]
    assert log.invalid_records == []


def test_statuses_of_a_call_have_the_fields_of_their_records(tmp_path):
    write_log(
        tmp_path,
        [
            STARTED,
            call_record("ABOUT_TO_START", files=FILES),
            call_record("DUMPED", files=FILES, warnings=["w1", "w2"]),
            call_record("PRE_FIDELITY"),
            call_record("FIDELITY_FAILED", reason="differs"),
            call_record("PRE_REPLAY", file="replay.pt"),
            call_record("REPLAYED", file="replay.pt"),
        ],
        "B",
    )

    [call] = read_rank_log(tmp_path, "B", 0).cases["vae"].calls.values()

    assert call.statuses == [
        status_record("ABOUT_TO_START", 1, files=FILES),
        status_record("DUMPED", 2, files=FILES, warnings=["w1", "w2"]),
        status_record("PRE_FIDELITY", 3),
        status_record("FIDELITY_FAILED", 4, reason="differs"),
        status_record("PRE_REPLAY", 5, file="replay.pt"),
        status_record("REPLAYED", 6, file="replay.pt"),
    ]


@pytest.mark.parametrize(
    "instance, status, expected",
    [
        ("A", "DUMPED", CallClass.PENDING),
        ("B", "DUMPED", CallClass.PENDING),
        ("A", "FIDELITY_PASSED", CallClass.SETTLED),
        ("B", "FIDELITY_PASSED", CallClass.PENDING),
    ],
)
def test_class_of_a_call_is_that_of_its_last_status_in_the_instance(tmp_path, instance, status, expected):
    write_log(tmp_path, [STARTED, call_record("ABOUT_TO_START"), call_record(status, files=FILES)], instance)

    log = read_rank_log(tmp_path, instance, 0)

    assert log.cases["vae"].calls["vae@1"].call_class is expected
    assert log.open_calls == []


def test_statuses_of_the_three_scopes(tmp_path):
    write_log(
        tmp_path,
        [
            STARTED,
            {"status": "UNSUPPORTED", "reason": "instance"},
            {"status": "UNSUPPORTED", "case": "vae", "reason": "case"},
            call_record("UNSUPPORTED", reason="call"),
            {"status": "FAILED_TO_START", "case": "vae"},
        ],
    )

    log = read_rank_log(tmp_path, "A", 0)

    assert log.instance_statuses == [status_record("UNSUPPORTED", 1, "instance")]
    assert log.cases["vae"].statuses == [
        status_record("UNSUPPORTED", 2, "case"),
        status_record("FAILED_TO_START", 4),
    ]
    assert log.cases["vae"].calls["vae@1"].statuses == [status_record("UNSUPPORTED", 3, "call")]


def test_one_call_identifier_in_two_cases_gives_two_calls(tmp_path):
    write_log(tmp_path, [STARTED, call_record("ABOUT_TO_START", case="a"), call_record("CALL_EXCEPTION", case="b")])

    log = read_rank_log(tmp_path, "A", 0)

    assert log.cases["a"].calls["vae@1"].call_class is CallClass.OPEN
    assert log.cases["b"].calls["vae@1"].call_class is CallClass.SETTLED


def test_pass_records_before_and_after_a_case_status(tmp_path):
    passed = {"case": "vae", "pass": True}
    write_log(
        tmp_path,
        [STARTED, passed, {"status": "NOT_REACHED", "case": "vae"}, passed, {"status": "NOT_REACHED", "case": "x"}],
    )

    log = read_rank_log(tmp_path, "A", 0)

    case = log.cases["vae"]
    assert (case.passed, case.pass_positions, [record.position for record in case.statuses]) == (True, [1, 3], [2])
    assert (log.cases["x"].passed, log.cases["x"].pass_positions) == (False, [])


def test_sequence_that_the_status_graph_does_not_permit_stays_as_it_is(tmp_path):
    write_log(
        tmp_path,
        [STARTED, call_record("REPLAYED", file="f"), call_record("ABOUT_TO_START"), call_record("ABOUT_TO_START")],
    )

    log = read_rank_log(tmp_path, "A", 0)

    statuses = [record.status for record in log.cases["vae"].calls["vae@1"].statuses]
    assert statuses == ["REPLAYED", "ABOUT_TO_START", "ABOUT_TO_START"]
    assert log.invalid_records == []


# Invalid records

HUGE = 10**400  # 401 digits.


@pytest.mark.parametrize(
    "record",
    [
        # HLS30.
        {"call": "vae@1"},
        {"call": "vae@1", "status": "DUMPED", "files": FILES},
        {"case": "vae"},
        {"case": "vae", "call": "vae@1"},
        {"case": "vae", "call": "vae@1", "pass": True},
        # The type of a field.
        {"case": "vae", "pass": "false"},
        {"case": "vae", "pass": "true"},
        {"case": "vae", "pass": 1},
        {"case": None, "status": "NOT_REACHED"},
        {"case": ["vae"], "status": "NOT_REACHED"},
        {"status": 5},
        {"status": ["DUMPED"]},
        {"status": "CRASHED", "reason": None},
        call_record("ABOUT_TO_START", call=1),
        {"phase": 3, "duration_excluded": 9.0},
        {"phase": "run", "duration_excluded": "1"},
        {"phase": "run", "duration_excluded": 1},
        {"phase": "run", "duration_excluded": HUGE},
        {"phase": "run", "duration_excluded": True},
        {"finished": "true"},
        {"finished": 1},
        {"audit_issues": ["text"]},
        call_record("PRE_FIDELITY", warnings=7),
        call_record("PRE_FIDELITY", warnings="text"),
        call_record("PRE_FIDELITY", warnings=[7]),
        call_record("PRE_REPLAY", file=["f"]),
        *(
            call_record("DUMPED", files=files)
            for files in [None, "ab", [], [[]], [["i"]], [["i"], []], [["i"], ["o", "p"]], [["i"], [1]], ["i", "o"]]
        ),
        # The value of a field.
        {"case": "vae", "pass": False},
        {"finished": False},
        # A field that is missing.
        call_record("DUMPED"),
        call_record("PRE_REPLAY"),
        call_record("REPLAYED"),
        # Records with `started` after the first one.
        {"started": True, "world_size": 2},
        {"started": False, "world_size": 3},
    ],
    ids=lambda record: ascii(record)[:80],
)
def test_invalid_record_changes_only_the_last_time_and_the_invalid_records(tmp_path, record):
    valid = [
        STARTED,
        {"phase": "loading"},
        {"phase": "run", "duration_excluded": 0.5},
        call_record("ABOUT_TO_START", files=FILES),
        {"status": "NOT_REACHED", "case": "x"},
    ]
    write_log(tmp_path, valid)
    expected = read_rank_log(tmp_path, "A", 0)
    assert expected.invalid_records == []
    write_log(tmp_path, [*valid, record])

    log = read_rank_log(tmp_path, "A", 0)

    expected.last_time = at(5)
    expected.invalid_records = [stamped([*valid, record])[-1]]
    assert log == expected


def test_invalid_record_of_a_new_case_adds_no_case(tmp_path):
    write_log(tmp_path, [STARTED, call_record("DUMPED")])

    assert read_rank_log(tmp_path, "A", 0).cases == {}


def test_position_counts_the_invalid_records(tmp_path):
    write_log(tmp_path, [STARTED, {"finished": False}, {"case": "vae", "pass": True}])

    assert read_rank_log(tmp_path, "A", 0).cases["vae"].pass_positions == [2]


@pytest.mark.parametrize("world_size", [True, 1.0, 0, -1, None, "2"])
def test_valid_started_record_after_an_invalid_one_counts(tmp_path, world_size):
    write_log(tmp_path, [{"started": True, "world_size": world_size}, {"started": False, "world_size": 4}])

    log = read_rank_log(tmp_path, "A", 0)

    assert (log.started, log.world_size, len(log.invalid_records)) == (False, 4, 1)


# The number of ranks


@pytest.mark.parametrize("started", [True, False])
def test_number_of_ranks_comes_from_the_log_of_rank_0(tmp_path, started):
    write_log(tmp_path, [{"started": started, "world_size": 3}])
    write_log(tmp_path, [{"started": True, "world_size": 9}, {"finished": True}], rank=2)
    # A rank above N-1, and the other instance.
    write_log(tmp_path, [STARTED], rank=3)
    write_log(tmp_path, [STARTED], "B")

    logs = read_rank_logs(tmp_path, "A")

    assert [log.path.name for log in logs] == ["A_rank_0.jsonl", "A_rank_1.jsonl", "A_rank_2.jsonl"]
    # The log of rank 1 does not exist.
    assert [(log.started, log.last_time) for log in logs] == [(started, at(0)), (False, None), (True, at(1))]


@pytest.mark.parametrize("records", [None, [], [{"started": True}], [{"started": True}, {"phase": "loading"}]])
def test_no_world_size_in_the_log_of_rank_0_gives_no_logs(tmp_path, records):
    if records is not None:
        write_log(tmp_path, records)
    write_log(tmp_path, [STARTED], rank=1)

    assert read_rank_logs(tmp_path, "A") == []


@pytest.mark.parametrize(
    "records, invalid",
    [
        ([{"started": True, "world_size": 0}], 0),
        ([{"started": True, "world_size": "2"}, {"phase": "loading"}], 0),
        ([{"started": "true", "world_size": 2}], 0),
        ([{"started": True}, {"started": True, "world_size": 2}], 1),
    ],
)
def test_no_world_size_and_invalid_records_in_the_log_of_rank_0_raise(tmp_path, records, invalid):
    path = write_log(tmp_path, records)

    with pytest.raises(ValueError) as caught:
        read_rank_logs(tmp_path, "A")

    assert str(path) in str(caught.value)
    assert repr(stamped(records)[invalid]) in str(caught.value)


def test_valid_world_size_after_an_invalid_one_gives_the_number_of_ranks(tmp_path):
    write_log(tmp_path, [{"started": True, "world_size": 0}, {"started": False, "world_size": 2}])

    logs = read_rank_logs(tmp_path, "A")

    assert [len(log.invalid_records) for log in logs] == [1, 0]


# Imports


def test_import_loads_no_torch_no_xfuser_and_no_pytest():
    probe = probe_imports("harness.rank_log_model")

    assert probe.loaded("torch", "xfuser", "pytest") == []
