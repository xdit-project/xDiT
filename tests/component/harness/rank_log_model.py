"""The record model: the state of a rank log, made from its records (files_new_5.md: 5).

The launcher and the pytest part use this module. It is the only code with the classes of the call statuses
(requirements_HLS.md: HLS16) and with the rule for the number of ranks of the pytest part (requirements_HL.md: HL120).
It imports no torch, no xfuser and no pytest (instance_a_2_3.md: 2.3).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import os
from pathlib import Path

from harness.names import rank_log_name
from harness.rank_log import parse_timestamp, record_time
from harness.rank_log_reader import read_records


class CallClass(Enum):
    """The class of a call, which its last status in a rank log gives (HLS16)."""

    OPEN = "open"
    SETTLED = "settled"
    PENDING = "pending"


_OPEN = frozenset({"ABOUT_TO_START", "PRE_FIDELITY", "PRE_REPLAY"})
_SETTLED_IN_BOTH = frozenset({"UNSUPPORTED", "CALL_EXCEPTION", "CASE_CALLS_MISMATCH", "CRASHED", "HANGED"})
_SETTLED = {
    "A": _SETTLED_IN_BOTH | {"FIDELITY_PASSED", "FIDELITY_FAILED", "FIDELITY_READ_FAILED", "FIDELITY_EXCEPTION"},
    "B": _SETTLED_IN_BOTH
    | {
        "CALL_A_NOT_FOUND",
        "CALL_A_NOT_APPROPRIATE",
        "REPLAY_READ_FAILED",
        "REPLAY_CAST_FAILED",
        "REPLAY_EXCEPTION",
        "REPLAY_WRITE_FAILED",
        "REPLAYED",
    },
}


def call_class(instance: str, status: str) -> CallClass:
    """Return the class of a call of `instance`, `"A"` or `"B"`, whose last status is `status`.

    A status that is neither open nor settled in the instance is pending, also an unknown name (files_new_5.md: 5.1).
    """
    if status in _OPEN:
        return CallClass.OPEN
    if status in _SETTLED[instance]:
        return CallClass.SETTLED
    return CallClass.PENDING


@dataclass(frozen=True)
class StatusRecord:
    """A record with `status`. `position` is its index among the records of the rank log.

    A field that the record does not have is `None`, and `warnings` is then `[]`.
    """

    status: str
    time: datetime
    position: int
    reason: str | None
    files: list[list[str]] | None
    file: str | None
    warnings: list[str]


@dataclass
class CallLog:
    """The records of one call of one case.

    `statuses` is in file order and never empty, and `call_class` is the class of the last one.
    """

    case_id: str
    call_id: str
    call_class: CallClass
    statuses: list[StatusRecord]


@dataclass
class CaseLog:
    """The records of one case.

    `statuses` has only the case-level statuses, in file order. `calls` has the calls by their identifiers, in the order
    of their first records. `pass_positions` has the position of each record `pass=true`, as `StatusRecord.position`.
    """

    statuses: list[StatusRecord]
    calls: dict[str, CallLog]
    pass_positions: list[int]

    @property
    def passed(self) -> bool:
        return bool(self.pass_positions)


@dataclass
class RankLog:
    """The state of one rank log. files_new_5.md: 5.2 defines the fields.

    A record of `invalid_records` (files_new_5.md: 5.3.1) has no effect on the other fields, except on `last_time`.
    """

    path: Path  # Also if the file does not exist.
    started: bool
    world_size: int | None
    finished: bool
    phase: str | None
    phase_time: datetime | None
    duration_excluded: float
    last_time: datetime | None
    cases: dict[str, CaseLog]
    instance_statuses: list[StatusRecord]
    audit_issues: str | None
    invalid_records: list[dict[str, object]]

    @property
    def open_calls(self) -> list[CallLog]:
        return [
            call for case in self.cases.values() for call in case.calls.values() if call.call_class is CallClass.OPEN
        ]


def read_rank_log(config_dir: str | os.PathLike[str], instance: str, rank: int) -> RankLog:
    """Return the state of the rank log of `rank`. A file that does not exist is a log without records.

    Raises the other exceptions of `read_records()`. A fault in the records does not raise: see `invalid_records`.
    """
    path = Path(config_dir, rank_log_name(instance, rank))
    try:
        records = read_records(path)
    except FileNotFoundError:
        records = []
    return _fold(path, instance, records)


def read_rank_logs(config_dir: str | os.PathLike[str], instance: str) -> list[RankLog]:
    """Return the states of the rank logs of `instance` in the order of the ranks, for the pytest part.

    The number of ranks is the `world_size` of the log of rank 0, and never comes from the files that exist (HL120).
    Without this value, the instance has no records and the result is `[]`.

    Raises `ValueError` if the value is missing and the log of rank 0 has invalid records, because `[]` would hide
    them. Raises the exceptions of `read_rank_log()`.
    """
    first = read_rank_log(config_dir, instance, 0)
    if first.world_size is None:
        if first.invalid_records:
            raise ValueError(f"{first.path} has no valid world_size, but invalid records: {first.invalid_records!r}")
        return []
    return [first, *(read_rank_log(config_dir, instance, rank) for rank in range(1, first.world_size))]


def _fold(path: Path, instance: str, records: list[dict[str, object]]) -> RankLog:
    log = RankLog(
        path=path,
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
    # read_records() makes sure that the first record has a valid timestamp.
    start_ns = parse_timestamp(records[0]["timestamp"]) if records else None
    has_started_record = False
    for position, record in enumerate(records):
        time = log.last_time = record_time(start_ns, record)
        if not _is_valid(record) or ("started" in record and has_started_record):
            log.invalid_records.append(record)
            continue

        if "started" in record:
            has_started_record = True
            log.started = record["started"]
            log.world_size = record.get("world_size")
        if "finished" in record:
            log.finished = True
        if "phase" in record:
            log.phase, log.phase_time = record["phase"], time
        if "duration_excluded" in record:
            log.duration_excluded = record["duration_excluded"]
        if "audit_issues" in record:
            log.audit_issues = record["audit_issues"]

        case = None
        if "case" in record:
            case = log.cases.setdefault(record["case"], CaseLog(statuses=[], calls={}, pass_positions=[]))
            if "pass" in record:
                case.pass_positions.append(position)
        if "status" in record:
            _statuses_of_scope(log, case, instance, record).append(_status_record(record, time, position))
    return log


def _statuses_of_scope(
    log: RankLog, case: CaseLog | None, instance: str, record: dict[str, object]
) -> list[StatusRecord]:
    """Return the list for the status of the valid `record`, which HLS30 selects: of the instance, `case` or a call.

    For a call, also sets the class that the status gives, and adds the call if it is new.
    """
    if case is None:
        return log.instance_statuses
    if "call" not in record:
        return case.statuses
    call_id = record["call"]
    new_class = call_class(instance, record["status"])
    call = case.calls.setdefault(call_id, CallLog(record["case"], call_id, new_class, []))
    call.call_class = new_class
    return call.statuses


def _status_record(record: dict[str, object], time: datetime, position: int) -> StatusRecord:
    return StatusRecord(
        status=record["status"],
        time=time,
        position=position,
        reason=record.get("reason"),
        files=record.get("files"),
        file=record.get("file"),
        warnings=record.get("warnings", []),
    )


def _is_str(value: object) -> bool:
    return isinstance(value, str)


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(map(_is_str, value))


def _is_files(value: object) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(_is_str_list(item) and len(item) == 1 for item in value)


# The fields that the model uses, each with the check of its value (files_new_2.md: 2.5; files_new_5.md: 5.3.1). The
# checks of numbers compare the exact type, because a bool is also an int.
_FIELD_CHECKS: dict[str, Callable[[object], bool]] = {
    "duration_excluded": lambda value: type(value) is float,
    "started": lambda value: type(value) is bool,
    "world_size": lambda value: type(value) is int and value > 0,
    "phase": _is_str,
    "finished": lambda value: value is True,
    "audit_issues": _is_str,
    "status": _is_str,
    "reason": _is_str,
    "case": _is_str,
    "call": _is_str,
    "files": _is_files,
    "file": _is_str,
    "warnings": _is_str_list,
    "pass": lambda value: value is True,
}

# The field that a record with the status must have, because a reader of the status needs it.
_REQUIRED_FIELD = {"DUMPED": "files", "PRE_REPLAY": "file", "REPLAYED": "file"}


def _is_valid(record: dict[str, object]) -> bool:
    """Return whether `record`, taken alone, follows files_new_5.md: 5.3.1."""
    if not all(check(record[key]) for key, check in _FIELD_CHECKS.items() if key in record):
        return False
    # HLS30.
    if "call" in record and not ("case" in record and "status" in record):
        return False
    if "case" in record and not ("status" in record or "pass" in record):
        return False
    required = _REQUIRED_FIELD.get(record.get("status"))
    return required is None or required in record
