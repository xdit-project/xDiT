"""The read of a rank log, and the append to it after its rank ended (files_new_4.md: 4).

This is the only code that decodes a line of a rank log. The launcher, the pytest part and `InstanceB` use it. The rank
imports it before `process_setup()`, so it imports no torch and no xfuser. It also imports no pytest
(instance_a_2_3.md: 2.3).
"""

from collections.abc import Sequence
import os
import time

from harness.json_codec import decode_json
from harness.rank_log import format_timestamp, parse_timestamp, record_line, record_time


# It ends a line that a process left incomplete. A record ends with "}", so no record ends with the mark.
_TRUNCATED_MARK = b"[truncated]"


def read_records(path: str | os.PathLike[str]) -> list[dict[str, object]]:
    """Return the records of the rank log `path` in file order, without its truncated lines (files_new_4.md: 4.1-4.2).

    The rank can write to the file during the read. Only the fields that give the times are checked, `since_start` of
    each record and `started` and `timestamp` of the first one: the caller checks each other field that it uses.

    Raises `OSError` for an I/O error, also `FileNotFoundError` for a file that does not exist, and `ValueError` with
    the path and the line number for a line that is neither a record nor a truncated line.
    """
    with open(path, "rb") as file:
        *lines, last_line = file.read().split(b"\n")
    # Only the "\n" of a complete last line is missing, so this line gets the same checks as the others.
    if _is_complete(last_line):
        lines.append(last_line)

    records = []
    start_ns = None
    for number, line in enumerate(lines, start=1):
        if line.endswith(_TRUNCATED_MARK):
            continue
        try:
            record = _decode_line(line)
            if not isinstance(record, dict):
                raise ValueError(f"the line is not a JSON object, but a {type(record).__name__}")
            if start_ns is None:
                if "started" not in record:
                    raise ValueError("the first record does not have the key 'started'")
                start_ns = parse_timestamp(record.get("timestamp"))
            record_time(start_ns, record)
        except ValueError as e:
            raise ValueError(f"{os.fspath(path)}, line {number}: not a record of a rank log: {e}") from e
        records.append(record)
    return records


def append_records(path: str | os.PathLike[str], records: Sequence[dict[str, object]]) -> None:
    """Append `records` to the rank log `path` with the current system time. Create the file if it does not exist.

    If the last line of the file has no newline, the function first ends it, so that `read_records()` gives the same
    records for the old content as before (files_new_4.md: 4.2). It never changes or deletes existing content.

    Precondition: no process of the instance writes to the file (files_new_4.md: 4.4.5).

    Raises `ValueError` for a record with a key of the time fields or `duration_excluded`, and if the first record of
    the log would not have the key `started`. Raises the exceptions of `record_line()`, and those of `read_records()`
    for a file that exists. The file is then unchanged. An `OSError` of the file goes to the caller.
    """
    new_lines = _new_lines(path, records)

    # The mode "a" writes at the end of the file, wherever the read stops.
    with open(path, "a+b") as file:
        file.seek(0)
        last_line = file.read().rpartition(b"\n")[2]
        if not last_line:
            ending = b""
        elif _is_complete(last_line):
            ending = b"\n"
        else:
            ending = _TRUNCATED_MARK + b"\n"
        file.write(ending + "".join(new_lines).encode("utf-8"))


def _new_lines(path: str | os.PathLike[str], records: Sequence[dict[str, object]]) -> list[str]:
    """Return the lines of `records` with their time fields, for an append to `path` now (files_new_4.md: 4.4.1)."""
    try:
        old_records = read_records(path)
    except FileNotFoundError:
        old_records = []
    now_ns = time.time_ns()
    if old_records:
        start_ns = parse_timestamp(old_records[0]["timestamp"])
    elif records and "started" not in records[0]:
        raise ValueError(f"{os.fspath(path)} has no records, so the first new record must have the key 'started'")
    else:
        start_ns = now_ns

    lines = []
    for record in records:
        # record_line() accepts these keys, because the writer of the rank needs them. It rejects `since_start`.
        for key in ("timestamp", "duration_excluded"):
            if key in record:
                raise ValueError(f"the key {key!r} is reserved: a caller cannot give it")
        if "started" in record:
            lines.append(record_line({**record, "timestamp": format_timestamp(now_ns)}, 0.0))
        else:
            lines.append(record_line(record, (now_ns - start_ns) / 1e9))
    return lines


def _is_complete(last_line: bytes) -> bool:
    """Return whether only the newline of `last_line`, a last line without a newline, is missing.

    The test is exact for a record: no incomplete part of a JSON object is valid JSON.
    """
    try:
        _decode_line(last_line)
    except ValueError:
        return False
    return True


def _decode_line(line: bytes) -> object:
    # UnicodeDecodeError is a ValueError, so a line that is not UTF-8 is handled as invalid JSON.
    return decode_json(line.decode("utf-8"))
