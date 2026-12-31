"""The read of a rank log, and the append to it after its rank ended (files_new_4.md: 4).

This is the only code that decodes a line of a rank log. The launcher, the pytest part and `InstanceB` use it. The rank
imports it before `process_setup()`, so it imports no torch and no xfuser. It also imports no pytest
(instance_a_2_3.md: 2.3).
"""

from collections.abc import Sequence
import os

from harness.json_codec import decode_json
from harness.rank_log import record_line, record_time


# It ends a line that a process left incomplete. A record ends with "}", so no record ends with the mark.
_TRUNCATED_MARK = b"[truncated]"


def read_records(path: str | os.PathLike[str]) -> list[dict[str, object]]:
    """Return the records of the rank log `path` in file order, without its truncated lines (files_new_4.md: 4.1-4.2).

    The rank can write to the file during the read. Only the `timestamp` of a record is checked: the caller checks each
    other field that it uses.

    Raises `OSError` for an I/O error, also `FileNotFoundError` for a file that does not exist, and `ValueError` with
    the path and the line number for a line that is neither a record nor a truncated line.
    """
    with open(path, "rb") as file:
        *lines, last_line = file.read().split(b"\n")
    # Only the "\n" of a complete last line is missing, so this line gets the same checks as the others.
    if _is_complete(last_line):
        lines.append(last_line)

    records = []
    for number, line in enumerate(lines, start=1):
        if line.endswith(_TRUNCATED_MARK):
            continue
        try:
            record = _decode_line(line)
            if not isinstance(record, dict):
                raise ValueError(f"the line is not a JSON object, but a {type(record).__name__}")
            record_time(record)
        except ValueError as e:
            raise ValueError(f"{os.fspath(path)}, line {number}: not a record of a rank log: {e}") from e
        records.append(record)
    return records


def append_records(path: str | os.PathLike[str], records: Sequence[dict[str, object]]) -> None:
    """Append `records` to the rank log `path`, each with the current time, and create the file if it does not exist.

    If the last line of the file has no newline, the function first ends it, so that `read_records()` gives the same
    records for the old content as before (files_new_4.md: 4.2). It never changes or deletes existing content.

    Precondition: no process of the instance writes to the file (files_new_4.md: 4.4.5).

    Raises `ValueError` for a record with the key `duration_excluded`, and the exceptions of `record_line()`. The file
    is then unchanged. An `OSError` of the file goes to the caller.
    """
    new_lines = []
    for record in records:
        # record_line() accepts the key, because the writer of the rank needs it.
        if "duration_excluded" in record:
            raise ValueError("the key 'duration_excluded' is reserved: only a rank writes it")
        new_lines.append(record_line(record))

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
