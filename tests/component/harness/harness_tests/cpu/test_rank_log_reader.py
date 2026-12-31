from datetime import datetime, timezone
import json
import math
import re

import pytest

from harness.rank_log import RankLogWriter, record_time
from harness.rank_log_reader import append_records, read_records
from harness.testing.import_probe import probe_imports


T = "2026-12-31T10:00:00Z"
STARTED = {"timestamp": T, "started": True, "world_size": 2}
DUMPED = {"timestamp": T, "status": "DUMPED", "case": "pipe.é", "call": "pipe.é@1", "files": [["i"], ["o"]]}
FINISHED = {"timestamp": T, "finished": True}

# Lines that are neither records nor parts of a record that a process left incomplete, but valid JSON.
JSON_BUT_NO_RECORD = [
    b"null",
    b"5",
    b"[]",
    b'"text"',
    b"{}",
    b'{"timestamp": null}',
    b'{"timestamp": "2026-1-1T0:0:0Z"}',
    b'{"finished": true}',
]
DUPLICATE_KEY = b'{"timestamp": "%b", "x": 1, "x": 1}' % T.encode()
NOT_UTF_8 = b'{"timestamp": "%b", "x": "\xff"}' % T.encode()
# Texts that the strict decoder does not accept.
INVALID_JSON = [
    DUPLICATE_KEY,
    NOT_UTF_8,
    b'{"timestamp": "%b", "x": NaN}' % T.encode(),
    b'{"timestamp": "%b", "x": 1e999}' % T.encode(),
    b'{"timestamp": "%b", "x": ' % T.encode(),
]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "A_rank_0.jsonl"


def text_of(*records):
    return b"".join(json.dumps(record).encode() + b"\n" for record in records)


def without_timestamp(records):
    return [{key: value for key, value in record.items() if key != "timestamp"} for record in records]


# read_records()


def test_read_gives_the_records_in_file_order(path):
    path.write_bytes(text_of(STARTED, DUMPED, FINISHED))

    assert read_records(path) == read_records(str(path)) == [STARTED, DUMPED, FINISHED]


def test_read_of_the_log_of_the_rank_writer(tmp_path, path):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    writer.start_phase("run")
    writer.write({"case": "vae/中文\u2028", "status": "NOT_REACHED"})
    writer.close()

    assert without_timestamp(read_records(path)) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "vae/中文\u2028", "status": "NOT_REACHED", "duration_excluded": 0.0},
    ]


def test_lines_end_only_at_the_newline_byte(path):
    record = {"timestamp": T, "case": "a\u2028b\x85c"}
    path.write_bytes(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n" + text_of(FINISHED))

    assert read_records(path) == [record, FINISHED]


def test_empty_file_has_no_records(path):
    path.touch()

    assert read_records(path) == []


def test_last_line_without_newline_that_is_complete_is_a_record(path):
    path.write_bytes(text_of(STARTED, DUMPED)[:-1])

    assert read_records(path) == [STARTED, DUMPED]


@pytest.mark.parametrize("last_line", [text_of(DUMPED)[:-2], b"{", *INVALID_JSON])
def test_last_line_without_newline_that_is_no_json_is_skipped(path, last_line):
    path.write_bytes(text_of(STARTED) + last_line)

    assert read_records(path) == [STARTED]


@pytest.mark.parametrize("end", [b"", b"\n"], ids=["without_newline", "with_newline"])
@pytest.mark.parametrize("line", JSON_BUT_NO_RECORD)
def test_json_that_is_no_record_raises(path, line, end):
    path.write_bytes(text_of(STARTED) + line + end)

    with pytest.raises(ValueError, match=re.escape(f"{path}, line 2:")):
        read_records(path)


@pytest.mark.parametrize("line", [*INVALID_JSON, b"", b"[truncated] "])
@pytest.mark.parametrize("next_lines", [b"", text_of(FINISHED)], ids=["last", "in_the_middle"])
def test_complete_line_that_is_no_strict_json_raises(path, line, next_lines):
    path.write_bytes(text_of(STARTED) + line + b"\n" + next_lines)

    with pytest.raises(ValueError, match=re.escape(f"{path}, line 2:")):
        read_records(path)


def test_lines_with_the_truncated_mark_are_skipped(path):
    path.write_bytes(
        text_of(STARTED) + b'{"timest[truncated]\n' + text_of(DUMPED) + b"\xff[truncated]\n" + text_of(FINISHED)
    )

    assert read_records(path) == [STARTED, DUMPED, FINISHED]


def test_file_that_does_not_exist_raises(path):
    with pytest.raises(FileNotFoundError):
        read_records(path)


def test_io_error_raises(tmp_path):
    with pytest.raises(IsADirectoryError):
        read_records(tmp_path)


def test_reads_while_the_rank_writes(path):
    with pytest.raises(FileNotFoundError):
        read_records(path)

    line = text_of(DUMPED)
    with open(path, "xb", buffering=0) as file:
        assert read_records(path) == []
        file.write(text_of(STARTED))
        assert read_records(path) == [STARTED]
        file.write(line[:20])
        assert read_records(path) == [STARTED]
        file.write(line[20:-1])
        assert read_records(path) == [STARTED, DUMPED]
        file.write(line[-1:])
        assert read_records(path) == [STARTED, DUMPED]
        file.write(text_of(FINISHED))
        assert read_records(path) == [STARTED, DUMPED, FINISHED]


# append_records()

NEW = [{"status": "CRASHED", "reason": "exit code 1"}, {"case": "pipe.é", "pass": True}]


@pytest.mark.parametrize(
    "old, ending",
    [
        (text_of(STARTED, DUMPED), b""),
        (text_of(STARTED, DUMPED)[:-1], b"\n"),
        (text_of(STARTED, DUMPED)[:-2], b"[truncated]\n"),
        (text_of(STARTED) + NOT_UTF_8, b"[truncated]\n"),
        (text_of(STARTED) + DUPLICATE_KEY, b"[truncated]\n"),
        (b"", b""),
    ],
    ids=["complete", "newline_missing", "incomplete", "not_utf_8", "duplicate_key", "empty"],
)
def test_append_ends_the_last_line_and_keeps_the_old_content(path, old, ending):
    path.write_bytes(old)
    old_records = read_records(path)

    append_records(path, NEW)
    first = path.read_bytes()
    append_records(path, NEW[:1])
    second = path.read_bytes()

    assert first.startswith(old + ending + b'{"')
    assert first.count(b"\n") == (old + ending).count(b"\n") + 2
    assert second.startswith(first + b'{"')
    records = read_records(path)
    assert records[: len(old_records)] == old_records
    assert without_timestamp(records[len(old_records) :]) == NEW + NEW[:1]


def test_append_does_not_hide_a_last_line_that_is_json_but_no_record(path):
    path.write_bytes(text_of(STARTED) + b"null")

    append_records(path, NEW)

    with pytest.raises(ValueError, match="line 2:"):
        read_records(path)


def test_append_gives_each_reader_the_same_records_for_each_cut_of_the_log(path):
    # The second record has a mark of an earlier append after it, so that some cuts are inside or after the mark.
    log = text_of(STARTED, DUMPED) + b'{"timest[truncated]\n' + text_of(FINISHED)
    for length in range(len(log) + 1):
        path.write_bytes(log[:length])
        before = read_records(path)

        append_records(path, NEW)

        records = read_records(path)
        assert records[: len(before)] == before, length
        assert without_timestamp(records[len(before) :]) == NEW, length


def test_append_without_records_only_ends_the_last_line(path):
    path.write_bytes(text_of(STARTED) + b"{")

    append_records(path, [])

    assert path.read_bytes() == text_of(STARTED) + b"{[truncated]\n"


def test_append_creates_a_file_that_does_not_exist(path):
    append_records(path, [{"started": False, "world_size": 2}])

    assert without_timestamp(read_records(path)) == [{"started": False, "world_size": 2}]


def test_form_of_an_appended_record(path):
    before = datetime.now(timezone.utc).replace(microsecond=0)
    append_records(str(path), [{"case": "pipe.é", "pass": True}])
    after = datetime.now(timezone.utc)

    line = path.read_bytes()
    assert line.isascii() and line.endswith(b"\n")
    record = json.loads(line)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["timestamp"])
    assert before <= record_time(record) <= after
    assert record == {"timestamp": record["timestamp"], "case": "pipe.é", "pass": True}
    assert record["pass"] is True


def test_append_after_a_record_of_phase_run_has_no_duration_excluded(tmp_path, path):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    writer.start_phase("run")
    writer.close()

    append_records(path, NEW)

    assert ["duration_excluded" in record for record in read_records(path)] == [True, False, False]


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"x": math.nan}, ValueError),
        ({"x": [math.inf]}, ValueError),
        ({"x": object()}, TypeError),
        ({"timestamp": T}, ValueError),
        ({"duration_excluded": 1.0}, ValueError),
    ],
)
@pytest.mark.parametrize("old", [None, text_of(STARTED) + b"{"], ids=["no_file", "incomplete_line"])
def test_rejected_record_leaves_the_file_unchanged(path, bad, error, old):
    if old is not None:
        path.write_bytes(old)

    with pytest.raises(error):
        append_records(path, [NEW[0], bad])

    assert (path.read_bytes() if path.exists() else None) == old


def test_append_does_not_change_the_given_records(path):
    record = {"finished": True}

    append_records(path, [record])

    assert record == {"finished": True}


def test_io_error_of_the_append_raises(tmp_path):
    with pytest.raises(IsADirectoryError):
        append_records(tmp_path, NEW)


# Imports


def test_import_loads_no_torch_no_xfuser_and_no_pytest():
    probe = probe_imports("harness.rank_log_reader")

    assert probe.loaded("torch", "xfuser", "pytest") == []
