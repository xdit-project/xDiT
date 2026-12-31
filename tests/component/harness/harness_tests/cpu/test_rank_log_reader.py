import json
import math
import re
import types

import pytest

from harness import rank_log_reader
from harness.rank_log import RankLogWriter, format_timestamp, parse_timestamp
from harness.rank_log_reader import append_records, read_records
from harness.testing.import_probe import probe_imports


T = "2026-12-31T10:00:00.000000001Z"
T_NS = parse_timestamp(T)
STARTED = {"since_start": 0.0, "started": True, "world_size": 2, "timestamp": T}
DUMPED = {"since_start": 1.5, "status": "DUMPED", "case": "pipe.é", "call": "pipe.é@1", "files": [["i"], ["o"]]}
FINISHED = {"since_start": 2.5, "finished": True}

# Lines that are neither records nor parts of a record that a process left incomplete, but valid JSON.
JSON_BUT_NO_RECORD = [
    b"null",
    b"5",
    b"[]",
    b'"text"',
    b"{}",
    b'{"since_start": null}',
    b'{"since_start": 1}',
    b'{"since_start": "1.0"}',
    b'{"since_start": 1e300}',
    b'{"finished": true}',
]
# Lines that are records, but not the first one of a rank log.
NOT_FIRST = [
    b'{"since_start": 0.0, "finished": true}',
    b'{"since_start": 0.0, "timestamp": "%b"}' % T.encode(),
    b'{"since_start": 0.0, "started": true}',
    b'{"since_start": 0.0, "started": true, "timestamp": null}',
    b'{"since_start": 0.0, "started": true, "timestamp": "2026-12-31T10:00:00Z"}',
]
DUPLICATE_KEY = b'{"since_start": 1.0, "x": 1, "x": 1}'
NOT_UTF_8 = b'{"since_start": 1.0, "x": "\xff"}'
# Texts that the strict decoder does not accept.
INVALID_JSON = [
    DUPLICATE_KEY,
    NOT_UTF_8,
    b'{"since_start": 1.0, "x": NaN}',
    b'{"since_start": 1.0, "x": 1e999}',
    b'{"since_start": 1.0, "x": ',
]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "A_rank_0.jsonl"


def text_of(*records):
    return b"".join(json.dumps(record).encode() + b"\n" for record in records)


def without_since_start(records):
    return [{key: value for key, value in record.items() if key != "since_start"} for record in records]


# read_records()


def test_read_gives_the_records_in_file_order(path):
    path.write_bytes(text_of(STARTED, DUMPED, FINISHED))

    assert read_records(path) == read_records(str(path)) == [STARTED, DUMPED, FINISHED]


def test_read_of_the_log_of_the_rank_writer(tmp_path, path):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    writer.write_started(2)
    writer.start_phase("run")
    writer.write({"case": "vae/中文\u2028", "status": "NOT_REACHED"})
    writer.close()

    first, *records = read_records(path)
    assert (first["started"], first["world_size"]) == (True, 2)
    assert without_since_start(records) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "vae/中文\u2028", "status": "NOT_REACHED", "duration_excluded": 0.0},
    ]


def test_lines_end_only_at_the_newline_byte(path):
    record = {"since_start": 1.0, "case": "a\u2028b\x85c"}
    path.write_bytes(
        text_of(STARTED) + json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n" + text_of(FINISHED)
    )

    assert read_records(path) == [STARTED, record, FINISHED]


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


@pytest.mark.parametrize("end", [b"", b"\n"], ids=["without_newline", "with_newline"])
@pytest.mark.parametrize("line", NOT_FIRST)
def test_wrong_first_record_raises(path, line, end):
    # A truncated line is not the first record.
    path.write_bytes(b"{[truncated]\n" + line + end)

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
NOT_STARTED = {"started": False, "world_size": 2}


@pytest.fixture
def now(monkeypatch):
    """The system time of an append: 2.500000001 seconds after `T`.

    A conversion of the two times to `float` before the subtraction loses the last digit.
    """
    now_ns = T_NS + 2_500_000_001
    monkeypatch.setattr(rank_log_reader, "time", types.SimpleNamespace(time_ns=lambda: now_ns))
    return format_timestamp(now_ns)


@pytest.mark.parametrize(
    "old, ending",
    [
        (text_of(STARTED, DUMPED), b""),
        (text_of(STARTED, DUMPED)[:-1], b"\n"),
        (text_of(STARTED, DUMPED)[:-2], b"[truncated]\n"),
        (text_of(STARTED) + NOT_UTF_8, b"[truncated]\n"),
        (text_of(STARTED) + DUPLICATE_KEY, b"[truncated]\n"),
    ],
    ids=["complete", "newline_missing", "incomplete", "not_utf_8", "duplicate_key"],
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
    assert without_since_start(records[len(old_records) :]) == NEW + NEW[:1]


@pytest.mark.parametrize("old", [text_of(STARTED) + b"null", text_of(STARTED) + b"{}\n" + text_of(FINISHED)])
def test_append_to_a_damaged_log_raises_and_leaves_the_file_unchanged(path, old):
    path.write_bytes(old)

    with pytest.raises(ValueError, match="line 2:"):
        append_records(path, NEW)

    assert path.read_bytes() == old


def test_append_gives_each_reader_the_same_records_for_each_cut_of_the_log(path):
    # The second record has a mark of an earlier append after it, so that some cuts are inside or after the mark.
    log = text_of(STARTED, DUMPED) + b'{"timest[truncated]\n' + text_of(FINISHED)
    for length in range(len(log) + 1):
        path.write_bytes(log[:length])
        before = read_records(path)
        # Without the record of the rank, the launcher writes the first one.
        new = NEW if before else [NOT_STARTED, *NEW]

        append_records(path, new)

        records = read_records(path)
        assert records[: len(before)] == before, length
        added = [
            {key: value for key, value in record.items() if key != "timestamp"} for record in records[len(before) :]
        ]
        assert without_since_start(added) == new, length


@pytest.mark.parametrize("old", [None, b"", text_of(STARTED)[:-2]], ids=["no_file", "empty", "incomplete_line"])
def test_append_to_a_log_without_records_needs_a_started_record(path, old):
    if old is not None:
        path.write_bytes(old)

    with pytest.raises(ValueError, match="started"):
        append_records(path, [NEW[0], NOT_STARTED])

    assert (path.read_bytes() if path.exists() else None) == old


def test_append_without_records_only_ends_the_last_line(path):
    path.write_bytes(text_of(STARTED) + b"{")

    append_records(path, [])

    assert path.read_bytes() == text_of(STARTED) + b"{[truncated]\n"


def test_append_creates_a_file_that_does_not_exist(path, now):
    append_records(path, [NOT_STARTED, NEW[0]])

    assert read_records(path) == [
        {**NOT_STARTED, "timestamp": now, "since_start": 0.0},
        {**NEW[0], "since_start": 0.0},
    ]


@pytest.mark.parametrize("started", [True, False])
def test_appended_records_have_the_time_since_the_first_record(path, now, started):
    first = {**STARTED, "started": started}
    path.write_bytes(text_of(first))

    append_records(path, [*NEW, NOT_STARTED])

    assert read_records(path) == [
        first,
        *({**record, "since_start": 2.500000001} for record in NEW),
        {**NOT_STARTED, "timestamp": now, "since_start": 0.0},
    ]


def test_form_of_an_appended_record(path, now):
    path.write_bytes(text_of(STARTED))

    append_records(str(path), [{"case": "pipe.é", "pass": True}])

    line = path.read_bytes().removeprefix(text_of(STARTED))
    assert line.isascii() and line.endswith(b"\n")
    record = json.loads(line)
    assert record == {"since_start": 2.500000001, "case": "pipe.é", "pass": True}
    assert record["pass"] is True


def test_append_after_a_record_of_phase_run_has_no_duration_excluded(tmp_path, path):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    writer.write_started(2)
    writer.start_phase("run")
    writer.close()

    append_records(path, NEW)

    assert ["duration_excluded" in record for record in read_records(path)] == [False, True, False, False]


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"x": math.nan}, ValueError),
        ({"x": [math.inf]}, ValueError),
        ({"x": object()}, TypeError),
        ({"timestamp": T}, ValueError),
        ({"started": False, "timestamp": T}, ValueError),
        ({"since_start": 1.0}, ValueError),
        ({"duration_excluded": 1.0}, ValueError),
    ],
)
@pytest.mark.parametrize("old", [None, text_of(STARTED) + b"{"], ids=["no_file", "incomplete_line"])
def test_rejected_record_leaves_the_file_unchanged(path, bad, error, old):
    if old is not None:
        path.write_bytes(old)

    with pytest.raises(error):
        append_records(path, [NOT_STARTED, bad])

    assert (path.read_bytes() if path.exists() else None) == old


def test_append_does_not_change_the_given_records(path):
    records = [{"started": False, "world_size": 2}, {"finished": True}]

    append_records(path, records)

    assert records == [{"started": False, "world_size": 2}, {"finished": True}]


def test_io_error_of_the_append_raises(tmp_path):
    with pytest.raises(IsADirectoryError):
        append_records(tmp_path, NEW)


# Imports


def test_import_loads_no_torch_no_xfuser_and_no_pytest():
    probe = probe_imports("harness.rank_log_reader")

    assert probe.loaded("torch", "xfuser", "pytest") == []
