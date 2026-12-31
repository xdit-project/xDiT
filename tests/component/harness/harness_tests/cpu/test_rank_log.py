from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import subprocess
import sys
import time

import pytest

from harness import rank_log
from harness.rank_log import (
    RankLogWriter,
    exception_texts,
    format_timestamp,
    parse_timestamp,
    problem_fields,
    record_line,
    record_time,
)
from harness.testing.import_probe import probe_imports


PHASES = ["initialization", "loading", "run", "after_run", "replay", "cleanup"]
OTHER_PHASES = [name for name in PHASES if name != "run"]


# 2026-12-31T23:58:59.000000001Z in nanoseconds since the epoch.
TIME_NS = 1_798_761_539_000_000_001


@pytest.fixture
def writer(tmp_path):
    """A writer whose log has the first record."""
    writer = RankLogWriter(str(tmp_path), "A", 0)
    writer.write_started(8)
    yield writer
    writer.close()


class Clock:
    """The clocks of the writer, which move only when a test calls `advance()`."""

    def __init__(self):
        # Above 2**53, so that a conversion to `float` before the subtraction loses the nanoseconds
        # (_facts/nanosecond-time-values.md).
        self.monotonic = 2**53 + 1
        self.system = TIME_NS

    def advance(self, seconds=0, ns=0):
        self.monotonic += round(seconds * 10**9) + ns

    def monotonic_ns(self):
        return self.monotonic

    def time_ns(self):
        return self.system


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(rank_log, "time", clock)
    return clock


def read_records(directory, name="A_rank_0.jsonl"):
    """Return the records of a log. Each line must end with a newline and be one JSON object."""
    text = (directory / name).read_bytes().decode("utf-8")
    assert text == "" or text.endswith("\n")
    return [json.loads(line) for line in text.split("\n")[:-1]]


def without_since_start(records):
    return [{key: value for key, value in record.items() if key != "since_start"} for record in records]


def later_records(directory):
    """Return the records after the first one, which `write_started()` writes, without `since_start`."""
    first, *records = read_records(directory)
    assert first["started"] is True
    return without_since_start(records)


# record_line()


def test_record_line_is_one_line_of_strict_json():
    fields = {"case": "vae/中文", "traceback": "a\nb\u2028c\udce9", "files": [["x"], []], "pass": True}

    line = record_line(fields, 1.5)

    assert line.endswith("\n")
    assert len(line.splitlines()) == 1
    assert json.loads(line) == {"since_start": 1.5, **fields}


def test_record_line_rejects_the_since_start_key():
    with pytest.raises(ValueError, match="since_start"):
        record_line({"since_start": 1.0}, 1.0)


def test_record_line_does_not_change_the_fields():
    fields = {"finished": True}

    record_line(fields, 1.0)

    assert fields == {"finished": True}


# The time functions


@pytest.mark.parametrize(
    "time_ns, text",
    [
        (0, "1970-01-01T00:00:00.000000000Z"),
        (TIME_NS, "2026-12-31T23:58:59.000000001Z"),
        (TIME_NS + 999_999_998, "2026-12-31T23:58:59.999999999Z"),
        (-1, "1969-12-31T23:59:59.999999999Z"),
    ],
)
def test_timestamp_has_all_nanoseconds_in_both_directions(time_ns, text):
    assert format_timestamp(time_ns) == text
    assert parse_timestamp(text) == time_ns


def test_timestamp_is_in_utc(monkeypatch):
    monkeypatch.setenv("TZ", "XYZ-5")  # A local time of UTC+5.
    time.tzset()
    try:
        text = format_timestamp(TIME_NS)
        time_ns = parse_timestamp(text)
    finally:
        monkeypatch.undo()
        time.tzset()

    assert (text, time_ns) == ("2026-12-31T23:58:59.000000001Z", TIME_NS)


@pytest.mark.parametrize(
    "value",
    [
        None,
        TIME_NS,
        ["2026-12-31T23:58:59.000000001Z"],
        "",
        "2026-12-31",
        "2026-12-31T23:58:59Z",
        "2026-12-31T23:58:59.Z",
        "2026-12-31T23:58:59.5Z",
        "2026-12-31T23:58:59.0000000010Z",
        # Times that are out of range in different ways (_facts/fromtimestamp-oserror.md).
        "2026-12-31T23:58:59." + "1" * 27 + "Z",
        "2026-12-31T23:58:59." + "9" * 100 + "Z",
        "2026-12-31T23:58:59.000000001",
        "2026-12-31T23:58:59.000000001ZZ",
        "2026-12-31T23:58:59.000000001+00:00",
        "2026-12-31 23:58:59.000000001Z",
        "2026-12-31t23:58:59.000000001z",
        "2026-12-31T23:58:59.000000001Z\n",
        "2026-12-31T23:58:59.00000_001Z",
        "2026-12-31T23:58:59.-00000001Z",
        "2026-1-1T0:0:0.000000001Z",
        "2026-02-30T00:00:00.000000001Z",
        "2026-12-31T23:58:5\u0665.000000001Z",
        "2026-12-31T23:58:59.00000000\u0665Z",
    ],
    ids=ascii,
)
def test_parse_timestamp_rejects_each_other_value(value):
    with pytest.raises(ValueError, match="timestamp"):
        parse_timestamp(value)


@pytest.mark.parametrize("since_start", [0.0, 1.25, -1.25])
def test_record_time_is_the_start_plus_since_start_in_utc(since_start):
    result = record_time(TIME_NS + 123_456_000, {"since_start": since_start, "finished": True})

    start = datetime(2026, 12, 31, 23, 58, 59, 123_456, tzinfo=timezone.utc)
    assert result == start + timedelta(seconds=since_start)
    assert result.utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "record",
    [{}] + [{"since_start": value} for value in [None, 1, True, "1.0", [1.0], math.nan, math.inf, 1e300, -1e11, 1e12]],
    ids=ascii,
)
def test_record_time_rejects_each_other_since_start(record):
    with pytest.raises(ValueError, match="since_start"):
        record_time(TIME_NS, record)


# Creation


def test_creation_makes_an_empty_log_with_the_name_of_the_rank(tmp_path):
    writer = RankLogWriter(str(tmp_path), "B", 12)

    assert not writer.closed
    assert [path.name for path in tmp_path.iterdir()] == ["B_rank_12.jsonl"]
    assert read_records(tmp_path, "B_rank_12.jsonl") == []
    writer.close()


def test_creation_fails_for_an_existing_file_and_keeps_its_content(tmp_path):
    path = tmp_path / "A_rank_0.jsonl"
    path.write_bytes(b"content of another writer")

    with pytest.raises(FileExistsError):
        RankLogWriter(str(tmp_path), "A", 0)

    assert path.read_bytes() == b"content of another writer"


@pytest.mark.parametrize("directory, error", [("missing", FileNotFoundError), ("nul\0", ValueError)])
def test_creation_error_of_open_goes_to_the_caller(tmp_path, directory, error):
    with pytest.raises(error):
        RankLogWriter(os.path.join(tmp_path, directory), "A", 0)


def test_close_works_as_that_of_a_file(tmp_path):
    writer = RankLogWriter(str(tmp_path), "A", 0)

    writer.close()
    assert writer.closed
    writer.close()
    assert writer.closed


# Records


def test_records_are_appended_and_visible_directly_after_each_write(tmp_path, clock):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    clock.advance(5.0)

    writer.write_started(8)
    started = {
        "started": True,
        "world_size": 8,
        "timestamp": "2026-12-31T23:58:59.000000001Z",
        "since_start": 0.0,
    }
    assert read_records(tmp_path) == [started]
    assert type(read_records(tmp_path)[0]["since_start"]) is float

    clock.advance(1.5)
    # A change of the system clock has no effect on `since_start`.
    clock.system += 10**12
    writer.write({"finished": True})
    assert read_records(tmp_path) == [started, {"finished": True, "since_start": 1.5}]

    clock.advance(1.0)
    writer.start_phase("cleanup")
    assert read_records(tmp_path)[2:] == [{"phase": "cleanup", "since_start": 2.5}]
    writer.close()


def test_times_have_the_resolution_of_nanoseconds(tmp_path, clock, writer):
    writer.start_phase("run")
    elapsed = writer.start_timer()
    clock.advance(ns=1)
    assert elapsed() == 1e-09
    with writer.excluded():
        clock.advance(ns=1)

    writer.write({"case": "vae"})

    assert read_records(tmp_path)[-1] == {"case": "vae", "since_start": 2e-09, "duration_excluded": 1e-09}
    assert elapsed() == 1e-09


@pytest.mark.parametrize("phase", PHASES)
def test_write_does_not_change_the_fields(writer, phase):
    writer.start_phase(phase)
    fields = {"case": "vae", "files": [["a"], ["b"]]}

    writer.write(fields)

    assert fields == {"case": "vae", "files": [["a"], ["b"]]}


def test_phase_field_of_write_does_not_change_the_phase(tmp_path, writer):
    writer.write({"phase": "run"})
    writer.write({"case": "vae"})

    assert later_records(tmp_path) == [{"phase": "run"}, {"case": "vae"}]


@pytest.mark.parametrize("name", OTHER_PHASES)
def test_start_phase_writes_the_name(tmp_path, writer, name):
    writer.start_phase(name)

    assert later_records(tmp_path) == [{"phase": name}]


@pytest.mark.parametrize("name", ["", "Run", "after run", None])
def test_unknown_phase_raises_and_changes_nothing(tmp_path, writer, clock, name):
    writer.start_phase("run")
    with writer.excluded():
        clock.advance(2.0)

    with pytest.raises(ValueError, match="phase"):
        writer.start_phase(name)

    writer.write({"case": "vae"})
    assert later_records(tmp_path) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "vae", "duration_excluded": 2.0},
    ]


# duration_excluded


def excluded_after(directory, writer):
    writer.write({"case": "vae"})
    return read_records(directory)[-1]["duration_excluded"]


def test_duration_excluded_is_only_in_the_records_of_phase_run(tmp_path, writer, clock):
    for name in PHASES:
        writer.start_phase(name)
        with writer.excluded():
            clock.advance(1.5)
        writer.write({"case": name})

    records = [record for record in read_records(tmp_path) if "duration_excluded" in record]
    assert without_since_start(records) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "run", "duration_excluded": 1.5},
    ]
    assert all(type(record["duration_excluded"]) is float for record in records)


def test_duration_excluded_sums_the_blocks_and_not_the_time_between_them(tmp_path, writer, clock):
    writer.start_phase("run")
    clock.advance(10.0)
    with writer.excluded():
        clock.advance(1.0)
    clock.advance(10.0)
    with writer.excluded():
        clock.advance(2.0)

    assert excluded_after(tmp_path, writer) == 3.0


def test_nested_excluded_blocks_count_once(tmp_path, writer, clock):
    writer.start_phase("run")
    with writer.excluded():
        clock.advance(1.0)
        with writer.excluded():
            clock.advance(2.0)
        clock.advance(4.0)
    assert excluded_after(tmp_path, writer) == 7.0

    with writer.excluded():
        clock.advance(8.0)
    assert excluded_after(tmp_path, writer) == 15.0


def test_excluded_block_that_raises_counts_and_passes_the_exception(tmp_path, writer, clock):
    writer.start_phase("run")
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            with writer.excluded():
                clock.advance(1.0)
                raise KeyboardInterrupt

    assert excluded_after(tmp_path, writer) == 2.0


def test_excluded_outside_phase_run_adds_nothing_to_a_later_phase_run(tmp_path, writer, clock):
    with writer.excluded():
        clock.advance(1.0)
    writer.start_phase("loading")
    with writer.excluded():
        clock.advance(1.0)
    writer.start_phase("run")

    assert excluded_after(tmp_path, writer) == 0.0


def test_excluded_checks_the_phase_when_the_block_starts(tmp_path, writer, clock):
    with writer.excluded():
        writer.start_phase("run")
        clock.advance(1.0)

    assert excluded_after(tmp_path, writer) == 0.0


def test_start_of_phase_run_sets_duration_excluded_to_zero(tmp_path, writer, clock):
    writer.start_phase("run")
    with writer.excluded():
        clock.advance(1.0)
    writer.start_phase("run")

    assert later_records(tmp_path)[-1] == {"phase": "run", "duration_excluded": 0.0}


# start_timer()


@pytest.mark.parametrize("phase", OTHER_PHASES)
def test_timer_gives_the_time_since_its_start(writer, clock, phase):
    writer.start_phase(phase)
    clock.advance(8.0)
    elapsed = writer.start_timer()
    clock.advance(1.0)
    with writer.excluded():
        clock.advance(2.0)

    assert elapsed() == 3.0
    clock.advance(4.0)
    assert elapsed() == 7.0


def test_timer_in_phase_run_does_not_count_the_excluded_blocks_after_its_start(writer, clock):
    writer.start_phase("run")
    with writer.excluded():
        clock.advance(16.0)
    outer = writer.start_timer()
    clock.advance(1.0)
    with writer.excluded():
        clock.advance(2.0)
    inner = writer.start_timer()
    clock.advance(4.0)
    with writer.excluded():
        clock.advance(8.0)

    assert (outer(), inner()) == (5.0, 4.0)


# exception_texts()


def test_exception_texts_are_the_message_and_the_traceback_with_the_notes():
    def failing_function():
        raise RuntimeError("the message")

    with pytest.raises(RuntimeError) as caught:
        failing_function()
    caught.value.add_note("the note")

    text, traceback_text = exception_texts(caught.value)

    assert text == "RuntimeError: the message"
    assert traceback_text.startswith("Traceback (most recent call last):\n")
    assert "in failing_function\n" in traceback_text
    assert traceback_text.endswith("RuntimeError: the message\nthe note\n")


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_exception_texts_of_an_exception_with_a_failing_str(error):
    class Unprintable(Exception):
        def __str__(self):
            raise error

    text, traceback_text = exception_texts(Unprintable())

    assert text == "Unprintable"
    # The format of the traceback has its own replacement for the message.
    assert "Unprintable: " in traceback_text


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("attribute", ["__cause__", "__context__", "__traceback__"])
def test_exception_texts_keep_the_stack_and_the_notes_if_the_full_format_fails(error, attribute):
    def fail(self):
        raise error

    def failing_function():
        raise unformattable

    unformattable = type("Unformattable", (Exception,), {attribute: property(fail)})("the message")
    unformattable.add_note("the note")
    try:
        failing_function()
    except Exception as e:
        text, traceback_text = exception_texts(e)

    assert text == "Unformattable: the message"
    first_line, stack = traceback_text.split("\n", 1)
    assert error.__name__ in first_line
    assert stack.startswith("Traceback (most recent call last):\n")
    assert "in failing_function\n" in stack
    assert stack.endswith("Unformattable: the message\nthe note\n")


def test_exception_texts_keep_the_stack_if_the_notes_cannot_be_read_either():
    def fail(self):
        raise RuntimeError

    unformattable = type("Unformattable", (Exception,), {"__cause__": property(fail), "__notes__": property(fail)})
    try:
        raise unformattable("the message")
    except Exception as e:
        _, traceback_text = exception_texts(e)

    assert "in test_exception_texts_keep_the_stack_if_the_notes_cannot_be_read_either\n" in traceback_text
    assert traceback_text.endswith("Unformattable: the message\n")


def test_exception_texts_keep_the_notes_before_one_that_cannot_be_read():
    class BadNote:
        def __str__(self):
            raise RuntimeError

    class Unformattable(Exception):
        __notes__ = ["the note", BadNote()]

        @property
        def __cause__(self):
            raise RuntimeError

    _, traceback_text = exception_texts(Unformattable("the message"))

    assert traceback_text.endswith("Unformattable: the message\nthe note\n")


def test_exception_texts_without_a_traceback_if_the_stack_cannot_be_formatted(monkeypatch):
    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(rank_log.traceback, "format_exception", fail)
    monkeypatch.setattr(rank_log.traceback, "format_tb", fail)

    assert exception_texts(ValueError("the message")) == ("ValueError: the message", None)


def test_problem_fields():
    assert problem_fields(("text", "traceback text")) == {"reason": "text", "traceback": "traceback text"}
    assert problem_fields(("text", None), "exception") == {"exception": "text"}


# The ends of the process. They run in a child process, because os._exit() ends the process, and a replacement that
# raises would be caught inside end_with_exception().

CHILD_PRELUDE = """
import atexit, math, pathlib, resource, sys
from harness.rank_log import RankLogWriter, end_rank, end_with_exception

# An exit through the interpreter runs this function, and os._exit() does not.
atexit.register(pathlib.Path("interpreter_exit").touch)

def break_the_file():
    # The log cannot grow, so the next flush() raises OSError. Python ignores SIGXFSZ.
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))

writer = RankLogWriter(".", "A", 0)
writer.write_started(8)
"""


def run_child(directory, code, broken=()):
    """Run `code` after the prelude in `directory` and return the completed process, which must end by `os._exit()`.

    `broken` names the streams ("stdout", "stderr") that are pipes without a reader, so that a write to them raises
    `BrokenPipeError`.
    """
    reader, broken_pipe = os.pipe()
    os.close(reader)
    try:
        completed = subprocess.run(
            [sys.executable, "-c", CHILD_PRELUDE + code],
            cwd=directory,
            stdout=broken_pipe if "stdout" in broken else subprocess.PIPE,
            stderr=broken_pipe if "stderr" in broken else subprocess.PIPE,
            text=True,
            timeout=60,
        )
    finally:
        os.close(broken_pipe)
    assert not (directory / "interpreter_exit").exists(), completed.stderr
    return completed


BROKEN_STDERR = pytest.mark.parametrize("broken", [(), ("stderr",)], ids=["stderr_works", "stderr_broken"])


@BROKEN_STDERR
@pytest.mark.parametrize(
    "fields, reason",
    [
        ("{'timestamp': 'x'}", "ValueError: .*timestamp"),
        ("{'since_start': 1.0}", "ValueError: .*since_start"),
        ("{'duration_excluded': 1.0}", "ValueError: .*duration_excluded"),
        ("{'x': math.nan}", "ValueError: .*finite"),
        ("{'x': [math.inf]}", "ValueError: .*finite"),
        ("{1: 'x'}", "TypeError: .*key"),
        ("{'x': {1: 'x'}}", "TypeError: .*key"),
        ("{'x': pathlib.Path('p')}", "TypeError: .*PosixPath"),
        ("circular", "ValueError: .*itself"),
    ],
)
def test_invalid_record_ends_the_process_without_a_record(tmp_path, fields, reason, broken):
    completed = run_child(
        tmp_path,
        f"""
circular = {{}}
circular["x"] = circular
def calling_function():
    writer.write({fields})
calling_function()
writer.write({{"finished": True}})
""",
        broken,
    )

    assert completed.returncode == 1
    assert later_records(tmp_path) == []
    if not broken:
        # The reason, and then the stack with the code that called the writer.
        assert re.search(rf"{reason}(.|\n)*in calling_function\n", completed.stderr)


@BROKEN_STDERR
@pytest.mark.parametrize("call", ["write({'case': 'vae'})", "start_phase('run')"])
def test_record_before_the_first_one_ends_the_process(tmp_path, call, broken):
    completed = run_child(
        tmp_path,
        f"""
other = RankLogWriter(".", "A", 1)
def calling_function():
    other.{call}
calling_function()
other.write_started(8)
""",
        broken,
    )

    assert completed.returncode == 1
    assert read_records(tmp_path, "A_rank_1.jsonl") == []
    if not broken:
        assert re.search(r"ValueError: .*write_started(.|\n)*in calling_function\n", completed.stderr)


@BROKEN_STDERR
def test_second_first_record_ends_the_process(tmp_path, broken):
    completed = run_child(tmp_path, "writer.write_started(8)\nwriter.write({'finished': True})", broken)

    assert completed.returncode == 1
    assert later_records(tmp_path) == []
    if not broken:
        assert re.search("ValueError: .*started", completed.stderr)


@BROKEN_STDERR
@pytest.mark.parametrize(
    "break_log, reason",
    [("writer.close()", "ValueError: .*closed file"), ("break_the_file()", "OSError: .*File too large")],
    ids=["write_raises", "flush_raises"],
)
@pytest.mark.parametrize("call", ["writer.write({'case': 'vae'})", "writer.start_phase('run')"])
def test_failed_write_of_the_file_ends_the_process(tmp_path, call, break_log, reason, broken):
    completed = run_child(
        tmp_path,
        f"""
sys.stdout.write("text without newline")
{break_log}
{call}
""",
        broken,
    )

    assert completed.returncode == 1
    assert completed.stdout == "text without newline"
    assert later_records(tmp_path) == []
    if not broken:
        assert re.search(reason, completed.stderr)


@pytest.mark.parametrize("code", [0, 1, 7])
def test_end_rank_flushes_the_streams_and_exits_with_the_code(tmp_path, code):
    completed = run_child(
        tmp_path,
        f"""
sys.stdout.write("text without newline")
sys.stderr.write("error without newline")
end_rank({code}, writer)
""",
    )

    assert completed.returncode == code
    assert completed.stdout == "text without newline"
    assert completed.stderr == "error without newline"


def test_end_rank_closes_an_open_writer(tmp_path):
    completed = run_child(
        tmp_path,
        """
class ReportingWriter(RankLogWriter):
    def close(self):
        super().close()
        print("closed", self.closed)

end_rank(0, ReportingWriter(".", "A", 1))
""",
    )

    assert (completed.returncode, completed.stdout) == (0, "closed True\n")


@pytest.mark.parametrize("setup", ["writer = None", "writer.close()"])
def test_end_rank_without_an_open_writer(tmp_path, setup):
    completed = run_child(tmp_path, f"{setup}\nend_rank(5, writer)")

    assert (completed.returncode, completed.stderr) == (5, "")


@pytest.mark.parametrize("error", ["OSError", "KeyboardInterrupt"])
def test_end_rank_ignores_an_error_of_the_close(tmp_path, error):
    completed = run_child(
        tmp_path,
        f"""
class FailingWriter(RankLogWriter):
    def close(self):
        raise {error}

sys.stdout.write("text")
end_rank(0, FailingWriter(".", "A", 1))
""",
    )

    assert (completed.returncode, completed.stdout) == (0, "text")


@pytest.mark.parametrize("broken", [("stdout",), ("stderr",), ("stdout", "stderr")])
def test_end_rank_ignores_an_error_of_a_flush(tmp_path, broken):
    completed = run_child(
        tmp_path,
        """
sys.stdout.write("text")
sys.stderr.write("error")
end_rank(0, writer)
""",
        broken,
    )

    assert completed.returncode == 0
    if "stdout" not in broken:
        assert completed.stdout == "text"
    if "stderr" not in broken:
        assert completed.stderr == "error"


def test_end_with_exception_reports_the_exception_and_its_note(tmp_path):
    completed = run_child(
        tmp_path,
        """
def failing_function():
    raise RuntimeError("the message")
try:
    failing_function()
except RuntimeError as e:
    e.add_note("the note")
    end_with_exception(e, writer)
""",
    )

    assert completed.returncode == 1
    [record] = later_records(tmp_path)
    assert record.keys() == {"exception", "traceback"}
    assert record["exception"] == "RuntimeError: the message"
    assert record["traceback"].startswith("Traceback (most recent call last):\n")
    assert "in failing_function\n" in record["traceback"]
    assert record["traceback"].endswith("RuntimeError: the message\nthe note\n")
    assert completed.stderr == record["traceback"]


def test_end_with_exception_in_phase_run_has_duration_excluded(tmp_path):
    run_child(tmp_path, "writer.start_phase('run')\nend_with_exception(ValueError('x'), writer)")

    record = read_records(tmp_path)[-1]
    assert record["exception"] == "ValueError: x"
    assert record["duration_excluded"] == 0.0


@pytest.mark.parametrize("exception", ["SystemExit(0)", "KeyboardInterrupt()"])
def test_end_with_exception_gives_exit_code_1_for_each_base_exception(tmp_path, exception):
    completed = run_child(tmp_path, f"end_with_exception({exception}, writer)")

    assert completed.returncode == 1
    [record] = later_records(tmp_path)
    assert record["exception"].startswith(exception.split("(")[0] + ": ")


@pytest.mark.parametrize("error", ["RuntimeError", "KeyboardInterrupt"])
def test_exception_with_a_failing_str_is_named_by_its_type(tmp_path, error):
    completed = run_child(
        tmp_path,
        f"""
class Unprintable(Exception):
    def __str__(self):
        raise {error}
end_with_exception(Unprintable(), writer)
""",
    )

    assert completed.returncode == 1
    [record] = later_records(tmp_path)
    assert record["exception"] == "Unprintable"


@pytest.mark.parametrize("error", ["RuntimeError", "KeyboardInterrupt"])
def test_failing_format_of_the_traceback_gives_a_record_with_the_stack(tmp_path, error):
    completed = run_child(
        tmp_path,
        f"""
class Unformattable(Exception):
    @property
    def __cause__(self):
        raise {error}
def failing_function():
    raise Unformattable("the message")
try:
    failing_function()
except Exception as e:
    end_with_exception(e, writer)
""",
    )

    assert completed.returncode == 1
    [record] = later_records(tmp_path)
    assert record.keys() == {"exception", "traceback"}
    assert record["exception"] == "Unformattable: the message"
    assert "in failing_function\n" in record["traceback"]
    assert completed.stderr == record["traceback"]


def test_exception_without_any_traceback_has_its_message_in_the_record_and_on_stderr(tmp_path):
    completed = run_child(
        tmp_path,
        """
import traceback
def fail(*args, **kwargs):
    raise MemoryError
traceback.format_exception = traceback.format_tb = fail
end_with_exception(ValueError("the message"), writer)
""",
    )

    assert completed.returncode == 1
    assert later_records(tmp_path) == [{"exception": "ValueError: the message"}]
    assert completed.stderr == "ValueError: the message\n"


def test_end_with_exception_writes_the_record_with_a_broken_stderr(tmp_path):
    completed = run_child(tmp_path, "end_with_exception(ValueError('x'), writer)", ["stderr"])

    assert completed.returncode == 1
    [record] = later_records(tmp_path)
    assert record["exception"] == "ValueError: x"


@pytest.mark.parametrize("setup", ["writer = None", "writer.close()"])
def test_end_with_exception_without_an_open_writer(tmp_path, setup):
    completed = run_child(tmp_path, f"{setup}\nend_with_exception(ValueError('the message'), writer)")

    assert completed.returncode == 1
    assert completed.stderr == "ValueError: the message\n"
    assert later_records(tmp_path) == []


@BROKEN_STDERR
def test_end_with_exception_with_a_failing_write_keeps_the_traceback_on_stderr(tmp_path, broken):
    completed = run_child(tmp_path, "break_the_file()\nend_with_exception(ValueError('the message'), writer)", broken)

    assert completed.returncode == 1
    if not broken:
        assert completed.stderr.startswith("ValueError: the message\n")
        assert "File too large" in completed.stderr


# Imports


def test_import_loads_no_torch_no_xfuser_and_no_pytest():
    probe = probe_imports("harness.rank_log")

    assert probe.loaded("torch", "xfuser", "pytest") == []
