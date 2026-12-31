from datetime import datetime, timedelta, timezone
import json
import os
import re
import subprocess
import sys
import time
import types

import pytest

from harness import rank_log
from harness.rank_log import RankLogWriter, exception_texts, problem_fields, record_line, record_time
from harness.testing.import_probe import probe_imports


PHASES = ["initialization", "loading", "run", "after_run", "replay", "cleanup"]
OTHER_PHASES = [name for name in PHASES if name != "run"]


@pytest.fixture
def writer(tmp_path):
    writer = RankLogWriter(str(tmp_path), "A", 0)
    yield writer
    writer.close()


@pytest.fixture
def clock(monkeypatch):
    """The monotonic clock of the writer, which moves only when a test changes `now`."""
    clock = types.SimpleNamespace(now=100.0)
    monkeypatch.setattr(rank_log, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def read_records(directory, name="A_rank_0.jsonl"):
    """Return the records of a log. Each line must end with a newline and be one JSON object."""
    text = (directory / name).read_bytes().decode("utf-8")
    assert text == "" or text.endswith("\n")
    return [json.loads(line) for line in text.split("\n")[:-1]]


def without_timestamp(records):
    return [{key: value for key, value in record.items() if key != "timestamp"} for record in records]


# record_line()


def test_record_line_is_one_line_of_strict_json():
    line = record_line({"case": "vae/中文", "traceback": "a\nb\u2028c\udce9", "files": [["x"], []], "pass": True})

    assert line.endswith("\n")
    assert len(line.splitlines()) == 1
    record = json.loads(line)
    del record["timestamp"]
    assert record == {"case": "vae/中文", "traceback": "a\nb\u2028c\udce9", "files": [["x"], []], "pass": True}


def test_timestamp_is_the_current_time_in_utc(monkeypatch):
    monkeypatch.setenv("TZ", "XYZ-5")  # A local time of UTC+5.
    time.tzset()
    try:
        before = datetime.now(timezone.utc)
        text = json.loads(record_line({}))["timestamp"]
        after = datetime.now(timezone.utc)
    finally:
        monkeypatch.undo()
        time.tzset()

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", text)
    timestamp = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    # The format has a resolution of one second.
    assert before - timedelta(seconds=1) < timestamp <= after


def test_record_line_rejects_the_timestamp_key():
    with pytest.raises(ValueError, match="timestamp"):
        record_line({"timestamp": "2026-01-01T00:00:00Z"})


def test_record_line_does_not_change_the_fields():
    fields = {"finished": True}

    record_line(fields)

    assert fields == {"finished": True}


# record_time()


def test_record_time_is_in_utc():
    record = {"timestamp": "2026-12-31T23:58:59Z", "finished": True}

    assert record_time(record) == datetime(2026, 12, 31, 23, 58, 59, tzinfo=timezone.utc)
    assert record_time(record).utcoffset() == timedelta(0)


def test_record_time_reads_the_timestamp_of_record_line():
    before = datetime.now(timezone.utc).replace(microsecond=0)

    assert before <= record_time(json.loads(record_line({}))) <= datetime.now(timezone.utc)


@pytest.mark.parametrize(
    "record",
    [{}]
    + [
        {"timestamp": value}
        for value in [
            None,
            1767225599,
            ["2026-12-31T23:58:59Z"],
            "",
            "2026-12-31",
            "2026-12-31T23:58:59",
            "2026-12-31T23:58:59+00:00",
            "2026-12-31T23:58:59.5Z",
            "2026-12-31 23:58:59Z",
            "2026-12-31t23:58:59z",
            "2026-12-31T23:58:59Z\n",
            "2026-1-1T0:0:0Z",
            "2026-02-30T00:00:00Z",
            "2026-12-31T23:58:5\u0665Z",
        ]
    ],
    ids=ascii,
)
def test_record_time_rejects_each_other_format(record):
    with pytest.raises(ValueError, match="timestamp"):
        record_time(record)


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


def test_records_are_appended_and_visible_directly_after_each_write(tmp_path, writer):
    writer.write({"started": True, "world_size": 8})
    assert without_timestamp(read_records(tmp_path)) == [{"started": True, "world_size": 8}]

    writer.write({"finished": True})
    records = read_records(tmp_path)
    assert without_timestamp(records) == [{"started": True, "world_size": 8}, {"finished": True}]
    assert all("timestamp" in record for record in records)


@pytest.mark.parametrize("phase", PHASES)
def test_write_does_not_change_the_fields(writer, phase):
    writer.start_phase(phase)
    fields = {"case": "vae", "files": [["a"], ["b"]]}

    writer.write(fields)

    assert fields == {"case": "vae", "files": [["a"], ["b"]]}


def test_phase_field_of_write_does_not_change_the_phase(tmp_path, writer):
    writer.write({"phase": "run"})
    writer.write({"case": "vae"})

    assert without_timestamp(read_records(tmp_path)) == [{"phase": "run"}, {"case": "vae"}]


@pytest.mark.parametrize("name", OTHER_PHASES)
def test_start_phase_writes_the_name(tmp_path, writer, name):
    writer.start_phase(name)

    assert without_timestamp(read_records(tmp_path)) == [{"phase": name}]


@pytest.mark.parametrize("name", ["", "Run", "after run", None])
def test_unknown_phase_raises_and_changes_nothing(tmp_path, writer, clock, name):
    writer.start_phase("run")
    with writer.excluded():
        clock.now += 2.0

    with pytest.raises(ValueError, match="phase"):
        writer.start_phase(name)

    writer.write({"case": "vae"})
    assert without_timestamp(read_records(tmp_path)) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "vae", "duration_excluded": 2.0},
    ]


# duration_excluded


def excluded_after(directory, writer):
    writer.write({"case": "vae"})
    return read_records(directory)[-1]["duration_excluded"]


def test_duration_excluded_is_only_in_the_records_of_phase_run(tmp_path, writer, clock):
    writer.write({"started": True})
    for name in PHASES:
        writer.start_phase(name)
        with writer.excluded():
            clock.now += 1.5
        writer.write({"case": name})

    records = [record for record in read_records(tmp_path) if "duration_excluded" in record]
    assert without_timestamp(records) == [
        {"phase": "run", "duration_excluded": 0.0},
        {"case": "run", "duration_excluded": 1.5},
    ]
    assert all(type(record["duration_excluded"]) is float for record in records)


def test_duration_excluded_sums_the_blocks_and_not_the_time_between_them(tmp_path, writer, clock):
    writer.start_phase("run")
    clock.now += 10.0
    with writer.excluded():
        clock.now += 1.0
    clock.now += 10.0
    with writer.excluded():
        clock.now += 2.0

    assert excluded_after(tmp_path, writer) == 3.0


def test_nested_excluded_blocks_count_once(tmp_path, writer, clock):
    writer.start_phase("run")
    with writer.excluded():
        clock.now += 1.0
        with writer.excluded():
            clock.now += 2.0
        clock.now += 4.0
    assert excluded_after(tmp_path, writer) == 7.0

    with writer.excluded():
        clock.now += 8.0
    assert excluded_after(tmp_path, writer) == 15.0


def test_excluded_block_that_raises_counts_and_passes_the_exception(tmp_path, writer, clock):
    writer.start_phase("run")
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            with writer.excluded():
                clock.now += 1.0
                raise KeyboardInterrupt

    assert excluded_after(tmp_path, writer) == 2.0


def test_excluded_outside_phase_run_adds_nothing_to_a_later_phase_run(tmp_path, writer, clock):
    with writer.excluded():
        clock.now += 1.0
    writer.start_phase("loading")
    with writer.excluded():
        clock.now += 1.0
    writer.start_phase("run")

    assert excluded_after(tmp_path, writer) == 0.0


def test_excluded_checks_the_phase_when_the_block_starts(tmp_path, writer, clock):
    with writer.excluded():
        writer.start_phase("run")
        clock.now += 1.0

    assert excluded_after(tmp_path, writer) == 0.0


def test_start_of_phase_run_sets_duration_excluded_to_zero(tmp_path, writer, clock):
    writer.start_phase("run")
    with writer.excluded():
        clock.now += 1.0
    writer.start_phase("run")

    assert without_timestamp(read_records(tmp_path))[-1] == {"phase": "run", "duration_excluded": 0.0}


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
writer.write({{"started": True}})
calling_function()
writer.write({{"finished": True}})
""",
        broken,
    )

    assert completed.returncode == 1
    assert without_timestamp(read_records(tmp_path)) == [{"started": True}]
    if not broken:
        # The reason, and then the stack with the code that called the writer.
        assert re.search(rf"{reason}(.|\n)*in calling_function\n", completed.stderr)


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
writer.write({{"started": True}})
sys.stdout.write("text without newline")
{break_log}
{call}
""",
        broken,
    )

    assert completed.returncode == 1
    assert completed.stdout == "text without newline"
    assert without_timestamp(read_records(tmp_path)) == [{"started": True}]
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
    [record] = without_timestamp(read_records(tmp_path))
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
    [record] = read_records(tmp_path)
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
    [record] = read_records(tmp_path)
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
    [record] = without_timestamp(read_records(tmp_path))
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
    assert without_timestamp(read_records(tmp_path)) == [{"exception": "ValueError: the message"}]
    assert completed.stderr == "ValueError: the message\n"


def test_end_with_exception_writes_the_record_with_a_broken_stderr(tmp_path):
    completed = run_child(tmp_path, "end_with_exception(ValueError('x'), writer)", ["stderr"])

    assert completed.returncode == 1
    [record] = read_records(tmp_path)
    assert record["exception"] == "ValueError: x"


@pytest.mark.parametrize("setup", ["writer = None", "writer.close()"])
def test_end_with_exception_without_an_open_writer(tmp_path, setup):
    completed = run_child(tmp_path, f"{setup}\nend_with_exception(ValueError('the message'), writer)")

    assert completed.returncode == 1
    assert completed.stderr == "ValueError: the message\n"
    assert read_records(tmp_path) == []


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
