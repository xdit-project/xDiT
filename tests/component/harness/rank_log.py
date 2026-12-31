"""The writer of the rank log and the ends of the rank process (instance_a_2_5.md: 2.5; instance_a_2_7.md: 2.7).

The rank imports this module before `process_setup()`, so it imports no torch and no xfuser. It also imports no pytest
(instance_a_2_3.md: 2.3).
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
import math
import os
import sys
import time
import traceback
from typing import NoReturn

from harness.json_codec import encode_json
from harness.names import rank_log_name

Problem = tuple[str, str | None]
"""The text of a problem for the rank log and the formatted traceback, or `None` if there is no traceback to show.

Only texts: an exception object would keep the tensors of a call in memory (_facts/stored-exception-keeps-locals.md).
"""

PHASES = ("initialization", "loading", "run", "after_run", "replay", "cleanup")

_NS_PER_SECOND = 1_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# The part of `timestamp` before the fraction, because strftime() and strptime() do not support nanoseconds.
_SECONDS_FORMAT = "%Y-%m-%dT%H:%M:%S"


def record_line(fields: dict[str, object], since_start: float) -> str:
    """Return the line of a rank-log record: `fields` and `since_start` as strict JSON, with the final newline.

    Does not change `fields`. Raises `ValueError` if `fields` has the key `since_start`, and the exceptions of
    `encode_json()`. Accepts the keys `timestamp` and `duration_excluded`, which only some records may have
    (files_new_2.md: 2.5): each caller makes sure that they are only in these records.
    """
    if "since_start" in fields:
        raise ValueError("the key 'since_start' is reserved: each record gets it automatically")
    return encode_json({"since_start": since_start, **fields}) + "\n"


def format_timestamp(time_ns: int) -> str:
    """Return the value of the key `timestamp` for `time_ns`, the nanoseconds since the epoch (RL10)."""
    seconds, nanoseconds = divmod(time_ns, _NS_PER_SECOND)
    text = datetime.fromtimestamp(seconds, timezone.utc).strftime(_SECONDS_FORMAT)
    return f"{text}.{nanoseconds:09d}Z"


def parse_timestamp(value: object) -> int:
    """Return the nanoseconds since the epoch for `value`: the inverse of `format_timestamp()`.

    Raises `ValueError` for each value that `format_timestamp()` cannot make.
    """
    if isinstance(value, str):
        # A fraction with too many digits can give a time that is out of range. fromtimestamp() then raises any of these
        # types (_facts/fromtimestamp-oserror.md).
        with suppress(ValueError, OverflowError, OSError):
            seconds_text, _, fraction = value.partition(".")
            time_utc = datetime.strptime(seconds_text, _SECONDS_FORMAT).replace(tzinfo=timezone.utc)
            time_ns = (time_utc - _EPOCH) // timedelta(seconds=1) * _NS_PER_SECOND + int(fraction.removesuffix("Z"))
            # strptime() and int() also accept other forms, such as 2026-1-1T0:0:0
            # (_facts/strptime-accepts-other-forms.md).
            if format_timestamp(time_ns) == value:
                return time_ns
    raise ValueError(
        f"the key 'timestamp' must have a UTC time YYYY-MM-DDThh:mm:ss.nnnnnnnnnZ, but its value is {value!r}"
    )


def record_time(start_ns: int, record: Mapping[str, object]) -> datetime:
    """Return the absolute time of `record`, in UTC and with a resolution of microseconds.

    `start_ns` is the `parse_timestamp()` of the first record of the rank log. Raises `ValueError` if `since_start` is
    missing or not a finite `float`, or if the time is outside the range of `datetime`.
    """
    since_start = record.get("since_start")
    if type(since_start) is not float or not math.isfinite(since_start):
        raise ValueError(f"the key 'since_start' must have a finite float, but its value is {since_start!r}")
    try:
        return _EPOCH + timedelta(microseconds=start_ns // 1000) + timedelta(seconds=since_start)
    except OverflowError as e:
        raise ValueError(f"the key 'since_start' gives a time that is out of range: {since_start!r}") from e


class RankLogWriter:
    """The only writer of the log of one rank while the instance runs (requirements_RL.md: RL10).

    The construction creates the file and raises the errors of `open()`, also if the file exists. Each record is in the
    file when the method that writes it returns. If a record cannot be written, the process ends with exit code 1,
    because a log that lost a record misleads its readers (instance_a_2_5.md: 2.5.6).

    The first record must be the one of `write_started()`. All intervals are integers of nanoseconds, because a `float`
    of the monotonic clock loses resolution when the uptime of the machine grows.
    """

    def __init__(self, config_dir: str, instance: str, rank: int) -> None:
        self._phase: str | None = None
        self._start_ns: int | None = None
        """The monotonic time of the first record, or `None` before it."""
        self._duration_excluded_ns = 0
        self._in_excluded = False
        self._file = open(os.path.join(config_dir, rank_log_name(instance, rank)), "x", encoding="utf-8")

    @property
    def closed(self) -> bool:
        return self._file.closed

    def close(self) -> None:
        """Close the file. Does nothing for a closed writer, and can raise, as `close()` of a Python file."""
        self._file.close()

    def write_started(self, world_size: int) -> None:
        """Write the first record, `started=true`, whose time is the zero point of `since_start` (RL10, RL30).

        A second call, like an error of the file, ends the process and does not raise.
        """
        try:
            if self._start_ns is not None:
                raise ValueError("the rank log already has its record 'started'")
            # Directly one after the other, because both values stand for the same moment.
            timestamp_ns = time.time_ns()
            self._start_ns = time.monotonic_ns()
            fields = {"started": True, "world_size": world_size, "timestamp": format_timestamp(timestamp_ns)}
            self._write_line(record_line(fields, 0.0))
        except Exception as e:
            self._end_after_failed_write(e)

    def start_phase(self, name: str) -> None:
        """Make `name` the current phase and write the record `phase=<name>` (RL20).

        Raises `ValueError` for a name that is not in `PHASES`, before it changes anything.
        """
        if name not in PHASES:
            raise ValueError(f"unknown phase {name!r}; the phases are {', '.join(PHASES)}")
        # The phase changes before the write, because it decides whether the record gets `duration_excluded`.
        self._phase = name
        if name == "run":
            self._duration_excluded_ns = 0
        self.write({"phase": name})

    def write(self, fields: dict[str, object]) -> None:
        """Write one record with `fields`, and in phase=run with `duration_excluded` (RL70). Does not change `fields`.

        The values must be those that `encode_json()` permits. The keys `timestamp`, `since_start` and
        `duration_excluded` are reserved, and `write_started()` must come first. A violation, like an error of the
        file, ends the process and does not raise.
        """
        try:
            if self._start_ns is None:
                raise ValueError("write_started() must write the first record of the rank log")
            # record_line() rejects `since_start`.
            for key in ("timestamp", "duration_excluded"):
                if key in fields:
                    raise ValueError(f"the key {key!r} is reserved: the writer adds it to the records that have it")
            if self._phase == "run":
                fields = {**fields, "duration_excluded": self._duration_excluded_ns / _NS_PER_SECOND}
            self._write_line(record_line(fields, (time.monotonic_ns() - self._start_ns) / _NS_PER_SECOND))
        except Exception as e:
            self._end_after_failed_write(e)

    @contextmanager
    def excluded(self) -> Iterator[None]:
        """Add the duration of the block to `duration_excluded`, also if the block raises (RL70).

        Adds nothing if the block starts outside phase=run or inside another `excluded()` block.
        """
        if self._phase != "run" or self._in_excluded:
            yield
            return
        self._in_excluded = True
        start_ns = time.monotonic_ns()
        try:
            yield
        finally:
            self._duration_excluded_ns += time.monotonic_ns() - start_ns
            self._in_excluded = False

    def start_timer(self) -> Callable[[], float]:
        """Start a timer, and return a function that gives the seconds since the start (RL75).

        The result does not include the growth of `duration_excluded` since the start. Precondition: neither this
        method nor the function is called inside `excluded()`, whose block counts only when it ends.
        """
        excluded_at_start_ns = self._duration_excluded_ns
        start_ns = time.monotonic_ns()

        def elapsed() -> float:
            duration_ns = time.monotonic_ns() - start_ns
            return (duration_ns - (self._duration_excluded_ns - excluded_at_start_ns)) / _NS_PER_SECOND

        return elapsed

    def _write_line(self, line: str) -> None:
        self._file.write(line)
        self._file.flush()

    def _end_after_failed_write(self, error: Exception) -> NoReturn:
        try:
            # The reason comes first, so that it is on stderr even if the format of the stack fails.
            print(f"cannot write a record to the rank log: {type(error).__name__}: {error}", file=sys.stderr)
            print("Stack (most recent call last):", file=sys.stderr)
            traceback.print_stack()
        except Exception:
            pass  # stderr can be broken, and there is no other place for the text.
        finally:
            end_rank(1, self)


def end_rank(code: int, writer: RankLogWriter | None = None) -> NoReturn:
    """Close `writer` if it is open, flush stdout and stderr, and end the process with `code`. Never raises.

    `os._exit()` skips the shutdown of the interpreter, which may block while other ranks wait in a collective
    (an assumption that no run verified, instance_a_2_7.md: 2.7.1.1).
    """
    try:
        with suppress(BaseException):
            if writer is not None and not writer.closed:
                writer.close()
        with suppress(BaseException):
            sys.stdout.flush()
        with suppress(BaseException):
            sys.stderr.flush()
    finally:
        os._exit(code)


def exception_texts(exception: BaseException) -> Problem:
    """Return the texts of `exception` for the rank log: `<type>: <message>` and the formatted traceback with the notes.

    Never raises. The first text is only `<type>` if `str()` of the exception raises. If Python cannot format the
    exception (_facts/format-exception-failures.md), the second text has only the stack, the first text and the notes.
    It is `None` if that also fails.
    """
    text = type(exception).__name__
    with suppress(BaseException):
        text = f"{text}: {exception}"
    traceback_text = None
    with suppress(BaseException):
        try:
            traceback_text = "".join(traceback.format_exception(exception))
        except BaseException as error:
            traceback_text = _reduced_traceback(exception, text, type(error).__name__)
    return text, traceback_text


def _reduced_traceback(exception: BaseException, text: str, error_name: str) -> str:
    """Return a traceback with only the stack of `exception`, `text` and the notes.

    Everything else of the full format is missing, for example the causes and the exceptions of an `ExceptionGroup`.
    `text` is `<type>: <message>`, and `error_name` is the type of the error of the full format.
    """
    # The descriptor of the base class, because the class of the exception can override the attribute.
    stack = traceback.format_tb(BaseException.__traceback__.__get__(exception))
    notes = []
    # Without a note, the attribute does not exist. The notes before one that cannot be read stay.
    with suppress(BaseException):
        for note in exception.__notes__:
            notes.append(f"{note}\n")
    return "".join(
        [
            f"The full traceback cannot be formatted ({error_name}). "
            "Only the stack, the message and the notes follow.\n",
            "Traceback (most recent call last):\n",
            *stack,
            f"{text}\n",
            *notes,
        ]
    )


def problem_fields(problem: Problem, text_key: str = "reason") -> dict[str, object]:
    """Return the fields of a record for `problem`: its text under `text_key`, and `traceback` if it has one."""
    text, traceback_text = problem
    fields = {text_key: text}
    # A field that does not apply is absent and never null (files_new_2.md: 2.3).
    if traceback_text is not None:
        fields["traceback"] = traceback_text
    return fields


def end_with_exception(exception: BaseException, writer: RankLogWriter | None = None) -> NoReturn:
    """Report `exception` on stderr and, if `writer` is open, in the rank log, and end the process with exit code 1.

    Never raises. The exit code is 1 also for `SystemExit(0)`, because only a rank that did all its work ends with 0
    (instance_a_2_7.md: 2.7.3).
    """
    try:
        fields = problem_fields(exception_texts(exception), "exception")
        # stderr comes before the record, because a failed write of the record ends the process.
        with suppress(BaseException):
            print(fields.get("traceback", f"{fields['exception']}\n"), end="", file=sys.stderr)
        with suppress(BaseException):
            if writer is not None and not writer.closed:
                writer.write(fields)
    finally:
        end_rank(1, writer)
