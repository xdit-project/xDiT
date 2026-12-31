"""The writer of the rank log and the ends of the rank process (instance_a_2_5.md: 2.5; instance_a_2_7.md: 2.7).

The rank imports this module before `process_setup()`, so it imports no torch and no xfuser. It also imports no pytest
(instance_a_2_3.md: 2.3).
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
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

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def record_line(fields: dict[str, object]) -> str:
    """Return the line of a rank-log record: `fields` and the current time as strict JSON, with the final newline.

    Does not change `fields`. Raises `ValueError` if `fields` has the key `timestamp`, and the exceptions of
    `encode_json()`. Accepts the key `duration_excluded`, which only a record of the rank in phase=run may have
    (files_new_2.md: 2.5): each other caller makes sure that `fields` does not have it.
    """
    if "timestamp" in fields:
        raise ValueError("the key 'timestamp' is reserved: each record gets it automatically")
    timestamp = datetime.now(timezone.utc).strftime(_TIMESTAMP_FORMAT)
    return encode_json({"timestamp": timestamp, **fields}) + "\n"


def record_time(record: Mapping[str, object]) -> datetime:
    """Return the time of the key `timestamp` of `record`, with the time zone UTC.

    Raises `ValueError` if the key is missing or if its value does not have exactly the format of `record_line()`.
    """
    text = record.get("timestamp")
    if isinstance(text, str):
        with suppress(ValueError):
            time_utc = datetime.strptime(text, _TIMESTAMP_FORMAT).replace(tzinfo=timezone.utc)
            # strptime() also accepts other forms, such as 2026-1-1T0:0:0Z (_facts/strptime-accepts-other-forms.md).
            if time_utc.strftime(_TIMESTAMP_FORMAT) == text:
                return time_utc
    raise ValueError(f"the key 'timestamp' must have a UTC time YYYY-MM-DDThh:mm:ssZ, but its value is {text!r}")


class RankLogWriter:
    """The only writer of the log of one rank while the instance runs (requirements_RL.md: RL10).

    The construction creates the file and raises the errors of `open()`, also if the file exists. Each record is in the
    file when the method that writes it returns. If a record cannot be written, the process ends with exit code 1,
    because a log that lost a record misleads its readers (instance_a_2_5.md: 2.5.6).
    """

    def __init__(self, config_dir: str, instance: str, rank: int) -> None:
        self._phase: str | None = None
        self._duration_excluded = 0.0
        self._in_excluded = False
        self._file = open(os.path.join(config_dir, rank_log_name(instance, rank)), "x", encoding="utf-8")

    @property
    def closed(self) -> bool:
        return self._file.closed

    def close(self) -> None:
        """Close the file. Does nothing for a closed writer, and can raise, as `close()` of a Python file."""
        self._file.close()

    def start_phase(self, name: str) -> None:
        """Make `name` the current phase and write the record `phase=<name>` (RL20).

        Raises `ValueError` for a name that is not in `PHASES`, before it changes anything.
        """
        if name not in PHASES:
            raise ValueError(f"unknown phase {name!r}; the phases are {', '.join(PHASES)}")
        # The phase changes before the write, because it decides whether the record gets `duration_excluded`.
        self._phase = name
        if name == "run":
            self._duration_excluded = 0.0
        self.write({"phase": name})

    def write(self, fields: dict[str, object]) -> None:
        """Write one record with `fields`, and in phase=run with `duration_excluded` (RL70). Does not change `fields`.

        The values must be those that `encode_json()` permits. The keys `timestamp` and `duration_excluded` are
        reserved. A violation, like an error of the file, ends the process and does not raise.
        """
        try:
            if "duration_excluded" in fields:
                raise ValueError("the key 'duration_excluded' is reserved: the writer adds it in phase=run")
            if self._phase == "run":
                fields = {**fields, "duration_excluded": self._duration_excluded}
            self._file.write(record_line(fields))
            self._file.flush()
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
        start = time.monotonic()
        try:
            yield
        finally:
            self._duration_excluded += time.monotonic() - start
            self._in_excluded = False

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
