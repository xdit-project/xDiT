"""phase=run of the rank: the pipeline run and the capture of the selected calls (instance_a_5.md: 5).

The functions of `device` are called through the module object, so that a test can replace them (instance_a_2_8.md:
2.8.3). This module imports no pytest (instance_a_2_3.md: 2.3).
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
from typing import Any

from harness import device
from harness.call_tracking import CallTracker, resolve_paths
from harness.data_files import INPUTS_CONTENT_ID, OUTPUTS_CONTENT_ID, UnsupportedData, save_inputs, save_outputs
from harness.extension_points import AuditIssues, ExtensionPoints
from harness.json_codec import encode_json
from harness.names import check_basename_length, data_file_name
from harness.rank_log import RankLogWriter, end_with_exception, exception_texts


Problem = tuple[str, str | None]
"""The reason why the harness cannot use a call, and the formatted traceback or `None`.

Only texts: an exception object would keep the tensors of the call in memory
(_facts/stored-exception-keeps-locals.md).
"""


def run_phase(
    runner: Any,
    input_args: dict[str, Any],
    cases: Sequence[str],
    points: ExtensionPoints,
    writer: RankLogWriter,
    instance: str,
    config_dir: str,
    rank: int,
) -> tuple["Capture", CallTracker, set[str]]:
    """Run the pipeline of `runner` once and capture the calls that `cases` select (instance_a_5_1.md: 5.1).

    The caller has already written `phase=run`. `cases` is in the order of `components`. Return the capture, the
    tracker, whose interceptions stay installed, and the cases with a path error, which have UNRESOLVABLE_PATH.

    An exception of a step, also one that the pipeline does not handle, passes to the caller and must end the rank.
    """
    resolution = resolve_paths(runner.model, cases)
    unresolvable = [case_id for case_id in cases if case_id in resolution.errors]
    for case_id in unresolvable:
        writer.write({"status": "UNRESOLVABLE_PATH", "case": case_id, "reason": resolution.errors[case_id]})

    resolved = [case_id for case_id in cases if case_id not in resolution.errors]
    capture = Capture(resolved, points, writer, instance, config_dir, rank)
    tracker = CallTracker(resolution, capture)
    for record in tracker.interception_records():
        writer.write(asdict(record))
        if rank == 0:
            print(
                f"call_rule={record.call_rule} mechanism={record.mechanism} element={record.element} "
                f"cases={encode_json(record.cases)}"
            )

    issues = points.open_audit_issues("outside of the captured calls")
    try:
        # Also without a resolved case: all ranks must take part in the collectives of the pipeline.
        with points.model_execution_context(), tracker.counting():
            runner.run(input_args)
    finally:
        points.close_audit_issues(issues)
        problem = issues.combine(None)
        if problem is not None:
            text, traceback_text = problem
            writer.write({"audit_issues": text, **_traceback_field(traceback_text)})
    return capture, tracker, set(unresolvable)


@dataclass(frozen=True)
class _Call:
    """An open call: the token that `Capture.call_started()` gives to `Capture.call_ended()`."""

    case_id: str
    call_id: str
    basenames: tuple[str, str]
    """The names of the inputs file and of the outputs file."""
    inputs_problem: Problem | None
    """Why the inputs are not saved, or `None` if they are saved."""
    warnings: list[str]
    audit_issues: AuditIssues


class Capture:
    """Saves the data of the selected calls and writes their records: the `CallObserver` of phase=run
    (instance_a_5_2.md: 5.2).

    The attributes hold the state for the later phases:

    - `unseen_cases`: the cases of `cases` without a call, in the order of `cases`;
    - `call_to_case`: the case identifier of each call that has a record;
    - `replay_list`: the calls with DUMPED, in the order of these records.

    `cases` holds only cases without a path error. A problem with the data of a call gives UNSUPPORTED to this call. A
    device that is not usable (requirements_RL.md: RL65.2, RL65.3) and a defect of the harness end the process.
    """

    def __init__(
        self,
        cases: Sequence[str],
        points: ExtensionPoints,
        writer: RankLogWriter,
        instance: str,
        config_dir: str,
        rank: int,
    ) -> None:
        self.unseen_cases: list[str] = list(cases)
        self.call_to_case: dict[str, str] = {}
        self.replay_list: list[str] = []
        self._basenames: dict[str, tuple[str, str]] = {}
        self._points = points
        self._writer = writer
        self._instance = instance
        self._config_dir = config_dir
        self._rank = rank

    def dumped_paths(self, call_id: str) -> tuple[str, ...]:
        """Return the absolute paths of the data files of `call_id`, a call of `replay_list`."""
        return tuple(self._path(basename) for basename in self._basenames[call_id])

    def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict[str, Any]) -> _Call:
        """Write ABOUT_TO_START and save the inputs. Never raises an `Exception`."""
        with self._exceptions_end_the_rank(), self._points.pause_audit():
            try:
                device.synchronize()
            except Exception as e:
                # The record `exception=` cannot have the keys `case` and `call` (requirements_HLS.md: HLS30).
                e.add_note(f"before the call {call_id} of the case {case_id} (RL65.3)")
                raise

            if case_id in self.unseen_cases:
                self.unseen_cases.remove(case_id)
            # Before the record: phase=after_run takes the calls that have a record from this map.
            self.call_to_case[call_id] = case_id
            basenames = (
                data_file_name(self._instance, self._rank, call_id, INPUTS_CONTENT_ID),
                data_file_name(self._instance, self._rank, call_id, OUTPUTS_CONTENT_ID),
            )
            self._basenames[call_id] = basenames
            self._writer.write(
                {"status": "ABOUT_TO_START", "case": case_id, "call": call_id, "files": _files_field(basenames)}
            )

            with self._writer.excluded():
                problem, warnings = self._save_inputs(basenames, args, kwargs)
            issues = self._points.open_audit_issues(f"call {call_id}")
            return _Call(case_id, call_id, basenames, problem, warnings, issues)

    def call_ended(self, token: _Call, result: object, exception: Exception | None) -> None:
        """Save the outputs, and write the record that ends the call.

        If the call returned and the device synchronization after it raises, this exception is the exception of the
        call: the method raises it after the record. The method raises no other `Exception`.
        """
        returned = exception is None
        with self._exceptions_end_the_rank(), self._points.pause_audit():
            self._points.close_audit_issues(token.audit_issues)
            if returned:
                try:
                    device.synchronize()
                except Exception as e:
                    exception = e
            if exception is None:
                self._end_returned_call(token, result)
            else:
                self._end_raised_call(token, exception)

        if returned and exception is not None:
            # Not inside the block above, which would end the rank.
            try:
                raise exception
            finally:
                # The traceback of the exception refers to this frame. Without the deletion, this cycle keeps `result`
                # in device memory (_facts/stored-exception-keeps-locals.md).
                del exception

    @contextmanager
    def _exceptions_end_the_rank(self) -> Iterator[None]:
        """End the rank at once if the block raises an `Exception`.

        The tracker does not permit an exception of `call_started()`, and the pipeline could catch one of
        `call_ended()`, which would hide the defect (instance_a_5_2.md: 5.2.5.5).
        """
        try:
            yield
        except Exception as e:
            end_with_exception(e, self._writer)

    def _save_inputs(
        self, basenames: tuple[str, str], args: tuple, kwargs: dict[str, Any]
    ) -> tuple[Problem | None, list[str]]:
        """Save the inputs, and return the problem of the save, or `None`, and the warnings."""
        # Outside of the `try`: a failure here is no problem of the data of the call, so it ends the rank.
        rng_states = device.get_rng_states()
        try:
            # Also the outputs file, because inputs without outputs have no use (instance_a_5_3.md: 5.3.2.1).
            for basename in basenames:
                check_basename_length(basename)
        except ValueError as e:
            return (str(e), None), []
        try:
            return None, save_inputs(self._path(basenames[0]), args, kwargs, rng_states)
        except Exception as e:
            return _save_problem(e), []

    def _end_returned_call(self, call: _Call, result: object) -> None:
        problem = call.audit_issues.combine(call.inputs_problem)
        if problem is None:
            with self._writer.excluded():
                try:
                    save_outputs(self._path(call.basenames[1]), result)
                except Exception as e:
                    problem = _save_problem(e)
        if problem is not None:
            self._write_end(call, "UNSUPPORTED", _problem_fields(problem))
            return
        self._write_end(call, "DUMPED", {"files": _files_field(call.basenames)})
        self.replay_list.append(call.call_id)

    def _end_raised_call(self, call: _Call, exception: Exception) -> None:
        text, traceback_text = exception_texts(exception)
        if call.inputs_problem is not None:
            text = f"{text}; inputs not saved: {call.inputs_problem[0]}"
        problem = call.audit_issues.combine((text, traceback_text))
        self._write_end(call, "CALL_EXCEPTION", _problem_fields(problem))
        # After the record, because this can hang on a broken device. An exception ends the rank (RL65.2).
        device.synchronize()

    def _write_end(self, call: _Call, status: str, fields: dict[str, object]) -> None:
        """Write the record that ends `call`, with its warnings."""
        record = {"status": status, "case": call.case_id, "call": call.call_id, **fields}
        if call.warnings:
            record["warnings"] = call.warnings
        self._writer.write(record)
        # A warning is in one record only (requirements_FD.md: FD30.6).
        call.warnings.clear()

    def _path(self, basename: str) -> str:
        return os.path.join(self._config_dir, basename)


def _save_problem(exception: Exception) -> Problem:
    """Return the texts of an exception of `save_inputs()` or `save_outputs()` (instance_a_5_5.md: 5.5.2)."""
    if isinstance(exception, UnsupportedData):
        return str(exception), None
    return exception_texts(exception)


def _files_field(basenames: tuple[str, str]) -> list[list[str]]:
    """Return the value of `files=`: the list of the inputs files and the list of the outputs files (RL60.1)."""
    return [[basename] for basename in basenames]


def _problem_fields(problem: Problem) -> dict[str, object]:
    reason, traceback_text = problem
    return {"reason": reason, **_traceback_field(traceback_text)}


def _traceback_field(traceback_text: str | None) -> dict[str, object]:
    # A field that does not apply is absent and never null (files_new.md: 2.3).
    return {} if traceback_text is None else {"traceback": traceback_text}
