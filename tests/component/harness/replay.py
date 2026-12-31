"""phase=replay of the rank: the fidelity checks and the replays of the inputs of A (instance_a_7.md: 7).

The functions of `device` are called through the module object, so that a test can replace them (instance_a_2_8.md:
2.8.3). This module imports no pytest (instance_a_2_3.md: 2.3).
"""

from dataclasses import dataclass
import os
from typing import Any

import torch

from harness import device
from harness.call_tracking import CallTracker
from harness.capture import Capture
from harness.data_files import (
    INPUTS_CONTENT_ID,
    OUTPUTS_CONTENT_ID,
    REPLAY_CONTENT_ID,
    alignment_warnings,
    compare_outputs,
    read_inputs,
    read_outputs,
    save_outputs,
)
from harness.extension_points import ExtensionPoints
from harness.names import data_file_name
from harness.rank_log import RankLogWriter, end_with_exception, exception_texts, problem_fields


def replay_phase(
    lists: tuple[list[str], list[str], dict[str, tuple[list[int], list[int]]]],
    capture: Capture,
    tracker: CallTracker,
    points: ExtensionPoints,
    writer: RankLogWriter,
    instance: str,
    config_dir: str,
    rank: int,
) -> None:
    """Replay the captured calls and write their records (instance_a_7_1.md: 7.1).

    The caller has already written `phase=replay`. `lists` is the result of `after_run_phase()`. All ranks of the
    default process group must call the function with the same `lists`, because each replay runs barriers. Counting must
    be off in `tracker`.

    A failure in the read, the cast, the call or the save gives a failure status to its call, and the phase continues.
    A device that is not usable (requirements_RL.md: RL65.2, RL65.4) ends the process. Every other exception passes to
    the caller and must end the rank.
    """
    final, calls_of_a, not_appropriate = lists
    replayer = _Replayer(capture, tracker, points, writer, instance, config_dir, rank)
    for call_id in final:
        replayer.run(_FIDELITY_CHECK, call_id)
        if call_id in not_appropriate:
            writer.write(
                {
                    "status": "CALL_A_NOT_APPROPRIATE",
                    "case": capture.call_to_case[call_id],
                    "call": call_id,
                    "reason": _not_appropriate_reason(*not_appropriate[call_id]),
                }
            )
            points.dumped_call_settled(call_id, capture.dumped_paths(call_id))
    for call_id in calls_of_a:
        replayer.run(_REPLAY_OF_A, call_id)


def _not_appropriate_reason(missing_dumped_ranks: list[int], mismatched_ranks: list[int]) -> str:
    parts = (("DUMPED", "without", missing_dumped_ranks), ("CASE_CALLS_MISMATCH", "with", mismatched_ranks))
    return "RL100: " + "; ".join(
        f"ranks of A {preposition} {status}: {', '.join(map(str, ranks))}"
        for status, preposition, ranks in parts
        if ranks
    )


@dataclass(frozen=True)
class _Kind:
    """What differs in the texts of the two kinds of replay."""

    name: str
    start_status: str
    read_failed_status: str
    exception_status: str


_FIDELITY_CHECK = _Kind("fidelity check", "PRE_FIDELITY", "FIDELITY_READ_FAILED", "FIDELITY_EXCEPTION")
_REPLAY_OF_A = _Kind("replay of the inputs of A", "PRE_REPLAY", "REPLAY_READ_FAILED", "REPLAY_EXCEPTION")


@dataclass(frozen=True)
class _Replay:
    """One replay of one call."""

    kind: _Kind
    case_id: str
    call_id: str

    def __str__(self) -> str:
        return f"{self.kind.name} of the call {self.call_id}"


@dataclass(frozen=True)
class _Data:
    """What a replay needs from the data files.

    It does not hold the `ReadInputs`, so that the tensors that the cast replaced are free before the call.
    """

    args: tuple
    kwargs: dict[str, Any]
    rng_states: device.RngStates
    expected: dict[str, object] | None
    """The outputs of the capture, or `None` in a replay of the inputs of A."""
    warnings: list[str]


class _Replayer:
    """Runs the procedure of RL100 for one call at a time (instance_a_7_2.md: 7.2).

    "Step N" in this class is RL100.N. No tensor of a call stays in memory after `run()`: the data is only in local
    variables, and a failure keeps the texts of an exception and never the exception, whose traceback would keep the
    local variables alive (_facts/stored-exception-keeps-locals.md).
    """

    def __init__(
        self,
        capture: Capture,
        tracker: CallTracker,
        points: ExtensionPoints,
        writer: RankLogWriter,
        instance: str,
        config_dir: str,
        rank: int,
    ) -> None:
        self._capture = capture
        self._tracker = tracker
        self._points = points
        self._writer = writer
        self._instance = instance
        self._config_dir = config_dir
        self._rank = rank

    def run(self, kind: _Kind, call_id: str) -> None:
        """Run all steps for one call. After a failure status, only the lock step with the other ranks continues."""
        replay = _Replay(kind, self._capture.call_to_case[call_id], call_id)
        if kind is _REPLAY_OF_A:
            replay_file = data_file_name(self._instance, self._rank, call_id, REPLAY_CONTENT_ID)
            file_field = {"file": replay_file}
        else:
            replay_file = None
            file_field = {}
        self._write(replay, kind.start_status, file_field)

        data = self._read(replay)
        self._synchronize_ranks(replay, step=3)
        returned = None if data is None else self._call(replay, data, replay_file)
        self._synchronize_ranks(replay, step=5)
        if returned is None:
            return

        result, duration = returned
        if kind is _REPLAY_OF_A:
            self._write(replay, "REPLAYED", {"duration": duration, **file_field}, data.warnings)
            self._settle(replay)
            return
        differences = compare_outputs(data.expected, result)
        if differences:
            self._write(
                replay, "FIDELITY_FAILED", {"duration": duration, "reason": "; ".join(differences)}, data.warnings
            )
        else:
            self._write(replay, "FIDELITY_PASSED", {"duration": duration}, data.warnings)

    def _read(self, replay: _Replay) -> _Data | None:
        """Do step 2. Return `None` after a failure status."""
        # The paths are made outside of the `try`: an exception there is a defect and not a failure of the read.
        expected_path = None
        if replay.kind is _REPLAY_OF_A:
            inputs_path = self._path(data_file_name("A", self._rank, replay.call_id, INPUTS_CONTENT_ID))
        else:
            inputs_path = self._path(data_file_name(self._instance, self._rank, replay.call_id, INPUTS_CONTENT_ID))
            expected_path = self._path(data_file_name(self._instance, self._rank, replay.call_id, OUTPUTS_CONTENT_ID))

        failure = None
        try:
            read = read_inputs(inputs_path)
            expected = None if expected_path is None else read_outputs(expected_path)
        except Exception as e:
            failure = (replay.kind.read_failed_status, problem_fields(exception_texts(e)))
        if failure is None:
            args, kwargs = read.args, read.kwargs
            if replay.kind is _REPLAY_OF_A:
                try:
                    args, kwargs = self._points.cast_inputs_of_a(read.args, read.kwargs)
                except Exception as e:
                    failure = ("REPLAY_CAST_FAILED", problem_fields(exception_texts(e)))
        if failure is not None:
            self._write_failure(replay, *failure, warnings=[])
            self._settle_after_failure(replay)
            return None
        return _Data(args, kwargs, read.rng_states, expected, alignment_warnings(read, args, kwargs))

    def _call(self, replay: _Replay, data: _Data, replay_file: str | None) -> tuple[object, float] | None:
        """Do step 4, and save the result to `replay_file` if it is not `None`.

        Return the result and the duration of the call (requirements_RL.md: RL75), or `None` after a failure status.
        """
        target = self._tracker.replay_target(replay.case_id)
        saved = device.get_rng_states()
        failure = None
        try:
            device.set_rng_states(data.rng_states)
            problem = None
            issues = self._points.open_audit_issues(str(replay))
            try:
                # Only the call and its timer: the audit of B must not see the operations of the harness
                # (requirements_IB.md: IB30).
                with self._points.model_execution_context():
                    elapsed = self._writer.start_timer()
                    result = target(*data.args, **data.kwargs)
                device.synchronize()
                duration = elapsed()
            except Exception as e:
                problem = exception_texts(e)
            finally:
                self._points.close_audit_issues(issues)
            problem = issues.combine(problem)

            if problem is not None:
                failure = (replay.kind.exception_status, problem_fields(problem))
            elif replay_file is not None:
                try:
                    save_outputs(self._path(replay_file), result)
                except Exception as e:
                    failure = ("REPLAY_WRITE_FAILED", {"duration": duration, **problem_fields(exception_texts(e))})
            if failure is not None:
                # Before the restore of the states, so that a broken device ends the rank before its next use.
                self._write_failure(replay, *failure, data.warnings)
        finally:
            device.set_rng_states(saved)
        if failure is not None:
            self._settle_after_failure(replay)
            return None
        return result, duration

    def _synchronize_ranks(self, replay: _Replay, step: int) -> None:
        """Do step 3 or step 5: synchronize the device and wait for the other ranks."""
        try:
            device.synchronize()
        except Exception as e:
            # The record `exception=` cannot have the keys `case` and `call` (requirements_HLS.md: HLS30).
            e.add_note(f"in step {step} of the {replay} of the case {replay.case_id} (RL65.4)")
            end_with_exception(e, self._writer)
        torch.distributed.barrier()

    def _write_failure(self, replay: _Replay, status: str, fields: dict[str, object], warnings: list[str]) -> None:
        """Write a failure status, and end the rank if the device is not usable after it (RL65.2)."""
        self._write(replay, status, fields, warnings)
        # After the record, because this can hang on a broken device.
        try:
            device.synchronize()
        except Exception as e:
            end_with_exception(e, self._writer)

    def _settle_after_failure(self, replay: _Replay) -> None:
        # A failed fidelity check does not settle the call in B: its replay of the inputs of A or
        # CALL_A_NOT_APPROPRIATE follows (HLS16).
        if replay.kind is _REPLAY_OF_A:
            self._settle(replay)

    def _settle(self, replay: _Replay) -> None:
        self._points.dumped_call_settled(replay.call_id, self._capture.dumped_paths(replay.call_id))

    def _write(
        self, replay: _Replay, status: str, fields: dict[str, object], warnings: list[str] | None = None
    ) -> None:
        """Write a status record of the call. Only the record that ends the procedure gets the `warnings`
        (requirements_FD.md: FD30.6)."""
        record = {"status": status, "case": replay.case_id, "call": replay.call_id, **fields}
        if warnings:
            record["warnings"] = warnings
        self._writer.write(record)

    def _path(self, basename: str) -> str:
        return os.path.join(self._config_dir, basename)
