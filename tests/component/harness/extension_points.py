"""`ExtensionPoints`: the steps of the rank program where B adds or changes work (instance_a_2_4.md: 2.4).

The base class of `InstanceB` is not in `instance_rank.py`, because no module can import that file: it runs as
`__main__`, and an import would run it a second time (instance_a_2_3.md: 2.3.2). The rank imports this module before
`process_setup()`, so it imports no torch and no xfuser (instance_a_2_3.md: 2.3.3).
"""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

from harness.rank_input import RankInput
from harness.replay_lists import ListsOfA
from harness.support import SupportFacts


# `eq=False`: B keeps the open objects in a list and removes one by identity. Two objects without issues would be equal.
@dataclass(eq=False)
class AuditIssues:
    """The audit issues (requirements_IB.md: IB35) of one captured call, of one replay, or of the code outside of the
    captured calls.

    It holds only texts. An exception object would keep the tensors of the checked operation in memory
    (_facts/stored-exception-keeps-locals.md).
    """

    count: int = 0
    first: str | None = None
    first_traceback: str | None = None

    def add(self, text: str, traceback_text: str | None) -> None:
        """Count one issue. Only the first one keeps its texts.

        `text` is `<operation>: <type>: <message>`. `traceback_text` is `None` if the format of the traceback failed.
        """
        self.count += 1
        if self.count == 1:
            self.first, self.first_traceback = text, traceback_text

    def combine(self, problem: tuple[str, str | None] | None) -> tuple[str, str | None] | None:
        """Return the texts for `reason=` and `traceback=` from the issues and from another problem of the same code.

        `problem` and the result are `(reason, traceback_text)`, or `None` if there is no problem. If there are issues
        and a problem, the reason names both, and the traceback is the one of the problem, also if that is `None`:
        a reader would take the traceback of the issue for the one of the problem.
        """
        if self.count == 0:
            return problem
        text = f"dtype audit: {self.count} issue(s), first: {self.first}"
        if problem is None:
            return text, self.first_traceback
        reason, traceback_text = problem
        return f"{reason}; {text}", traceback_text


class ExtensionPoints:
    """The extension points with the behavior of A. `InstanceB` overrides them with the work of B.

    The rank program calls the methods at fixed places and has no checks of the instance (instance_a_2_4.md: 2.4.1).
    The docstring of each method gives the place of the call and the contract for B; the code does what A does.

    An exception of a method ends the rank, with two differences (instance_a_2_4.md: 2.4.2). An `Exception` of
    `cast_inputs_of_a()` gives REPLAY_CAST_FAILED to the call. In a replay, an `Exception` of
    `model_execution_context()`, or of the start or the end of its context manager, gives FIDELITY_EXCEPTION or
    REPLAY_EXCEPTION to the call.
    """

    def __init__(self, rank_input: RankInput) -> None:
        self._rank_input = rank_input

    def process_setup(self) -> None:
        """Prepare the process, as the first step of phase=initialization.

        The rank has imported no torch and no xfuser before this call. B blocks the vendor packages
        (requirements_IB.md: IB10.4) and sets the matmul precision (IB10.1).
        """

    def pre_build_support_reasons(self, actual: dict[str, Any], facts: SupportFacts) -> list[str]:
        """Return the additional reasons of B for UNSUPPORTED that the runner flags alone show.

        The rank calls it directly after `parse_flags()` and before `build_runner()`, thus before the validation of
        xDiT can fail for the same cause. `actual` is `vars()` of the parsed flags, and `facts` is
        `pre_build_support_facts(actual)`. B returns the reasons of requirements_IB.md: IB80 for the attention backends
        that the flags select.
        """
        return []

    def support_reasons(self, config: Any, facts: SupportFacts) -> list[str]:
        """Return the additional reasons of B for UNSUPPORTED that the built runner shows.

        The rank calls it after `build_runner()`. `config` is `runner.config`, and `facts` is `support_facts(config)`.
        B returns the reasons of requirements_IB.md: IB80, also for the attention backends that the model selected by
        default.
        """
        return []

    def after_load(self, runner: Any) -> None:
        """Change the loaded model, at the end of phase=loading.

        The rank calls it after the check of the rank numbers and the world size and after `device.configure_mode()`.
        B casts the model to the reference dtype (requirements_IB.md: IB20).
        """

    def model_execution_context(self) -> AbstractContextManager[object]:
        """Return the context manager for the execution of the model or of a component.

        The rank enters it only around `runner.run(input_args)` and around the call of the target in a replay
        (requirements_RL.md: RL100.4). B enables the dtype audit in it (requirements_IB.md: IB30). The audit must not
        cover other code, because it would also report the operations of the harness
        (_facts/dispatch-mode-harness-ops.md). An audit issue does not leave the context manager: it goes to the open
        objects of `open_audit_issues()`. A failure to start or to stop the audit raises.
        """
        return nullcontext()

    def pause_audit(self) -> AbstractContextManager[object]:
        """Return the context manager for the work of the harness inside `runner.run()`.

        `Capture.call_started()` and `Capture.call_ended()` enter it around their work, for example saves and
        synchronizations. B suspends the warnings of requirements_IB.md: IB30 in it. The context manager must be
        re-entrant.
        """
        return nullcontext()

    def open_audit_issues(self, what: str) -> AuditIssues:
        """Return a new object that collects the audit issues until `close_audit_issues()` gets it.

        `run_phase()` calls it for the code outside of the captured calls, `Capture.call_started()` for its call, and
        the procedure of a replay for its replay. `what` names this code in the messages on stderr, for example
        `call pipe.vae:1`.

        Several objects can be open, because captured calls can be nested. B adds each issue to all of them, but to the
        one that was opened first only if no other one is open: in the pipeline run, that one is for the code outside
        of the captured calls (requirements_IB.md: IB35.2).
        """
        return AuditIssues()

    def close_audit_issues(self, issues: AuditIssues) -> None:
        """End the collection in `issues`, an open object of `open_audit_issues()`. The caller then reads it.

        If the object has issues, B prints their total number to stderr, with the rank and the `what` of the object
        (requirements_IB.md: IB35.4). It ignores an error of this print, because an audit issue must not end the rank.
        """

    def after_run_shared(self, rank: int) -> tuple[object, object]:
        """Return `(shared_value, local_state)`, before the gather of requirements_RL.md: RL80.

        `rank` is `int(LOCAL_RANK)`. `shared_value` goes to all ranks through the gather, so pickle must be able to save
        it. `local_state` stays in this rank and goes to `lists_of_a()`. B reads the rank log of rank `rank` of A:
        `shared_value` holds the call identifiers with DUMPED and those with CASE_CALLS_MISMATCH, and `local_state`
        holds the `(call_id, case_id)` items of the DUMPED records in file order (instance_a_6_4.md: 6.4.1).
        """
        return None, None

    def lists_of_a(
        self,
        final_replay_list: list[str],
        gathered_shared: list[object],
        local_state: object,
        recorded_calls: set[str],
        case_level_cases: set[str],
    ) -> ListsOfA:
        """Return the lists for the calls of A, after the CASE_CALLS_MISMATCH records.

        `gathered_shared` holds the `shared_value` of `after_run_shared()` of each rank, in rank order, and
        `local_state` is the second result of that method in this rank. `recorded_calls` holds the calls that have a
        record in the rank log of this rank, and `case_level_cases` holds the cases that have a case-level status in it.
        B returns the list of A's calls, the calls for CALL_A_NOT_APPROPRIATE and the calls for CALL_A_NOT_FOUND
        (instance_a_6_4.md: 6.4.2).
        """
        return ListsOfA([], {}, [])

    def dumped_call_settled(self, call_id: str, paths: tuple[str, ...]) -> None:
        """React to a record that settles a DUMPED call of B (requirements_HLS.md: HLS16).

        The rank calls it directly after CASE_CALLS_MISMATCH, REPLAYED and CALL_A_NOT_APPROPRIATE. After a failure
        status of a replay of A's inputs, it calls it only after the device synchronization of
        requirements_RL.md: RL65.2. The statuses of the fidelity check, which settle a call in A, cause no call of this
        method. `paths` holds the absolute paths of the data files of the DUMPED record. B deletes these files (RL120).
        """

    def cast_inputs_of_a(self, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        """Return the inputs for a replay of A's inputs, after their read (requirements_RL.md: RL100.2).

        `args` and `kwargs` are the inputs of A from the read. B casts them to the reference dtype
        (requirements_IB.md: IB18) and keeps their memory layout (requirements_FD.md: FD30.1). The contract:

        1. The method does not mutate `args`, `kwargs` or the objects in them.
        2. The result has the structure of `args` and `kwargs`. An object that they contain several times is one object
           in the result.
        3. Each tensor that the method does not cast stays the same object. `alignment_warnings()` identifies the
           tensors of the cast by this rule (instance_a_7_5.md: 7.5). A cast tensor in a mutated container of `args` or
           `kwargs` would look like a tensor of the read, and its alignment would be checked by mistake.

        A never calls this method, because its list of A's calls is empty (instance_a_7_1.md: 7.1.4).
        """
        return args, kwargs
