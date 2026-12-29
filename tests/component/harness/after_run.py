"""phase=after_run of the rank: the records about missing calls and the lists of calls for phase=replay
(instance_a_6_1.md: 6.1).

This module imports no pytest (instance_a_2_3.md: 2.3).
"""

import torch

from harness.capture import Capture
from harness.extension_points import ExtensionPoints
from harness.rank_log import RankLogWriter
from harness.replay_lists import compare_replay_lists


def after_run_phase(
    capture: Capture,
    unresolvable_cases: set[str],
    points: ExtensionPoints,
    writer: RankLogWriter,
    rank: int,
    world_size: int,
) -> tuple[list[str], list[str], dict[str, tuple[list[int], list[int]]]]:
    """Agree with the other ranks on the calls to replay, and record the calls and cases that get no replay.

    The caller has already written `phase=after_run`. All ranks of the default process group must call the function,
    because it runs a collective. `capture` has its state after the run, and `unresolvable_cases` holds the cases with
    UNRESOLVABLE_PATH. `rank` and `world_size` are those of the default process group.

    Return the final replay list, the list of A's calls, and the calls for CALL_A_NOT_APPROPRIATE with their
    `(missing_dumped_ranks, mismatched_ranks)`. All three are the same on all ranks. In A, the last two are empty.

    An exception of a step passes to the caller and must end the rank.
    """
    for case_id in capture.unseen_cases:
        writer.write({"status": "NOT_REACHED", "case": case_id})

    replay_items = [(call_id, capture.call_to_case[call_id]) for call_id in capture.replay_list]
    local_shared, local_state = points.after_run_shared(rank)
    # One gather for both values, because requirements_RL.md: RL80 permits only one.
    gathered = [None] * world_size
    torch.distributed.all_gather_object(gathered, (replay_items, local_shared))

    comparison = compare_replay_lists([items for items, _ in gathered])
    for mark in comparison.marks[rank]:
        record = {"status": "CASE_CALLS_MISMATCH", "case": mark.case_id, "call": mark.call_id}
        if mark.reason is not None:
            record["reason"] = mark.reason
        writer.write(record)
        points.dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))

    lists = points.lists_of_a(
        comparison.final,
        [shared for _, shared in gathered],
        local_state,
        # Not the replay list: a call that raised or is UNSUPPORTED also has a record, so this rank did make it.
        recorded_calls=set(capture.call_to_case),
        case_level_cases=unresolvable_cases.union(capture.unseen_cases),
    )
    # No `dumped_call_settled()` here: this rank did not make these calls, so it has no files of them.
    for call_id, case_id in lists.not_found:
        writer.write({"status": "CALL_A_NOT_FOUND", "case": case_id, "call": call_id})
    return comparison.final, lists.calls, lists.not_appropriate
