"""Pure functions of RL80: the comparison of the replay lists and the lists of A's calls (instance_a.md, 6.2, 6.4).

The steps with the gather and the records are in `after_run.py`; this module holds only pure functions, so the harness
tests can check the many edge cases of RL80 without ranks (instance_a.md, section 6.2.6). For the same reason it
depends on no rank log code and no pytest (instance_a.md, section 2.3). The rank imports it before `process_setup()`
through `extension_points.py`, so it imports no torch and no xfuser (instance_a.md, sections 2.3.3 and 6.4.6).
"""

from dataclasses import dataclass
import heapq


@dataclass(frozen=True)
class Mark:
    """A CASE_CALLS_MISMATCH mark of one call of a rank (instance_a.md, section 6.2.2.2).

    `reason` is `None` for every mark of a step except the mark of the current call of the rank.
    """

    call_id: str
    case_id: str
    reason: str | None


@dataclass(frozen=True)
class Comparison:
    """The result of `compare_replay_lists()` (instance_a.md, section 6.2.2).

    `final` is the final replay list. `marks[i]` holds the marks of the calls of rank i, in the order in which rank i
    writes them (instance_a.md, section 6.3).
    """

    final: list[str]
    marks: list[list[Mark]]


@dataclass(frozen=True)
class ListsOfA:
    """The lists of B for the calls of A (instance_a.md, sections 6.4.2 and 6.4.6).

    `calls` is the list of A's calls; `not_appropriate` maps each call for CALL_A_NOT_APPROPRIATE to
    `(missing_dumped_ranks, mismatched_ranks)`; `not_found` holds the `(call_id, case_id)` items for CALL_A_NOT_FOUND.
    """

    calls: list[str]
    not_appropriate: dict[str, tuple[list[int], list[int]]]
    not_found: list[tuple[str, str]]


def compare_replay_lists(lists: list[list[tuple[str, str]]]) -> Comparison:
    """Run the steps of RL80 on the replay lists of all ranks (instance_a.md, section 6.2).

    `lists[i]` holds the `(call_id, case_id)` items of rank i in the order of its replay list. Raises `ValueError` if
    `lists` is empty or if a `call_id` occurs more than once in one `lists[i]`. Every rank that calls the function with
    the same `lists` gets the same result.
    """
    if not lists:
        raise ValueError("compare_replay_lists() needs the replay lists of at least one rank")
    for rank, items in enumerate(lists):
        _check_unique_calls(f"the replay list of rank {rank}", items)
    case_positions = [_case_positions(items) for items in lists]

    final: list[str] = []
    in_final: set[str] = set()
    marked = [[False] * len(items) for items in lists]
    marks: list[list[Mark]] = [[] for _ in lists]
    # `pos[i]` only advances: an item before it is in `final` or marked. A call enters `final` only as the current
    # call of every rank, so no item after `pos[i]` is in `final`. This keeps the search of the current calls linear
    # (instance_a.md, section 6.2.5.5).
    pos = [0] * len(lists)

    while True:
        current: list[tuple[str, str] | None] = []
        for rank, items in enumerate(lists):
            p = pos[rank]
            while p < len(items) and (marked[rank][p] or items[p][0] in in_final):
                p += 1
            pos[rank] = p
            current.append(items[p] if p < len(items) else None)

        if all(item is None for item in current):
            return Comparison(final, marks)

        first = current[0]
        if first is not None and all(item is not None and item[0] == first[0] for item in current):
            final.append(first[0])
            in_final.add(first[0])
            continue

        reason = _mismatch_reason(current)
        step_cases = {item[1] for item in current if item is not None}
        for rank, items in enumerate(lists):
            # Merging the ascending positions of the step's cases gives the order of `lists[i]` even when the cases
            # interleave; walking case by case would group the marks by case (instance_a.md, section 6.2.5.5). The
            # current call of the rank is its first item that is not in `final` and has no mark, and its case is in
            # `step_cases`, so it is the first position that the filter below keeps: its mark comes first and is
            # the only one with the reason (instance_a.md, section 6.3.2). The iteration order of the set `step_cases`
            # depends on the hash seed of the process, which can differ between ranks; the merge makes the marks
            # independent of it, so all ranks get the same result (instance_a.md, section 6.2.5.1).
            positions = (case_positions[rank][case] for case in step_cases if case in case_positions[rank])
            for p in heapq.merge(*positions):
                call_id, case_id = items[p]
                if marked[rank][p] or call_id in in_final:
                    continue
                marked[rank][p] = True
                marks[rank].append(Mark(call_id, case_id, reason if p == pos[rank] else None))


def calls_of_a(
    final_replay_list: list[str], a_rank_calls: list[tuple[list[str], list[str]]]
) -> tuple[list[str], dict[str, tuple[list[int], list[int]]]]:
    """Split the final replay list of B by the records of the ranks of A (instance_a.md, section 6.4.2.1).

    `a_rank_calls[r]` is `(dumped_ids, mismatched_ids)` of rank r of A. The first result holds, in the order of
    `final_replay_list`, the calls that every rank of A dumped and no rank of A marked with CASE_CALLS_MISMATCH. The
    second result maps each other call, in the order of `final_replay_list`, to `(missing_dumped_ranks,
    mismatched_ranks)`, each in ascending order. Raises `ValueError` if `a_rank_calls` is empty.
    """
    if not a_rank_calls:
        raise ValueError("calls_of_a() needs the calls of at least one rank of A")
    rank_sets = [(set(dumped_ids), set(mismatched_ids)) for dumped_ids, mismatched_ids in a_rank_calls]

    calls: list[str] = []
    not_appropriate: dict[str, tuple[list[int], list[int]]] = {}
    for call_id in final_replay_list:
        missing_dumped = [rank for rank, (dumped, _) in enumerate(rank_sets) if call_id not in dumped]
        mismatched = [rank for rank, (_, mismatches) in enumerate(rank_sets) if call_id in mismatches]
        if missing_dumped or mismatched:
            not_appropriate[call_id] = (missing_dumped, mismatched)
        else:
            calls.append(call_id)
    return calls, not_appropriate


def calls_not_found(
    dumped_of_a: list[tuple[str, str]], recorded_calls: set[str], case_level_cases: set[str]
) -> list[tuple[str, str]]:
    """Return the calls for CALL_A_NOT_FOUND (instance_a.md, section 6.4.2.2).

    `dumped_of_a` holds the `(call_id, case_id)` items of the DUMPED records of one rank of A, in file order. The result
    holds, in that order, the items whose call is not in `recorded_calls` and whose case is not in `case_level_cases`.
    Raises `ValueError` if a `call_id` occurs more than once in `dumped_of_a`.
    """
    _check_unique_calls("dumped_of_a", dumped_of_a)
    return [
        (call_id, case_id)
        for call_id, case_id in dumped_of_a
        if call_id not in recorded_calls and case_id not in case_level_cases
    ]


def _case_positions(items: list[tuple[str, str]]) -> dict[str, list[int]]:
    """Map each case of `items` to the ascending positions of its items."""
    positions: dict[str, list[int]] = {}
    for p, (_, case_id) in enumerate(items):
        positions.setdefault(case_id, []).append(p)
    return positions


def _check_unique_calls(where: str, items: list[tuple[str, str]]) -> None:
    seen: set[str] = set()
    for call_id, _ in items:
        if call_id in seen:
            raise ValueError(f"the call {call_id!r} occurs more than once in {where}")
        seen.add(call_id)


def _mismatch_reason(current: list[tuple[str, str] | None]) -> str:
    """Build the `reason=` text of a mismatch step (instance_a.md, section 6.2.4)."""
    parts = (f"rank {rank}: {item[0] if item is not None else 'no current call'}" for rank, item in enumerate(current))
    return "RL80: the current calls of the ranks differ: " + "; ".join(parts)
