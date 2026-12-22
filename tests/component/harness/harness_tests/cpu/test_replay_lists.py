import copy
import os

import pytest

from harness.replay_lists import (
    Comparison,
    ListsOfA,
    Mark,
    calls_not_found,
    calls_of_a,
    compare_replay_lists,
)
from harness.testing.import_probe import probe_imports


REPLAY_LISTS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "replay_lists.py"))
PREFIX = "RL80: the current calls of the ranks differ: "


def reason(*parts: str) -> str:
    return PREFIX + "; ".join(f"rank {rank}: {part}" for rank, part in enumerate(parts))


# compare_replay_lists()


def test_equal_lists_give_all_calls_in_order_and_no_marks():
    items = [("a1", "a"), ("b1", "b"), ("a2", "a")]

    assert compare_replay_lists([list(items), list(items)]) == Comparison(["a1", "b1", "a2"], [[], []])


def test_one_rank_gives_its_list():
    assert compare_replay_lists([[("a1", "a"), ("b1", "b")]]) == Comparison(["a1", "b1"], [[]])


@pytest.mark.parametrize("ranks", [1, 3])
def test_all_lists_empty(ranks):
    assert compare_replay_lists([[] for _ in range(ranks)]) == Comparison([], [[] for _ in range(ranks)])


def test_rank_with_empty_list_marks_each_call_of_the_other_rank_with_reason():
    result = compare_replay_lists([[("a1", "a"), ("b1", "b")], []])

    assert result == Comparison(
        [],
        [
            [
                Mark("a1", "a", reason("a1", "no current call")),
                Mark("b1", "b", reason("b1", "no current call")),
            ],
            [],
        ],
    )


def test_call_that_one_rank_does_not_have():
    result = compare_replay_lists(
        [
            [("a1", "a"), ("b1", "b")],
            [("a1", "a"), ("b1", "b")],
            [("b1", "b")],
        ]
    )

    step_reason = reason("a1", "a1", "b1")
    assert result == Comparison(
        [],
        [
            [Mark("a1", "a", step_reason), Mark("b1", "b", None)],
            [Mark("a1", "a", step_reason), Mark("b1", "b", None)],
            [Mark("b1", "b", step_reason)],
        ],
    )


def test_call_that_only_one_rank_has():
    result = compare_replay_lists(
        [
            [("z1", "z"), ("a1", "a")],
            [("a1", "a")],
            [("a1", "a")],
        ]
    )

    step_reason = reason("z1", "a1", "a1")
    assert result == Comparison(
        [],
        [
            [Mark("z1", "z", step_reason), Mark("a1", "a", None)],
            [Mark("a1", "a", step_reason)],
            [Mark("a1", "a", step_reason)],
        ],
    )


def test_missing_last_call_marks_only_the_rank_that_has_it():
    result = compare_replay_lists([[("a1", "a"), ("a2", "a")], [("a1", "a")]])

    assert result == Comparison(["a1"], [[Mark("a2", "a", reason("a2", "no current call"))], []])


def test_two_calls_in_different_orders_on_two_ranks():
    result = compare_replay_lists([[("a1", "a"), ("b1", "b")], [("b1", "b"), ("a1", "a")]])

    step_reason = reason("a1", "b1")
    assert result == Comparison(
        [],
        [
            [Mark("a1", "a", step_reason), Mark("b1", "b", None)],
            [Mark("b1", "b", step_reason), Mark("a1", "a", None)],
        ],
    )


def test_interleaved_cases_are_marked_in_list_order_and_matching_call_follows_into_final():
    # A walk case by case would group the marks by case, for example a1, a2, b1, b2 on rank 0: the marks must
    # follow the order of the list.
    result = compare_replay_lists(
        [
            [("a1", "a"), ("b1", "b"), ("a2", "a"), ("b2", "b"), ("c1", "c")],
            [("b1", "b"), ("a1", "a"), ("b2", "b"), ("a2", "a"), ("c1", "c")],
        ]
    )

    step_reason = reason("a1", "b1")
    assert result == Comparison(
        ["c1"],
        [
            [
                Mark("a1", "a", step_reason),
                Mark("b1", "b", None),
                Mark("a2", "a", None),
                Mark("b2", "b", None),
            ],
            [
                Mark("b1", "b", step_reason),
                Mark("a1", "a", None),
                Mark("b2", "b", None),
                Mark("a2", "a", None),
            ],
        ],
    )


def test_calls_of_step_cases_already_in_final_keep_their_place_and_later_calls_get_marks():
    result = compare_replay_lists(
        [
            [("a1", "a"), ("a2", "a"), ("c1", "c"), ("a3", "a")],
            [("a1", "a"), ("b1", "b"), ("a2", "a"), ("c1", "c")],
        ]
    )

    step_reason = reason("a2", "b1")
    assert result == Comparison(
        ["a1", "c1"],
        [
            [Mark("a2", "a", step_reason), Mark("a3", "a", None)],
            [Mark("b1", "b", step_reason), Mark("a2", "a", None)],
        ],
    )


def test_case_gets_marks_only_because_of_current_call_of_another_rank():
    # The example of instance_a_6_5.md: 6.5.2 (HL50): case b has no problem of its own.
    result = compare_replay_lists(
        [
            [("a1", "a"), ("a2", "a"), ("b1", "b")],
            [("a1", "a"), ("b1", "b")],
        ]
    )

    step_reason = reason("a2", "b1")
    assert result == Comparison(
        ["a1"],
        [
            [Mark("a2", "a", step_reason), Mark("b1", "b", None)],
            [Mark("b1", "b", step_reason)],
        ],
    )


def test_reason_text_names_current_call_of_each_rank_in_rank_order():
    result = compare_replay_lists([[("a1", "a"), ("a2", "a")], [("a1", "a")]])

    assert (
        result.marks[0][0].reason == "RL80: the current calls of the ranks differ: rank 0: a2; rank 1: no current call"
    )


def test_steps_compare_only_call_identifiers():
    assert compare_replay_lists([[("x1", "a")], [("x1", "b")]]) == Comparison(["x1"], [[], []])


def test_each_mismatch_step_marks_current_call_first_and_only_it_with_reason():
    result = compare_replay_lists(
        [
            [("a1", "a"), ("a2", "a"), ("b1", "b"), ("c1", "c"), ("c2", "c")],
            [("a1", "a"), ("b1", "b"), ("a2", "a"), ("d1", "d"), ("c2", "c")],
        ]
    )

    first_reason = reason("a2", "b1")
    second_reason = reason("c1", "d1")
    assert first_reason != second_reason
    assert result == Comparison(
        ["a1"],
        [
            [
                Mark("a2", "a", first_reason),
                Mark("b1", "b", None),
                Mark("c1", "c", second_reason),
                Mark("c2", "c", None),
            ],
            [
                Mark("b1", "b", first_reason),
                Mark("a2", "a", None),
                Mark("d1", "d", second_reason),
                Mark("c2", "c", None),
            ],
        ],
    )


def test_empty_lists_raise_value_error():
    with pytest.raises(ValueError):
        compare_replay_lists([])


def test_call_twice_in_one_list_raises_value_error():
    with pytest.raises(ValueError):
        compare_replay_lists([[("a1", "a")], [("a1", "a"), ("b1", "b"), ("a1", "c")]])


# calls_of_a()


def test_calls_of_a_when_all_ranks_dumped_all_calls():
    assert calls_of_a(["c1", "c2"], [(["c1", "c2"], []), (["c2", "c1"], [])]) == (["c1", "c2"], {})


def test_calls_of_a_with_rank_without_dumped():
    assert calls_of_a(["c1", "c2"], [(["c1", "c2"], []), (["c2"], [])]) == (["c2"], {"c1": ([1], [])})


def test_calls_of_a_with_rank_with_case_calls_mismatch():
    assert calls_of_a(["c1", "c2"], [(["c1", "c2"], ["c1"]), (["c1", "c2"], [])]) == (["c2"], {"c1": ([], [0])})


def test_calls_of_a_with_both_reasons_for_one_call_gives_ranks_in_ascending_order():
    a_rank_calls = [
        (["c1"], ["c1"]),
        ([], []),
        (["c1"], ["c1"]),
        ([], []),
        (["c1"], []),
    ]

    assert calls_of_a(["c1"], a_rank_calls) == ([], {"c1": ([1, 3], [0, 2])})


def test_calls_of_a_keeps_order_of_final_replay_list_in_both_results():
    calls, not_appropriate = calls_of_a(
        ["c3", "c1", "c4", "c2"],
        [(["c1", "c2", "c4"], ["c1"]), (["c4", "c2", "c1"], [])],
    )

    assert calls == ["c4", "c2"]
    assert list(not_appropriate.items()) == [("c3", ([0, 1], [])), ("c1", ([], [0]))]


def test_calls_of_a_with_empty_ranks_raises_value_error():
    with pytest.raises(ValueError):
        calls_of_a(["c1"], [])


# calls_not_found()


def test_calls_not_found_keeps_order_of_dumped_of_a():
    dumped_of_a = [("c3", "a"), ("c1", "b"), ("c2", "a")]

    assert calls_not_found(dumped_of_a, set(), set()) == dumped_of_a


def test_calls_not_found_skips_recorded_calls_also_open_ones():
    # A call that stays open in B has ABOUT_TO_START, so it is in `recorded_calls` (instance_a_6_4.md: 6.4.3.1).
    dumped_of_a = [("c1", "a"), ("open", "a"), ("c2", "b")]

    assert calls_not_found(dumped_of_a, {"c1", "open"}, set()) == [("c2", "b")]


def test_calls_not_found_skips_calls_of_cases_with_case_level_status():
    dumped_of_a = [("c1", "a"), ("c2", "b"), ("c3", "a")]

    assert calls_not_found(dumped_of_a, set(), {"a"}) == [("c2", "b")]


def test_calls_not_found_with_call_twice_raises_value_error():
    with pytest.raises(ValueError):
        calls_not_found([("c1", "a"), ("c1", "b")], set(), set())


# The functions of B together (RL80).


def test_call_that_a_marked_with_mismatch_and_b_did_not_make():
    # Rank 0 of A dumped c1 and marked it CASE_CALLS_MISMATCH; B made only c2.
    a_rank_calls = [(["c1", "c2"], ["c1"]), (["c1", "c2"], [])]

    calls, not_appropriate = calls_of_a(["c2"], a_rank_calls)

    assert calls == ["c2"]
    assert not_appropriate == {}
    assert calls_not_found([("c1", "a"), ("c2", "b")], {"c2"}, set()) == [("c1", "a")]


def test_lists_of_a_holds_its_fields():
    # instance_a_6_4.md: 6.4.6. No function of the module returns it.
    lists = ListsOfA(calls=["c1"], not_appropriate={"c2": ([0], [1])}, not_found=[("c3", "a")])

    assert (lists.calls, lists.not_appropriate, lists.not_found) == (["c1"], {"c2": ([0], [1])}, [("c3", "a")])


# Purity (instance_a_6_2.md: 6.2.6) and imports.


def change_containers(value):
    """Add an item to each list and each dict in ``value``, a result of a function of the module."""
    if isinstance(value, Comparison):
        change_containers([value.final, value.marks])
    elif isinstance(value, (list, tuple, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            change_containers(item)
        if isinstance(value, list):
            value.append("added")
        elif isinstance(value, dict):
            value["added"] = None


@pytest.mark.parametrize(
    ("function", "arguments", "expected"),
    [
        (
            compare_replay_lists,
            ([[("a1", "a"), ("b1", "b")], [("a1", "a")]],),
            Comparison(["a1"], [[Mark("b1", "b", reason("b1", "no current call"))], []]),
        ),
        (calls_of_a, (["c1", "c2"], [(["c1", "c2"], ["c1"]), (["c2"], [])]), (["c2"], {"c1": ([1], [0])})),
        (calls_not_found, ([("c1", "a"), ("c2", "b"), ("c3", "c")], {"c1"}, {"b"}), [("c3", "c")]),
    ],
)
def test_functions_keep_their_inputs_and_give_independent_results(function, arguments, expected):
    before = copy.deepcopy(arguments)

    first, second = function(*arguments), function(*arguments)
    assert first == second == expected
    assert arguments == before

    # A change of one result changes neither the inputs nor the other result. A later call changes no earlier result.
    change_containers(first)
    assert arguments == before
    assert second == expected
    changed = copy.deepcopy(first)
    assert function(*arguments) == expected
    assert (first, second) == (changed, expected)


def test_import_replay_lists_is_isolated_in_fresh_interpreter():
    probe = probe_imports("harness.replay_lists")

    assert probe.files["harness.replay_lists"] == REPLAY_LISTS_PATH
    assert probe.loaded("torch", "xfuser", "pytest") == []
    # No other harness module: this also excludes the rank log code (instance_a_2_3.md: 2.3).
    assert probe.submodules("harness") == ["harness.replay_lists"]
