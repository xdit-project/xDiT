"""Request files for xdit run: single requests, lists and session episodes."""

import pytest
from pydantic import Field

from xfuser.engine.plan import build_plan, fresh_session_ids
from xfuser.interface.contract import ModelInterface
from xfuser.interface.fields import ArrayInput, array_field
from xfuser.interface.request import Request


class Observe(Request):
    """One observation."""

    state: ArrayInput = array_field("Current state.", shape=(2,), unit="1")


class Options(Request):
    """Session options."""

    gain: float = Field(1.0, description="Gain applied to every action.")


INTERFACE = ModelInterface(
    summary="Echoes the state as an action.",
    request_type=Observe,
    outputs=(),
    session_type=Options,
    step_type=Observe,
)


def test_request_file_forms_become_commands():
    single = build_plan({"state": [0, 1]}, INTERFACE)
    several = build_plan([{"state": [0, 1]}, {"state": [1, 0]}], INTERFACE)
    episode = build_plan({"session": {"gain": 2}, "steps": [{"state": [0, 1]}, {"state": [1, 1]}]}, INTERFACE)

    assert [type(entry).__name__ for entry in single.entries] == ["Infer"]
    assert several.calls() == 2
    commands = [type(command).__name__ for command in episode.entries[0]]
    assert commands == ["OpenSession", "Step", "Step", "CloseSession"]
    assert episode.calls() == 2
    again = fresh_session_ids(episode)
    assert again.entries[0][0].session_id != episode.entries[0][0].session_id
    assert len({command.session_id for command in again.entries[0]}) == 1


def test_episode_needs_a_model_with_sessions():
    stateless = ModelInterface(summary="x", request_type=Observe, outputs=())
    with pytest.raises(ValueError, match="has no sessions"):
        build_plan({"steps": [{"state": [0, 1]}]}, stateless)


def test_invalid_request_names_the_field():
    with pytest.raises(ValueError, match="state"):
        build_plan({"state": [0, 1, 2]}, INTERFACE)
