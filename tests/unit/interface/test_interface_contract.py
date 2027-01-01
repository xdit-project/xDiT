"""Model interfaces: description, documentation checks, and the registered v2 models."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import List, Literal, Optional

import pytest
from pydantic import Field, ValidationError

from xfuser.interface.contract import ModelInterface, OutputSpec, describe, documentation_problems
from xfuser.interface.fields import ArrayInput, ImageInput, array_field
from xfuser.interface.outputs import TextOutput, TrajectoryOutput
from xfuser.interface.request import Request


class Documented(Request):
    """A documented request."""

    history: ArrayInput = array_field("Past positions.", shape=(16, 3), unit="m", frame="ego at t0")
    note: str = Field("", description="Free text.")


class Undocumented(Request):
    """Has gaps."""

    history: ArrayInput
    note: str = ""


def _interface(request_type):
    return ModelInterface(
        summary="Plans a trajectory.",
        request_type=request_type,
        outputs=(OutputSpec("trajectory", TrajectoryOutput, "Planned poses."),),
    )


def test_documented_interface_has_no_problems():
    assert documentation_problems(_interface(Documented)) == []


def test_gaps_are_reported():
    problems = documentation_problems(_interface(Undocumented))
    assert "request.history: no description" in problems
    assert "request.history: array field without array_field() shape and unit" in problems
    assert "request.note: no description" in problems


class NestedArrays(Request):
    """Has a list of arrays without facts."""

    tracks: Optional[List[ArrayInput]] = Field(None, description="Tracks.")


def test_arrays_inside_lists_and_optionals_need_array_field():
    problems = documentation_problems(_interface(NestedArrays))
    assert problems == ["request.tracks: array field without array_field() shape and unit"]


def test_sessions_need_both_types():
    with pytest.raises(ValueError, match="both session_type and step_type"):
        ModelInterface(summary="x", request_type=Documented, outputs=(), step_type=Documented)


def test_describe_lists_fields_facts_and_outputs():
    class Model:
        interface = ModelInterface(
            summary="Plans a trajectory.",
            request_type=Documented,
            outputs=(
                OutputSpec("trajectory", TrajectoryOutput, "Planned poses."),
                OutputSpec("reasoning", TextOutput, "Why.", optional=True),
            ),
        )

    text = describe("test/planner", Model)

    assert "history: array  (required)" in text
    assert "shape (16, 3), unit m, frame ego at t0" in text
    assert "note: str  (default '')" in text
    assert "reasoning: text, optional" in text


class Pick(Request):
    """Pick a target."""

    target: int | str = Field(description="Index or name of the target.")
    image: ImageInput | None = Field(None, description="Image of the target.")


def test_describe_names_union_types_and_the_supported_parallel_options():
    class Model:
        interface = _interface(Pick)
        capabilities = SimpleNamespace(ulysses_degree=True, data_parallel_degree=True)

    text = describe("test/picker", Model)

    assert "target: int | str  (required)" in text
    assert "image: image | None  (default None)" in text
    # A v2 deployment refuses data_parallel_degree above 1, so describe does not offer it.
    assert "Parallel options (parallel section of the config): ulysses_degree\n" in text


def _registered_v2_models():
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    unique = {}
    for name, model_cls in MODEL_REGISTRY.items():
        if 2 in model_cls.config_versions:
            unique.setdefault(model_cls, name)
    return [pytest.param(cls, id=name) for cls, name in unique.items()]


@pytest.mark.parametrize("model_cls", _registered_v2_models())
def test_registered_v2_model_is_documented_and_its_example_is_valid(model_cls):
    from xfuser.engine.plan import build_plan

    assert documentation_problems(model_cls.interface) == []
    model_cls.options_type.model_validate({})
    with tempfile.TemporaryDirectory() as directory:
        data = model_cls.example_request(Path(directory))
        plan = build_plan(data, model_cls.interface, base_dir=directory)
    assert plan.calls() >= 1


class Walk(Request):
    """Walk somewhere."""

    task: Literal["walk"] = Field(description="Task.")
    steps: int = Field(description="Steps to take.")


class Look(Request):
    """Look at something."""

    task: Literal["look"] = Field(description="Task.")
    target: str = Field(description="What to look at.")


def test_task_field_selects_the_request_type():
    interface = ModelInterface(summary="x", request_type=(Walk, Look), outputs=())

    assert isinstance(interface.parse_request({"task": "look", "target": "door"}), Look)
    assert isinstance(interface.parse_request({"task": "walk", "steps": 3}), Walk)
    with pytest.raises(ValueError, match=r"task: expected one of \['look', 'walk'\], got 'run'"):
        interface.parse_request({"task": "run"})
    for bad_task in ([], {}):
        with pytest.raises(ValueError, match=r"task: expected one of \['look', 'walk'\]"):
            interface.parse_request({"task": bad_task})
    with pytest.raises(ValidationError, match="target"):
        interface.parse_request({"task": "look"})
    schema = interface.json_schemas()["request"]
    assert schema["discriminator"]["propertyName"] == "task"
    assert set(interface.request_types()) == {"request walk", "request look"}
    assert "Request, task 'walk'" in describe("test/walker", type("M", (), {"interface": interface}))


def test_task_variant_needs_a_literal_task_field():
    with pytest.raises(TypeError, match="task: Literal"):
        ModelInterface(summary="x", request_type=(Walk, Documented), outputs=())


class WalkFaster(Request):
    """Walk faster."""

    task: Literal["walk"] = Field(description="Task.")
    speed: float = Field(description="Speed.")


def test_task_names_are_unique_and_a_task_tuple_is_not_empty():
    with pytest.raises(ValueError, match=r"Task names repeat: \['walk'\]"):
        ModelInterface(summary="x", request_type=(Walk, Look, WalkFaster), outputs=())
    with pytest.raises(ValueError, match="at least one request type"):
        ModelInterface(summary="x", request_type=(), outputs=())
