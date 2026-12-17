"""Profiler stepping in InferenceEngine and _drive: empty outputs do not advance the profiler schedule."""

import json

import pytest
from pydantic import Field

from xfuser.config.v2.schema import load_config
from xfuser.engine import engine as engine_module
from xfuser.engine import run as run_module
from xfuser.engine.engine import CloseSession, Infer, InferenceEngine, OpenSession, StartProfiler, Step
from xfuser.engine.plan import build_plan
from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.outputs import ModelOutput, TextOutput
from xfuser.interface.request import Request
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY, ModelSettings
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

MODEL_NAME = "test/history-stepper"


class StepInput(Request):
    """One step that may only record history."""

    emit: bool = Field(True, description="Whether this call produces output.")


class SessionOptions(Request):
    """Empty session options."""


class HistoryStepper(xFuserInterfaceModel):
    """Returns empty ModelOutput when emit is False and a text item when emit is True."""

    interface = ModelInterface(
        summary="Test model with history-only steps.",
        request_type=StepInput,
        outputs=(OutputSpec("note", TextOutput, "Note.", optional=True),),
        session_type=SessionOptions,
        step_type=StepInput,
    )
    settings = ModelSettings(model_name=MODEL_NAME, output_name="history")

    def _load_model(self):
        return None

    def infer(self, request):
        return ModelOutput(items=[TextOutput("note", "ok")]) if request.emit else ModelOutput()

    def open_session(self, options):
        return []

    def step(self, state, request):
        state.append(request.emit)
        return ModelOutput(items=[TextOutput("note", f"step {len(state)}")]) if request.emit else ModelOutput()

    @classmethod
    def example_request(cls, directory):
        return {"emit": True}


class _StubProfiler:
    def __init__(self):
        self.started = False
        self.steps = 0

    def start(self):
        self.started = True

    def step(self):
        self.steps += 1


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, MODEL_NAME, HistoryStepper)
    monkeypatch.setattr(engine_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(run_module.torch.cuda, "is_available", lambda: False)


def _engine(tmp_path, run_options=None):
    config = load_config(
        {
            "model": MODEL_NAME,
            "run": {"output_directory": str(tmp_path / "out"), **(run_options or {})},
        }
    )
    engine = InferenceEngine(config)
    engine.model = HistoryStepper(engine.args)
    return engine


def test_profiler_steps_only_for_non_empty_outputs(tmp_path):
    engine = _engine(tmp_path)
    profiler = _StubProfiler()
    engine.attach_profiler(profiler)
    engine.submit(StartProfiler())
    assert profiler.started

    engine.submit(OpenSession("s1", SessionOptions.parse({})))
    engine.submit(Step("s1", StepInput.parse({"emit": False})))
    engine.submit(Step("s1", StepInput.parse({"emit": False})))
    assert profiler.steps == 0

    engine.submit(Step("s1", StepInput.parse({"emit": True})))
    assert profiler.steps == 1

    engine.submit(Infer(StepInput.parse({"emit": False})))
    assert profiler.steps == 1

    engine.submit(Infer(StepInput.parse({"emit": True})))
    assert profiler.steps == 2
    engine.submit(CloseSession("s1"))


def test_drive_repeats_passes_until_timed_calls_fill_profiler_schedule(tmp_path):
    output_dir = tmp_path / "out"
    engine = _engine(
        tmp_path,
        {
            "num_iterations": 1,
            "warmup_calls": 0,
            "profile": True,
            "profile_wait": 0,
            "profile_warmup": 1,
            "profile_active": 1,
        },
    )
    profiler = _StubProfiler()
    engine.attach_profiler(profiler)
    plan = build_plan(
        {"session": {}, "steps": [{"emit": False}, {"emit": False}, {"emit": True}]},
        HistoryStepper.interface,
    )

    run_module._drive(engine, plan, output_dir, profiling=True)

    assert profiler.steps == 2
    assert len(json.loads((output_dir / "timings.json").read_text())) == 2


def test_drive_stops_profiling_when_pass_produces_no_timed_calls(tmp_path):
    output_dir = tmp_path / "out"
    engine = _engine(
        tmp_path,
        {
            "num_iterations": 1,
            "warmup_calls": 0,
            "profile": True,
            "profile_wait": 0,
            "profile_warmup": 0,
            "profile_active": 1,
        },
    )
    profiler = _StubProfiler()
    engine.attach_profiler(profiler)
    plan = build_plan({"session": {}, "steps": [{"emit": False}]}, HistoryStepper.interface)

    run_module._drive(engine, plan, output_dir, profiling=True)

    assert profiler.steps == 0
    assert json.loads((output_dir / "timings.json").read_text()) == []
