"""The v2 engine on Gloo ranks: commands run on every rank, sessions keep state, errors reach rank 0."""

import json
import traceback
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from pydantic import Field

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ArrayInput, array_field
from xfuser.interface.outputs import ActionChunkOutput, ModelOutput, TextOutput
from xfuser.interface.request import Request
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY, ModelSettings
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

pytestmark = pytest.mark.gloo

MODEL_NAME = "test/echo-policy"


class Observe(Request):
    """One observation."""

    state: ArrayInput = array_field("Current state.", shape=(2,), unit="1")
    fail_on_rank: int = Field(-1, description="Raise on this rank, to test error reporting.")
    emit_output: bool = Field(True, description="Return outputs; False simulates a history-only step.")


class Options(Request):
    """Session options."""

    decay: float = Field(1.0, description="Factor on the running sum before each step adds the state.")
    fail_on_rank: int = Field(-1, description="Fail to open the session on this rank, to test the rollback.")


class EchoPolicy(xFuserInterfaceModel):
    """Actions are the state times the sum of the ranks plus one, so every rank takes part."""

    interface = ModelInterface(
        summary="Echo policy for tests.",
        request_type=Observe,
        outputs=(
            OutputSpec("actions", ActionChunkOutput, "The state times the rank factor."),
            OutputSpec("note", TextOutput, "Which call this was."),
        ),
        session_type=Options,
        step_type=Observe,
    )
    settings = ModelSettings(model_name=MODEL_NAME, output_name="echo")

    def _load_model(self):
        return torch.nn.Identity()

    def _rank_factor(self, request):
        total = torch.tensor([float(dist.get_rank())])
        dist.all_reduce(total)
        # After the collective: a rank that failed before it would leave the others waiting in it.
        if request.fail_on_rank == dist.get_rank():
            raise RuntimeError("failing as asked")
        return total.item() + 1.0

    def _output(self, actions, note):
        return ModelOutput(
            items=[
                ActionChunkOutput("actions", actions[None, :], 0.1, ("a", "b"), ("1", "1")),
                TextOutput("note", note),
            ]
        )

    def infer(self, request):
        return self._output(request.state.numpy() * self._rank_factor(request), "infer")

    def open_session(self, options):
        if options.fail_on_rank == dist.get_rank():
            raise RuntimeError("cannot open the session")
        return {"decay": options.decay, "sum": None}

    def step(self, state, request):
        current = request.state.numpy() * self._rank_factor(request)
        state["sum"] = current if state["sum"] is None else state["sum"] * state["decay"] + current
        if not request.emit_output:
            return ModelOutput()
        return self._output(state["sum"], "step")

    @classmethod
    def example_request(cls, directory):
        return {"session": {"decay": 0.5}, "steps": [{"state": [1.0, 2.0]}, {"state": [1.0, 2.0]}]}


def _register_echo_model():
    MODEL_REGISTRY[MODEL_NAME] = EchoPolicy
    return EchoPolicy


def _unregister_echo_model():
    MODEL_REGISTRY.pop(MODEL_NAME, None)


def _engine_worker(rank, world_size, init_method, result_queue, output_dir):
    try:
        import numpy as np

        dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=world_size)
        model_cls = _register_echo_model()
        from xfuser.config.v2.schema import load_config
        from xfuser.engine.engine import CloseSession, EngineError, Infer, InferenceEngine, OpenSession, Step

        engine = InferenceEngine(
            load_config(
                {
                    "model": MODEL_NAME,
                    "parallel": {"ulysses_degree": world_size},
                    "run": {"output_directory": output_dir},
                }
            )
        )
        engine.initialize()
        if rank != 0:
            engine.worker_loop()
            result_queue.put(("done", rank, sorted(engine.sessions)))
            return

        observe = model_cls.interface.request_type
        factor = world_size * (world_size - 1) / 2 + 1
        results = {}
        output = engine.submit(Infer(observe.parse({"state": [1.0, 2.0]})))
        results["infer"] = output.get("actions").actions.tolist()
        engine.submit(OpenSession("s1", model_cls.interface.session_type.parse({"decay": 0.5})))
        for _ in range(2):
            output = engine.submit(Step("s1", observe.parse({"state": [1.0, 2.0]})))
        results["step"] = output.get("actions").actions.tolist()
        results["session_step"] = output.metadata["session_step"]
        try:
            engine.submit(Infer(observe.parse({"state": [0.0, 0.0], "fail_on_rank": world_size - 1})))
        except EngineError as e:
            results["error"] = str(e)
        # The deployment keeps working after a failed call.
        results["after_error"] = (
            engine.submit(Infer(observe.parse({"state": [1.0, 0.0]}))).get("actions").actions.tolist()
        )
        options = model_cls.interface.session_type
        try:
            engine.submit(OpenSession("s2", options.parse({"fail_on_rank": world_size - 1})))
        except EngineError as e:
            results["open_error"] = str(e)
        results["sessions_after_open_error"] = sorted(engine.sessions)
        # No rank kept s2, so it opens again on every rank.
        engine.submit(OpenSession("s2", options.parse({})))
        engine.submit(CloseSession("s2"))
        # A failed step closes the session on every rank so state cannot drift between ranks.
        try:
            engine.submit(Step("s1", observe.parse({"state": [1.0, 0.0], "fail_on_rank": world_size - 1})))
        except EngineError as e:
            results["step_error"] = str(e)
        results["sessions_after_step_error"] = sorted(engine.sessions)
        try:
            engine.submit(Step("s1", observe.parse({"state": [1.0, 0.0]})))
        except EngineError as e:
            results["step_after_close_error"] = str(e)
        engine.submit(OpenSession("s1", options.parse({"decay": 0.5})))
        results["reopened_step"] = (
            engine.submit(Step("s1", observe.parse({"state": [1.0, 0.0]}))).get("actions").actions.tolist()
        )
        engine.submit(CloseSession("s1"))
        engine.shutdown()
        np.testing.assert_allclose(results["infer"], [[factor, 2 * factor]])
        np.testing.assert_allclose(results["step"], [[1.5 * factor, 3.0 * factor]])
        result_queue.put(("done", rank, results))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        _unregister_echo_model()


def _run_main_worker(rank, world_size, init_method, result_queue, output_dir, request_path, run_options=None):
    try:
        dist.init_process_group(backend="gloo", init_method=init_method, rank=rank, world_size=world_size)
        _register_echo_model()
        from xfuser.config.v2.schema import load_config
        from xfuser.engine.run import run_main

        config = load_config(
            {
                "model": MODEL_NAME,
                "parallel": {"ulysses_degree": world_size},
                "run": {"output_directory": output_dir, "num_iterations": 2, **(run_options or {})},
            }
        )
        run_main(config, request_path)
        result_queue.put(("done", rank, None))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        _unregister_echo_model()


def _require_gloo():
    torch = pytest.importorskip("torch", reason="PyTorch is required for gloo test")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")


@pytest.mark.parametrize("world_size", [1, 2])
def test_commands_run_on_every_rank_and_errors_reach_rank_zero(tmp_path, run_spawned, world_size):
    _require_gloo()

    results = run_spawned(
        _engine_worker,
        f"file://{tmp_path / 'engine-init'}",
        world_size=world_size,
        args=(str(tmp_path / "out"),),
    )

    by_rank = {result[1]: result[2] for result in results}
    assert by_rank[0]["session_step"] == 2
    assert f"rank {world_size - 1}: RuntimeError: failing as asked" in by_rank[0]["error"]
    assert by_rank[0]["after_error"][0][0] == world_size * (world_size - 1) / 2 + 1
    assert f"rank {world_size - 1}: RuntimeError: cannot open the session" in by_rank[0]["open_error"]
    assert by_rank[0]["sessions_after_open_error"] == ["s1"]
    assert f"rank {world_size - 1}: RuntimeError: failing as asked" in by_rank[0]["step_error"]
    assert "session s1 was closed and must be reopened" in by_rank[0]["step_error"]
    assert by_rank[0]["sessions_after_step_error"] == []
    assert "No open session s1" in by_rank[0]["step_after_close_error"]
    assert by_rank[0]["reopened_step"] == [[world_size * (world_size - 1) / 2 + 1, 0.0]]
    for rank in range(1, world_size):
        assert by_rank[rank] == []  # the worker closed its copies of the sessions


def test_run_main_saves_the_outputs_of_an_episode_and_one_timing_per_call(tmp_path, run_spawned):
    _require_gloo()
    request_path = tmp_path / "episode.json"
    request_path.write_text(
        json.dumps({"session": {"decay": 0.5}, "steps": [{"state": [1.0, 2.0]}, {"state": [0.0, 1.0]}]})
    )
    output_dir = tmp_path / "out"

    run_spawned(
        _run_main_worker,
        f"file://{tmp_path / 'run-init'}",
        world_size=2,
        args=(str(output_dir), str(request_path)),
    )

    timings = json.loads((output_dir / "timings.json").read_text())
    assert len(timings) == 4  # two steps, two iterations
    saved = json.loads((output_dir / "echo_000_step0001_actions.json").read_text())
    # Factor 2 on two ranks: (1, 2) * 2 * 0.5 + (0, 1) * 2.
    assert saved["actions"] == [[1.0, 4.0]]
    assert (output_dir / "echo_000_step0001_note.txt").read_text() == "step\n"
    assert Path(output_dir / "echo_000_step0000.json").exists()


def test_run_main_profiles_the_timed_calls_on_every_rank(tmp_path, run_spawned):
    _require_gloo()
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps({"state": [1.0, 2.0]}))
    output_dir = tmp_path / "out"
    profile = {
        "num_iterations": 1,
        "warmup_calls": 1,
        "profile": True,
        "profile_wait": 0,
        "profile_warmup": 0,
        "profile_active": 1,
    }

    run_spawned(
        _run_main_worker,
        f"file://{tmp_path / 'profile-init'}",
        world_size=2,
        args=(str(output_dir), str(request_path), profile),
    )

    for rank in range(2):
        assert (output_dir / f"profile_trace_rank_{rank}.json.gz").stat().st_size > 0
    assert len(json.loads((output_dir / "timings.json").read_text())) == 1


def test_run_main_profiles_only_timed_calls_when_steps_return_empty_outputs(tmp_path, run_spawned):
    _require_gloo()
    request_path = tmp_path / "episode.json"
    request_path.write_text(
        json.dumps(
            {
                "session": {"decay": 0.5},
                "steps": [
                    {"state": [1.0, 0.0], "emit_output": False},
                    {"state": [0.0, 1.0], "emit_output": False},
                    {"state": [1.0, 1.0], "emit_output": True},
                ],
            }
        )
    )
    output_dir = tmp_path / "out"
    profile = {
        "num_iterations": 1,
        "warmup_calls": 0,
        "profile": True,
        "profile_wait": 0,
        "profile_warmup": 1,
        "profile_active": 1,
    }

    run_spawned(
        _run_main_worker,
        f"file://{tmp_path / 'profile-empty-init'}",
        world_size=2,
        args=(str(output_dir), str(request_path), profile),
    )

    for rank in range(2):
        assert (output_dir / f"profile_trace_rank_{rank}.json.gz").stat().st_size > 0
    assert len(json.loads((output_dir / "timings.json").read_text())) == 2
