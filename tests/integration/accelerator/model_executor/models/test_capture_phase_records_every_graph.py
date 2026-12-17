"""The capture phase's profiled call records the CUDA graph of a function that every call runs twice."""

import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.models.runner_models import base_model


class _Runner(base_model.xFuserModel):
    settings = base_model.ModelSettings(model_name="test/model")

    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


def test_a_function_run_twice_per_call_records_in_the_profiled_call(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch._dynamo.reset()
    encoder = torch.compile(torch.nn.Linear(64, 64).cuda(), mode="reduce-overhead")
    x = torch.randn(8, 64, device="cuda")

    def call(input_args):
        # Two prompts through one compiled encoder: the second run records its graph, if not kept in warmup.
        for _ in range(2):
            encoder(x).sum().item()

    model = object.__new__(_Runner)
    model.config = SimpleNamespace(profile_capture_phase=True, output_directory=str(tmp_path))
    model.pipe = SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(shift_terminal=None)))
    model._get_compile_mode = lambda: "reduce-overhead"
    model._run_timed_pipe = call
    monkeypatch.setattr(base_model, "get_world_group", lambda: SimpleNamespace(rank=0))

    model._run_compile_warmup({"num_inference_steps": 4})

    with gzip.open(tmp_path / "capture_traces" / "capture_trace_rank_0.json.gz", "rt") as f:
        events = json.load(f)["traceEvents"]
    assert any("StreamBeginCapture" in event.get("name", "") for event in events)
