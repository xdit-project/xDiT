"""Smoke tests of the fake runner in a rank process (harness_tests.md: 6; instance_a_2_2.md: 2.2.6.1)."""

import json
import os
import subprocess
import sys

import pytest

from harness.testing.rendezvous import single_rank_env


# The fixture starts a rank over Gloo.
pytestmark = pytest.mark.gloo

# One rank uses the fake runner through the functions of the rank program, and prints what it saw as JSON in its last
# line. It decides nothing, so that the tests show each failure separately.
RANK_CODE = """
import json
import sys

import torch

from harness import device, xdit_runner
from harness.call_tracking import CallTracker, resolve_paths


class RecordingObserver:
    def __init__(self):
        self.call_ids = []
        self.pipeline_inputs = []

    def call_started(self, case_id, call_id, args, kwargs):
        self.call_ids.append(call_id)
        if case_id in ("pipe", "second_pipe"):
            self.pipeline_inputs.append(args[0].tolist())

    def call_ended(self, token, result, exception):
        pass


def call_from(state, component):
    device.set_rng_states(state)
    return component(torch.ones(2, 3, dtype=torch.bfloat16))


def rng_report(component):
    # Two calls from one random-number state, and one call from another state.
    torch.manual_seed(1)
    state = device.get_rng_states()
    torch.manual_seed(2)
    other_state = device.get_rng_states()
    first = call_from(state, component)
    draws = not torch.equal(device.get_rng_states()[0], state[0])
    return {
        "draws": draws,
        "repeats": torch.equal(call_from(state, component), first),
        "depends_on_state": not torch.equal(call_from(other_state, component), first),
    }


report = {}
factory = xdit_runner.load_factory("harness.testing.fake_runner:FakeRunner")
namespace = xdit_runner.parse_flags(["--model", "some/model", "--num_inference_steps", "5"])
runner = xdit_runner.build_runner(namespace, factory)
methods = ("print_args", "preprocess_args", "initialize", "run", "cleanup")
report["methods"] = [name for name in methods if callable(getattr(runner, name, None))]
report["config"] = [type(runner.config).__name__, runner.config.model]
input_args = xdit_runner.load_model(runner, namespace)
report["input_args"] = [type(input_args).__name__, input_args["num_inference_steps"]]
report["group"] = {
    "initialized": torch.distributed.is_initialized(),
    "backend": torch.distributed.get_backend(),
    "rank": torch.distributed.get_rank(),
    "world_size": torch.distributed.get_world_size(),
}
report["cpu_mode"] = device.configure_mode()

pipe, second_pipe = runner.model.pipe, runner.model.second_pipe
report["shared_transformer"] = pipe.transformer is second_pipe.transformer
report["components"] = {
    "transformer": rng_report(pipe.transformer),
    "decode": rng_report(pipe.vae.decode),
    "blocks": [rng_report(block) for block in pipe.transformer.blocks],
}

blocks = [f"pipe.transformer.blocks[{index}]" for index in range(len(pipe.transformer.blocks))]
resolution = resolve_paths(runner.model, ["pipe", "pipe.transformer", *blocks, "pipe.vae.decode", "second_pipe"])
report["path_errors"] = resolution.errors
observer = RecordingObserver()
tracker = CallTracker(resolution, observer)
with tracker.counting():
    runner.run(input_args)
report["call_ids"] = observer.call_ids
report["pipeline_inputs"] = observer.pipeline_inputs

runner.cleanup()
report["after_cleanup"] = {
    "model_attributes": sorted(vars(runner.model)),
    "group_initialized": torch.distributed.is_initialized(),
    "cuda_initialized": torch.cuda.is_initialized(),
    "xfuser.runner": "xfuser.runner" in sys.modules,
}
print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """What one rank with the fake runner saw. The rank must end with the exit code 0."""
    completed = subprocess.run(
        [sys.executable, "-c", RANK_CODE],
        # An empty directory, so that only PYTHONPATH can give the rank the module of the fake runner.
        cwd=tmp_path_factory.mktemp("rank"),
        env={**os.environ, **single_rank_env()},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.splitlines()[-1])


def test_runner_has_the_members_of_the_contract(report):
    assert report["methods"] == ["print_args", "preprocess_args", "initialize", "run", "cleanup"]
    assert report["config"] == ["xFuserArgs", "some/model"]
    assert report["input_args"] == ["dict", 5]


def test_loading_initializes_a_gloo_group_in_cpu_mode(report):
    assert report["group"] == {"initialized": True, "backend": "gloo", "rank": 0, "world_size": 1}
    assert report["cpu_mode"] is True


def test_run_makes_the_calls_in_their_order(report):
    assert report["path_errors"] == {}
    assert report["call_ids"] == [
        "pipe:1",
        "pipe:1.transformer:1",
        "pipe:1.transformer:1.blocks[0]:1",
        "pipe:1.transformer:1.blocks[1]:1",
        "pipe:2",
        "pipe:2.transformer:1",
        "pipe:2.transformer:1.blocks[0]:1",
        "pipe:2.transformer:1.blocks[1]:1",
        "second_pipe:1",
        # The shared transformer, called by second_pipe: only a call of pipe resets its counter.
        "pipe:2.transformer:2",
        "pipe:2.transformer:2.blocks[0]:1",
        "pipe:2.transformer:2.blocks[1]:1",
        "pipe:2.vae:0.decode:1",
    ]


def test_run_gives_each_pipeline_call_another_input(report):
    first, second, third = report["pipeline_inputs"]

    assert first != second and second != third and first != third


def test_pipelines_share_the_transformer(report):
    assert report["shared_transformer"] is True


def test_calls_with_the_same_inputs_and_random_states_give_equal_outputs(report):
    components = report["components"]
    for component in (components["transformer"], components["decode"], *components["blocks"]):
        assert component["repeats"] is True


def test_one_block_draws_from_the_default_cpu_generator(report):
    drawing = [block for block in report["components"]["blocks"] if block["draws"]]

    assert len(drawing) == 1
    assert drawing[0]["depends_on_state"] is True


def test_cleanup_releases_what_loading_made(report):
    assert report["after_cleanup"]["model_attributes"] == []
    assert report["after_cleanup"]["group_initialized"] is False


def test_rank_used_no_cuda_and_no_xdit_runner(report):
    assert report["after_cleanup"]["cuda_initialized"] is False
    assert report["after_cleanup"]["xfuser.runner"] is False
