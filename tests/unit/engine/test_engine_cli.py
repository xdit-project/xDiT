"""The xdit subcommands for v2 configs: checks before processes start, the launcher, and the process entry point."""

import json
import sys

import pytest
from pydantic import Field

from xfuser.engine import cli
from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.outputs import ModelOutput, TextOutput
from xfuser.interface.request import Request
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY, ModelSettings
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

MODEL_NAME = "test/echo-text"


class Say(Request):
    """Say something."""

    text: str = Field(description="What to say.")


class EchoText(xFuserInterfaceModel):
    """Returns the text of the request."""

    interface = ModelInterface(
        summary="Says the text back.",
        request_type=Say,
        outputs=(OutputSpec("text", TextOutput, "The text of the request."),),
    )
    settings = ModelSettings(model_name=MODEL_NAME, output_name="echo")

    def _load_model(self):
        return None

    def infer(self, request):
        return ModelOutput(items=[TextOutput("text", request.text)])

    @classmethod
    def example_request(cls, directory):
        return {"text": "hello"}


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, MODEL_NAME, EchoText)


@pytest.fixture
def launches(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "launch_torchrun", lambda values, module, args, **kwargs: calls.append((values, args)))
    return calls


def _files(tmp_path, parallel="{}"):
    config = tmp_path / "config.yaml"
    config.write_text(f"model: {MODEL_NAME}\nparallel: {parallel}\n")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"text": "hi"}))
    return str(config), str(request)


def test_run_starts_the_processes_that_the_degrees_need(tmp_path, launches):
    config, request = _files(tmp_path, "{ulysses_degree: 2}")

    cli.main(["run", "--config", config, "--request", request, "--set", "run.num_iterations=3"])

    ((values, args),) = launches
    assert values["--nproc_per_node"] == "2"
    assert args[:5] == ["run", "--config", str((tmp_path / "config.yaml").resolve()), "--set", "run.num_iterations=3"]
    assert args[-2:] == ["--request", str((tmp_path / "request.json").resolve())]


@pytest.mark.parametrize(
    "parallel, flags, message",
    [
        ("{data_parallel_degree: 2}", [], "data_parallel_degree > 1 is not supported"),
        ("{}", ["--set", "runtime.gemm_quantization=no-such-format"], "invalid runner flag value"),
        ("{ulysses_degree: 2}", ["--nnodes", "0"], "--nnodes must be a positive number"),
        ("{ulysses_degree: 2}", ["--nnodes", "1:2"], "--nnodes must be a positive number"),
        ("{ulysses_degree: 2}", ["--nnodes", "3"], "2 processes do not divide over 3 nodes"),
    ],
)
def test_run_refuses_what_the_processes_would_refuse_before_it_starts_them(
    tmp_path, launches, parallel, flags, message
):
    config, request = _files(tmp_path, parallel)
    with pytest.raises(SystemExit, match=message):
        cli.main(["run", "--config", config, "--request", request, *flags])
    assert launches == []


def test_run_refuses_an_invalid_request_file(tmp_path, launches):
    config, request = _files(tmp_path)
    (tmp_path / "request.json").write_text(json.dumps({"txt": "hi"}))
    with pytest.raises(SystemExit, match="txt"):
        cli.main(["run", "--config", config, "--request", request])
    assert launches == []


def test_describe_models_and_example(tmp_path, capsys):
    cli.main(["describe", MODEL_NAME])
    assert "text: str  (required)" in capsys.readouterr().out
    cli.main(["models"])
    assert f"{MODEL_NAME}\n    Says the text back." in capsys.readouterr().out
    cli.main(["example", MODEL_NAME, str(tmp_path / "example")])
    assert json.loads((tmp_path / "example" / "request.json").read_text()) == {"text": "hello"}
    assert f"model: {MODEL_NAME}" in (tmp_path / "example" / "config.yaml").read_text()


def test_process_entry_point_applies_the_overrides_and_runs_the_request_file(tmp_path, monkeypatch):
    from xfuser.engine import main as entry_point
    from xfuser.engine import run

    calls = []
    monkeypatch.setattr(run, "run_main", lambda config, request: calls.append((config, request)))
    config, request = _files(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["main", "run", "--config", config, "--set", "run.num_iterations=3", "--request", request]
    )

    entry_point.main()

    ((loaded, request_path),) = calls
    assert loaded.model == MODEL_NAME and loaded.run.num_iterations == 3
    assert request_path == request
