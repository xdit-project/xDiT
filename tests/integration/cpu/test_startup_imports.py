"""The launcher and the argument parser must load without the runtime.

``xdit --help`` and argument errors must not wait for diffusers, aiter (which
can compile kernels when it loads), and the model registry. The launcher and
the parser also load without torch. Each case runs in a fresh interpreter
because an earlier test can already have loaded these modules into the pytest
process.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

UNIT_CONFTEST = Path(__file__).resolve().parents[2] / "unit" / "conftest.py"
ROOT_CONFTEST = Path(__file__).resolve().parents[2] / "conftest.py"

RUNTIME_MODULES = ("torch", "xfuser.envs", "xfuser.model_executor", "xfuser.core.distributed", "diffusers", "aiter")

REPORT = textwrap.dedent(
    """
    import json, sys

    def report(exit_code=None):
        loaded = [name for name in {modules!r} if name in sys.modules]
        print("\\n" + json.dumps({{"exit_code": exit_code, "runtime_modules": loaded}}))
    """
).format(modules=RUNTIME_MODULES)


def _run(code: str) -> tuple[subprocess.CompletedProcess, dict]:
    result = subprocess.run(
        [sys.executable, "-c", REPORT + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result, json.loads(result.stdout.splitlines()[-1])


def test_launcher_loads_without_the_runtime():
    _, report = _run(
        """
        import xfuser.cli
        report()
        """
    )

    assert report["runtime_modules"] == []


def test_unit_conftest_loads_without_the_runtime():
    # pytest loads this conftest for every unit test. The runtime can initialize the GPU.
    _, report = _run(
        f"""
        import runpy
        runpy.run_path({str(UNIT_CONFTEST)!r})
        report()
        """
    )

    assert report["runtime_modules"] == []


def test_root_conftest_loads_without_the_runtime():
    _, report = _run(
        f"""
        import runpy
        runpy.run_path({str(ROOT_CONFTEST)!r})
        report()
        """
    )

    assert report["runtime_modules"] == []


def test_launcher_help_loads_without_torch_and_the_runtime():
    result, report = _run(
        """
        import xfuser.cli
        try:
            xfuser.cli.main(["--help"])
        except SystemExit as exit:
            report(exit.code)
        """
    )

    assert report == {"exit_code": 0, "runtime_modules": []}
    assert "usage: xdit" in result.stdout


def test_runner_parser_builds_without_the_runtime():
    _, report = _run(
        """
        from xfuser.config import FlexibleArgumentParser, xFuserArgs
        xFuserArgs.add_runner_args(FlexibleArgumentParser()).parse_args(["--model", "m"])
        report()
        """
    )

    assert report["runtime_modules"] == []


@pytest.mark.parametrize(
    ("argv", "exit_code", "message"),
    [
        (["--help"], 0, "usage:"),
        ([], 2, "the following arguments are required: --model"),
    ],
    ids=["help", "missing_model"],
)
def test_runner_exits_on_arguments_before_it_loads_the_runtime(argv, exit_code, message):
    result, report = _run(
        f"""
        import runpy
        sys.argv = ["xfuser.runner", *{argv!r}]
        try:
            runpy.run_module("xfuser.runner", run_name="__main__", alter_sys=True)
        except SystemExit as exit:
            report(exit.code)
        """
    )

    assert report["exit_code"] == exit_code
    # The runner module itself can import torch, but nothing else of the runtime.
    assert set(report["runtime_modules"]) <= {"torch"}
    assert message in result.stdout + result.stderr


def test_fast_attention_core_loads_without_model_executor():
    _, report = _run(
        """
        from xfuser.core.fast_attention import FastAttnMethod, get_fast_attn_enable, xFuserFastAttention
        from xfuser.core.fast_attention.utils import load_config_file, save_config_file
        report()
        """
    )

    assert "xfuser.model_executor" not in report["runtime_modules"]


def test_runner_import_does_not_populate_distributed_environment():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import json, os
                keys = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
                for key in keys:
                    os.environ.pop(key, None)
                import xfuser.runner
                print(json.dumps({key: os.environ.get(key) for key in keys}))
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == {
        "RANK": None,
        "WORLD_SIZE": None,
        "MASTER_ADDR": None,
        "MASTER_PORT": None,
    }
