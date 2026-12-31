"""Tests of the direct runs of torchrun (harness_tests.md: 7)."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import pytest

from harness.settings import merge_settings, read_entry
from harness.testing import instance_runs
from harness.testing.import_probe import probe_imports
from harness.testing.instance_runs import rank_input_a, rank_input_b, run_torchrun, torchrun_options


# The limit of the runs that must end long before it.
LONG_LIMIT = 120.0
# torchrun must start its ranks in this time. The test of the time limit always waits for its end.
RANK_START_LIMIT = 30.0

# Starts a child process in a session of its own and writes both PIDs to a new file in the directory argv[1].
START_CHILD = """
import os, signal, subprocess, sys, time
child = subprocess.Popen(["sleep", "300"], start_new_session=True)
with open(os.path.join(sys.argv[1], str(os.getpid())), "x") as file:
    file.write(f"{os.getpid()} {child.pid}")
"""


def read_pids(directory):
    return [int(pid) for path in directory.iterdir() for pid in path.read_text().split()]


def is_alive(pid):
    """Return whether a thread of the process runs. The state of the process alone does not show this: it is `Z` as soon
    as the main thread ended (_facts/zombie-leader-live-threads.md)."""
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            state = (task / "stat").read_text().rpartition(")")[2].split()[0]
            if state not in ("Z", "X"):
                return True
    except (FileNotFoundError, ProcessLookupError):
        pass  # The process or the thread ended during the check.
    return False


@pytest.fixture
def pid_dir(tmp_path):
    directory = tmp_path / "pids"
    directory.mkdir()
    return directory


@pytest.fixture
def fake_pty(monkeypatch):
    """A function that replaces `run_in_pty()` by one that takes `duration` seconds and returns `status`. It returns the
    list that gets the arguments of each call."""

    def install(status=0, duration=0.0):
        calls = []

        def run_in_pty(argv, on_output, **kwargs):
            calls.append((argv, kwargs))
            time.sleep(duration)
            return status

        monkeypatch.setattr(instance_runs, "run_in_pty", run_in_pty)
        return calls

    return install


def test_import_loads_no_torch_or_xfuser():
    assert probe_imports("harness.testing.instance_runs").loaded("torch", "xfuser") == []


# ---------------------------------------------------------------------------------------------------------------
# The rank inputs and the options


def test_rank_input_a_of_the_milestone_configuration(tmp_path):
    cases = ("pipe.transformer", "pipe.transformer.blocks[0]", "pipe.transformer_2:5", "pipe.vae.decode")
    entry = read_entry("/app/.ci/benchmark_configs/wan2_2.yaml", "wan2_2.default.gfx950")
    merged = merge_settings(entry, {"args": {"num_inference_steps": 5}})

    rank_input = rank_input_a(merged, tmp_path, cases)

    assert (rank_input.instance, rank_input.config_dir) == ("A", str(tmp_path))
    assert rank_input.cases == list(cases)
    assert rank_input.reference is None
    flags = rank_input.flags
    assert flags[:2] == ["--model", entry["model"]]
    for flag, value in [
        ("--prompt", entry["args"]["prompt"]),
        ("--ulysses_degree", "8"),
        ("--num_inference_steps", "5"),
        ("--warmup_calls", "0"),
        ("--num_iterations", "1"),
    ]:
        assert flags.count(flag) == 1
        assert flags[flags.index(flag) + 1] == value
    # The entry turns it on, and the forced settings turn it off.
    assert entry["args"]["use_torch_compile"] is True and "--use_torch_compile" not in flags
    assert rank_input.expected_flags == ["--model", entry["model"], "--warmup_calls", "0", "--num_iterations", "1"]
    assert rank_input.expected_fields == ["warmup_calls", "num_iterations", "use_torch_compile"]


def test_rank_input_b_of_the_milestone_configuration(tmp_path):
    cases = ("pipe.transformer", "pipe.vae.decode")
    entry = read_entry("/app/.ci/benchmark_configs/wan2_2.yaml", "wan2_2.default.gfx950")
    merged = merge_settings(entry, {"args": {"num_inference_steps": 5}})

    # Each value differs from the defaults of B, and the two backends differ, so that each parameter shows its place.
    rank_input = rank_input_b(
        merged,
        tmp_path,
        cases,
        dtype="float16",
        self_attention_backend="sdpa",
        cross_attention_backend="sdpa_math",
    )

    assert (rank_input.instance, rank_input.config_dir) == ("B", str(tmp_path))
    assert rank_input.cases == list(cases)
    assert rank_input.reference == {"dtype": "float16"}
    layers = [
        ("--warmup_calls", "0"),
        ("--num_iterations", "1"),
        ("--attention_backend", "sdpa"),
        ("--cross_attention_backend", "sdpa_math"),
        ("--gemm_quantization", "none"),
    ]
    assert rank_input.expected_flags == ["--model", entry["model"], *(item for pair in layers for item in pair)]
    flags = rank_input.flags
    assert flags[:2] == ["--model", entry["model"]]
    # The flags of the run arguments of A stay.
    for flag, value in [*layers, ("--ulysses_degree", "8"), ("--num_inference_steps", "5")]:
        assert flags.count(flag) == 1
        assert flags[flags.index(flag) + 1] == value
    # Settings that the layers set or remove.
    assert {"attention_backend", "use_torch_compile", "use_fp8_gemms"} <= set(rank_input.expected_fields)


def test_torchrun_options_are_for_one_node_and_a_free_port(monkeypatch):
    monkeypatch.setattr(instance_runs, "free_port", lambda: 29777)

    assert torchrun_options(3) == {
        "--nproc_per_node": "3",
        "--nnodes": "1",
        "--node_rank": "0",
        "--master_addr": "localhost",
        "--master_port": "29777",
    }


# ---------------------------------------------------------------------------------------------------------------
# run_torchrun()


@pytest.mark.parametrize("code", [0, 7])
def test_run_prints_the_command_then_its_output_and_returns_its_exit_code(capfdbinary, code):
    command = [sys.executable, "-c", f"import os; os.write(1, b'a b\\xff\\n'); os.write(2, b'c'); os._exit({code})"]

    assert run_torchrun(command, LONG_LIMIT) == code

    assert capfdbinary.readouterr().out == shlex.join(command).encode() + b"\na b\xff\nc"


def test_printed_command_and_output_arrive_in_order_while_the_command_runs(tmp_path):
    """The command writes a line and then waits for a file, which the test creates after it read the line.

    The caller is a separate process with a pipe as stdout, because the capture of pytest writes without a buffer and thus
    hides a missing flush (_facts/pytest-capture-hides-flush.md).
    """
    seen = tmp_path / "seen"
    program = f"""
import os, sys, time
print("ready", flush=True)
deadline = time.monotonic() + 10
while not os.path.exists({str(seen)!r}):
    if time.monotonic() > deadline:
        sys.exit(3)
    time.sleep(0.01)
"""
    command = [sys.executable, "-c", program]
    caller = (
        "import sys; from harness.testing.instance_runs import run_torchrun; sys.exit(run_torchrun(sys.argv[1:], 60))"
    )
    # A set PYTHONUNBUFFERED would also hide a missing flush.
    env = {name: value for name, value in os.environ.items() if name != "PYTHONUNBUFFERED"}

    expected = shlex.join(command).encode() + b"\nready\n"
    with subprocess.Popen([sys.executable, "-c", caller, *command], stdout=subprocess.PIPE, env=env) as process:
        # Without the output in time, the program ends with 3, so this read always ends.
        output = process.stdout.read(len(expected))
        seen.touch()

    assert output == expected
    assert process.returncode == 0


def test_time_limit_stops_the_ranks_and_their_child_processes(tmp_path, pid_dir):
    script = tmp_path / "rank.py"
    script.write_text(START_CHILD + "time.sleep(300)\n")
    options = [f"{name}={value}" for name, value in torchrun_options(2).items()]
    command = [sys.executable, "-m", "torch.distributed.run", *options, str(script), str(pid_dir)]

    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_torchrun(command, RANK_START_LIMIT)

    assert (caught.value.cmd, caught.value.timeout) == (command, RANK_START_LIMIT)
    pids = read_pids(pid_dir)
    assert len(pids) == 4, "not all ranks started before the time limit"
    assert [pid for pid in pids if is_alive(pid)] == []


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        pytest.param("sys.exit(124)", 124, id="exit-124"),
        pytest.param("os.kill(os.getpid(), signal.SIGKILL)", -9, id="sigkill"),
    ],
)
def test_early_end_with_a_status_of_timeout_is_not_a_timeout(pid_dir, end, expected):
    assert run_torchrun([sys.executable, "-c", START_CHILD + end, str(pid_dir)], LONG_LIMIT) == expected

    pids = read_pids(pid_dir)
    assert len(pids) == 2
    assert [pid for pid in pids if is_alive(pid)] == []


@pytest.mark.parametrize("status", [124, -9])
def test_status_of_timeout_after_the_limit_is_a_timeout(fake_pty, status):
    fake_pty(status, duration=0.05)

    with pytest.raises(subprocess.TimeoutExpired):
        run_torchrun(["program"], 0.01)


@pytest.mark.parametrize("status", [0, 1, -15])
def test_other_status_after_the_limit_is_returned(fake_pty, status):
    # The command ended before the limit, and the cleanup of its processes ended after it.
    fake_pty(status, duration=0.05)

    assert run_torchrun(["program"], 0.01) == status


def test_both_stops_use_the_grace_period_of_the_environment(fake_pty, monkeypatch):
    # 10 gives a period that differs from its default and from DEFAULT_GRACE_PERIOD of terminal.py.
    monkeypatch.setenv("PET_SHUTDOWN_TIMEOUT", "10")
    calls = fake_pty()

    run_torchrun(["program", "argument"], 5.0)

    [(argv, kwargs)] = calls
    program, kill_after, limit, *command = argv
    option, _, value = kill_after.partition("=")
    assert (program, option, float(value), float(limit)) == ("timeout", "--kill-after", 13, 5)
    assert command == ["program", "argument"]
    assert kwargs["grace_period"] == 13


def test_invalid_shutdown_timeout_is_value_error_before_the_start(fake_pty, monkeypatch):
    monkeypatch.setenv("PET_SHUTDOWN_TIMEOUT", "abc")
    calls = fake_pty()

    with pytest.raises(ValueError, match="PET_SHUTDOWN_TIMEOUT"):
        run_torchrun(["program"], 5.0)

    assert calls == []
