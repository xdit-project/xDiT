"""Direct runs of torchrun, without the launcher, for the tests and the milestone driver (harness_tests.md: 7).

The module imports no torch and no xfuser: only the ranks need them.
"""

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

from harness.ci_shared import build_flags
from harness.rank_input import RankInput
from harness.reference_dtype import make_reference
from harness.settings import InstanceSettings, instance_settings_a, instance_settings_b
from harness.terminal import run_in_pty
from harness.testing.rendezvous import free_port
from harness.torchrun_command import torchrun_command, torchrun_grace_period


# The statuses of `timeout` after the limit: 124 if SIGTERM was enough, and its own death by SIGKILL if it had to send
# SIGKILL (harness_tests.md: 7.2.4).
_TIMEOUT_STATUSES = (124, -signal.SIGKILL)


def rank_input_a(merged: Mapping[str, Any], config_dir: Path, cases: Sequence[str]) -> RankInput:
    """Return the rank input of A for `merged`, the result of `merge_settings()`.

    The `args` of `merged` must hold no torchrun option, because the flags of all `args` go to the ranks. `config_dir`
    is absolute.
    """
    return _rank_input("A", instance_settings_a(merged), config_dir, cases, reference=None)


def rank_input_b(
    merged: Mapping[str, Any],
    config_dir: Path,
    cases: Sequence[str],
    *,
    dtype: str,
    self_attention_backend: str,
    cross_attention_backend: str | None,
) -> RankInput:
    """Return the rank input of B for the arguments that `rank_input_a()` got, and for the parameters of B.

    `dtype` is one of `REFERENCE_DTYPES`. `instance_settings_b()` describes the backends. The parameters have no
    defaults, because the defaults belong to the configuration call (harness_tests.md: 7.1.4).
    """
    instance_settings = instance_settings_b(
        merged, self_attention_backend=self_attention_backend, cross_attention_backend=cross_attention_backend
    )
    return _rank_input("B", instance_settings, config_dir, cases, reference=make_reference(dtype))


def _rank_input(
    instance: str,
    instance_settings: InstanceSettings,
    config_dir: Path,
    cases: Sequence[str],
    reference: dict[str, object] | None,
) -> RankInput:
    return RankInput(
        instance=instance,
        config_dir=str(config_dir),
        flags=build_flags(instance_settings.settings["model"], instance_settings.settings["args"]),
        expected_flags=instance_settings.expected_flags,
        expected_fields=instance_settings.expected_fields,
        cases=list(cases),
        reference=reference,
    )


def torchrun_options(nproc_per_node: int) -> dict[str, str]:
    """Return the options for `torchrun_command()`: one node, `localhost` and a port that is free now."""
    return {
        "--nproc_per_node": str(nproc_per_node),
        "--nnodes": "1",
        "--node_rank": "0",
        "--master_addr": "localhost",
        "--master_port": str(free_port()),
    }


def run_instance(rank_input: RankInput, nproc_per_node: int, time_limit: float) -> int:
    """Run the ranks of one instance on this node, and return the exit code of torchrun.

    B needs a complete run of A with the same `config_dir`, cases and `nproc_per_node`. The caller makes both calls, so
    that it can change files of A between them. For `time_limit` and the exceptions, see `run_torchrun()`.
    """
    return run_torchrun(torchrun_command(torchrun_options(nproc_per_node), rank_input), time_limit)


def run_torchrun(command: Sequence[str], time_limit: float) -> int:
    """Print `command`, run it with its output on stdout, and return its exit code, or -N if signal N ended it.

    `time_limit` is positive, in seconds. A command that does not end in this time is stopped, which can take two grace
    periods of `torchrun_grace_period()` more, and `subprocess.TimeoutExpired` is raised. A command that ends with 124 or
    -9 shortly before the limit can also give this exception (harness_tests.md: 7.2.4). When the function returns or
    raises, no process of the run is alive, except in the cases of harness_tests.md: 7.2.6. Raises `ValueError` before
    the start if the shutdown timeout of torchrun in `os.environ` is not an integer.
    """
    grace_period = torchrun_grace_period(os.environ)
    # run_in_pty() has no time limit, so `timeout` gives one. run_in_pty() is needed too: torchrun does not stop the
    # processes that a rank starts in a session of their own (harness_tests.md: 7.2.1-7.2.2).
    limited_command = ["timeout", f"--kill-after={grace_period}", str(time_limit), *command]
    print(shlex.join(command), flush=True)
    start = time.monotonic()
    status = run_in_pty(limited_command, _write_to_stdout, grace_period=grace_period)
    # The command can end with the same statuses itself, so the status alone does not show a timeout.
    if status in _TIMEOUT_STATUSES and time.monotonic() - start >= time_limit:
        raise subprocess.TimeoutExpired(list(command), time_limit)
    return status


def _write_to_stdout(chunk: bytes) -> None:
    # The bytes go past the text layer, because a chunk can end inside a UTF-8 character.
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
