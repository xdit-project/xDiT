"""The torchrun command that starts the ranks of an instance, and the grace period of its stop (processes_new.md: 1, 3).

Pure code: it reads no environment variable and no file, and it starts no process. It imports no torch, because torchrun
runs as a subprocess, so a process that must stay without torch can build the command.
"""

from collections.abc import Mapping
import sys

from harness.rank_input import RankInput


_DEFAULT_GRACE_PERIOD = 40.0
_GRACE_FACTOR = 1.3
# In the order in which torchrun reads them (_facts/torchrun-signals-rank-cleanup.md: fact 11).
_SHUTDOWN_TIMEOUT_VARIABLES = ("PET_SHUTDOWN_TIMEOUT", "TORCH_ELASTIC_SHUTDOWN_TIMEOUT")


def torchrun_command(torchrun_options: Mapping[str, str], rank_input: RankInput) -> list[str]:
    """Return the command that starts the ranks with `rank_input` (processes_new.md: 1).

    `torchrun_options` has a value for each key of `TORCHRUN_ARGS` of `xfuser/cli.py`, for example
    `"--nproc_per_node"`. Also raises the exceptions of `RankInput.to_json()`.
    """
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        # The form and the order of these five options come from the command of main() in xfuser/cli.py:202-213. The two
        # commands must stay equal when cli.py changes (processes_new.md: 1.1).
        f"--nproc_per_node={torchrun_options['--nproc_per_node']}",
        f"--nnodes={torchrun_options['--nnodes']}",
        f"--node_rank={torchrun_options['--node_rank']}",
        f"--master_addr={torchrun_options['--master_addr']}",
        f"--master_port={torchrun_options['--master_port']}",
        "-m",
        "harness.instance_rank",
        # torchrun substitutes macros such as $local_rank in each argument of a rank, and turns $$ into $
        # (_facts/torchrun-macros-substitute.md).
        rank_input.to_json().replace("$", "$$"),
    ]


def torchrun_grace_period(environ: Mapping[str, str]) -> float:
    """Return the seconds between SIGTERM and SIGKILL for a torchrun that gets the environment `environ`.

    The period is longer than the time that torchrun gives its ranks after SIGTERM, so that torchrun can finish its own
    stop: SIGKILL of torchrun leaves its ranks alive (processes_new.md: 3; known_limitations.md: 64 gives exceptions).
    Raises `ValueError` if the variable that sets the shutdown timeout of torchrun is not an integer. Call it before the
    start of torchrun, so that this error comes before the start.
    """
    for name in _SHUTDOWN_TIMEOUT_VARIABLES:
        if name in environ:
            value = environ[name]
            try:
                return _GRACE_FACTOR * int(value)
            except ValueError as e:
                raise ValueError(f"the environment variable {name} must be an integer, not {value!r}") from e
    return _DEFAULT_GRACE_PERIOD
