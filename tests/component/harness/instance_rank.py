"""The rank program: `python -m harness.instance_rank <rank input>` runs one rank of an instance (instance_a_2_1.md: 2.1).

Only this module knows the order of the phases. No module imports it: the file runs as `__main__`, and an import would
run it a second time as another module, with other class objects (instance_a_2_3.md: 2.3.2).

It imports torch, and the harness modules that import torch or xfuser, only after `process_setup()`, because B must
block the vendor packages before anything can load them (instance_a_2_3.md: 2.3.3).
"""

from dataclasses import dataclass
import os
import re
import sys

from harness.extension_points import ExtensionPoints
from harness.instance_b import InstanceB
from harness.rank_input import RankInput
from harness.rank_log import RankLogWriter, end_rank, end_with_exception


_FACTORY_VARIABLE = "XDITTEST_RUNNER_FACTORY"


@dataclass
class RankLogHolder:
    """Gives the `__main__` block the writer that `main()` creates, also if `main()` raises.

    `writer` is `None` until the rank log exists.
    """

    writer: RankLogWriter | None = None


def main(holder: RankLogHolder) -> int:
    """Run the rank and return its exit code: 0 only after the record `finished=true`.

    Returns 1 after a reason on stderr if the rank input, the environment or the creation of the rank log is wrong, and
    after the record `status=UNSUPPORTED`. Sets `holder.writer` as soon as the rank log exists. Every other failure
    leaves as an exception, also as the `SystemExit` of argparse, and must end the rank with exit code 1, or it ends the
    process with exit code 1 at once (instance_a_2_7.md: 2.7.1).
    """
    try:
        if len(sys.argv) != 2:
            raise ValueError(f"the rank needs exactly 1 argument, the rank input, but it got {len(sys.argv) - 1}")
        rank_input = RankInput.from_json(sys.argv[1])
        rank, world_size = _rank_and_world_size()
    except ValueError as e:
        print(f"The rank cannot start: {e}", file=sys.stderr)
        return 1
    factory_spec = os.environ.get(_FACTORY_VARIABLE)

    try:
        writer = RankLogWriter(rank_input.config_dir, rank_input.instance, rank)
    # open() raises ValueError for some paths (_facts/open-errors-not-oserror.md).
    except (OSError, ValueError) as e:
        print(
            f"Cannot create the rank log of the rank {rank} of the instance {rank_input.instance} in "
            f"{rank_input.config_dir!r}: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return 1
    holder.writer = writer
    writer.write({"started": True, "world_size": world_size})
    # An empty value is also a value: load_factory() rejects it, so it does not select the default factory silently.
    if factory_spec is not None:
        writer.write({"runner_factory": factory_spec})
        if rank == 0:
            print(
                f"WARNING: {_FACTORY_VARIABLE}={factory_spec!r} overrides the default runner factory",
                file=sys.stderr,
            )
    # After the creation of the rank log, so that the log shows an invalid `reference` (instance_a_2_6.md: 2.6.1.3).
    points = InstanceB(rank_input) if rank_input.instance == "B" else ExtensionPoints(rank_input)

    writer.start_phase("initialization")
    points.process_setup()

    import torch

    # The mode in which the xDiT runner runs its main(). The block covers all later phases (instance_a_2_6.md: 2.6.1.4).
    with torch.inference_mode():
        from harness import device, xdit_runner
        from harness.after_run import after_run_phase
        from harness.capture import run_phase
        from harness.replay import replay_phase

        xdit_runner.setup_logging(factory_spec)
        factory = xdit_runner.load_factory(factory_spec)
        # Before the parse, so that the rank log shows the input of a parse that fails.
        writer.write({"flags": rank_input.flags})
        namespace = xdit_runner.parse_flags(rank_input.flags)

        # The place of the pre-build support check (instance_a_3_4.md: 3.4.1). No check exists yet.
        reasons: list[str] = []
        if reasons:
            return _end_as_unsupported(writer, reasons)

        runner = xdit_runner.build_runner(namespace, factory)

        # The place of the post-build support check (instance_a_3_4.md: 3.4.2). No check exists yet.
        reasons = []
        if reasons:
            return _end_as_unsupported(writer, reasons)

        writer.start_phase("loading")
        input_args = xdit_runner.load_model(runner, namespace)
        _check_process_group(rank, world_size)
        device.configure_mode()
        points.after_load(runner)

        # Each barrier below comes before the record of the next phase, so that a rank that waits for a slower rank is
        # still under the deadline of the phase that the slower rank runs (instance_a_6.md: 6; instance_a_8.md: 8.1).
        writer.start_phase("run")
        capture, tracker, unresolvable_cases = run_phase(
            runner, input_args, rank_input.cases, points, writer, rank_input.instance, rank_input.config_dir, rank
        )
        torch.distributed.barrier()

        writer.start_phase("after_run")
        lists = after_run_phase(capture, unresolvable_cases, points, writer, rank, world_size)
        torch.distributed.barrier()

        writer.start_phase("replay")
        replay_phase(lists, capture, tracker, points, writer, rank_input.instance, rank_input.config_dir, rank)
        torch.distributed.barrier()

        writer.start_phase("cleanup")
        runner.cleanup()
        writer.write({"finished": True})
        return 0


def _rank_and_world_size() -> tuple[int, int]:
    """Return `LOCAL_RANK` and `LOCAL_WORLD_SIZE`. Raises `ValueError` if one is absent, not canonical or out of range."""
    rank = _decimal_variable("LOCAL_RANK", "0|[1-9][0-9]*")
    world_size = _decimal_variable("LOCAL_WORLD_SIZE", "[1-9][0-9]*")
    if rank >= world_size:
        raise ValueError(f"LOCAL_RANK must be less than LOCAL_WORLD_SIZE, but they are {rank} and {world_size}")
    return rank, world_size


def _decimal_variable(name: str, pattern: str) -> int:
    value = os.environ.get(name)
    if value is None:
        raise ValueError(f"the environment variable {name} is not set; it must match {pattern}")
    # The pattern and not only int(), which also accepts forms such as "+1", "01" and " 1".
    if not re.fullmatch(pattern, value):
        raise ValueError(f"the environment variable {name} is {value!r}; it must match {pattern}")
    return int(value)


def _end_as_unsupported(writer: RankLogWriter, reasons: list[str]) -> int:
    """Write the instance-level UNSUPPORTED with all `reasons`, and return the exit code (instance_a_3_4.md: 3.4.4)."""
    writer.write({"status": "UNSUPPORTED", "reason": "; ".join(reasons)})
    return 1


def _check_process_group(rank: int, world_size: int) -> None:
    """Raise `RuntimeError` if the default process group is missing or has another rank number or world size.

    The later phases use the rank numbers of the group as those of the rank logs, so a difference would give statuses
    to wrong ranks without an error (instance_a_4.md: 4.3).
    """
    import torch

    if not torch.distributed.is_initialized():
        raise RuntimeError("the default process group is missing: initialize() of the runner did not initialize it")
    group_rank, group_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    if (group_rank, group_size) != (rank, world_size):
        raise RuntimeError(
            "the default process group does not match the environment: "
            f"torch.distributed.get_rank()={group_rank}, LOCAL_RANK={rank}, "
            f"torch.distributed.get_world_size()={group_size}, LOCAL_WORLD_SIZE={world_size}"
        )


if __name__ == "__main__":
    holder = RankLogHolder()
    try:
        code = main(holder)
    except BaseException as e:
        end_with_exception(e, holder.writer)
    end_rank(code, holder.writer)
