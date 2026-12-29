"""The milestone driver: runs the ranks of one instance on Wan2.2 with torchrun, without the launcher (milestone M1).

harness_tests.md: 7.3 describes the driver, and harness_tests.md: 4.3.2 gives the command that starts it with GPUs, from
`xDiT/tests/component/` and with that directory in `PYTHONPATH`. Before a repeated run, delete the configuration
directory of the failed run: the driver deletes nothing.
"""

import argparse
import os
from pathlib import Path
import sys

from harness.settings import merge_settings, read_entry
from harness.testing.instance_runs import rank_input_a, run_torchrun, torchrun_options
from harness.torchrun_command import torchrun_command


YAML_PATH = "/app/.ci/benchmark_configs/wan2_2.yaml"
ENTRY = "wan2_2.default.gfx950"
OVERRIDES = {"args": {"num_inference_steps": 5}}
CASES = ("pipe.transformer", "pipe.transformer.blocks[0]", "pipe.transformer_2:5", "pipe.vae.decode")
# The `ulysses_degree` of the entry.
NPROC_PER_NODE = 8
TIME_LIMIT = 10 * 60.0
DATA_ROOT = Path(__file__).absolute().parent / "data" / "milestones"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one instance of the milestone configuration with torchrun.")
    parser.add_argument("instance", choices=["A"], help="the instance to run")
    parser.parse_args()

    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
    merged = merge_settings(read_entry(YAML_PATH, ENTRY), OVERRIDES)
    config_dir = DATA_ROOT / merged["name"]
    command = torchrun_command(torchrun_options(NPROC_PER_NODE), rank_input_a(merged, config_dir, CASES))
    # Directly before the run, so that an error above leaves no directory that blocks the next run.
    config_dir.mkdir(parents=True)
    status = run_torchrun(command, TIME_LIMIT)
    # As a shell does: sys.exit() of a negative number would hide the signal (harness_tests.md: 7.3.6).
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
