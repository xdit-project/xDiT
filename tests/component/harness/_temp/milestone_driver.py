"""The milestone driver: runs the ranks of one instance on Wan2.2 with torchrun, without the launcher.

The argument `A` runs milestone M1, and `B` runs milestone M2 after a complete run of A.

harness_tests.md: 7.3 describes the driver, and harness_tests.md: 4.3.2 gives the command that starts it with GPUs, from
`xDiT/tests/component/` and with that directory in `PYTHONPATH`. The driver deletes and moves nothing.
Before a repeated run of A, delete the configuration directory. Before a repeated run of B, move the files whose names
start with `B_` out of it, and keep the files of A.
"""

import argparse
import os
from pathlib import Path
import sys

from harness.settings import merge_settings, read_entry
from harness.testing.instance_runs import rank_input_a, rank_input_b, run_torchrun, torchrun_options
from harness.torchrun_command import torchrun_command


YAML_PATH = "/app/.ci/benchmark_configs/wan2_2.yaml"
ENTRY = "wan2_2.default.gfx950"
OVERRIDES = {"args": {"num_inference_steps": 5}}
CASES = ("pipe.transformer", "pipe.transformer.blocks[0]", "pipe.transformer_2:5", "pipe.vae.decode")
# The defaults of test_definition_4.md: 4.
B_PARAMETERS = {"dtype": "float32", "self_attention_backend": "sdpa_efficient", "cross_attention_backend": None}
# The `ulysses_degree` of the entry.
NPROC_PER_NODE = 8
TIME_LIMIT = 10 * 60.0
DATA_ROOT = Path(__file__).absolute().parent / "data" / "milestones"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one instance of the milestone configuration with torchrun.")
    parser.add_argument("instance", choices=["A", "B"], help="the instance to run")
    instance = parser.parse_args().instance

    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
    merged = merge_settings(read_entry(YAML_PATH, ENTRY), OVERRIDES)
    config_dir = DATA_ROOT / merged["name"]
    if instance == "A":
        rank_input = rank_input_a(merged, config_dir, CASES)
    else:
        rank_input = rank_input_b(merged, config_dir, CASES, **B_PARAMETERS)
    command = torchrun_command(torchrun_options(NPROC_PER_NODE), rank_input)
    if instance == "A":
        # Directly before the run, so that an error above leaves no directory that blocks the next run.
        config_dir.mkdir(parents=True)
    elif not config_dir.is_dir():
        raise FileNotFoundError(f"B needs the configuration directory of a complete run of A: {config_dir}")
    status = run_torchrun(command, TIME_LIMIT)
    # As a shell does: sys.exit() of a negative number would hide the signal (harness_tests.md: 7.3.6).
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
