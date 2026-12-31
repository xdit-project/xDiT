"""The best case of instance B after instance A, with two ranks and the fake runner, started with torchrun.

All tests examine one run of A and then B in one configuration directory: the exit code of B, and the rank logs and the
data files of each rank. test_rank_program_a.py has the tests of A alone.
"""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from harness.data_files import read_inputs, read_outputs
from harness.rank_log_model import read_rank_log
from harness.settings import merge_settings
from harness.testing.instance_runs import rank_input_a, rank_input_b, run_instance


# The fixture starts ranks over Gloo.
pytestmark = pytest.mark.gloo

WORLD_SIZE = 2
TIME_LIMIT = 120.0

# The cases cover the three mechanisms of the interception, nested calls, a component with a weight, and, inside `pipe`,
# a component that draws random numbers.
FIRST_BLOCK = "pipe.transformer.blocks[0]"
CASES = ["pipe", FIRST_BLOCK, "pipe.vae.decode"]

# (case, call) of the calls of the fake runner (harness_tests.md: 6.2) that CASES select.
CALLS = {
    ("pipe", "pipe:1"),
    ("pipe", "pipe:2"),
    (FIRST_BLOCK, "pipe:1.transformer:1.blocks[0]:1"),
    (FIRST_BLOCK, "pipe:2.transformer:1.blocks[0]:1"),
    # The call that `second_pipe` makes through the shared transformer.
    (FIRST_BLOCK, "pipe:2.transformer:2.blocks[0]:1"),
    ("pipe.vae.decode", "pipe:2.vae:0.decode:1"),
}


@dataclass(frozen=True)
class Run:
    """A complete run of A and the run of B after it."""

    config_dir: Path
    exit_code_b: int


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    config_dir = tmp_path_factory.mktemp("config")
    settings = merge_settings({"name": "fake", "model": "some/model"}, None)
    input_a = rank_input_a(settings, config_dir, CASES)
    input_b = rank_input_b(
        settings,
        config_dir,
        CASES,
        dtype="float32",
        self_attention_backend="sdpa_efficient",
        cross_attention_backend=None,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDITTEST_RUNNER_FACTORY", "harness.testing.fake_runner:FakeRunner")
        # Without a visible GPU, a CUDA call that needs a device raises, so the tests fail. The ranks must make no CUDA
        # call (instance_a_2_8.md: 2.8.1).
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setenv("HIP_VISIBLE_DEVICES", "")
        assert run_instance(input_a, WORLD_SIZE, TIME_LIMIT) == 0
        # B needs a complete run of A.
        assert all(read_rank_log(config_dir, "A", rank).finished for rank in range(WORLD_SIZE))
        exit_code_b = run_instance(input_b, WORLD_SIZE, TIME_LIMIT)
    return Run(config_dir, exit_code_b)


@pytest.fixture(params=range(WORLD_SIZE), ids=lambda rank: f"rank{rank}")
def rank(request):
    return request.param


@pytest.fixture
def log_a(run, rank):
    return read_rank_log(run.config_dir, "A", rank)


@pytest.fixture
def log_b(run, rank):
    return read_rank_log(run.config_dir, "B", rank)


def calls_of(log):
    """Map `(case, call)` to the status records of the call."""
    return {
        (case_id, call_id): call.statuses for case_id, case in log.cases.items() for call_id, call in case.calls.items()
    }


def records_with_status(log, status):
    """Map `(case, call)` to the record with `status`, for each call that has one."""
    return {call: record for call, records in calls_of(log).items() for record in records if record.status == status}


def dumped_files(log):
    """Map `(case, call)` to the basenames of the inputs file and of the outputs file in its DUMPED record."""
    return {
        call: [basename for group in record.files for basename in group]
        for call, record in records_with_status(log, "DUMPED").items()
    }


def replay_files(log, status):
    """Map `(case, call)` to the field `file=` of its record with `status`."""
    return {call: record.file for call, record in records_with_status(log, status).items()}


def read_output(run, basename):
    """Return the only tensor of an outputs file: each component of the fake runner returns one tensor."""
    [tensor] = read_outputs(run.config_dir / basename).values()
    return tensor


def test_torchrun_of_b_ends_with_exit_code_0(run):
    assert run.exit_code_b == 0


def test_rank_log_of_b_has_the_world_size_and_finished(log_b):
    assert (log_b.started, log_b.world_size, log_b.finished) == (True, WORLD_SIZE, True)
    assert log_b.invalid_records == []


def test_each_call_of_b_passes_its_fidelity_check_and_then_replays_the_inputs_of_a(log_b):
    """The records have no other status, also none of a case or of the instance."""
    statuses = {call: [record.status for record in records] for call, records in calls_of(log_b).items()}

    assert statuses == {
        call: ["ABOUT_TO_START", "DUMPED", "PRE_FIDELITY", "FIDELITY_PASSED", "PRE_REPLAY", "REPLAYED"]
        for call in CALLS
    }
    assert log_b.instance_statuses == []
    assert [case.statuses for case in log_b.cases.values()] == [[]] * len(CASES)


def test_replayed_names_the_file_of_pre_replay(log_b):
    replayed = replay_files(log_b, "REPLAYED")

    assert replayed == replay_files(log_b, "PRE_REPLAY")
    # One file for each call.
    assert len(set(replayed.values())) == len(CALLS)


def test_dumped_files_of_b_do_not_exist_after_the_run(run, log_b):
    dumped = dumped_files(log_b)

    assert dumped.keys() == CALLS
    assert [name for names in dumped.values() for name in names if (run.config_dir / name).exists()] == []


def test_data_files_of_a_still_exist(run, log_a):
    dumped = dumped_files(log_a)

    assert dumped.keys() == CALLS
    assert [name for names in dumped.values() for name in names if not (run.config_dir / name).is_file()] == []


def test_outputs_of_each_replay_of_the_inputs_of_a_are_readable(run, log_b):
    replayed = replay_files(log_b, "REPLAYED")

    assert replayed.keys() == CALLS
    for basename in replayed.values():
        assert isinstance(read_output(run, basename), torch.Tensor)


def test_first_block_replays_the_inputs_of_a_in_the_reference_dtype(run, log_a, log_b):
    """B casts the weight (requirements_IB.md: IB20) and the inputs of A (requirements_RL.md: RL100.2).

    Without one of the two casts, the block raises and the call does not reach REPLAYED. Without both, the outputs of B
    have the dtype of A (harness_tests.md: 6.3).
    """
    dumped, replayed = dumped_files(log_a), replay_files(log_b, "REPLAYED")

    for call in CALLS:
        if call[0] == FIRST_BLOCK:
            inputs_file, outputs_file = dumped[call]
            [x] = read_inputs(run.config_dir / inputs_file).args
            output = read_output(run, replayed[call])

            assert (x.dtype, read_output(run, outputs_file).dtype) == (torch.bfloat16, torch.bfloat16)
            assert output.dtype == torch.float32
            # The block computes 2 * x + 1 (harness_tests.md: 6.1). The inputs of the later calls contain random numbers,
            # which differ between the ranks and the instances, so this also shows that B used the inputs of the same
            # rank of A. The block draws no random numbers: the next test checks the random-number state.
            assert torch.equal(output, 2 * x.float() + 1)


def test_pipeline_replays_with_the_random_number_state_of_a(run, log_a, log_b):
    """B restores the state from the inputs file of the same rank and call of A (requirements_RL.md: RL100.4)."""
    dumped, replayed = dumped_files(log_a), replay_files(log_b, "REPLAYED")

    for call in CALLS:
        if call[0] == "pipe":
            inputs_file, _ = dumped[call]
            inputs = read_inputs(run.config_dir / inputs_file)
            [x] = inputs.args
            cpu_state, _ = inputs.rng_states
            generator = torch.Generator()
            generator.set_state(cpu_state)
            # The second block draws in the dtype of its input. The outputs of A are no reference for the noise: the same
            # state can give other noise in bfloat16 (_facts/noise-depends-on-dtype.md).
            noise = torch.rand(x.shape, generator=generator, dtype=torch.float32)
            output = read_output(run, replayed[call])

            assert output.dtype == torch.float32
            assert torch.equal(output, 2 * x.float() + 1 + noise)
