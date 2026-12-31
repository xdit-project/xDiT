"""The best case of instance A with two ranks and the fake runner, started with torchrun (instance_a_2_1.md: 2.1).

All tests examine one run: its exit code, its processes, and the rank log and the data files of each rank.
"""

from dataclasses import dataclass
import glob
import json
from pathlib import Path
import subprocess

import pytest

from harness.settings import merge_settings
from harness.testing.instance_runs import rank_input_a, run_torchrun, torchrun_options
from harness.torchrun_command import torchrun_command


# The fixture starts ranks over Gloo.
pytestmark = pytest.mark.gloo

WORLD_SIZE = 2
TIME_LIMIT = 120.0
FAKE_RUNNER = "harness.testing.fake_runner:FakeRunner"
# Only the processes of the run and the control process of the fixture have this variable in their environment.
RUN_MARKER = "TEST_RANK_PROGRAM_A_RUN"

# The cases cover the three mechanisms of the interception, nested calls, a case with several calls, a call number, and
# a component that draws random numbers.
CASES = ["pipe", "pipe.transformer:2", "pipe.transformer.blocks[1]", "pipe.vae.decode"]

# (call_rule, mechanism, element, cases), in the order of component_paths_5.md: 5.6.1.
INTERCEPTIONS = [
    ("object", "class_swap", "pipe", CASES),
    ("object", "hooks", "pipe.transformer", ["pipe.transformer:2", "pipe.transformer.blocks[1]"]),
    ("object", "hooks", "pipe.transformer.blocks[1]", ["pipe.transformer.blocks[1]"]),
    ("object", "hooks", "pipe.vae", ["pipe.vae.decode"]),
    ("attribute", "attribute_wrapper", "pipe.vae.decode", ["pipe.vae.decode"]),
]

# (case, call) of the calls of the fake runner (harness_tests.md: 6.2) that CASES select, in the order in which they end.
# This is the order of the DUMPED records, and thus of the fidelity checks. `second_pipe` makes the second call of the
# transformer after `pipe:2`.
CALLS = [
    ("pipe.transformer.blocks[1]", "pipe:1.transformer:1.blocks[1]:1"),
    ("pipe", "pipe:1"),
    ("pipe.transformer.blocks[1]", "pipe:2.transformer:1.blocks[1]:1"),
    ("pipe", "pipe:2"),
    ("pipe.transformer.blocks[1]", "pipe:2.transformer:2.blocks[1]:1"),
    ("pipe.transformer:2", "pipe:2.transformer:2"),
    ("pipe.vae.decode", "pipe:2.vae:0.decode:1"),
]


@dataclass(frozen=True)
class Run:
    """A run of the ranks that ended."""

    exit_code: int
    config_dir: Path
    flags: list[str]
    """The flags of the rank input."""
    control_pid: int
    """The PID of a process with the marker of the run that the test started itself."""
    marked_pids: set[int]
    """The PIDs of all processes with the marker, directly after the end of the run."""


def find_marked_pids(entry):
    """Return the PIDs of the live processes that have `entry`, a `NAME=value` text, in their environment.

    The environment also shows the child processes of the ranks, because they inherit it. The search reads the threads,
    because a process whose main thread ended can still run (_facts/zombie-leader-live-threads.md).
    """
    pids = set()
    for path in glob.glob("/proc/[0-9]*/task/[0-9]*/environ"):
        try:
            environment = Path(path).read_bytes()
        except OSError:
            continue  # The thread ended during the search, or the process belongs to another user.
        if entry.encode() in environment.split(b"\0"):
            pids.add(int(path.split("/")[2]))
    return pids


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    config_dir = tmp_path_factory.mktemp("config")
    settings = merge_settings({"name": "fake", "model": "some/model"}, None)
    rank_input = rank_input_a(settings, config_dir, CASES)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDITTEST_RUNNER_FACTORY", FAKE_RUNNER)
        patch.setenv(RUN_MARKER, str(config_dir))
        # Without a visible GPU, a CUDA call that needs a device raises, so the tests fail. The ranks must make no CUDA call
        # (instance_a_2_8.md: 2.8.1).
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setenv("HIP_VISIBLE_DEVICES", "")
        # An empty directory, so that only PYTHONPATH can give the ranks the package.
        patch.chdir(tmp_path_factory.mktemp("cwd"))
        # The search must find this process. Otherwise it would also miss the processes that it looks for. The process
        # starts before the run, because its environment can be empty directly after the start
        # (_facts/environ-marker-search.md).
        with subprocess.Popen(["sleep", "300"]) as control:
            try:
                exit_code = run_torchrun(torchrun_command(torchrun_options(WORLD_SIZE), rank_input), TIME_LIMIT)
                marked_pids = find_marked_pids(f"{RUN_MARKER}={config_dir}")
            finally:
                control.kill()
    return Run(exit_code, config_dir, rank_input.flags, control.pid, marked_pids)


@pytest.fixture(params=range(WORLD_SIZE), ids=lambda rank: f"rank{rank}")
def rank(request):
    return request.param


@pytest.fixture
def records(run, rank):
    """The records of the rank log of `rank`, without their time fields."""
    text = (run.config_dir / f"A_rank_{rank}.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in text.splitlines()]
    for record in records:
        del record["since_start"]
        record.pop("timestamp", None)
    return records


def split_by_phase(records):
    """Return `(phase, records)` for each `phase=` record in file order. The records before the first one have `None`."""
    phases = [(None, [])]
    for record in records:
        if "phase" in record:
            phases.append((record["phase"], []))
        phases[-1][1].append(record)
    return phases


def statuses_by_call(records):
    """Map `(case, call)` to its statuses in file order. A field that a record does not have is `None` in the key."""
    statuses = {}
    for record in records:
        if "status" in record:
            statuses.setdefault((record.get("case"), record.get("call")), []).append(record["status"])
    return statuses


def test_torchrun_ends_with_exit_code_0(run):
    assert run.exit_code == 0


def test_no_process_of_the_run_stays(run):
    assert run.marked_pids == {run.control_pid}


def test_rank_log_starts_with_the_world_size_and_the_runner_factory(records):
    assert records[:2] == [{"started": True, "world_size": WORLD_SIZE}, {"runner_factory": FAKE_RUNNER}]


def test_phases_are_in_order(records):
    assert [phase for phase, _ in split_by_phase(records)] == [
        None,
        "initialization",
        "loading",
        "run",
        "after_run",
        "replay",
        "cleanup",
    ]


def test_flags_are_in_the_initialization(run, records):
    with_flags = [(phase, record) for phase, group in split_by_phase(records) for record in group if "flags" in record]

    assert with_flags == [("initialization", {"flags": run.flags})]


def test_only_the_records_of_the_run_phase_have_duration_excluded(records):
    for phase, group in split_by_phase(records):
        for record in group:
            assert ("duration_excluded" in record) == (phase == "run"), record


def test_interception_records_agree_with_the_cases(records):
    interceptions = [record for record in records if "call_rule" in record]

    fields = ("call_rule", "mechanism", "element", "cases")
    assert [tuple(record[field] for field in fields) for record in interceptions] == INTERCEPTIONS
    # One element can serve several cases (requirements_CP.md: CP85.6).
    assert not any("case" in record for record in interceptions)


def test_each_call_is_dumped_and_passes_its_fidelity_check(records):
    """The records have no other status, also none of a case or of the instance."""
    statuses = {phase: statuses_by_call(group) for phase, group in split_by_phase(records)}

    assert {phase: calls for phase, calls in statuses.items() if calls} == {
        "run": {call: ["ABOUT_TO_START", "DUMPED"] for call in CALLS},
        "replay": {call: ["PRE_FIDELITY", "FIDELITY_PASSED"] for call in CALLS},
    }


def test_fidelity_checks_run_one_after_the_other_in_the_same_order_on_each_rank(records):
    [replay] = [group for phase, group in split_by_phase(records) if phase == "replay"]

    # Each rank is compared with the same list.
    assert [(record["status"], record["case"], record["call"]) for record in replay if "status" in record] == [
        (status, case_id, call_id) for case_id, call_id in CALLS for status in ("PRE_FIDELITY", "FIDELITY_PASSED")
    ]


def test_data_files_of_each_call_stay(run, rank, records):
    about_to_start, dumped = (
        {record["call"]: record["files"] for record in records if record.get("status") == status}
        for status in ("ABOUT_TO_START", "DUMPED")
    )

    assert set(dumped) == {call_id for _, call_id in CALLS}
    assert about_to_start == dumped
    basenames = [basename for files in dumped.values() for group in files for basename in group]
    # An inputs file and an outputs file for each call, with the number of this rank.
    assert len(set(basenames)) == 2 * len(CALLS)
    assert all(basename.startswith(f"A_{rank}_") for basename in basenames)
    assert [basename for basename in basenames if not (run.config_dir / basename).is_file()] == []


def test_rank_log_ends_with_finished_and_has_no_exception(records):
    assert records[-1] == {"finished": True}
    assert not any("exception" in record for record in records)
