"""Tests of the start of B: the check of `reference`, `process_setup()`, and the object that the rank program makes
(instance_b_new.md: 2-3, instance_a_2_6.md: 2.6.1.3)."""

import json
import os
import subprocess
import sys

import pytest

from harness.instance_b import InstanceB
from harness.rank_input import RankInput
from harness.testing.import_probe import probe_imports
from harness.testing.rendezvous import single_rank_env


# The list of instance_b_new.md: 2.1.1, written again, so that a package that the code loses fails a test.
BLOCKED = """
aiter flash_attn flash_attn_interface flex_block_attn sageattention sol_attn transformer_engine spas_sage_attn
flashinfer flydsl mori
""".split()
# The packages of instance_b_new.md: 2.1.5.
IMPORTABLE = ["yunchang", "distvae", "torchao", "triton"]

# `mkldnn` is not a setting of requirements_IB.md: IB10.1. Only set_float32_matmul_precision() changes it, so it shows a
# missing call, which the two matmul settings do not (_facts/tf32-defaults-env-override.md).
FULL_PRECISION = {"matmul": False, "cudnn": False, "precision": "highest", "mkldnn": "ieee"}

# Code for a new interpreter: it puts the precision settings of torch into `settings`.
READ_SETTINGS = """
import torch

settings = {
    "matmul": torch.backends.cuda.matmul.allow_tf32,
    "cudnn": torch.backends.cudnn.allow_tf32,
    "precision": torch.get_float32_matmul_precision(),
    "mkldnn": torch.backends.mkldnn.matmul.fp32_precision,
}
"""


def make_rank_input(instance="B", reference=None, config_dir="/config"):
    return RankInput(
        instance=instance,
        config_dir=str(config_dir),
        flags=["--model", "some/model"],
        expected_flags=["--model", "some/model"],
        expected_fields=[],
        cases=["pipe"],
        reference=reference,
    )


def run_python(arguments, cwd, env):
    """Run a new interpreter to its end. `env` adds variables to the environment."""
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


# ---------------------------------------------------------------------------------------------------------------
# Imports


@pytest.mark.parametrize("module", ["harness.instance_b", "harness.instance_rank"])
def test_import_before_process_setup_loads_no_torch_or_xfuser(module):
    probe = probe_imports(module)

    assert probe.loaded("torch", "xfuser") == []
    assert "harness.instance_b" in probe.modules


# ---------------------------------------------------------------------------------------------------------------
# The check of `reference`


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_each_reference_dtype_is_accepted(dtype):
    InstanceB(make_rank_input(reference={"dtype": dtype}))


class StrSubclass(str):
    pass


@pytest.mark.parametrize(
    ("reference", "texts"),
    [
        ({}, ["no key 'dtype'"]),
        ({"dtype": "float32", "backend": "sdpa"}, ["only the key 'dtype'", "'backend'"]),
        ({"dtype": "float64"}, ["`dtype`", "one of 'float32', 'bfloat16', 'float16'", "'float64'"]),
        ({"dtype": "Float32"}, ["`dtype`", "one of", "'Float32'"]),
        ({"dtype": None}, ["`dtype`", "one of", "None"]),
        ({"dtype": ["float32"]}, ["`dtype`", "one of", "['float32']"]),
        ({"dtype": StrSubclass("float32")}, ["`dtype`", "one of"]),
    ],
    ids=["missing key", "other key", "other dtype", "other case", "None", "list", "subclass of str"],
)
def test_invalid_reference_is_rejected(reference, texts):
    with pytest.raises(ValueError) as caught:
        InstanceB(make_rank_input(reference=reference))

    for text in texts:
        assert text in str(caught.value)


# ---------------------------------------------------------------------------------------------------------------
# process_setup()


# argv: the rank input, a JSON object that maps names to "module" or null (the entries of sys.modules before the call),
# and the JSON list [BLOCKED, IMPORTABLE]. The output is one JSON object.
SETUP_CODE = (
    """
import importlib
import importlib.util
import json
import sys
import types

from harness.instance_b import InstanceB
from harness.rank_input import RankInput

BLOCKED, IMPORTABLE = json.loads(sys.argv[3])


def outcome(action, *arguments):
    try:
        return "found" if action(*arguments) is not None else "None"
    except Exception as e:
        return type(e).__name__


def blocked_packages():
    return [name for name in BLOCKED if name in sys.modules and sys.modules[name] is None]


class TorchImportObserver:
    # Records the blocked packages at the start of the import of torch. It finds no module itself.
    def find_spec(self, name, path=None, target=None):
        if name == "torch":
            result["blocked_before_torch"] = blocked_packages()


points = InstanceB(RankInput.from_json(sys.argv[1]))
for name, value in json.loads(sys.argv[2]).items():
    sys.modules[name] = None if value is None else types.ModuleType(name)
result = {"torch_before": "torch" in sys.modules, "error": None}
sys.meta_path.insert(0, TorchImportObserver())
try:
    points.process_setup()
except RuntimeError as e:
    result["error"] = str(e)
result["torch_after"] = "torch" in sys.modules
result["blocked"] = blocked_packages()
result["effects"] = {
    name: [
        outcome(importlib.import_module, name),
        outcome(importlib.import_module, name + ".sub"),
        outcome(importlib.util.find_spec, name),
        outcome(importlib.util.find_spec, name + ".sub"),
    ]
    for name in BLOCKED + IMPORTABLE
}
"""
    + READ_SETTINGS
    + """
result["settings"] = settings
print(json.dumps(result))
"""
)


@pytest.fixture(scope="module")
def run_setup(tmp_path_factory):
    """A function that calls `process_setup()` in a new interpreter and returns the JSON object of `SETUP_CODE`."""
    # Most vendor packages are not installed here, so without these stubs their import fails also without a block.
    stubs = tmp_path_factory.mktemp("stubs")
    for name in BLOCKED + IMPORTABLE:
        (stubs / name).mkdir()
        (stubs / name / "__init__.py").touch()
        (stubs / name / "sub.py").touch()

    def run(dtype="float32", modules_before={}):
        rank_input = make_rank_input(reference={"dtype": dtype}).to_json()
        arguments = [rank_input, json.dumps(modules_before), json.dumps([BLOCKED, IMPORTABLE])]
        env = {
            # The stubs come first, because the first entry that has a package wins: a real package in the inherited
            # value has no submodule `sub` (_facts/pythonpath-order-and-isolated.md).
            "PYTHONPATH": os.pathsep.join([str(stubs), os.environ["PYTHONPATH"]]),
            # Without it, torch starts with two of the three settings of full precision
            # (_facts/tf32-defaults-env-override.md), and a test cannot see whether the code sets them.
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
        }
        completed = run_python(["-c", SETUP_CODE, *arguments], tmp_path_factory.mktemp("cwd"), env)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    return run


@pytest.fixture(scope="module")
def fp32_setup(run_setup):
    return run_setup("float32")


@pytest.fixture(scope="module", params=["bfloat16", "float16"])
def lower_precision_setup(request, run_setup):
    """The result of `run_setup()` for each reference dtype other than fp32."""
    return run_setup(request.param)


def test_process_setup_imports_torch(fp32_setup):
    assert fp32_setup["error"] is None
    assert not fp32_setup["torch_before"]
    assert fp32_setup["torch_after"]


def test_all_vendor_packages_are_blocked_when_the_import_of_torch_starts(fp32_setup):
    # torch itself can import installed packages (instance_a_2_3.md: 2.3.3.1).
    assert fp32_setup["blocked_before_torch"] == BLOCKED


def test_vendor_packages_are_also_blocked_for_a_lower_precision_reference(lower_precision_setup):
    # Only the matrix precision depends on the reference dtype (instance_b_new.md: 2).
    assert lower_precision_setup["error"] is None
    assert lower_precision_setup["blocked_before_torch"] == BLOCKED
    assert lower_precision_setup["blocked"] == BLOCKED


def test_vendor_packages_look_not_installed(fp32_setup):
    # The effects of instance_b_new.md: 2.1.3.
    expected = ["ModuleNotFoundError", "ModuleNotFoundError", "None", "ModuleNotFoundError"]
    assert {name: fp32_setup["effects"][name] for name in BLOCKED} == dict.fromkeys(BLOCKED, expected)


def test_packages_that_xdit_or_torch_needs_stay_importable(fp32_setup):
    assert {name: fp32_setup["effects"][name] for name in IMPORTABLE} == dict.fromkeys(IMPORTABLE, ["found"] * 4)


def test_vendor_package_that_is_already_loaded_is_an_error_and_nothing_is_blocked(run_setup):
    # The last names of the list, so that a check that comes after the first block fails the test.
    loaded = BLOCKED[-2:]
    result = run_setup(modules_before=dict.fromkeys(loaded, "module"))

    for name in loaded:
        assert name in result["error"]
    assert result["blocked"] == []


def test_vendor_package_that_is_already_blocked_stays_blocked(run_setup):
    result = run_setup(modules_before={"aiter": None})

    assert result["error"] is None
    assert result["blocked"] == BLOCKED


def test_float32_reference_forces_full_matrix_precision(fp32_setup):
    assert fp32_setup["settings"] == FULL_PRECISION


def test_other_reference_imports_torch_and_changes_no_precision_setting(lower_precision_setup, tmp_path):
    code = READ_SETTINGS + "import json; print(json.dumps(settings))"
    completed = run_python(["-c", code], tmp_path, {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})
    assert completed.returncode == 0, completed.stderr
    without_the_call = json.loads(completed.stdout)
    # Each setting differs from full precision, so a change of any of them is visible.
    assert all(without_the_call[name] != value for name, value in FULL_PRECISION.items())

    # B imports torch for each reference dtype (instance_b_new.md: 2.2).
    assert lower_precision_setup["torch_after"]
    assert lower_precision_setup["settings"] == without_the_call


# ---------------------------------------------------------------------------------------------------------------
# The object that the rank program makes


def print_blocked_and_stop(args):
    """A runner factory for a rank. It prints which vendor packages are blocked and ends the rank."""
    print("blocked:", *[name for name in BLOCKED if name in sys.modules and sys.modules[name] is None])
    raise RuntimeError("the test needs no runner")


def start_rank(rank_input, cwd):
    factory = "harness.harness_tests.cpu.test_instance_b_setup:print_blocked_and_stop"
    env = {**single_rank_env(), "XDITTEST_RUNNER_FACTORY": factory}
    return run_python(["-m", "harness.instance_rank", rank_input.to_json()], cwd, env)


@pytest.mark.parametrize(
    ("instance", "reference", "blocked"), [("A", None, []), ("B", {"dtype": "float32"}, BLOCKED)], ids=["A", "B"]
)
def test_only_the_rank_of_b_blocks_the_vendor_packages(tmp_path, tmp_path_factory, instance, reference, blocked):
    completed = start_rank(make_rank_input(instance, reference, tmp_path), tmp_path_factory.mktemp("cwd"))

    lines = [line for line in completed.stdout.splitlines() if line.startswith("blocked:")]
    assert lines == [" ".join(["blocked:", *blocked]).strip()], completed.stderr


def test_invalid_reference_ends_the_rank_with_an_exception_record(tmp_path, tmp_path_factory):
    completed = start_rank(make_rank_input("B", {"dtype": "float64"}, tmp_path), tmp_path_factory.mktemp("cwd"))

    assert completed.returncode == 1
    records = [json.loads(line) for line in (tmp_path / "B_rank_0.jsonl").read_text(encoding="utf-8").splitlines()]
    # The object is made before the first phase.
    assert [sorted(record.keys() - {"timestamp", "since_start"}) for record in records] == [
        ["started", "world_size"],
        ["runner_factory"],
        ["exception", "traceback"],
    ]
    assert records[-1]["exception"].startswith("ValueError: ")
    assert "'float64'" in records[-1]["exception"]
