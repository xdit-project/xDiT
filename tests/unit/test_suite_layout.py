"""The test tree stays inside the directories pytest and CI actually run."""

import importlib.util
import textwrap
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "check_test_layout.py"
_spec = importlib.util.spec_from_file_location("check_test_layout", _SCRIPT)
_layout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_layout)

_REPO = Path(__file__).resolve().parents[2]
_PYTEST_INI = """\
[pytest]
testpaths =
    tests/unit
    tests/integration/cpu
    tests/integration/accelerator
"""


def _write(root: Path, relative: str, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))


def test_repository_matches_the_documented_layout():
    assert _layout.find_problems(_REPO) == []


def test_a_test_module_outside_the_collected_trees_is_rejected(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(tmp_path, "tests/attention/test_framework.py", "def test_always_is_satisfied():\n    assert True\n")

    problems = _layout.find_problems(tmp_path)

    assert problems == [
        "tests/attention/test_framework.py is outside the test layout "
        "(tests/unit, tests/integration/cpu, tests/integration/accelerator, tests/e2e)"
    ]


def test_vendor_marks_and_gloo_must_match_a_selector(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(
        tmp_path,
        "tests/unit/test_marks.py",
        """\
        import pytest

        @pytest.mark.nvidia
        @pytest.mark.rocm
        def test_both_vendors():
            pass

        @pytest.mark.gloo
        def test_gloo_in_unit():
            pass

        @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
        def test_gpu_without_accelerator():
            pass
        """,
    )

    problems = _layout.find_problems(tmp_path)

    assert problems == [
        "tests/unit/test_marks.py::test_both_vendors is marked nvidia, rocm without accelerator",
        "tests/unit/test_marks.py::test_both_vendors is marked both nvidia and rocm, "
        "so neither vendor selector runs it",
        "tests/unit/test_marks.py::test_gloo_in_unit is marked gloo outside tests/integration/cpu",
        "tests/unit/test_marks.py::test_gpu_without_accelerator skips unless a GPU is present "
        "but is not marked accelerator, so the accelerator selectors never run it",
    ]


def test_accelerator_directory_implies_the_accelerator_mark(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(
        tmp_path,
        "tests/integration/accelerator/test_device.py",
        """\
        import pytest

        pytestmark = [pytest.mark.multi_gpu, pytest.mark.nvidia]

        def test_runs_on_nvidia():
            pass
        """,
    )
    _write(tmp_path, "tests/e2e/test_pipeline.py", "def test_pipeline():\n    pass\n")

    assert _layout.find_problems(tmp_path) == []


def test_source_inspection_and_unmarked_device_placement_are_rejected(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(
        tmp_path,
        "tests/unit/test_policy.py",
        """\
        import ast
        import inspect

        def test_reads_source():
            ast.parse("x = 1")

        def test_reads_callable_source():
            inspect.getsource(test_reads_source)

        def test_places_a_tensor():
            torch.randn(2, device="cuda")
            torch.rand_like(source, device="cuda:1")
            tensor.cuda()
            tensor.to("cuda")
        """,
    )
    _write(
        tmp_path,
        "tests/e2e/test_reads_source.py",
        """\
        import ast

        def test_reads_source():
            ast.parse("x = 1")
        """,
    )
    _write(
        tmp_path,
        "tests/unit/test_marked_device.py",
        """\
        import pytest

        @pytest.mark.accelerator
        def test_places_a_tensor_on_purpose():
            torch.zeros(2, device="cuda")
        """,
    )

    problems = _layout.find_problems(tmp_path)

    assert problems == [
        "tests/e2e/test_reads_source.py inspects source with ast.parse",
        "tests/unit/test_policy.py inspects source with ast.parse",
        "tests/unit/test_policy.py inspects source with inspect.getsource",
        "tests/unit/test_policy.py::test_places_a_tensor places a tensor on cuda "
        "but is not marked accelerator, so the CPU selector runs it",
    ]


def test_a_test_file_or_directory_that_hides_a_package_is_rejected(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(
        tmp_path,
        "pyproject.toml",
        """\
        [project]
        name = "xfuser"
        dependencies = ["transformers>=4.39.1"]

        [project.optional-dependencies]
        cache-dit = ["cache-dit>=1.5.7"]
        test = ["xfuser[cache-dit]"]
        """,
    )
    _write(tmp_path, "xfuser/layers.py", "import aiter\n")
    _write(tmp_path, "tests/unit/adapters/test_adapter.py", "from _helpers import value\n\ndef test_a():\n    pass\n")
    _write(tmp_path, "tests/unit/adapters/_helpers.py", "value = 1\n")
    # pyproject.toml declares cache-dit only as an extra, so it can be missing (#1061).
    _write(tmp_path, "tests/unit/adapters/cache_dit/test_cache.py", "def test_b():\n    pass\n")
    # A module hides an installed package too. xfuser imports aiter.
    _write(tmp_path, "tests/unit/adapters/aiter.py", "value = 1\n")
    # Python uses a directory without __init__.py only when no installed package
    # has the name. A required dependency and the standard library are always there.
    _write(tmp_path, "tests/unit/adapters/transformers/test_transformer.py", "def test_c():\n    pass\n")
    _write(tmp_path, "tests/unit/adapters/json/data.txt", "")

    problems = _layout.find_problems(tmp_path)

    assert problems == [
        "tests/unit/adapters/aiter.py hides the aiter package, because pytest puts "
        "tests/unit/adapters on sys.path; rename it",
        "tests/unit/adapters/cache_dit hides the cache_dit package, because pytest puts "
        "tests/unit/adapters on sys.path; rename it",
    ]


def test_modules_with_the_same_name_on_the_pytest_sys_path_are_rejected(tmp_path):
    _write(tmp_path, "pytest.ini", _PYTEST_INI)
    _write(tmp_path, "tests/unit/config/test_attention_a2a.py", "def test_config():\n    pass\n")
    _write(
        tmp_path,
        "tests/integration/accelerator/core/test_attention_a2a.py",
        "def test_kernel():\n    pass\n",
    )
    # Directories with the same name are separate namespace packages, and tests
    # do not import them by their bare name.
    _write(tmp_path, "tests/unit/core/test_one.py", "def test_one():\n    pass\n")
    _write(tmp_path, "tests/integration/cpu/core/test_two.py", "def test_two():\n    pass\n")
    _write(tmp_path, "tests/unit/conftest.py", "")
    _write(tmp_path, "tests/integration/cpu/conftest.py", "")

    problems = _layout.find_problems(tmp_path)

    assert problems == [
        "tests/integration/accelerator/core/test_attention_a2a.py, tests/unit/config/test_attention_a2a.py "
        "have the module name test_attention_a2a, and pytest imports only one of them; "
        "give each a unique file name",
    ]
