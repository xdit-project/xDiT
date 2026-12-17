"""Regression tests for the shared Tier 1 process-global state guard."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch

from tests._state_guard import check_and_restore_state, format_leak_report, snapshot_state

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROOT_CONFTEST = _REPO_ROOT / "tests" / "conftest.py"


def _run_pytest_on(directory: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(_REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--tb=short", str(directory)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_inductor_and_dynamo_config_leaks_are_detected_and_restored():
    import torch._dynamo.config as dynamo_config
    import torch._inductor.config as inductor_config

    original_cd = inductor_config.coordinate_descent_tuning
    original_limit = dynamo_config.recompile_limit
    snap = snapshot_state(include_process_state=False, include_xfuser_state=False)

    inductor_config.coordinate_descent_tuning = not original_cd
    dynamo_config.recompile_limit = original_limit + 5

    leaks = check_and_restore_state(snap)

    assert any("torch._inductor.config.coordinate_descent_tuning" in item for item in leaks)
    assert any("torch._dynamo.config.recompile_limit" in item for item in leaks)
    assert inductor_config.coordinate_descent_tuning == original_cd
    assert dynamo_config.recompile_limit == original_limit


def test_scoped_config_patch_reports_no_leak():
    import torch._inductor.config as inductor_config

    original_cd = inductor_config.coordinate_descent_tuning
    snap = snapshot_state(include_process_state=False, include_xfuser_state=False)

    with inductor_config.patch(coordinate_descent_tuning=not original_cd):
        assert inductor_config.coordinate_descent_tuning is (not original_cd)

    assert check_and_restore_state(snap) == []
    assert inductor_config.coordinate_descent_tuning == original_cd


def test_torch_flags_and_group_norm_leaks_are_detected_and_restored():
    original_grad = torch.is_grad_enabled()
    original_dtype = torch.get_default_dtype()
    original_gn = torch.nn.GroupNorm
    snap = snapshot_state(include_process_state=False, include_xfuser_state=False)

    torch.set_grad_enabled(not original_grad)
    torch.set_default_dtype(torch.bfloat16)
    torch.nn.GroupNorm = object

    leaks = check_and_restore_state(snap)

    assert any("torch.grad_enabled" in item for item in leaks)
    assert any("torch.default_dtype" in item for item in leaks)
    assert any("torch.group_norm" in item for item in leaks)
    assert torch.is_grad_enabled() == original_grad
    assert torch.get_default_dtype() == original_dtype
    assert torch.nn.GroupNorm is original_gn


def test_process_state_guard_restores_cwd_and_controlled_env_vars(tmp_path):
    original_cwd = os.getcwd()
    prev_triton = os.environ.get("TRITON_CACHE_DIR")
    os.environ["XDIT_GUARD_PREEXISTING"] = "before"
    try:
        os.environ.pop("TRITON_CACHE_DIR", None)
        snap = snapshot_state(include_process_state=True, include_xfuser_state=False)

        os.chdir(tmp_path)
        os.environ["XDIT_GUARD_PREEXISTING"] = "after"
        os.environ["XFUSER_GUARD_ADDED"] = "1"
        os.environ["TRITON_CACHE_DIR"] = str(tmp_path / "triton")
        os.environ["THIRD_PARTY_INIT_VAR"] = "keep"

        leaks = check_and_restore_state(snap)

        assert any("os.getcwd()" in item for item in leaks)
        assert any("XDIT_GUARD_PREEXISTING" in item for item in leaks)
        assert any("XFUSER_GUARD_ADDED" in item for item in leaks)
        assert not any("TRITON_CACHE_DIR" in item for item in leaks)
        assert not any("THIRD_PARTY_INIT_VAR" in item for item in leaks)
        assert os.getcwd() == original_cwd
        assert os.environ["XDIT_GUARD_PREEXISTING"] == "before"
        assert "XFUSER_GUARD_ADDED" not in os.environ
        assert os.environ.get("THIRD_PARTY_INIT_VAR") == "keep"
    finally:
        os.chdir(original_cwd)
        os.environ.pop("XDIT_GUARD_PREEXISTING", None)
        os.environ.pop("XFUSER_GUARD_ADDED", None)
        if prev_triton is None:
            os.environ.pop("TRITON_CACHE_DIR", None)
        else:
            os.environ["TRITON_CACHE_DIR"] = prev_triton
        os.environ.pop("THIRD_PARTY_INIT_VAR", None)


def test_xfuser_singleton_leaks_are_detected_and_cleaned():
    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import attention_a2a, runtime_state

    snap = snapshot_state(include_process_state=False, include_xfuser_state=True)

    runtime_state._RUNTIME = SimpleNamespace(leaked=True)
    get_cache_manager().register_cache_entry(torch.nn.Linear(1, 1), "attn")
    attention_a2a._OP_CACHE[("guard-test",)] = SimpleNamespace()

    leaks = check_and_restore_state(snap)

    assert any("runtime_state._RUNTIME" in item for item in leaks)
    assert any("cache_manager" in item for item in leaks)
    assert any("attention_a2a" in item for item in leaks)
    assert runtime_state._RUNTIME is None
    assert not get_cache_manager().cache
    assert not attention_a2a._OP_CACHE


def test_format_leak_report_lists_owner_and_entries():
    report = format_leak_report("tests/sample.py::test_a", ["torch.grad_enabled: True -> False"])
    assert "tests/sample.py::test_a" in report
    assert "torch.grad_enabled: True -> False" in report


def test_pytest_guard_catches_fixture_leak_restores_and_preserves_teardown_error(tmp_path):
    (tmp_path / "conftest.py").write_text(_ROOT_CONFTEST.read_text())
    (tmp_path / "test_guard_behavior.py").write_text(
        textwrap.dedent(
            """
            import pytest
            import torch
            import torch._inductor.config as inductor_config

            @pytest.fixture
            def leaking_setup_fixture():
                inductor_config.coordinate_descent_tuning = not inductor_config.coordinate_descent_tuning
                yield

            @pytest.fixture
            def failing_teardown_fixture():
                torch.set_grad_enabled(False)
                yield
                raise RuntimeError("original teardown error")

            @pytest.fixture(scope="module")
            def scoped_module_fixture():
                previous = inductor_config.coordinate_descent_tuning
                inductor_config.coordinate_descent_tuning = not previous
                yield not previous
                inductor_config.coordinate_descent_tuning = previous

            def test_1_first_import_or_fixture_leak(leaking_setup_fixture):
                assert inductor_config.coordinate_descent_tuning is True

            def test_2_sees_restored_setting():
                assert inductor_config.coordinate_descent_tuning is False

            def test_3_scoped_patch_passes():
                with inductor_config.patch(coordinate_descent_tuning=True):
                    assert inductor_config.coordinate_descent_tuning is True

            def test_4_teardown_exception_preserved(failing_teardown_fixture):
                assert not torch.is_grad_enabled()

            def test_5_sees_restored_grad_after_teardown_error():
                assert torch.is_grad_enabled()

            def test_6_module_fixture_first(scoped_module_fixture):
                assert inductor_config.coordinate_descent_tuning is scoped_module_fixture

            def test_7_module_fixture_second(scoped_module_fixture):
                assert inductor_config.coordinate_descent_tuning is scoped_module_fixture
            """
        )
    )

    result = _run_pytest_on(tmp_path)
    output = result.stdout + result.stderr

    assert result.returncode != 0
    assert "test_1_first_import_or_fixture_leak leaked process-global state" in output
    assert "torch._inductor.config.coordinate_descent_tuning: False -> True" in output
    assert "original teardown error" in output
    assert "7 passed, 2 errors" in output


def test_pytest_guard_catches_first_import_config_override(tmp_path):
    (tmp_path / "conftest.py").write_text(_ROOT_CONFTEST.read_text())
    (tmp_path / "test_first_import.py").write_text(
        textwrap.dedent(
            """
            def test_1_imports_and_mutates_inductor_config():
                import torch._inductor.config as inductor_config

                inductor_config.coordinate_descent_tuning = True

            def test_2_sees_restored_default():
                import torch._inductor.config as inductor_config

                assert inductor_config.coordinate_descent_tuning is False
            """
        )
    )

    result = _run_pytest_on(tmp_path)
    output = result.stdout + result.stderr

    assert result.returncode != 0
    assert "test_1_imports_and_mutates_inductor_config leaked process-global state" in output
    assert "torch._inductor.config.coordinate_descent_tuning: False -> True" in output
    assert "2 passed, 1 error" in output
