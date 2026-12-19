"""When a per-token FP8 GEMM takes its listed hipBLASLt solution, and when it keeps the default."""

import logging
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import fp8_hipblaslt_solutions as solutions

M, N, K = 8, 16, 32
INDEX, KERNEL = 7, "Cijk_recorded_MT256x256x128"


class _HipBLASLt:
    """AITER's hipBLASLt calls: which solutions it lists, the kernel names, and each solution's output."""

    def __init__(self, listed=(3, INDEX), name=KERNEL + ".kd", differs=None, error=None):
        self.listed, self.name, self.differs, self.error = listed, name, differs, error
        self.checks = 0

    def hipb_findallsols(self, codes, weight_t, **kwargs):
        self.checks += 1
        if self.error is not None:
            raise self.error
        assert codes.shape == (M, K) and weight_t.shape == (K, N)
        return list(self.listed)

    def getHipblasltKernelName(self, index):
        return self.name if index == INDEX else "Cijk_other"

    def hipb_mm(self, codes, weight_t, solution_index, out_dtype, scaleA, scaleB):
        out = (codes.float() @ weight_t.float() * scaleA * scaleB).to(out_dtype)
        if self.differs == "zero-sign":
            out[0, 0] = 0.0 if solution_index == -1 else -0.0
        elif self.differs == "lowest-bit" and solution_index != -1:
            out.view(torch.int16)[0, 0] ^= 1
        return out


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(solutions, "SOLUTIONS", {(M, N, K): (INDEX, KERNEL)})
    monkeypatch.setattr(solutions, "_checked", {})


@pytest.fixture
def logged_warnings():
    """The warnings the module logged during this test: its logger does not propagate to caplog."""
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    solutions.logger.addHandler(handler)
    yield lambda: [record.getMessage() for record in records]
    solutions.logger.removeHandler(handler)


def _weight():
    return torch.randn(N, K).to(torch.float8_e4m3fn), torch.rand(1, N)


@pytest.mark.parametrize(
    ("aiter", "index", "reason"),
    [
        (_HipBLASLt(), INDEX, None),
        (_HipBLASLt(listed=(3, 4)), -1, f"does not list solution {INDEX}"),
        (_HipBLASLt(name="Cijk_renumbered"), -1, "not the recorded kernel"),
        (_HipBLASLt(differs="lowest-bit"), -1, f"differs from the default in 1 of {M * N} outputs"),
        (_HipBLASLt(differs="zero-sign"), -1, f"differs from the default in 1 of {M * N} outputs"),
        (_HipBLASLt(error=RuntimeError("no extension")), -1, "the check raised RuntimeError: no extension"),
    ],
    ids=["passes", "not-listed", "other-kernel", "other-bytes", "zero-sign", "raises"],
)
def test_a_listed_gemm_takes_its_solution_only_where_the_check_passes(table, logged_warnings, aiter, index, reason):
    weight, scale = _weight()

    assert solutions.solution_index(aiter, M, weight, scale) == index
    assert solutions.solution_index(aiter, M, weight, scale) == index
    assert aiter.checks == 1
    if reason is None:
        assert logged_warnings() == []
    else:
        (warning,) = logged_warnings()
        assert "keeps hipBLASLt's default solution" in warning and reason in warning


def test_an_unlisted_gemm_keeps_the_default_unchecked(table):
    aiter = _HipBLASLt()
    weight, scale = _weight()

    assert solutions.solution_index(aiter, M + 1, weight, scale) == -1
    solutions.prepare(aiter, weight[:, : K // 2], scale)
    assert aiter.checks == 0


def test_loading_a_listed_linear_checks_its_gemm_once(table):
    aiter = _HipBLASLt()
    weight, scale = _weight()

    solutions.prepare(aiter, weight, scale)
    solutions.prepare(aiter, weight, scale)

    assert aiter.checks == 1
    assert solutions.solution_index(SimpleNamespace(), M, weight, scale) == INDEX
