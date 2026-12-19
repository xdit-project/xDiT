"""FLUX.3 klein base's feed-forward down GEMM on its listed hipBLASLt solution, against hipBLASLt's default."""

import logging

import pytest
import torch

from xfuser.core.utils.aiter_imports import require_aiter
from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason
from xfuser.model_executor.layers import fp8_hipblaslt_solutions as solutions
from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear

pytestmark = pytest.mark.rocm


def _same_bits(a, b):
    """Bit for bit: torch.equal would take -0.0 for 0.0."""
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.fixture
def per_token_fp8():
    """Skip unless AITER's per-token FP8 GEMM is selected here. Asked when the test runs: the check
    imports AITER, which must not happen during collection."""
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(f"AITER per-token FP8 is not selected: {reason}")


@pytest.fixture
def solution_indices(monkeypatch):
    """The solution index of each hipb_mm call from here on."""
    aiter = require_aiter()
    used = []
    hipb_mm = aiter.hipb_mm

    def recorded(*args, **kwargs):
        used.append(kwargs["solution_index"])
        return hipb_mm(*args, **kwargs)

    monkeypatch.setattr(aiter, "hipb_mm", recorded)
    monkeypatch.setattr(solutions, "_checked", {})
    return used


@pytest.fixture
def check_warnings():
    """The warnings of the solution check during this test: its logger does not propagate to caplog."""
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    solutions.logger.addHandler(handler)
    yield lambda: [record.getMessage() for record in records]
    solutions.logger.removeHandler(handler)


@torch.no_grad()
def test_the_down_gemm_takes_its_listed_solution_with_the_default_bytes(
    per_token_fp8, solution_indices, check_warnings, monkeypatch
):
    ((m, n, k), (index, _)) = next(iter(solutions.SOLUTIONS.items()))
    key = (m, n, k)
    generator = torch.Generator(device="cuda").manual_seed(43)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=generator) * k**-0.5
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    x[:, : k // 100] *= 20  # a heavy-tailed SwiGLU output, as the down linear of a feed-forward reads

    def linear():
        layer = xFuserFP8PerTokenLinear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
        layer.load_and_quantize_weights(weight, device="cuda")
        return layer

    def captured(layer):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer(x)
        graph.replay()
        return out

    def checked(layer):
        return solutions._checked.get((key, layer.weight_fp8.device, layer.weight_fp8.dtype))

    monkeypatch.setattr(solutions, "ENABLED", False)
    plain = linear()
    default = plain(x)
    assert solution_indices == [-1]

    # Gate on, the GEMM not checked yet (its linear loaded with the gate off): a captured call keeps -1.
    monkeypatch.setattr(solutions, "ENABLED", True)
    assert _same_bits(captured(plain), default)
    assert solution_indices == [-1, -1] and checked(plain) is None

    # A linear loaded with the gate on checks the listed GEMM at load. Another hipBLASLt build may list the
    # index for another kernel, or not at all; a check that raised is a failure.
    pinned = linear()
    warnings = check_warnings()
    assert not any("the check raised" in warning for warning in warnings), warnings
    if checked(pinned) != index:
        pytest.skip(f"this hipBLASLt does not give solution {index} for {key}: {warnings}")

    # The listed row count takes the solution, captured too; another row count keeps -1; the bytes stay.
    solution_indices.clear()
    assert _same_bits(pinned(x), default)
    assert pinned(x[:-20]).shape == (m - 20, n)
    assert _same_bits(captured(pinned), default)
    assert solution_indices == [index, -1, index]

    # Unchecked, a call outside a capture checks the GEMM itself.
    monkeypatch.setattr(solutions, "_checked", {})
    assert _same_bits(plain(x), default)
    assert checked(plain) == index and solution_indices[-1] == index
