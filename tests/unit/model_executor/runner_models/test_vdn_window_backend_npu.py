"""Behavioral regression tests for the VDN window-backend NPU value domain.

``_resolve_window_backend`` runs while the model loads -- before backend
selection refuses an unsupported ``--attention_backend`` -- so every entry
point is constrained at the resolution boundary: an explicit
``--vdn_window_backend`` override, the backend derived from
``--attention_backend`` (SDPA -> sdpa, AITER -> aiter_ck, AITER_FP8 ->
aiter_fp8), and the default (sdpa). On an effective NPU a non-sdpa result is
refused here, which is the sole validation of the window backend -- ``xFuserArgs``
no longer restates it. Off an NPU the resolution is unchanged.
"""

import types

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3",
    reason="installed diffusers does not include MiniMax-H3",
)

from xfuser.model_executor.models.runner_models import minimax_h3 as minimax_h3_runner


def _resolve(config, monkeypatch, *, npu):
    monkeypatch.setattr(minimax_h3_runner, "_is_npu", lambda: npu)
    self = types.SimpleNamespace(config=types.SimpleNamespace(**config))
    return minimax_h3_runner.xFuserVDNMiniMaxH3Model._resolve_window_backend(self)


def test_vdn_window_backend_resolves_to_sdpa_on_npu_with_defaults(monkeypatch):
    """vdn_window_backend=None and attention_backend=None -> sdpa."""
    assert _resolve({"vdn_window_backend": None, "attention_backend": None}, monkeypatch, npu=True) == "sdpa"


def test_vdn_window_backend_explicit_sdpa_accepted_on_npu(monkeypatch):
    assert _resolve({"vdn_window_backend": "sdpa", "attention_backend": None}, monkeypatch, npu=True) == "sdpa"


@pytest.mark.parametrize("attention_backend", ["aiter", "aiter_fp8"])
def test_vdn_window_backend_derived_aiter_refused_on_npu(monkeypatch, attention_backend):
    """attention_backend=aiter/aiter_fp8 derives aiter_ck/aiter_fp8; on NPU that
    derived value is refused at the resolution boundary (the model loads before
    backend selection would reject the AITER backend)."""
    with pytest.raises(ValueError, match="not available on NPU"):
        _resolve({"vdn_window_backend": None, "attention_backend": attention_backend}, monkeypatch, npu=True)


@pytest.mark.parametrize("window_backend", ["aiter", "aiter_ck", "aiter_fp8"])
def test_vdn_window_backend_explicit_aiter_refused_on_npu(monkeypatch, window_backend):
    """Each explicit aiter choice is refused: the varlen kernels are AITER."""
    with pytest.raises(ValueError, match="not available on NPU"):
        _resolve({"vdn_window_backend": window_backend, "attention_backend": None}, monkeypatch, npu=True)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"vdn_window_backend": None, "attention_backend": None}, "sdpa"),
        ({"vdn_window_backend": None, "attention_backend": "aiter"}, "aiter_ck"),
        ({"vdn_window_backend": None, "attention_backend": "aiter_fp8"}, "aiter_fp8"),
        ({"vdn_window_backend": "aiter_ck", "attention_backend": None}, "aiter_ck"),
        ({"vdn_window_backend": "sdpa", "attention_backend": "aiter"}, "sdpa"),
    ],
)
def test_vdn_window_backend_resolution_off_npu_is_unchanged(monkeypatch, config, expected):
    assert _resolve(config, monkeypatch, npu=False) == expected
