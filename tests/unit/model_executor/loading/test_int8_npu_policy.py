"""NPU int8 model-policy: only NPU-validated models may select the INT8 backend.

NPU enables INT8 (npu_quant_matmul) as a hardware capability, but it was only
validated for the MiniMax-H3 transformer-block family. These tests lock the
two-level contract:

- ``settings.int8_npu_validated`` marks the validated family (capability and the
  selection filter read from this single source of truth);
- ``QuantizationBackends.format_capabilities`` downgrades ``aiter_int8`` on NPU for
  models that do not set it, so an explicit ``--gemm_quantization int8`` fails fast
  (raises) instead of being routed to an untested NPU path;
- GPU/ROCm are untouched (the filter is ``_is_npu()``-guarded).
"""

from types import SimpleNamespace

import pytest


def test_int8_npu_validated_is_a_family_declaration():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
        xFuserMiniMaxH3Model,
        xFuserMiniMaxH3TurboModel,
        xFuserVDNMiniMaxH3Model,
    )

    for cls in (
        xFuserMiniMaxH3Model,
        xFuserFastH3Model,
        xFuserMiniMaxH3TurboModel,
        xFuserVDNMiniMaxH3Model,
    ):
        assert cls.settings.int8_npu_validated is True, cls.__name__


def test_ref2va_and_unrelated_models_are_not_npu_int8_validated():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Ref2VAModel,
    )
    from xfuser.model_executor.models.runner_models.wan import xFuserWan22T2VModel

    # Ref2VA has no int8_gemm_module_list and runs a separate transformer_ref
    # pipeline, so both levels must agree it is not int8-capable.
    ref = xFuserMiniMaxH3Ref2VAModel
    assert ref.settings.int8_npu_validated is False
    assert ref.capabilities.use_int8_gemms is False
    assert ref.capabilities.use_aiter_int8_gemms is False

    # Wan's AITER INT8 declaration is a ROCm feature, not an NPU validation.
    assert xFuserWan22T2VModel.settings.int8_npu_validated is False


def _fake_loader(*, validated: bool) -> SimpleNamespace:
    contract = SimpleNamespace(
        requested_format=SimpleNamespace(value="int8"),
        selected_backend=SimpleNamespace(value="aiter"),
    )
    model = SimpleNamespace(settings=SimpleNamespace(int8_npu_validated=validated))
    return SimpleNamespace(load_contract=contract, model=model)


def test_npu_selection_allows_validated_model(monkeypatch):
    monkeypatch.setattr("xfuser.envs._is_npu", lambda: True)
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.loading.format_backends._probe_npu_int8_gemm",
        lambda: (True, None),
    )
    from xfuser.model_executor.models.runner_models.loading.backend_selection import (
        QuantizationBackends,
    )

    capabilities = QuantizationBackends(_fake_loader(validated=True)).format_capabilities
    assert capabilities.aiter_int8 is True
    assert capabilities.aiter_int8_reason is None


def test_npu_selection_rejects_unvalidated_model(monkeypatch):
    monkeypatch.setattr("xfuser.envs._is_npu", lambda: True)
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.loading.format_backends._probe_npu_int8_gemm",
        lambda: (True, None),
    )
    from xfuser.model_executor.models.runner_models.loading.backend_selection import (
        QuantizationBackends,
    )
    from xfuser.model_executor.models.runner_models.loading.format_backends import (
        select_format_backend,
    )

    loader = _fake_loader(validated=False)
    capabilities = QuantizationBackends(loader).format_capabilities
    assert capabilities.aiter_int8 is False
    assert capabilities.aiter_int8_reason is not None

    # An explicit int8 request must raise, not silently fall back to unquantized.
    with pytest.raises(ValueError, match="AITER INT8 backend is unavailable"):
        select_format_backend(loader.load_contract, capabilities=capabilities)


def test_selection_filter_is_npu_guarded(monkeypatch):
    # On GPU/ROCm the filter must not run: even a model that is not NPU-validated
    # (e.g. Wan2.2 on ROCm gfx950) keeps the raw probe result. Inject a probe that
    # reports AITER INT8 available and verify the selection layer leaves it alone.
    monkeypatch.setattr("xfuser.envs._is_npu", lambda: False)
    from xfuser.model_executor.models.runner_models.loading.backend_selection import (
        QuantizationBackends,
    )
    from xfuser.model_executor.models.runner_models.loading.format_backends import (
        FormatBackendCapabilities,
    )

    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.loading.format_backends.probe_format_backend_capabilities",
        lambda **kw: FormatBackendCapabilities(aiter_int8=True, aiter_int8_reason=None),
    )
    capabilities = QuantizationBackends(_fake_loader(validated=False)).format_capabilities
    assert capabilities.aiter_int8 is True
    assert capabilities.aiter_int8_reason is None
