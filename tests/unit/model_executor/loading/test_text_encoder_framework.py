"""Dependency-light contracts for text-encoder framework integration."""

import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
ADAPTER_PATH = ROOT / "xfuser/model_executor/models/runner_models/loading/text_encoder_adapter.py"
LOADING_DIR = ROOT / "xfuser/model_executor/models/runner_models/loading"


# A synthetic package over the loading directory, so that the adapter module loads without the
# rest of the app and its relative imports resolve.
_PKG = "te_framework_pkg"


def _package():
    if _PKG not in sys.modules:
        package = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(_PKG, None, is_package=True))
        package.__path__ = [str(LOADING_DIR)]
        sys.modules[_PKG] = package
    return sys.modules[_PKG]


def _load_module(path, name):
    _package()
    spec = importlib.util.spec_from_file_location(f"{_PKG}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{_PKG}.{name}"] = module
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    return SimpleNamespace(adapter=_load_module(ADAPTER_PATH, "te_framework_adapter"))


def _backend(impl, **measured):
    """The FP8 adapter of one implementation, with the given capability."""
    from xfuser.model_executor.models.runner_models.loading.quant_adapter import Capability, adapter_class

    return adapter_class("fp8", impl)(Capability(available=True, **measured))


def _prepare(adapter, **overrides):
    from xfuser.model_executor.models.runner_models.loading.quant_adapter import prepare_text_encoder_load

    options = dict(
        component_name="text_encoder",
        roots=("encoder.block",),
        leaf_format=lambda name: "fp8" if name.startswith("encoder.block.") else None,
        whole=True,
    )
    options.update(overrides)
    return prepare_text_encoder_load(adapter, **options)


def _encoder_structure():
    from torch import nn

    return nn.ModuleDict(
        {
            "encoder": nn.ModuleDict({"block": nn.ModuleList([nn.Linear(4, 4)])}),
            "shared": nn.Linear(4, 4),
            "lm_head": nn.Linear(4, 4),
        }
    )


def test_import_has_no_diffusers_or_transformers_dependency(monkeypatch):
    blocked = {"diffusers", "transformers", "torchao"}
    real_import = __import__

    def guarded(name, *args, **kwargs):
        if name.split(".", 1)[0] in blocked:
            raise AssertionError(f"eager framework import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded)
    _load_module(ADAPTER_PATH, "te_adapter_import_probe")


def test_transformers_5_probe_is_lazy_and_actionable(modules):
    a = modules.adapter

    supported = a.probe_transformers_streaming_loader(find_spec=lambda name: object())
    unsupported = a.probe_transformers_streaming_loader(find_spec=lambda name: None)

    assert supported.available
    assert supported.reason is None
    assert not unsupported.available
    assert "transformers>=5.0" in unsupported.reason
    assert "core_model_loading" in unsupported.reason


def test_torchao_pipeline_mapping_uses_exact_exclusions_for_multiple_encoders(
    modules,
):
    a = modules.adapter
    calls = []
    framework = a.TextEncoderFrameworkAdapter(
        pipeline_config_factory=lambda mapping: SimpleNamespace(quant_mapping=mapping),
        torchao_config_factory=lambda exclusions, row_scales: (
            calls.append(exclusions) or ("torchao", tuple(exclusions))
        ),
    )

    config = framework.pipeline_quantization_config(
        {
            "text_encoder": framework.component_quantization_config(
                backend="torchao",
                targets=("encoder.block",),
                exclusions=("shared", "lm_head"),
            ),
            "text_encoder_2": framework.component_quantization_config(
                backend="torchao",
                targets=("model.layers",),
                exclusions=("embed_tokens", "lm_head"),
            ),
        }
    )

    assert calls == [
        ["shared", "lm_head"],
        ["embed_tokens", "lm_head"],
    ]
    assert config.quant_mapping == {
        "text_encoder": ("torchao", ("shared", "lm_head")),
        "text_encoder_2": ("torchao", ("embed_tokens", "lm_head")),
    }


def test_aiter_transformers_5_mapping_preserves_targets(modules):
    a = modules.adapter
    framework = a.TextEncoderFrameworkAdapter(
        pipeline_config_factory=lambda mapping: SimpleNamespace(quant_mapping=mapping),
        aiter_config_factory=lambda targets: ("aiter", tuple(targets)),
    )

    config = framework.pipeline_quantization_config(
        {
            "text_encoder": framework.component_quantization_config(
                backend="aiter",
                targets=("model.language_model.layers",),
            )
        }
    )

    assert config.quant_mapping == {
        "text_encoder": (
            "aiter",
            ("model.language_model.layers",),
        )
    }


def test_combined_pipeline_mapping_preserves_transformer_config(modules):
    a = modules.adapter
    transformer = object()
    text_encoder = object()
    existing = SimpleNamespace(quant_mapping={"transformer": transformer})
    framework = a.TextEncoderFrameworkAdapter(
        pipeline_config_factory=lambda mapping: SimpleNamespace(quant_mapping=mapping)
    )

    combined = framework.pipeline_quantization_config(
        {"text_encoder": text_encoder},
        existing=existing,
    )

    assert combined.quant_mapping == {
        "transformer": transformer,
        "text_encoder": text_encoder,
    }
    assert existing.quant_mapping == {"transformer": transformer}


def test_combined_mapping_rejects_component_overwrite(modules):
    a = modules.adapter
    framework = a.TextEncoderFrameworkAdapter(pipeline_config_factory=lambda mapping: mapping)

    with pytest.raises(ValueError, match="refusing to overwrite"):
        framework.pipeline_quantization_config(
            {"transformer": object()},
            existing=SimpleNamespace(quant_mapping={"transformer": object()}),
        )


def test_torchao_te_native_plan_derives_safe_negative_mapping(monkeypatch):
    adapter = _backend("torchao", te_streams=True)
    sentinel = object()
    captured = []
    monkeypatch.setattr(adapter, "text_encoder_stream_config", lambda names: captured.append(names) or sentinel)

    prepared = _prepare(adapter, model_factory=_encoder_structure)

    assert prepared.quantization_config is sentinel
    assert captured == [("shared", "lm_head")]
    assert prepared.descriptor.materialization_mode == "streaming"
    assert prepared.streamed_targets == ("encoder.block",)


def test_aiter_te_native_plan_names_its_targets(monkeypatch):
    adapter = _backend("aiter", te_streams=True)
    sentinel = object()
    captured = []
    monkeypatch.setattr(adapter, "text_encoder_stream_config", lambda names: captured.append(names) or sentinel)

    prepared = _prepare(adapter, model_factory=lambda: pytest.fail("must not inspect structure"))

    assert prepared.quantization_config is sentinel
    assert captured == [("encoder.block",)]
    assert prepared.streamed_targets == ("encoder.block",)

    partial = _prepare(adapter, whole=False)
    assert partial.quantization_config is None
    assert partial.descriptor.materialization_mode == "post_load"


@pytest.mark.parametrize(("row_scales", "granularity"), [(False, "tensor"), (True, "row")])
def test_torchao_te_streaming_follows_the_adapters_row_scales(monkeypatch, row_scales, granularity):
    from xfuser.model_executor.models.runner_models.loading.backend_adapters import TorchaoFp8Adapter
    from xfuser.model_executor.models.runner_models.loading.quant_adapter import Capability

    adapter = TorchaoFp8Adapter(Capability(available=True, te_streams=True), row_scales=row_scales)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(TorchAoConfig=lambda quant_type, modules_to_not_convert: quant_type),
    )
    monkeypatch.setitem(
        sys.modules,
        "xfuser.core.utils.runner_utils",
        SimpleNamespace(build_torchao_fp8_config=lambda *, row_scales: "row" if row_scales else "tensor"),
    )

    prepared = _prepare(adapter, model_factory=_encoder_structure)

    assert prepared.descriptor.materialization_mode == "streaming"
    assert prepared.quantization_config == granularity


def test_transformers_4_aiter_falls_back_to_post_load():
    adapter = _backend(
        "aiter",
        te_streams=False,
        te_streams_reason="transformers>=5.0 streaming loader is unavailable",
    )

    prepared = _prepare(adapter, model_factory=lambda: pytest.fail("must not inspect structure"))

    assert prepared.quantization_config is None
    assert prepared.descriptor.materialization_mode == "post_load"
    assert "transformers>=5.0" in prepared.descriptor.fallback_reason
    assert "text_encoder" in prepared.descriptor.log_message()


def test_transformers_4_raises_before_allocation_without_post_load():
    adapter = _backend(
        "aiter",
        te_streams=False,
        te_streams_reason="transformers>=5.0 is required",
    )
    with pytest.raises(RuntimeError, match="before allocation"):
        _prepare(adapter, supports_post_load=False, model_factory=lambda: pytest.fail("must not allocate"))


def test_missing_te_target_never_quantizes_all_linears():
    adapter = _backend("torchao", te_streams=True)

    prepared = _prepare(adapter, roots=("missing",), model_factory=_encoder_structure)

    assert prepared.quantization_config is None
    assert prepared.descriptor.materialization_mode == "post_load"
    assert "target mapping unavailable" in prepared.descriptor.fallback_reason


def test_a_text_encoder_load_that_the_runner_does_not_stream_converts_later():
    adapter = _backend("torchao", te_streams=True)

    prepared = _prepare(adapter, stream_quant=False, model_factory=lambda: pytest.fail("must not inspect structure"))

    assert prepared.descriptor.materialization_mode == "post_load"
    assert prepared.descriptor.fallback_reason == "streaming disabled by the runner"


def test_installed_torchao_te_pipeline_uses_transformers_config(modules):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    pytest.importorskip("torchao")
    from transformers import TorchAoConfig as TransformersTorchAoConfig

    framework = modules.adapter.TextEncoderFrameworkAdapter()
    te_config = framework.component_quantization_config(
        backend="torchao",
        targets=("encoder.block",),
        exclusions=("shared", "lm_head"),
    )
    pipeline_config = framework.pipeline_quantization_config(
        {
            "text_encoder": te_config,
            "text_encoder_2": framework.component_quantization_config(
                backend="torchao",
                targets=("model.layers",),
                exclusions=("embed_tokens", "lm_head"),
            ),
        }
    )

    assert isinstance(te_config, TransformersTorchAoConfig)
    assert te_config.modules_to_not_convert == ["shared", "lm_head"]
    assert set(pipeline_config.quant_mapping) == {
        "text_encoder",
        "text_encoder_2",
    }
    assert pipeline_config._resolve_quant_config(is_diffusers=False, module_name="text_encoder") is te_config


def test_installed_pipeline_accepts_combined_transformer_and_te_mapping(
    modules,
):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    pytest.importorskip("torchao")
    from diffusers import TorchAoConfig as DiffusersTorchAoConfig

    framework = modules.adapter.TextEncoderFrameworkAdapter()
    transformer_config = DiffusersTorchAoConfig(
        modules.adapter._torchao_quant_type(),
        modules_to_not_convert=["input_proj"],
    )
    existing = framework.pipeline_quantization_config({"transformer": transformer_config})
    te_config = framework.component_quantization_config(
        backend="torchao",
        targets=("encoder.block",),
        exclusions=("shared",),
    )

    combined = framework.pipeline_quantization_config(
        {"text_encoder": te_config},
        existing=existing,
    )

    assert combined._resolve_quant_config(is_diffusers=True, module_name="transformer") is transformer_config
    assert combined._resolve_quant_config(is_diffusers=False, module_name="text_encoder") is te_config
