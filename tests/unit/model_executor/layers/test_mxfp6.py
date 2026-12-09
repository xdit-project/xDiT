import copy
import sys
from types import SimpleNamespace

import pytest
import torch


def test_wan22_reuses_existing_fp4_and_quality_targets_for_mxfp6():
    from xfuser.config.gemm import GemmQuantizationSpec
    from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
        QuantizationPlan,
    )
    from xfuser.model_executor.models.runner_models.wan import xFuserWan22T2VModel

    model = object.__new__(xFuserWan22T2VModel)
    model.settings = copy.deepcopy(xFuserWan22T2VModel.settings)
    model._customize_settings(SimpleNamespace())
    model.config = SimpleNamespace(gemm_quantization_spec=GemmQuantizationSpec("fp4", "fp6"))

    gemm_plan = QuantizationPlan(model).gemm_plan

    # The low format takes the high-noise transformer, and the low-noise transformer takes the high format.
    assert gemm_plan.roots() == ("transformer.blocks", "transformer_2.blocks")
    assert gemm_plan.formats_under("transformer.blocks") == ("fp4",)
    assert gemm_plan.formats_under("transformer_2.blocks") == ("fp6",)
    assert gemm_plan.format_for("transformer.blocks.0.attn1.to_q") == "fp4"
    assert gemm_plan.format_for("transformer_2.blocks.0.attn1.to_q") == "fp6"


def test_wan22_logs_an_explicit_fp4_and_fp6_mapping(monkeypatch):
    from xfuser.config.gemm import GemmQuantizationSpec
    from xfuser.model_executor.models.runner_models.loading import quantization_plan
    from xfuser.model_executor.quant.targets import GemmTargets, Select

    messages = []
    model = SimpleNamespace(
        config=SimpleNamespace(
            gemm_quantization_spec=GemmQuantizationSpec("fp4", "fp6"),
            gemm_high_precision_targets="model",
            use_hybrid_gemm_schedule=False,
        ),
        settings=SimpleNamespace(
            gemm_targets=GemmTargets(
                transformer=Select(roots=("transformer.blocks", "transformer_2.blocks")),
                keep_high=Select(roots=("transformer_2.blocks",)),
            ),
        ),
    )
    model.config.quantize_text_encoder = False
    model.config.ulysses_degree = 1
    model.config.ring_degree = 1
    monkeypatch.setattr(quantization_plan, "log", messages.append)

    quantization_plan.QuantizationPlan(model).log_gemm_plan()

    assert messages[-2:] == [
        "GEMM quantization: transformer.blocks -> FP4",
        "GEMM quantization: transformer_2.blocks -> FP6",
    ]


def test_only_supported_wan_runners_enable_mxfp6():
    from xfuser.model_executor.models.runner_models.wan import (
        xFuserWan21I2VModel,
        xFuserWan21T2VModel,
        xFuserWan21VACEModel,
        xFuserWan22DistilledI2VModel,
        xFuserWan22TI2VModel,
    )

    assert "fp6" in xFuserWan21I2VModel.capabilities.gemm_formats
    assert "fp6" in xFuserWan21T2VModel.capabilities.gemm_formats
    assert "fp6" in xFuserWan22DistilledI2VModel.capabilities.gemm_formats
    assert "fp6" in xFuserWan22TI2VModel.capabilities.gemm_formats
    assert "fp6" not in xFuserWan21VACEModel.capabilities.gemm_formats


def test_wan_mxfp6_declaration_keeps_existing_load_modes():
    from xfuser.model_executor.models.runner_models.loading.contracts import (
        LoadDeclaration,
        MaterializationMode,
    )
    from xfuser.model_executor.models.runner_models.wan import xFuserWan21T2VModel

    declaration = LoadDeclaration.for_runner(
        xFuserWan21T2VModel.capabilities,
        load_support=xFuserWan21T2VModel.load_support,
        fsdp_strategy=xFuserWan21T2VModel.settings.fsdp_strategy,
    )

    assert MaterializationMode.FSDP_META in declaration.materialization_modes
    assert MaterializationMode.REPLICATED_META in declaration.materialization_modes


def test_aiter_mxfp6_probe_requires_gfx950(monkeypatch):
    from xfuser.model_executor.models.runner_models.loading import backend_capabilities as backends

    api = SimpleNamespace(
        quant_mxfp6_gemm=lambda value: value,
        gemm_a6w6=lambda *args: None,
        mxfp6_gemm_pack_size=lambda rows, features: (rows, features),
    )
    real_import = backends.import_module
    monkeypatch.setattr(
        backends,
        "import_module",
        lambda name: api if name == "aiter" else real_import(name),
    )

    assert backends.probe_aiter_mxfp6_apis(lambda: "gfx950") == (
        True,
        None,
    )
    available, reason = backends.probe_aiter_mxfp6_apis(lambda: "gfx942")
    assert not available
    assert "gfx950" in reason


def test_mxfp6_linear_uses_aiter_pack_and_gemm(monkeypatch):
    from xfuser.model_executor.layers import mxfp6_linear

    calls = []

    def pack(value):
        calls.append(("pack", tuple(value.shape)))
        return (
            torch.ones(8, dtype=torch.uint8),
            torch.ones(2, dtype=torch.uint8),
        )

    def gemm(a, b, a_scale, b_scale, rows, out_features, in_features, **kwargs):
        calls.append(("gemm", rows, out_features, in_features))
        return torch.full((rows, out_features), 2.0, dtype=torch.bfloat16)

    a6w6 = SimpleNamespace(quant_mxfp6_gemm=pack, gemm_a6w6=gemm)
    monkeypatch.setitem(sys.modules, "aiter.ops.gemm_op_a6w6", a6w6)

    layer = mxfp6_linear.xFuserMXFP6Linear(4, 3, bias=False)
    layer.load_and_quantize_weights(torch.zeros(3, 4, dtype=torch.bfloat16))
    output = layer(torch.zeros(2, 4, dtype=torch.bfloat16))

    assert output.shape == (2, 3)
    assert torch.all(output == 2)
    assert calls == [
        ("pack", (3, 4)),
        ("pack", (2, 4)),
        ("gemm", 2, 3, 4),
    ]

    state = layer.state_dict()
    monkeypatch.setattr(a6w6, "mxfp6_gemm_pack_size", lambda *args: (8, 2), raising=False)
    restored = mxfp6_linear.xFuserMXFP6Linear(4, 3, bias=False)
    restored.load_state_dict(state)
    assert restored.weight is None
    assert isinstance(restored.weight_packed, torch.nn.Parameter)

    meta_restored = mxfp6_linear.xFuserMXFP6Linear(4, 3, bias=False, device="meta")
    meta_restored.load_state_dict(state)
    assert meta_restored.weight_packed.device.type == "cpu"


def test_gathered_packed_rows_pack_like_the_rows_themselves():
    a6w6 = pytest.importorskip("aiter.ops.gemm_op_a6w6")
    from xfuser.model_executor.layers import mxfp6_linear

    generator = torch.Generator().manual_seed(0)
    weights = [torch.randn(512, 384, generator=generator).to(torch.bfloat16) for _ in range(3)]
    # Two 128-row heads of each weight, as a head group takes them: halves of different tiles.
    rows = torch.cat([torch.arange(128, 256), torch.arange(384, 512)])
    sources = [(*a6w6.quant_mxfp6_gemm(w), w.shape[0], rows) for w in weights]

    gathered = mxfp6_linear.gather_packed_rows(sources)
    direct = a6w6.quant_mxfp6_gemm(torch.cat([w.index_select(0, rows) for w in weights]))

    assert all(torch.equal(a, b) for a, b in zip(gathered, direct))
    assert mxfp6_linear.packed_row_gather_matches(torch.device("cpu"), 384)
