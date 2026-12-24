import copy
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    ("fp4", "fp6", "a6w4", "hybrid", "expected"),
    [
        (False, True, False, False, "fp6"),
        (True, True, False, False, "fp4_fp6"),
        (True, True, False, True, "fp4_fp6"),
        (False, False, True, False, "a6w4"),
        (True, False, True, True, "fp4_a6w4"),
    ],
)
def test_runtime_selects_aiter_mxfp_formats(fp4, fp6, a6w4, hybrid, expected):
    from xfuser.model_executor.models.runner_models.loading.contracts import (
        QuantizationBackend,
        select_runtime_quantization,
    )

    config = SimpleNamespace(
        use_fp8_gemms=False,
        use_fp4_gemms=fp4,
        use_fp6_gemms=fp6,
        use_a6w4_gemms=a6w4,
        use_int8_gemms=False,
        use_hybrid_gemm_schedule=hybrid,
    )

    format_, backend = select_runtime_quantization(
        config,
        aiter_fp8_active=False,
        cuda_active=False,
    )

    assert format_.value == expected
    assert backend is QuantizationBackend.AITER


def test_wan22_reuses_existing_fp4_and_quality_targets_for_mxfp6():
    from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
        QuantizationPlan,
    )
    from xfuser.model_executor.models.runner_models.wan import xFuserWan22T2VModel

    model = object.__new__(xFuserWan22T2VModel)
    model.settings = copy.deepcopy(xFuserWan22T2VModel.settings)
    model._customize_settings(SimpleNamespace())
    model.config = SimpleNamespace(use_fp8_text_encoder=False, use_fp6_gemms=True)
    plan = QuantizationPlan(model)

    assert plan.module_list("fp4") == ["transformer.blocks"]
    assert plan.module_list("fp6") == [
        "transformer.blocks",
        "transformer_2.blocks",
    ]
    assert set(plan.module_list("fp8")) - set(plan.module_list("fp4")) == {"transformer_2.blocks"}


def test_wan22_logs_explicit_fp4_fp6_mapping(monkeypatch):
    from xfuser.config.gemm import GemmQuantizationSpec
    from xfuser.model_executor.models.runner_models.loading import quantization_plan

    messages = []
    model = SimpleNamespace(
        config=SimpleNamespace(
            gemm_quantization_spec=GemmQuantizationSpec("fp4", "fp6"),
            gemm_high_precision_targets="model",
            use_hybrid_gemm_schedule=False,
        ),
        settings=SimpleNamespace(
            fp4_gemm_module_list=["transformer.blocks"],
            fp8_gemm_module_list=[
                "transformer.blocks",
                "transformer_2.blocks",
            ],
            fp8_precision_overrides=None,
            fp8_precision_override_suffixes=None,
        ),
    )
    monkeypatch.setattr(quantization_plan, "log", messages.append)

    quantization_plan.QuantizationPlan(model).log_gemm_plan()

    assert messages[-2:] == [
        "GEMM quantization: transformer.blocks -> FP4",
        "GEMM quantization: transformer_2.blocks -> FP6",
    ]


def test_wan22_mixed_mode_routes_primary_to_fp4_and_second_transformer_to_fp6(
    monkeypatch,
):
    from xfuser.model_executor.models.runner_models.loading import placement

    calls = []
    monkeypatch.setattr(placement, "log", lambda *args, **kwargs: None)
    fp4_blocks, fp6_blocks = object(), object()
    model = SimpleNamespace(
        config=SimpleNamespace(
            use_fp4_gemms=True,
            use_fp6_gemms=True,
            use_hybrid_gemm_schedule=False,
            enable_model_cpu_offload=False,
            enable_sequential_cpu_offload=False,
            enable_group_cpu_offload=False,
        ),
        settings=SimpleNamespace(
            fp8_precision_overrides=None,
            fp8_precision_override_suffixes=None,
            fp8_gemm_include_suffixes=None,
        ),
        pipe=SimpleNamespace(
            transformer=SimpleNamespace(blocks=fp4_blocks),
            transformer_2=SimpleNamespace(blocks=fp6_blocks),
        ),
    )
    loader = SimpleNamespace(
        model=model,
        backends=SimpleNamespace(
            format_entries=lambda: ("transformer.blocks",),
            format=SimpleNamespace(convert_module=lambda module, **kwargs: calls.append(("fp4", module))),
            fp6=SimpleNamespace(convert_module=lambda module, **kwargs: calls.append(("fp6", module))),
        ),
        quantization_plan=SimpleNamespace(
            module_list=lambda format_name="fp8": (
                ["transformer.blocks"] if format_name == "fp4" else ["transformer.blocks", "transformer_2.blocks"]
            )
        ),
        quantization_ledger=SimpleNamespace(
            streaming_targets=set(),
            claim_description=lambda component: None,
            already_quantized=lambda **kwargs: set(),
        ),
    )

    placement.setup_mxfp4_gemms(loader, local_rank=0)

    assert calls == [("fp4", fp4_blocks), ("fp6", fp6_blocks)]


def test_only_supported_wan_runners_enable_mxfp6():
    from xfuser.model_executor.models.runner_models.wan import (
        xFuserWan21I2VModel,
        xFuserWan21T2VModel,
        xFuserWan21VACEModel,
        xFuserWan22DistilledI2VModel,
        xFuserWan22TI2VModel,
    )

    assert xFuserWan21I2VModel.capabilities.use_fp6_gemms
    assert xFuserWan21T2VModel.capabilities.use_fp6_gemms
    assert xFuserWan22DistilledI2VModel.capabilities.use_fp6_gemms
    assert xFuserWan22TI2VModel.capabilities.use_fp6_gemms
    assert not xFuserWan21VACEModel.capabilities.use_fp6_gemms


def test_wan_mxfp6_declaration_keeps_existing_load_modes():
    from xfuser.model_executor.models.runner_models.loading.contracts import (
        LoadDeclaration,
        MaterializationMode,
        QuantizationBackend,
        QuantizationFormat,
    )
    from xfuser.model_executor.models.runner_models.wan import xFuserWan21T2VModel

    declaration = LoadDeclaration.for_runner(
        xFuserWan21T2VModel.capabilities,
        load_support=xFuserWan21T2VModel.load_support,
        fsdp_strategy=xFuserWan21T2VModel.settings.fsdp_strategy,
    )

    assert (
        QuantizationFormat.FP6,
        QuantizationBackend.AITER,
    ) in declaration.quantization_contracts
    assert (
        QuantizationFormat.FP4_FP6,
        QuantizationBackend.AITER,
    ) in declaration.quantization_contracts
    assert MaterializationMode.FSDP_META in declaration.materialization_modes
    assert MaterializationMode.REPLICATED_META in declaration.materialization_modes


def test_aiter_mxfp6_probe_requires_gfx950(monkeypatch):
    from xfuser.model_executor.models.runner_models.loading import format_backends

    api = SimpleNamespace(
        quant_mxfp6_gemm=lambda value: value,
        gemm_a6w6=lambda *args: None,
        mxfp6_gemm_pack_size=lambda rows, features: (rows, features),
    )
    real_import = format_backends.import_module
    monkeypatch.setattr(
        format_backends,
        "import_module",
        lambda name: api if name == "aiter" else real_import(name),
    )

    assert format_backends._probe_aiter_mxfp6_apis(lambda: "gfx950") == (
        True,
        None,
    )
    available, reason = format_backends._probe_aiter_mxfp6_apis(lambda: "gfx942")
    assert not available
    assert "gfx950" in reason


@pytest.mark.parametrize("high_format", ["fp6", "a6w4"])
def test_fp4_hybrid_builds_selected_high_branch(monkeypatch, high_format):
    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import (
        mixed_mxfp_linear,
        mxfp4_linear,
        mxfp6_linear,
    )

    class StubLinear(torch.nn.Module):
        def __init__(self, in_features, out_features, **kwargs):
            super().__init__()

        def load_and_quantize_weights(self, weight, bias=None, **kwargs):
            pass

    class StubFP4(StubLinear):
        pass

    class StubFP6(StubLinear):
        pass

    class StubA6W4(StubLinear):
        pass

    monkeypatch.setattr(mxfp4_linear, "xFuserMXFP4Linear", StubFP4)
    monkeypatch.setattr(mxfp6_linear, "xFuserMXFP6Linear", StubFP6)
    monkeypatch.setattr(mixed_mxfp_linear, "xFuserA6W4Linear", StubA6W4)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16))

    runner_utils.quantize_linear_layers_to_fp4(
        model,
        use_hybrid_schedule=True,
        use_fp6_for_overrides=high_format == "fp6",
        use_a6w4_for_overrides=high_format == "a6w4",
        device="cpu",
    )

    assert isinstance(model[0], mxfp4_linear.xFuserHybridMXFP4Linear)
    assert isinstance(model[0].low_precision_linear, StubFP4)
    expected = StubFP6 if high_format == "fp6" else StubA6W4
    assert isinstance(model[0].high_precision_linear, expected)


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


def test_mxfp6_host_layout_also_packs_the_rows_in_the_hosts_order(monkeypatch):
    from xfuser.model_executor.layers import mxfp6_linear

    order = torch.tensor([2, 0, 3, 1])
    host = SimpleNamespace(host_weight_order=lambda rows: order[:rows])
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.pre_attention_monokernel", host)
    a6w6 = SimpleNamespace(quant_mxfp6_gemm=lambda value: (value.clone(), value[:, 0].clone()))
    monkeypatch.setitem(sys.modules, "aiter.ops.gemm_op_a6w6", a6w6)
    weight = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)

    layer = mxfp6_linear.xFuserMXFP6Linear(3, 4, bias=False, host_layout=True)
    layer.load_and_quantize_weights(weight)
    plain = mxfp6_linear.xFuserMXFP6Linear(3, 4, bias=False)
    plain.load_and_quantize_weights(weight)

    assert torch.equal(layer.weight_packed, weight)
    assert torch.equal(layer.weight_packed_host, weight[order])
    assert torch.equal(layer.weight_scale_host, weight[order][:, 0])
    assert "weight_packed_host" not in layer.state_dict()
    assert not hasattr(plain, "weight_packed_host")


class _StubMXFP6Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, host_layout=False):
        super().__init__()
        self.host_layout = host_layout

    def load_and_quantize_weights(self, weight, bias=None, *, device=None):
        self.packed = weight


@pytest.mark.parametrize("fuse_qkv", [False, True])
def test_fp6_conversion_fuses_wan_self_attention_qkv_for_the_monokernel(monkeypatch, fuse_qkv):
    """Only the fused projection is packed for the host; cross-attention keeps its projections."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import mxfp6_linear

    monkeypatch.setattr(mxfp6_linear, "xFuserMXFP6Linear", _StubMXFP6Linear)
    block = torch.nn.Module()
    block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)
    qkv = torch.cat([block.attn1.to_q.weight, block.attn1.to_k.weight, block.attn1.to_v.weight]).detach().clone()

    runner_utils.quantize_linear_layers_to_fp6(block, fuse_qkv=fuse_qkv)

    if fuse_qkv:
        assert not hasattr(block.attn1, "to_q")
        assert block.attn1.to_qkv.host_layout
        assert torch.equal(block.attn1.to_qkv.packed, qkv)
    else:
        assert not hasattr(block.attn1, "to_qkv")
        assert not block.attn1.to_q.host_layout
    assert not block.attn1.to_out[0].host_layout
    assert not block.attn2.to_q.host_layout
    assert not hasattr(block.attn2, "to_qkv")


class _StubMXFP4Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, host_layout=False):
        super().__init__()
        self.host_layout = host_layout

    def load_and_quantize_weights(self, weight, bias=None):
        self.quantized = weight


@pytest.mark.parametrize("hybrid", [False, True])
def test_fp4_conversion_fuses_wan_self_attention_qkv_for_the_monokernel(monkeypatch, hybrid):
    """Each linear of the fused projection is packed for its host, the MXFP6 override's and
    the hybrid schedule's included; cross-attention keeps its projections."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import mxfp4_linear, mxfp6_linear

    monkeypatch.setattr(mxfp4_linear, "xFuserMXFP4Linear", _StubMXFP4Linear)
    monkeypatch.setattr(mxfp6_linear, "xFuserMXFP6Linear", _StubMXFP6Linear)
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in model.blocks:
        block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
        block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)

    runner_utils.quantize_linear_layers_to_fp4(
        model, fp8_layers=("blocks.0.",), use_hybrid_schedule=hybrid, use_fp6_for_overrides=True, fuse_qkv=True
    )

    def linears(projection):
        if isinstance(projection, mxfp4_linear.xFuserHybridMXFP4Linear):
            return projection.high_precision_linear, projection.low_precision_linear
        return (projection,)

    override, fp4 = (block.attn1.to_qkv for block in model.blocks)
    assert isinstance(override, _StubMXFP6Linear) and override.host_layout
    assert isinstance(fp4, mxfp4_linear.xFuserHybridMXFP4Linear if hybrid else _StubMXFP4Linear)
    assert all(linear.host_layout for linear in linears(fp4))
    for block in model.blocks:
        assert not hasattr(block.attn1, "to_q") and not hasattr(block.attn2, "to_qkv")
        assert not any(linear.host_layout for linear in linears(block.attn1.to_out[0]) + linears(block.attn2.to_q))


def test_fp6_conversion_packs_the_post_attention_projections_for_the_host(monkeypatch):
    """--post_attention_monokernel runs the output projections, the cross-attention's Q and the
    FFN on the A6W6 host; the cross-attention's K and V keep the plain GEMM."""
    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import mxfp6_linear

    monkeypatch.setattr(mxfp6_linear, "xFuserMXFP6Linear", _StubMXFP6Linear)
    block = torch.nn.Module()
    block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)
    block.ffn = FeedForward(128, inner_dim=256, activation_fn="gelu-approximate")

    runner_utils.quantize_linear_layers_to_fp6(block, fuse_qkv=True, post_attention=True)

    host = [block.attn1.to_qkv, block.attn1.to_out[0], block.attn2.to_q, block.attn2.to_out[0]]
    host += [block.ffn.net[0].proj, block.ffn.net[2]]
    assert all(layer.host_layout for layer in host)
    assert not block.attn2.to_k.host_layout and not block.attn2.to_v.host_layout


@pytest.mark.parametrize("hybrid", [False, True])
def test_fp4_conversion_packs_the_post_attention_projections_for_the_host(monkeypatch, hybrid):
    """The same projections run on the A4W4 host, and the hybrid schedule's MXFP6 linears of
    them on the A6W6 host; the cross-attention's K and V keep the plain GEMMs."""
    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import mxfp4_linear, mxfp6_linear

    monkeypatch.setattr(mxfp4_linear, "xFuserMXFP4Linear", _StubMXFP4Linear)
    monkeypatch.setattr(mxfp6_linear, "xFuserMXFP6Linear", _StubMXFP6Linear)
    block = torch.nn.Module()
    block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)
    block.ffn = FeedForward(128, inner_dim=256, activation_fn="gelu-approximate")

    runner_utils.quantize_linear_layers_to_fp4(
        block, use_hybrid_schedule=hybrid, use_fp6_for_overrides=True, fuse_qkv=True, post_attention=True
    )

    def linears(projection):
        if isinstance(projection, mxfp4_linear.xFuserHybridMXFP4Linear):
            return projection.high_precision_linear, projection.low_precision_linear
        return (projection,)

    host = [block.attn1.to_qkv, block.attn1.to_out[0], block.attn2.to_q, block.attn2.to_out[0]]
    host += [block.ffn.net[0].proj, block.ffn.net[2]]
    assert all(linear.host_layout for layer in host for linear in linears(layer))
    assert len(linears(block.ffn.net[2])) == (2 if hybrid else 1)
    assert not any(linear.host_layout for layer in (block.attn2.to_k, block.attn2.to_v) for linear in linears(layer))
