"""Routing tests for FP8-only blocks inside FP4/hybrid materialization."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.models.runner_models.loading import (
    placement,
    shard,
    transformer_load,
)
from xfuser.model_executor.models.runner_models.loading.quantization_ledger import (
    QuantizationLedger,
)
from xfuser.model_executor.models.runner_models.loading import fp8_backends
from xfuser.model_executor.models.runner_models.loading.contracts import (
    MaterializationMode,
    QuantizationBackend,
    QuantizationFormat,
)
from xfuser.model_executor.models.runner_models.loading.fp8_backends import (
    Fp8BackendCapabilities,
    select_blockwise_fp8_backend,
)


@pytest.fixture(autouse=True)
def _cuda_device(monkeypatch):
    """Pin the effective device to CUDA for tests that assert literal device
    strings: on a CPU-only CI host get_device() would otherwise resolve every
    rank to "cpu", and the rank-local placement assertion would reduce to
    "cpu" == "cpu" (R2: the regression the test exists for would go silent)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: True)


def backends(model):
    """The quantization backend selector under test, bound to a fake model."""
    from xfuser.model_executor.models.runner_models.loading.backend_selection import (
        QuantizationBackends,
    )

    loader = runtime(model)
    selected = QuantizationBackends(loader)
    for runtime_name, fixture_name in (
        ("fp8", "fp8_backend"),
        ("format", "format_backend"),
        ("blockwise_fp8", "blockwise_fp8_backend"),
    ):
        if hasattr(model, fixture_name):
            selected.__dict__[runtime_name] = getattr(model, fixture_name)
    return selected


class _StubPlan:
    def __init__(self, model):
        self.model = model

    def module_list(self, format_name="fp8"):
        if format_name == "fp8":
            return list(self.model.fp8.module_list())
        return list(
            getattr(
                self.model.settings,
                f"{format_name}_gemm_module_list",
                (),
            )
            or ()
        )

    def targets_for(self, component_name, format_name="fp8"):
        if format_name == "fp8" and hasattr(self.model.fp8, "targets_for"):
            return self.model.fp8.targets_for(component_name)
        prefix = f"{component_name}."
        return [
            "" if target == component_name else target[len(prefix) :]
            for target in self.module_list(format_name)
            if target == component_name or target.startswith(prefix)
        ]


def runtime(model):
    """Wrap a legacy-shaped test fixture in the loader-owned runtime surface."""
    plan = _StubPlan(model)
    return SimpleNamespace(
        model=model,
        load_contract=getattr(model, "load_contract", None),
        quantization_plan=plan,
        quantization_ledger=getattr(model, "quantization_ledger", QuantizationLedger()),
        backends=SimpleNamespace(
            fp8=getattr(model, "fp8_backend", None),
            format=getattr(model, "format_backend", None),
            blockwise_fp8=getattr(model, "blockwise_fp8_backend", None),
            format_targets_for=lambda name: plan.targets_for(name, "fp4"),
            fp8_adapter_for=lambda module_path: getattr(model, "fp8_backend", None),
        ),
        fill_eager_transformers=lambda: None,
        replicated_broadcast_load=getattr(model, "_replicated_broadcast_load", lambda: False),
        broadcast_fill_replicated=lambda offload: None,
    )


class RecordingAdapter:
    def __init__(self):
        self.calls = []

    def convert_block(self, block, *, device, filter_fn=None):
        self.calls.append((block, device))


class RecordingFormatAdapter:
    def __init__(self):
        self.calls = []

    def convert_block(self, block, **kwargs):
        self.calls.append((block, kwargs))


class FilterRecordingFp8Adapter:
    backend = QuantizationBackend.TORCHAO

    def __init__(self):
        self.calls = []

    def convert_block(self, block, *, device, filter_fn):
        self.calls.append((block, device, filter_fn))


def _hybrid_model(
    *,
    adapter,
    format_adapter=None,
    overrides=(),
    suffixes=None,
    fp8_include_suffixes=None,
):
    return SimpleNamespace(
        config=SimpleNamespace(
            use_fp4_gemms=True,
            use_fp8_gemms=False,
            use_int8_gemms=False,
            use_hybrid_gemm_schedule=False,
        ),
        settings=SimpleNamespace(
            fp4_gemm_module_list=["transformer.blocks"],
            fp8_precision_overrides=overrides,
            fp8_precision_override_suffixes=suffixes,
            fp8_gemm_include_suffixes=fp8_include_suffixes,
            int8_gemm_module_list=None,
        ),
        fp8=SimpleNamespace(
            module_list=lambda: [
                "transformer.blocks",
                "transformer_2.blocks",
            ]
        ),
        blockwise_fp8_backend=adapter,
        format_backend=format_adapter or RecordingFormatAdapter(),
    )


def test_wan_fp8_only_second_transformer_uses_blockwise_backend(monkeypatch):
    adapter = RecordingAdapter()
    model = _hybrid_model(adapter=adapter)

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer_2", ["blocks"], local_rank=3)
    block = object()
    quantize(block, 0)

    assert adapter.calls == [(block, torch.device("cuda", 3))]
    assert model.format_backend.calls == []


def test_blockwise_fp8_only_target_honors_include_suffixes():
    adapter = FilterRecordingFp8Adapter()
    model = _hybrid_model(
        adapter=adapter,
        fp8_include_suffixes=("attn.to_qkv", "ff.net.0.proj"),
    )

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer_2", ["blocks"], local_rank=0)
    quantize(object(), 0)
    filter_fn = adapter.calls[0][2]

    assert filter_fn(object(), "attn.to_qkv")
    assert filter_fn(object(), "ff.net.0.proj")
    assert not filter_fn(object(), "attn.to_out.0")


def test_native_fp8_streaming_is_disabled_for_suffix_restricted_targets(
    monkeypatch,
):
    observed = {}
    monkeypatch.setattr(
        fp8_backends,
        "prepare_native_transformer_fp8_load",
        lambda _adapter, **kwargs: observed.update(kwargs),
    )
    model = SimpleNamespace(
        settings=SimpleNamespace(
            fp8_gemm_include_suffixes=("attn.to_qkv",),
        )
    )

    transformer_load._prepare_native_load(
        model,
        SimpleNamespace(format=QuantizationFormat.FP8),
        "transformer",
        ("blocks",),
        True,
        lambda: object(),
    )

    assert observed["stream_quant"] is False


def test_native_int8_does_not_receive_fp4_precision_overrides(monkeypatch):
    observed = {}

    def prepare(_adapter, **kwargs):
        observed.update(kwargs)

    from xfuser.model_executor.models.runner_models.loading import format_backends

    monkeypatch.setattr(
        format_backends,
        "prepare_native_transformer_format_load",
        prepare,
    )
    model = SimpleNamespace(
        settings=SimpleNamespace(
            fp8_precision_overrides=("0.",),
            fp8_precision_override_suffixes=(".ff.net.2",),
        ),
        config=SimpleNamespace(use_hybrid_gemm_schedule=True),
    )

    transformer_load._prepare_native_load(
        model,
        SimpleNamespace(format=QuantizationFormat.INT8),
        "transformer",
        ("blocks",),
        True,
        lambda: object(),
    )

    assert observed["precision_prefixes"] == ()
    assert observed["precision_suffixes"] == ()
    assert observed["hybrid"] is False


def test_fp4_target_keeps_precision_overrides_in_fp4_owner(monkeypatch):
    adapter = RecordingAdapter()
    format_adapter = RecordingFormatAdapter()
    model = _hybrid_model(
        adapter=adapter,
        format_adapter=format_adapter,
        overrides=("3.attn.proj", "8.mlp"),
        suffixes=(".net.0.proj",),
    )

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=1)
    block = object()
    quantize(block, 3)

    call_block, call_kwargs = format_adapter.calls[0]
    filter_fn = call_kwargs.pop("filter_fn")
    assert filter_fn(object(), "anything")
    assert [(call_block, call_kwargs)] == [
        (
            block,
            {
                "fp8_layers": ("attn.proj",),
                "fp8_suffix_layers": (".net.0.proj",),
                "hybrid": False,
                "device": torch.device("cuda", 1),
            },
        )
    ]
    assert adapter.calls == []


def test_stage_local_block_uses_global_checkpoint_path_and_policy_index():
    adapter = RecordingAdapter()
    format_adapter = RecordingFormatAdapter()
    model = _hybrid_model(
        adapter=adapter,
        format_adapter=format_adapter,
        overrides=("0.wrong", "7.attn.proj"),
    )
    block = SimpleNamespace(
        _xfuser_checkpoint_fqn="blocks.7",
        _xfuser_checkpoint_block_index=7,
    )
    component = SimpleNamespace(blocks=[block])

    quantize = shard.build_block_quantize_fn(
        runtime(model),
        "transformer",
        ["blocks"],
        local_rank=1,
        component=component,
    )
    quantize(block, 0)

    call_block, call_kwargs = format_adapter.calls[0]
    assert call_block is block
    assert call_kwargs["fp8_layers"] == ("attn.proj",)


@pytest.mark.parametrize(
    ("format_name", "config_flags", "target_setting"),
    [
        (
            "fp4",
            {"use_fp4_gemms": True, "use_int8_gemms": False},
            "fp4_gemm_module_list",
        ),
        (
            "int8",
            {"use_fp4_gemms": False, "use_int8_gemms": True},
            "int8_gemm_module_list",
        ),
    ],
)
def test_blockwise_fp4_and_int8_route_through_format_adapter(
    format_name,
    config_flags,
    target_setting,
):
    adapter = RecordingFormatAdapter()
    settings = SimpleNamespace(
        fp4_gemm_module_list=[],
        int8_gemm_module_list=[],
        fp8_precision_overrides=("2.attn",),
        fp8_precision_override_suffixes=(".proj",),
    )
    setattr(settings, target_setting, ["transformer.blocks"])
    model = SimpleNamespace(
        config=SimpleNamespace(
            use_fp8_gemms=False,
            use_hybrid_gemm_schedule=False,
            **config_flags,
        ),
        settings=settings,
        fp8=SimpleNamespace(module_list=lambda: []),
        blockwise_fp8_backend=None,
        format_backend=adapter,
    )

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=2)
    block = object()
    quantize(block, 2)

    expected = {"device": torch.device("cuda", 2)}
    if format_name == "fp4":
        expected.update(
            fp8_layers=("attn",),
            fp8_suffix_layers=(".proj",),
            hybrid=False,
        )
    call_block, call_kwargs = adapter.calls[0]
    filter_fn = call_kwargs.pop("filter_fn")
    assert filter_fn(object(), "anything")
    assert [(call_block, call_kwargs)] == [(block, expected)]


def test_blockwise_exact_component_target_routes_wrapped_blocks():
    adapter = RecordingFormatAdapter()
    model = SimpleNamespace(
        config=SimpleNamespace(
            use_fp4_gemms=False,
            use_fp8_gemms=False,
            use_int8_gemms=True,
            use_hybrid_gemm_schedule=False,
        ),
        settings=SimpleNamespace(
            fp4_gemm_module_list=[],
            int8_gemm_module_list=["transformer"],
            fp8_precision_overrides=None,
            fp8_precision_override_suffixes=None,
        ),
        fp8=SimpleNamespace(module_list=lambda: []),
        blockwise_fp8_backend=None,
        format_backend=adapter,
    )

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=1)
    block = object()
    quantize(block, 0)

    call_block, call_kwargs = adapter.calls[0]
    filter_fn = call_kwargs.pop("filter_fn")
    assert filter_fn(object(), "anything")
    assert [(call_block, call_kwargs)] == [(block, {"device": torch.device("cuda", 1)})]


def _targeted_block_model(*, format_adapter, fp4=(), int8=(), fp8=()):
    return SimpleNamespace(
        config=SimpleNamespace(
            use_fp4_gemms=bool(fp4),
            use_fp8_gemms=bool(fp8),
            use_int8_gemms=bool(int8),
            use_hybrid_gemm_schedule=False,
        ),
        settings=SimpleNamespace(
            fp4_gemm_module_list=list(fp4),
            int8_gemm_module_list=list(int8),
            fp8_precision_overrides=None,
            fp8_precision_override_suffixes=None,
        ),
        fp8=SimpleNamespace(module_list=lambda: list(fp8)),
        blockwise_fp8_backend=(format_adapter if fp8 else None),
        format_backend=(None if fp8 else format_adapter),
    )


@pytest.mark.parametrize("format_name", ["fp4", "int8", "fp8"])
def test_descendant_target_quantizes_only_block_zero_subpath(format_name):
    adapter = FilterRecordingFp8Adapter() if format_name == "fp8" else RecordingFormatAdapter()
    targets = {format_name: ("transformer.blocks.0.attn",)}
    model = _targeted_block_model(
        format_adapter=adapter,
        fp4=targets.get("fp4", ()),
        int8=targets.get("int8", ()),
        fp8=targets.get("fp8", ()),
    )
    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=0)
    blocks = [object(), object()]

    quantize(blocks[0], 0)
    quantize(blocks[1], 1)

    assert len(adapter.calls) == 1
    call = adapter.calls[0]
    filter_fn = call[2] if format_name == "fp8" else call[1]["filter_fn"]
    assert filter_fn(object(), "attn.proj")
    assert not filter_fn(object(), "mlp.proj")


def test_descendant_target_filter_is_suffix_collision_safe():
    adapter = RecordingFormatAdapter()
    model = _targeted_block_model(
        format_adapter=adapter,
        int8=("transformer.blocks.0.attn",),
    )
    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=0)

    quantize(object(), 0)

    filter_fn = adapter.calls[0][1]["filter_fn"]
    assert filter_fn(object(), "attn.proj")
    assert not filter_fn(object(), "attention.proj")


def test_multiple_wrap_attrs_resolve_flattened_index_to_actual_fqn():
    adapter = RecordingFormatAdapter()
    model = _targeted_block_model(
        format_adapter=adapter,
        int8=("transformer.refiner.0.attn",),
    )
    component = SimpleNamespace(
        blocks=[object(), object()],
        refiner=[object(), object()],
    )
    quantize = shard.build_block_quantize_fn(
        runtime(model),
        "transformer",
        ["blocks", "refiner"],
        local_rank=0,
        component=component,
    )
    flattened = component.blocks + component.refiner

    for index, block in enumerate(flattened):
        quantize(block, index)

    assert len(adapter.calls) == 1
    assert adapter.calls[0][0] is component.refiner[0]
    filter_fn = adapter.calls[0][1]["filter_fn"]
    assert filter_fn(object(), "attn.proj")
    assert not filter_fn(object(), "attention.proj")


@pytest.mark.parametrize(
    "target",
    ["transformer", "transformer.blocks"],
)
def test_whole_component_or_list_target_quantizes_every_wrapped_block(target):
    adapter = RecordingFormatAdapter()
    model = _targeted_block_model(
        format_adapter=adapter,
        int8=(target,),
    )
    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=0)
    blocks = [object(), object()]

    for index, block in enumerate(blocks):
        quantize(block, index)

    assert [call[0] for call in adapter.calls] == blocks
    assert all(call[1]["filter_fn"](object(), "any.linear") for call in adapter.calls)


def test_exact_component_target_maps_to_transformer_root():
    adapter = object()
    model = SimpleNamespace(
        load_contract=SimpleNamespace(requested_format=QuantizationFormat.INT8),
        settings=SimpleNamespace(
            fp4_gemm_module_list=[],
            int8_gemm_module_list=["transformer", "transformer_2.blocks"],
        ),
        format_backend=adapter,
        fp8=SimpleNamespace(targets_for=lambda component: ()),
    )

    assert backends(model).format_targets_for("transformer") == ("",)
    assert backends(model).format_targets_for("transformer_2") == ("blocks",)
    assert backends(model).transformer_adapter("transformer") == (
        adapter,
        ("",),
    )
    assert backends(model).transformer_adapter("transformer_2") == (
        adapter,
        ("blocks",),
    )


@pytest.mark.parametrize(
    ("target", "wrapped", "expected"),
    [
        ("transformer", "blocks", True),
        ("transformer.blocks.attn", "blocks", True),
        ("transformer.blocks", "blocks", True),
        ("transformer.block", "blocks", False),
        ("transformer.blocks_extra", "blocks", False),
    ],
)
def test_format_fsdp_preflight_uses_boundary_safe_path_containment(
    target,
    wrapped,
    expected,
):
    model = SimpleNamespace(
        config=SimpleNamespace(fully_shard_degree=2),
        load_contract=SimpleNamespace(requested_format=QuantizationFormat.INT8),
        settings=SimpleNamespace(
            fsdp_strategy={"transformer": {"wrap_attrs": [wrapped]}},
            fp4_gemm_module_list=[],
            int8_gemm_module_list=[target],
        ),
    )

    assert backends(model).places_format_backend_under_fsdp2() is expected


def test_pure_fp4_wan_targets_require_backend_preflight():
    model = _hybrid_model(adapter=RecordingAdapter())

    assert backends(model).requires_blockwise_fp8()


def test_narrow_fp4_target_preserves_broad_fp8_remainder():
    fp8_adapter = FilterRecordingFp8Adapter()
    fp4_adapter = RecordingFormatAdapter()
    model = _hybrid_model(
        adapter=fp8_adapter,
        format_adapter=fp4_adapter,
    )
    model.settings.fp4_gemm_module_list = ["transformer.blocks.0.attn"]
    model.fp8 = SimpleNamespace(module_list=lambda: ["transformer.blocks"])

    quantize = shard.build_block_quantize_fn(runtime(model), "transformer", ["blocks"], local_rank=2)
    block = object()
    quantize(block, 0)

    fp4_filter = fp4_adapter.calls[0][1]["filter_fn"]
    fp8_filter = fp8_adapter.calls[0][2]
    assert fp4_filter(object(), "attn.proj")
    assert not fp4_filter(object(), "mlp.proj")
    assert not fp4_filter(object(), "attention.proj")
    assert not fp8_filter(object(), "attn.proj")
    assert fp8_filter(object(), "mlp.proj")
    assert fp8_filter(object(), "attention.proj")


def test_narrow_fp4_target_under_broad_fp8_requires_backend_preflight():
    model = _hybrid_model(adapter=RecordingAdapter())
    model.settings.fp4_gemm_module_list = ["transformer.blocks.0.attn"]
    model.fp8 = SimpleNamespace(module_list=lambda: ["transformer.blocks"])

    assert backends(model).requires_blockwise_fp8()


def test_eager_narrow_fp4_target_converts_broad_fp8_remainder(
    monkeypatch,
):
    fp8_calls = []
    broad_module = object()
    model = SimpleNamespace(
        settings=SimpleNamespace(
            fp4_gemm_module_list=["transformer.blocks.0.attn"],
            fp8_gemm_include_suffixes=None,
        ),
        fp8=SimpleNamespace(module_list=lambda: ["transformer.blocks"]),
        pipe=SimpleNamespace(transformer=SimpleNamespace(blocks=broad_module)),
        blockwise_fp8_backend=SimpleNamespace(
            convert_module=lambda module, **kwargs: fp8_calls.append((module, kwargs))
        ),
        quantization_ledger=QuantizationLedger(),
    )
    monkeypatch.setattr(placement, "log", lambda *_args: None)

    placement.setup_fp8_only_gemm_modules(runtime(model), local_rank=1)

    module, kwargs = fp8_calls[0]
    filter_fn = kwargs.pop("filter_fn")
    assert module is broad_module
    assert kwargs == {"device": torch.device("cuda", 1)}
    assert not filter_fn(object(), "0.attn.proj")
    assert filter_fn(object(), "0.mlp.proj")
    assert filter_fn(object(), "1.attn.proj")


def test_eager_fp4_with_fp8_only_target_preflights_component_backend():
    model = _hybrid_model(adapter=RecordingAdapter())
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        materialization_mode=MaterializationMode.EAGER,
    )

    assert backends(model).uses_blockwise_fp8()


@pytest.mark.parametrize(
    ("uses_blockwise", "fp8_text_encoder", "expected"),
    [
        (False, False, ["fp8", "format"]),
        (True, False, ["fp8", "format", "blockwise_fp8"]),
        # Text encoders can take another FP8 backend than the transformer, also checked before allocation.
        (False, True, ["fp8", "format", "text_encoder_fp8"]),
    ],
)
def test_quantization_backends_preflight_resolves_required_adapters(
    monkeypatch, uses_blockwise, fp8_text_encoder, expected
):
    from xfuser.model_executor.models.runner_models.loading.backend_selection import (
        QuantizationBackends,
    )

    observed = []
    for name in ("fp8", "format", "blockwise_fp8", "text_encoder_fp8"):
        monkeypatch.setattr(
            QuantizationBackends,
            name,
            property(lambda _self, name=name: observed.append(name)),
        )
    selected = object.__new__(QuantizationBackends)
    selected.uses_blockwise_fp8 = lambda: uses_blockwise
    selected.model = SimpleNamespace(
        config=SimpleNamespace(use_fp8_text_encoder=fp8_text_encoder),
        settings=SimpleNamespace(fp8_text_encoder_module_list=["text_encoder.encoder.block"]),
    )

    selected.preflight()

    assert observed == expected


def _fsdp_patch_model(
    *,
    strategy,
    fp4_targets=("transformer.blocks",),
    fp8_targets=("transformer.blocks", "transformer_2.blocks"),
    prefixes=(),
    suffixes=(),
    hybrid=False,
    fully_shard_degree=2,
):
    model = SimpleNamespace(
        config=SimpleNamespace(
            fully_shard_degree=fully_shard_degree,
            use_fp4_gemms=True,
            use_hybrid_gemm_schedule=hybrid,
        ),
        settings=SimpleNamespace(
            fsdp_strategy=strategy,
            fp4_gemm_module_list=list(fp4_targets),
            fp8_precision_overrides=prefixes,
            fp8_precision_override_suffixes=suffixes,
        ),
        fp8=SimpleNamespace(module_list=lambda: list(fp8_targets)),
    )
    return model


def test_fp8_only_target_outside_fsdp_strategy_needs_no_torchao_patches():
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.TORCHAO)

    assert not backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter)


def test_fsdp_sharded_fp8_only_torchao_target_needs_patches():
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.TORCHAO)

    assert backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter)


@pytest.mark.parametrize(
    ("prefers", "fully_shard_degree", "expected"),
    [(True, 1, True), (True, 2, False), (False, 1, False)],
)
def test_fp8_row_scales_where_preferred_and_not_under_fsdp2(monkeypatch, prefers, fully_shard_degree, expected):
    from xfuser.core.utils import runner_utils

    monkeypatch.setattr(runner_utils, "prefers_fp8_row_scales", lambda: prefers)
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
        fully_shard_degree=fully_shard_degree,
    )

    assert backends(model)._fp8_row_scales() is expected


@pytest.mark.parametrize(
    ("reason", "fully_shard_degree", "attention_a2a_output", "compile", "cudagraphs", "expected"),
    [
        (None, 1, "none", True, True, True),
        (None, 2, "none", True, True, False),
        (None, 1, "mori", True, True, False),
        # Compiled without CUDA graphs, TorchAO; eager, per-token.
        (None, 1, "none", True, False, False),
        (None, 1, "none", False, False, True),
        ("AITER is not available", 1, "none", True, True, False),
    ],
)
def test_aiter_fp8_per_token_where_available_outside_fsdp2_and_the_output_hop(
    monkeypatch, reason, fully_shard_degree, attention_a2a_output, compile, cudagraphs, expected
):
    from xfuser.core.utils import runner_utils

    monkeypatch.setattr(runner_utils, "aiter_fp8_per_token_reason", lambda: reason)
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
        fully_shard_degree=fully_shard_degree,
    )
    model.config.attention_a2a_output = attention_a2a_output
    model.config.use_torch_compile = compile
    model._transformer_records_cudagraphs = lambda: cudagraphs

    assert backends(model).aiter_fp8_per_token() is expected


def _fp8_run(monkeypatch, backend, text_encoder_backend="auto", **capabilities):
    """A pure-FP8 model whose contract names `backend`, with the capability probe fixed."""
    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.models.runner_models.loading.contracts import LoadContract

    monkeypatch.setattr(fp8_backends, "probe_fp8_backend_capabilities", lambda: Fp8BackendCapabilities(**capabilities))
    monkeypatch.setattr(runner_utils, "prefers_fp8_row_scales", lambda: False)
    return SimpleNamespace(
        config=SimpleNamespace(fully_shard_degree=1, fp8_text_encoder_backend=text_encoder_backend),
        settings=SimpleNamespace(fp8_text_encoder_module_list=["text_encoder.encoder.block"]),
        load_contract=LoadContract(QuantizationFormat.FP8, backend, MaterializationMode.EAGER),
    )


@pytest.mark.parametrize(
    ("backend", "text_encoder_backend", "capabilities", "transformer_adapter", "text_encoder_adapter"),
    [
        (
            QuantizationBackend.AITER,
            "auto",
            {"aiter_per_token": True, "torchao_fp8": True},
            fp8_backends.AiterPerTokenFp8BackendAdapter,
            fp8_backends.TorchaoFp8BackendAdapter,
        ),
        # --gemm_config's fp8_text_encoder_backend: per_token keeps the transformer's per-token GEMM.
        (
            QuantizationBackend.AITER,
            "per_token",
            {"aiter_per_token": True, "torchao_fp8": True},
            fp8_backends.AiterPerTokenFp8BackendAdapter,
            fp8_backends.AiterPerTokenFp8BackendAdapter,
        ),
        (
            QuantizationBackend.TORCHAO,
            "auto",
            {"aiter_per_token": True, "torchao_fp8": True},
            fp8_backends.TorchaoFp8BackendAdapter,
            fp8_backends.TorchaoFp8BackendAdapter,
        ),
        # Where the transformer runs TorchAO, per_token changes nothing.
        (
            QuantizationBackend.TORCHAO,
            "per_token",
            {"aiter_per_token": True, "torchao_fp8": True},
            fp8_backends.TorchaoFp8BackendAdapter,
            fp8_backends.TorchaoFp8BackendAdapter,
        ),
        (
            QuantizationBackend.AITER,
            "auto",
            {"aiter_block_scale": True, "torchao_fp8": True},
            fp8_backends.AiterFp8BackendAdapter,
            fp8_backends.AiterFp8BackendAdapter,
        ),
    ],
)
def test_text_encoder_fp8_is_torchao_where_the_transformer_runs_per_token(
    monkeypatch, backend, text_encoder_backend, capabilities, transformer_adapter, text_encoder_adapter
):
    selected = backends(_fp8_run(monkeypatch, backend, text_encoder_backend, **capabilities))

    assert type(selected.fp8_adapter_for("transformer.blocks")) is transformer_adapter
    assert type(selected.fp8_adapter_for("text_encoder.encoder.block")) is text_encoder_adapter


def test_per_token_run_converts_its_text_encoder_with_torchao_after_the_device_move(monkeypatch):
    """Per-token converts before the device move, TorchAO after it: each walk takes its own targets."""
    events = []
    for adapter_cls in (fp8_backends.AiterPerTokenFp8BackendAdapter, fp8_backends.TorchaoFp8BackendAdapter):
        monkeypatch.setattr(
            adapter_cls,
            "convert_module",
            lambda self, module, **kwargs: events.append((type(self).__name__, module)) or 1,
        )
    pipe = SimpleNamespace(
        transformer=SimpleNamespace(blocks="transformer blocks"),
        text_encoder=SimpleNamespace(encoder=SimpleNamespace(block="text encoder blocks")),
        components={},
    )
    pipe.to = lambda device: events.append(("moved", device)) or pipe
    model = _fp8_run(monkeypatch, QuantizationBackend.AITER, aiter_per_token=True, torchao_fp8=True)
    model.config = SimpleNamespace(
        fully_shard_degree=1,
        enable_model_cpu_offload=False,
        enable_sequential_cpu_offload=False,
        enable_group_cpu_offload=False,
        use_fp4_gemms=False,
        use_fp8_gemms=True,
        use_int8_gemms=False,
    )
    model.settings.fp8_gemm_include_suffixes = None
    model.fp8 = SimpleNamespace(module_list=lambda: ["transformer.blocks", "text_encoder.encoder.block"])
    model.pipe = pipe
    model.quantization_ledger = QuantizationLedger(fp8_descriptor_components={"transformer", "text_encoder"})
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=0))
    loader = runtime(model)
    loader.backends = backends(model)

    placement.place_pipeline_components(loader)

    assert events == [
        ("AiterPerTokenFp8BackendAdapter", "transformer blocks"),
        ("moved", torch.device("cuda", 0)),
        ("TorchaoFp8BackendAdapter", "text encoder blocks"),
    ]


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("transformer", True),
        ("transformer.blocks.attn", True),
        ("transformer.blocks", True),
        ("transformer.block", False),
        ("transformer.blocks_extra", False),
    ],
)
def test_fp8_fsdp_preflight_uses_boundary_safe_path_containment(
    target,
    expected,
):
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        fp4_targets=(),
        fp8_targets=(target,),
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.TORCHAO)

    assert backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter) is expected


def test_fsdp_sharded_fp8_only_aiter_target_needs_no_torchao_patches():
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.AITER)

    assert not backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter)


@pytest.mark.parametrize(
    ("prefixes", "suffixes", "hybrid"),
    [
        (("0.",), (), False),
        ((), (".net.0.proj",), False),
        ((), (), True),
    ],
)
def test_fsdp_sharded_fp4_torchao_fp8_paths_need_patches(
    prefixes,
    suffixes,
    hybrid,
):
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        prefixes=prefixes,
        suffixes=suffixes,
        hybrid=hybrid,
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.AITER)

    assert backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter)


def test_fp4_torchao_fp8_paths_outside_fsdp_strategy_need_no_patches():
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
        prefixes=("0.",),
    )
    adapter = SimpleNamespace(backend=QuantizationBackend.AITER)

    assert not backends(model).places_torchao_tensor_subclass_under_fsdp2(adapter)


def test_fsdp_fp4_override_triggers_startup_backend_preflight():
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        fp8_targets=("transformer.blocks",),
        prefixes=("0.",),
    )
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        materialization_mode=MaterializationMode.FSDP_META,
    )

    assert backends(model).uses_blockwise_fp8()


def test_eager_fsdp_fp8_triggers_startup_backend_preflight():
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        fp4_targets=(),
        fp8_targets=("transformer.blocks",),
    )
    model.config.use_fp4_gemms = False
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP8,
        materialization_mode=MaterializationMode.EAGER,
    )

    assert backends(model).uses_blockwise_fp8()


def test_fp4_override_outside_strategy_skips_startup_backend_preflight():
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
        fp8_targets=("transformer.blocks",),
        prefixes=("0.",),
    )
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        materialization_mode=MaterializationMode.FSDP_META,
    )

    assert not backends(model).uses_blockwise_fp8()


def test_backend_preflight_uses_component_target_requirement(monkeypatch):
    observed = []
    adapter = SimpleNamespace(backend=QuantizationBackend.TORCHAO)
    monkeypatch.setattr(
        fp8_backends,
        "probe_fp8_backend_capabilities",
        lambda: Fp8BackendCapabilities(),
    )

    def select_backend(contract, *, capabilities, row_scales):
        return adapter

    monkeypatch.setattr(
        fp8_backends,
        "select_blockwise_fp8_backend",
        select_backend,
    )
    monkeypatch.setattr(
        fp8_backends,
        "validate_torchao_fsdp2_patches",
        lambda contract, *, capabilities, required: observed.append(required),
    )
    model = _fsdp_patch_model(
        strategy={"transformer_2": {"wrap_attrs": ["blocks"]}},
    )
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        selected_backend=QuantizationBackend.TORCHAO,
        materialization_mode=MaterializationMode.FSDP_META,
    )

    selected = backends(model).blockwise_fp8

    assert selected is adapter
    assert observed == [True]


def test_component_outside_fsdp_strategy_does_not_block_startup(monkeypatch):
    monkeypatch.setattr(
        fp8_backends,
        "probe_fp8_backend_capabilities",
        lambda: Fp8BackendCapabilities(
            torchao_fp8=True,
            torchao_fsdp_patches=False,
            torchao_fsdp_reason="patches unavailable",
        ),
    )
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
    )
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        selected_backend=QuantizationBackend.TORCHAO,
    )

    adapter = backends(model).blockwise_fp8

    assert adapter.backend is QuantizationBackend.TORCHAO


def test_fsdp_boundary_has_no_global_fp8_patch_assertion(monkeypatch):
    from xfuser.core.utils import runner_utils

    monkeypatch.setattr(runner_utils, "_TORCHAO_FLOAT8_FSDP2_PATCHES", [])
    monkeypatch.setattr(
        shard,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=0),
    )
    monkeypatch.setattr(
        shard,
        "get_fs_group",
        lambda: SimpleNamespace(local_rank=0, device_group=object()),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(use_fp8_gemms=True),
        settings=SimpleNamespace(fsdp_strategy={}),
        pipe=SimpleNamespace(components={}),
        _loader=object(),
    )

    shard.shard_pipeline_components(runtime(model))


def test_fp4_override_under_fsdp_requires_patches_with_aiter_fp8_backend(
    monkeypatch,
):
    monkeypatch.setattr(
        fp8_backends,
        "probe_fp8_backend_capabilities",
        lambda: Fp8BackendCapabilities(
            aiter_block_scale=True,
            torchao_fp8=True,
            torchao_fsdp_patches=False,
            torchao_fsdp_reason="missing fsdp_post_all_gather",
        ),
    )
    model = _fsdp_patch_model(
        strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        prefixes=("0.",),
    )
    model.load_contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        selected_backend=QuantizationBackend.AITER,
    )

    with pytest.raises(ValueError, match=r"FSDP.*fsdp_post_all_gather"):
        backends(model).blockwise_fp8


@pytest.mark.parametrize(
    (
        "platform",
        "fp4_backend",
        "aiter_fp8",
        "setup_name",
        "expected_fp8_backend",
    ),
    [
        (
            "cuda",
            QuantizationBackend.TORCHAO,
            False,
            "setup_nvfp4_gemms",
            QuantizationBackend.TORCHAO,
        ),
        (
            "rdna4_rocm",
            QuantizationBackend.AITER,
            True,
            "setup_mxfp4_gemms",
            QuantizationBackend.AITER,
        ),
        (
            "other_rocm",
            QuantizationBackend.AITER,
            False,
            "setup_mxfp4_gemms",
            QuantizationBackend.TORCHAO,
        ),
    ],
)
def test_eager_fp4_routes_fp8_only_module_by_hardware(
    monkeypatch,
    platform,
    fp4_backend,
    aiter_fp8,
    setup_name,
    expected_fp8_backend,
):
    contract = SimpleNamespace(
        requested_format=QuantizationFormat.FP4,
        selected_backend=fp4_backend,
    )
    adapter = select_blockwise_fp8_backend(
        contract,
        capabilities=Fp8BackendCapabilities(
            aiter_block_scale=aiter_fp8,
            torchao_fp8=True,
            torchao_fsdp_patches=True,
        ),
    )
    fp4_module = object()
    fp8_module = object()
    fp4_calls = []
    fp8_calls = []
    format_adapter = SimpleNamespace(convert_module=lambda module, **kwargs: fp4_calls.append((module, kwargs)))
    adapter.convert_module = lambda module, **kwargs: fp8_calls.append((module, kwargs))
    monkeypatch.setattr(placement, "log", lambda *args, **kwargs: None)
    model = SimpleNamespace(
        settings=SimpleNamespace(
            fp4_gemm_module_list=["transformer.blocks"],
            fp8_precision_overrides=None,
            fp8_precision_override_suffixes=None,
            fp8_gemm_include_suffixes=None,
        ),
        config=SimpleNamespace(use_hybrid_gemm_schedule=False),
        fp8=SimpleNamespace(
            module_list=lambda: [
                "transformer.blocks",
                "transformer_2.blocks",
            ]
        ),
        pipe=SimpleNamespace(
            transformer=SimpleNamespace(blocks=fp4_module),
            transformer_2=SimpleNamespace(blocks=fp8_module),
        ),
        blockwise_fp8_backend=adapter,
        format_backend=format_adapter,
        quantization_ledger=QuantizationLedger(descriptor_components={"transformer"}),
    )
    getattr(placement, setup_name)(runtime(model), local_rank=2)

    assert adapter.backend is expected_fp8_backend, platform
    assert [call[0] for call in fp4_calls] == [fp4_module]
    assert fp8_calls == [(fp8_module, {"device": torch.device("cuda", 2)})]


def test_streamed_fp8_target_does_not_skip_disjoint_target_in_component(
    monkeypatch,
):
    streamed_module = object()
    post_load_module = object()
    fp8_calls = []
    adapter = SimpleNamespace(
        converts_before_device_move=False,
        backend=QuantizationBackend.TORCHAO,
        storage_semantics="tensorwise_dynamic",
        convert_module=lambda module, **kwargs: fp8_calls.append((module, kwargs)),
    )
    pipe = SimpleNamespace(
        transformer=SimpleNamespace(
            blocks=streamed_module,
            encoder=post_load_module,
        )
    )
    pipe.components = {}
    pipe.to = lambda _device: pipe
    model = SimpleNamespace(
        config=SimpleNamespace(
            fully_shard_degree=1,
            enable_model_cpu_offload=False,
            enable_sequential_cpu_offload=False,
            enable_group_cpu_offload=False,
            use_fp4_gemms=False,
            use_fp8_gemms=True,
            use_int8_gemms=False,
            use_hybrid_attn_schedule=False,
            use_hybrid_gemm_schedule=False,
            use_vae_channels_last_format=False,
        ),
        settings=SimpleNamespace(
            int8_gemm_module_list=None,
            fp8_gemm_include_suffixes=None,
        ),
        fp8=SimpleNamespace(
            module_list=lambda: [
                "transformer.blocks",
                "transformer.encoder",
            ]
        ),
        fp8_backend=adapter,
        pipe=pipe,
        quantization_ledger=QuantizationLedger(
            fp8_streaming_targets={"transformer.blocks"},
            fp8_descriptor_components={"transformer"},
        ),
        _replicated_broadcast_load=lambda: False,
    )
    monkeypatch.setattr(
        placement,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=0),
    )

    placement.place_pipeline_components(runtime(model))

    assert fp8_calls == [(post_load_module, {"device": torch.device("cuda", 0)})]
