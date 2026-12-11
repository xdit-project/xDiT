"""Unit tests for the memory-efficient load's branch selection.

Both loads are collective, so choosing the wrong branch hangs the run instead of raising: hence
--memory_efficient_replicated_load being opt-in rather than inferred, hence its exclusions
(weight-splitting parallelism, single rank, runners that do not build through the meta seams), and
hence a fill strategy chosen by identity rather than by guessing from a component's name. Those
decisions are pure and worth pinning on CPU; the fills themselves need multiple GPUs and are covered
by the GPU suite.

Run with:
    python -m pytest tests/unit/model_executor/loading/test_replicated_load.py -v
"""

from functools import partial
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.model_executor.quant.targets import GemmTargets, Select, resolve

# One transformer target.
_BLOCKS = GemmTargets(transformer=Select(roots=("transformer.blocks",)))

# Two transformer targets. A tiered run holds the second one at the high format.
_TWO_TARGETS = GemmTargets(
    transformer=Select(roots=("transformer.blocks", "transformer.encoder")),
    keep_high=Select(roots=("transformer.encoder",)),
)

# One layer of a block that a tiered run holds at the high format.
_CARVED = GemmTargets(
    transformer=Select(roots=("transformer.blocks",)),
    keep_high=Select(roots=("transformer.blocks.0.override",)),
)

# One text encoder target.
_ENCODER = GemmTargets(text_encoder=Select(roots=("text_encoder.encoder.block",)))
from xfuser.model_executor.models.runner_models.loading import (
    meta_load,
    text_encoder_plan,
    transformer_load,
)
from xfuser.model_executor.models.runner_models.loading.meta_load import (
    ModelLoader,
)
from xfuser.model_executor.models.runner_models.loading.backend_selection import (
    QuantizationBackends,
)
from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
    QuantizationPlan,
)
from xfuser.model_executor.models.runner_models.loading.contracts import (
    LoadDeclaration,
    LoadRoute,
    LoadSupport,
    STANDARD_LOAD_ROUTES,
    UnsupportedLoadContract,
)
from xfuser.model_executor.models.runner_models.loading.quant_adapter import Capability, adapter_class
from xfuser.model_executor.models.runner_models.loading.quantization_ledger import (
    QuantizationLedger,
)
from xfuser.model_executor.models.runner_models.loading.checkpoint import (
    CheckpointManifest,
    CheckpointRequest,
)


@pytest.fixture(autouse=True)
def single_process_env(monkeypatch):
    """The decision logs, and runner_utils.log reads RANK/WORLD_SIZE straight from the env."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def loader_for(runner):
    """The loader surface the load routes need, backed by a stub runner.

    A test describes the runner it wants and gets the loader that owns it, so the stubs stay a
    description of one model rather than of two collaborating objects. Anything the route can
    call is present: a test that leaves out the meta fill wants the case where it is never
    reached, not an AttributeError from the branch it forgot.
    """
    inner = getattr(runner, "loader", getattr(runner, "_loader", SimpleNamespace()))

    def missing_route(name):
        def fail(*args, **kwargs):
            raise AssertionError(f"this case should not reach {name}")

        return fail

    ledger = getattr(runner, "quantization_ledger", QuantizationLedger())
    runner.quantization_ledger = ledger
    if not hasattr(runner, "config"):
        runner.config = SimpleNamespace()
    if not hasattr(runner.config, "fully_shard_degree"):
        runner.config.fully_shard_degree = 1
    if not hasattr(runner.settings, "gemm_targets"):
        runner.settings.gemm_targets = None
    # The load routes ask the plan first. A runner that declares targets gets the plan of its
    # ``profile``, with each declared component enabled unless the runner sets ``enable``.
    declared = runner.settings.gemm_targets
    plan = SimpleNamespace(
        gemm_plan=(
            resolve(
                declared,
                GemmQuantizationSpec.parse(getattr(runner, "profile", "fp8")),
                enable=getattr(runner, "enable", tuple(declared.components)),
                component_formats={"text_encoder": ("fp8",)},
                hybrid=getattr(runner.config, "use_hybrid_gemm_schedule", False),
            )
            if declared is not None
            else None
        )
    )
    plan.component_format = partial(QuantizationPlan.component_format, plan)
    backends = QuantizationBackends(SimpleNamespace(model=runner, quantization_plan=plan, quantization_ledger=ledger))
    # The adapters come from the runner, by format name, and not from a probe of this machine.
    backends.adapter_for = getattr(runner, "adapter_for", lambda name: getattr(runner, "adapters", {}).get(name))
    transformer_adapter = backends.transformer_adapter
    loader = SimpleNamespace(
        model=runner,
        load_contract=getattr(runner, "load_contract", None),
        checkpoint_request=lambda subfolder=None, **kwargs: runner._checkpoint_request(subfolder, **kwargs),
        quantization_ledger=ledger,
        quantization_plan=plan,
        backends=backends,
        transformer_quantization_adapter=transformer_adapter,
        fsdp_meta_load=runner._memory_efficient_fsdp_load,
        replicated_broadcast_load=runner._replicated_broadcast_load,
        build_meta_transformer=getattr(inner, "build_meta_transformer", missing_route("build_meta_transformer")),
        build_meta_component=getattr(inner, "build_meta_component", missing_route("build_meta_component")),
        plan_eager_blockwise_fallback=getattr(inner, "plan_eager_blockwise_fallback", lambda *args, **kwargs: None),
        mark_local_blockwise=getattr(inner, "mark_local_blockwise", lambda component: None),
        will_fill_blockwise=getattr(inner, "will_fill_blockwise", lambda name: False),
        meta_te_kwargs=getattr(inner, "meta_te_kwargs", lambda: None),
        meta_te_kwargs_replicated=getattr(
            inner,
            "meta_te_kwargs_replicated",
            missing_route("meta_te_kwargs_replicated"),
        ),
    )
    runner.loader = loader
    return loader


def preflight_loader(runner):
    """Build only the loader-owned runtime state needed by preflight tests."""
    if not hasattr(runner.settings, "gemm_targets"):
        # These stubs describe a model that declares nothing; the routes ask
        # for the declaration before they ask it anything.
        runner.settings.gemm_targets = None
    loader = object.__new__(ModelLoader)
    loader.model = runner
    loader.load_declaration = runner.load_declaration
    loader.load_contract = None
    loader.quantization_plan = QuantizationPlan(runner)
    # These tests check the materialization that the preflight selects, and not the backends
    # of this machine.
    loader.backends = SimpleNamespace(preflight=lambda: None)
    return loader


def make_loader(
    monkeypatch,
    *,
    requested=True,
    world_size=2,
    fully_shard_degree=1,
    pipefusion_parallel_degree=1,
    tensor_parallel_degree=1,
    supported=True,
    memory_efficient_sharding=False,
):
    monkeypatch.setattr(meta_load, "get_world_group", lambda: SimpleNamespace(world_size=world_size))
    model = SimpleNamespace(
        settings=SimpleNamespace(model_name="stand-in/checkpoint"),
        capabilities=SimpleNamespace(fully_shard_degree=True),
        load_support=(
            LoadSupport(
                meta_transformers=("transformer",),
                replicated_meta=True,
                routes=STANDARD_LOAD_ROUTES,
            )
            if supported
            else LoadSupport()
        ),
        config=SimpleNamespace(
            memory_efficient_replicated_load=requested,
            memory_efficient_sharding=memory_efficient_sharding,
            fully_shard_degree=fully_shard_degree,
            pipefusion_parallel_degree=pipefusion_parallel_degree,
            tensor_parallel_degree=tensor_parallel_degree,
        ),
    )
    model.settings.fsdp_strategy = {"transformer": {"wrap_attrs": ["blocks"]}}
    return ModelLoader(model)


# ============================================================================
# The flag: opt-in only, never inferred
# ============================================================================


def test_off_unless_asked_for(monkeypatch):
    """Default off like --memory_efficient_sharding: a mismatched collective here hangs rather than
    raises, so it is the user's call and never inferred from the hardware."""
    assert not make_loader(monkeypatch, requested=False).replicated_broadcast_load()


def test_broadcasts_when_asked_for_on_a_replicated_multi_gpu_run(monkeypatch):
    assert make_loader(monkeypatch, requested=True).replicated_broadcast_load()


# ============================================================================
# Exclusions that hold even when the flag is passed
# ============================================================================


@pytest.mark.parametrize(
    "degrees",
    [
        {"fully_shard_degree": 2},
        {"pipefusion_parallel_degree": 2},
        {"tensor_parallel_degree": 2},
    ],
)
def test_never_broadcasts_when_ranks_hold_different_weights(monkeypatch, degrees):
    """Nothing is replicated under FSDP/PipeFusion/TP, so broadcasting rank0 would be wrong."""
    loader = make_loader(monkeypatch, **degrees)
    assert not loader.replicated_broadcast_load()


def test_never_broadcasts_on_a_single_rank(monkeypatch):
    loader = make_loader(monkeypatch, world_size=1)
    assert not loader.replicated_broadcast_load()


def test_single_rank_unsupported_runner_resolves_to_eager(monkeypatch):
    loader = make_loader(monkeypatch, world_size=1, supported=False)

    assert not loader.replicated_broadcast_load()


def test_never_broadcasts_for_a_runner_that_is_not_wired_for_it(monkeypatch):
    """A runner loading its components directly leaves peers with no meta tensors to fill."""
    loader = make_loader(monkeypatch, supported=False)
    with pytest.raises(
        UnsupportedLoadContract,
        match="does not support replicated_meta materialization",
    ):
        loader.replicated_broadcast_load()


# ============================================================================
# Caching: several load-time seams consult the decision and must all agree
# ============================================================================


def test_decision_is_resolved_once(monkeypatch):
    loader = make_loader(monkeypatch)
    calls = []
    original = loader._resolve_replicated_broadcast_load

    def counted():
        calls.append(1)
        return original()

    monkeypatch.setattr(loader, "_resolve_replicated_broadcast_load", counted)
    assert loader.replicated_broadcast_load()
    assert loader.replicated_broadcast_load()
    assert len(calls) == 1


# ============================================================================
# The FSDP meta path is a separate decision
# ============================================================================


def test_fsdp_meta_load_needs_both_the_flag_and_sharding(monkeypatch):
    assert not make_loader(monkeypatch, memory_efficient_sharding=True).fsdp_meta_load()
    assert not make_loader(monkeypatch, fully_shard_degree=2).fsdp_meta_load()
    assert make_loader(monkeypatch, memory_efficient_sharding=True, fully_shard_degree=2).fsdp_meta_load()


# ============================================================================
# Which meta components can self-fill from disk
# ============================================================================


class FakeWrapper(torch.nn.Module):
    """Stands in for a diffusers transformer wrapper: enough of the from_config API to be built."""

    @classmethod
    def load_config(cls, model_name, subfolder=None, **kwargs):
        return {"hidden": 4}

    @classmethod
    def from_config(cls, config, **kwargs):
        module = cls()
        module.blocks = torch.nn.ModuleList([torch.nn.Linear(config["hidden"], config["hidden"])])
        return module


def test_only_the_transformer_we_built_self_fills_from_disk(monkeypatch):
    """The two fill strategies need different collectives, and only a transformer this loader
    meta-built has the checkpoint mapping the per-block disk fill reads. Regression: this used to be
    decided by whether the component's name started with "transformer"."""
    loader = make_loader(monkeypatch)
    built = loader.build_meta_transformer(FakeWrapper, subfolder="transformer")
    assert loader.self_fills_from_disk(built)
    # Anything this loader did not build (a text encoder, or a transformer some runner meta-built
    # itself) is filled by the generic rank0 broadcast instead.
    assert not loader.self_fills_from_disk(FakeWrapper.from_config({"hidden": 4}))


def test_the_meta_transformer_is_built_on_meta_in_bf16(monkeypatch):
    """The per-block disk fill and the AITER quantize both expect the checkpoint's bf16 on meta;
    from_config would otherwise leave fp32 on cpu."""
    loader = make_loader(monkeypatch)
    built = loader.build_meta_transformer(FakeWrapper, subfolder="transformer")
    assert all(p.is_meta for p in built.parameters())
    assert all(p.dtype is torch.bfloat16 for p in built.parameters())


class FakeFp32Wrapper(FakeWrapper):
    """A wrapper that pins some modules to fp32, the way diffusers models do."""

    _keep_in_fp32_modules = ["norm2", "scale_shift_table"]

    @classmethod
    def from_config(cls, config, **kwargs):
        module = cls()
        hidden = config["hidden"]
        block = torch.nn.Module()
        block.attn = torch.nn.Linear(hidden, hidden)
        block.norm2 = torch.nn.LayerNorm(hidden)
        block.scale_shift_table = torch.nn.Parameter(torch.zeros(1, 6, hidden))
        module.blocks = torch.nn.ModuleList([block])
        return module


def test_the_meta_transformer_keeps_the_wrappers_fp32_modules(monkeypatch):
    """The disk fill adopts each meta parameter's dtype, so demoting the modules
    diffusers pins to fp32 would silently round their checkpoint weights."""
    loader = make_loader(monkeypatch)

    built = loader.build_meta_transformer(FakeFp32Wrapper, subfolder="transformer")

    dtypes = dict((name, param.dtype) for name, param in built.named_parameters())
    assert dtypes["blocks.0.norm2.weight"] is torch.float32
    assert dtypes["blocks.0.scale_shift_table"] is torch.float32
    assert dtypes["blocks.0.attn.weight"] is torch.bfloat16


def test_the_meta_transformer_is_built_in_eval_mode(monkeypatch):
    """from_pretrained ends with eval(); from_config leaves nn.Module's training
    default, which would run inference with dropout active."""
    loader = make_loader(monkeypatch)

    built = loader.build_meta_transformer(FakeWrapper, subfolder="transformer")

    assert not built.training
    assert all(not module.training for module in built.modules())


def test_tracking_a_built_transformer_does_not_keep_it_alive(monkeypatch):
    """The bookkeeping must not pin a component the pipeline has replaced or dropped."""
    import gc

    loader = make_loader(monkeypatch)
    built = loader.build_meta_transformer(FakeWrapper, subfolder="transformer")
    assert len(loader._blockwise_sources) == 1
    del built
    gc.collect()
    assert len(loader._blockwise_sources) == 0


def test_custom_mapped_source_can_build_meta_only_for_local_fill(monkeypatch):
    loader = make_loader(monkeypatch, world_size=1)
    loader.load_declaration = LoadDeclaration(
        local_meta_transformers=("transformer",),
        routes=LoadRoute.LOCAL_BLOCKWISE,
    )
    source = CheckpointManifest(weight_map={"blocks.0.weight": "/weights/distilled.safetensors"})

    built = loader.build_meta_transformer(
        FakeWrapper,
        subfolder="transformer",
        weight_source=source,
    )

    assert loader._blockwise_sources[built] is source


def test_disk_filler_receives_the_exact_request_used_for_meta_build(monkeypatch):
    loader = make_loader(monkeypatch)
    request = CheckpointRequest(
        "org/repo",
        subfolder="transformer",
        revision="refs/pr/7",
        variant="fp16",
        token="secret",
        cache_dir="/cache",
        local_files_only=True,
    )
    built = loader.build_meta_transformer(FakeWrapper, request)
    captured = []

    class Filler:
        def __init__(self, model, component, wrap_attrs, request, device, group):
            captured.append(request)

        fill_block = None
        finalize = None

    monkeypatch.setattr(meta_load, "_BlockwiseDiskFiller", Filler)
    loader.build_blockwise_disk_loaders(built, ["blocks"], "transformer", "cpu")

    assert captured == [request]
    assert captured[0] is request


def test_dual_meta_transformers_keep_distinct_checkpoint_requests(monkeypatch):
    loader = make_loader(monkeypatch)
    loader.load_declaration = LoadDeclaration.meta("transformer", "transformer_2", replicated=True)
    loader.model.settings.fsdp_strategy["transformer_2"] = {"wrap_attrs": ["blocks"]}
    first_request = CheckpointRequest("org/repo", subfolder="transformer", revision="main")
    second_request = CheckpointRequest("org/repo", subfolder="transformer_2", revision="refs/pr/9")
    first = loader.build_meta_transformer(FakeWrapper, first_request)
    second = loader.build_meta_transformer(FakeWrapper, second_request)
    captured = []

    class Filler:
        def __init__(self, model, component, wrap_attrs, request, device, group):
            captured.append((component, request))

        fill_block = None
        finalize = None

    monkeypatch.setattr(meta_load, "_BlockwiseDiskFiller", Filler)
    loader.build_blockwise_disk_loaders(first, ["blocks"], "transformer", "cpu")
    loader.build_blockwise_disk_loaders(second, ["blocks"], "transformer_2", "cpu")

    assert captured == [(first, first_request), (second, second_request)]


def test_base_runner_selects_the_production_contract_before_loading(monkeypatch):
    from xfuser.model_executor.models.runner_models import base_model

    model_capabilities = base_model.ModelCapabilities(
        fully_shard_degree=True,
        gemm_formats=frozenset({"fp8"}),
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(
            fully_shard_degree=2,
            pipefusion_parallel_degree=1,
            tensor_parallel_degree=1,
            memory_efficient_sharding=True,
            memory_efficient_replicated_load=False,
            gemm_quantization_spec=GemmQuantizationSpec.parse("fp8"),
        ),
        settings=SimpleNamespace(fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"]}}),
        load_declaration=LoadDeclaration.for_runner(
            model_capabilities,
            load_support=LoadSupport(
                meta_transformers=("transformer",),
                replicated_meta=True,
                routes=STANDARD_LOAD_ROUTES,
            ),
            fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"]}},
        ),
    )

    loader = preflight_loader(runner)
    loader.preflight(world_size=2)
    selected = loader.load_contract

    assert selected.materialization_mode.name == "FSDP_META"


def test_base_runner_rejects_unsupported_meta_mode_before_loading(monkeypatch):
    from xfuser.model_executor.models.runner_models import base_model

    runner = SimpleNamespace(
        config=SimpleNamespace(
            fully_shard_degree=1,
            pipefusion_parallel_degree=1,
            tensor_parallel_degree=1,
            memory_efficient_sharding=False,
            memory_efficient_replicated_load=True,
            gemm_quantization_spec=GemmQuantizationSpec.parse("none"),
        ),
        settings=SimpleNamespace(fsdp_strategy={}),
        load_declaration=LoadDeclaration.for_runner(
            base_model.ModelCapabilities(),
            load_support=LoadSupport(),
        ),
    )

    with pytest.raises(
        UnsupportedLoadContract,
        match="does not support replicated_meta materialization",
    ):
        preflight_loader(runner).preflight(world_size=2)


def test_base_runner_uses_effective_single_rank_mode(monkeypatch):
    from xfuser.model_executor.models.runner_models import base_model

    runner = SimpleNamespace(
        config=SimpleNamespace(
            fully_shard_degree=1,
            pipefusion_parallel_degree=1,
            tensor_parallel_degree=1,
            memory_efficient_sharding=False,
            memory_efficient_replicated_load=True,
            gemm_quantization_spec=GemmQuantizationSpec.parse("none"),
        ),
        settings=SimpleNamespace(fsdp_strategy={}),
        load_declaration=LoadDeclaration.for_runner(
            base_model.ModelCapabilities(),
            load_support=LoadSupport(),
        ),
    )

    loader = preflight_loader(runner)
    loader.preflight(world_size=1)
    selected = loader.load_contract

    assert selected.materialization_mode.name == "EAGER"


def test_wan22_spec_resolves_after_dynamic_instance_settings(monkeypatch):
    import copy

    from xfuser.model_executor.models.runner_models.wan import (
        xFuserWan22I2VModel,
    )

    runner = object.__new__(xFuserWan22I2VModel)
    runner.settings = copy.deepcopy(xFuserWan22I2VModel.settings)
    runner.config = SimpleNamespace(
        fully_shard_degree=2,
        pipefusion_parallel_degree=1,
        tensor_parallel_degree=1,
        memory_efficient_sharding=True,
        memory_efficient_replicated_load=False,
        gemm_quantization_spec=GemmQuantizationSpec.parse("fp8"),
    )
    runner._customize_settings(SimpleNamespace())

    loader = ModelLoader(runner)
    loader.backends = SimpleNamespace(preflight=lambda: None)
    loader.preflight(world_size=2)
    fsdp_selected = loader.load_contract

    assert loader.load_declaration.fsdp_meta_transformers == (
        "transformer",
        "transformer_2",
    )
    assert loader.load_declaration.replicated_meta_transformers == (
        "transformer",
        "transformer_2",
    )
    assert fsdp_selected.materialization_mode.name == "FSDP_META"

    runner.config.fully_shard_degree = 1
    runner.config.memory_efficient_sharding = False
    runner.config.memory_efficient_replicated_load = True
    # One loader owns one immutable preflight result; a changed run gets a new loader.
    loader = ModelLoader(runner)
    loader.backends = SimpleNamespace(preflight=lambda: None)
    loader.preflight(world_size=2)
    replicated_selected = loader.load_contract

    assert replicated_selected.materialization_mode.name == "REPLICATED_META"


def test_build_transformer_preserves_request_subfolder_without_override():
    calls = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append((model_name, kwargs))
            return "loaded"

    request = CheckpointRequest(
        "org/repo",
        subfolder="transformer_2",
        revision="refs/pr/9",
    )
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        settings=SimpleNamespace(fsdp_strategy={}),
    )

    result = transformer_load.load_transformer(loader_for(runner), Wrapper, checkpoint_request=request)

    assert result == "loaded"
    assert calls == [
        (
            "org/repo",
            {
                "torch_dtype": torch.bfloat16,
                "quantization_config": None,
                "subfolder": "transformer_2",
                "revision": "refs/pr/9",
                "local_files_only": False,
            },
        )
    ]


def test_transformer_structure_inspection_keeps_parameters_and_buffers_meta(
    monkeypatch,
):
    from contextlib import contextmanager
    import accelerate

    calls = []

    @contextmanager
    def empty_weights(**kwargs):
        calls.append(kwargs)
        yield

    class Wrapper:
        @classmethod
        def load_config(cls, model_name, **kwargs):
            return "config"

        @classmethod
        def from_config(cls, config, **kwargs):
            return "structure"

    monkeypatch.setattr(accelerate, "init_empty_weights", empty_weights)

    result = transformer_load.build_transformer_structure(
        Wrapper,
        CheckpointRequest("org/repo", subfolder="transformer"),
        None,
    )

    assert result == "structure"
    assert calls == [{"include_buffers": True}]


def test_structure_inspection_reports_old_accelerate_explicitly(monkeypatch):
    import accelerate

    def legacy_empty_weights():
        raise AssertionError("must fail before entering context")

    class Wrapper:
        @classmethod
        def load_config(cls, model_name, **kwargs):
            return "config"

    monkeypatch.setattr(accelerate, "init_empty_weights", legacy_empty_weights)

    with pytest.raises(
        RuntimeError,
        match=r"accelerate\.init_empty_weights.*include_buffers",
    ):
        transformer_load.build_transformer_structure(
            Wrapper,
            CheckpointRequest("org/repo", subfolder="transformer"),
            None,
        )


def test_structure_inspection_catches_include_buffers_error_on_context_enter(
    monkeypatch,
):
    from contextlib import contextmanager
    import accelerate

    @contextmanager
    def broken_empty_weights(**kwargs):
        raise TypeError("include_buffers is unsupported")
        yield

    class Wrapper:
        @classmethod
        def load_config(cls, model_name, **kwargs):
            return "config"

        @classmethod
        def from_config(cls, config, **kwargs):
            raise AssertionError("structure allocation must not start")

    monkeypatch.setattr(accelerate, "init_empty_weights", broken_empty_weights)

    with pytest.raises(
        RuntimeError,
        match=r"accelerate\.init_empty_weights.*include_buffers",
    ):
        transformer_load.build_transformer_structure(
            Wrapper,
            CheckpointRequest("org/repo", subfolder="transformer"),
            None,
        )


def test_build_transformer_routes_torchao_fp8_to_native_diffusers_config(
    monkeypatch,
):
    adapter = _fp8_adapter("torchao", streams=True)
    calls = []
    sentinel = object()

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "streamed"

    monkeypatch.setattr(adapter, "transformer_stream_config", lambda exclusions: sentinel)

    def structure_factory(*args, **kwargs):
        return SimpleNamespace(
            named_modules=lambda: [
                ("", object()),
                ("blocks", object()),
                ("blocks.0.proj", torch.nn.Linear(2, 2)),
            ],
            get_submodule=lambda name: object(),
        )

    monkeypatch.setattr(transformer_load, "build_transformer_structure", structure_factory)
    monkeypatch.setattr(transformer_load, "native_quantization_device_map", lambda *args: {"": 0})
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_BLOCKS),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "streamed"
    assert calls[0]["quantization_config"] is sentinel
    assert runner.quantization_ledger.streamed_at("fp8") == {"transformer.blocks"}


def test_blockwise_transformer_marks_only_wrapped_target_as_streamed(monkeypatch):
    monkeypatch.setattr(transformer_load, "log", lambda message: None)
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: True,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": _fp8_adapter("torchao")},
        settings=SimpleNamespace(
            fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"]}},
            gemm_targets=_TWO_TARGETS,
        ),
        _loader=SimpleNamespace(build_meta_transformer=lambda *args, **kwargs: "meta"),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), SimpleNamespace())

    assert result == "meta"
    assert runner.quantization_ledger.streamed_at("fp8") == {"transformer.blocks"}
    assert runner.quantization_ledger.already_quantized() == {"transformer.blocks"}


def test_blockwise_fill_of_a_tiered_component_is_recorded_for_each_format(monkeypatch):
    monkeypatch.setattr(transformer_load, "log", lambda message: None)
    runner = SimpleNamespace(
        profile="low=fp4,high=fp8",
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: True,
        adapters={"fp4": _adapter("fp4", "aiter"), "fp8": _fp8_adapter("torchao")},
        settings=SimpleNamespace(
            fsdp_strategy={"transformer": {"wrap_attrs": ["blocks", "encoder"]}},
            gemm_targets=_TWO_TARGETS,
        ),
        _loader=SimpleNamespace(build_meta_transformer=lambda *args, **kwargs: "meta"),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), SimpleNamespace())

    assert result == "meta"
    # The fill converts each block one time for both formats, so the later conversion leaves both.
    assert runner.quantization_ledger.already_quantized() == {"transformer.blocks", "transformer.encoder"}
    assert runner.quantization_ledger.described == {("transformer", "fp4"), ("transformer", "fp8")}


def test_build_transformer_logs_explicit_torchao_post_load_fallback(monkeypatch):
    calls = []
    logs = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "loaded"

    adapter = _fp8_adapter("torchao")
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_BLOCKS),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )
    monkeypatch.setattr(transformer_load, "log", logs.append)

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "loaded"
    assert calls[0]["quantization_config"] is None
    assert any(
        "backend=torchao" in message and "materialization=post_load" in message and "fallback=" in message
        for message in logs
    )


def test_build_transformer_mapping_failure_falls_back_without_streaming_claim(
    monkeypatch,
):
    calls = []
    logs = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "loaded"

    adapter = _fp8_adapter("torchao", streams=True)
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_BLOCKS),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    def structure_factory(*args, **kwargs):
        raise RuntimeError("config shape unavailable")

    monkeypatch.setattr(transformer_load, "build_transformer_structure", structure_factory)
    monkeypatch.setattr(transformer_load, "log", logs.append)

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "loaded"
    assert calls[0]["quantization_config"] is None
    assert any(
        "backend=torchao" in message
        and "materialization=post_load" in message
        and "target mapping unavailable" in message
        for message in logs
    )


def test_eager_post_load_fallback_builds_meta_for_local_block_fill(monkeypatch):
    adapter = _adapter("fp4", "aiter", streams_reason="requires full-precision block")
    meta_component = object()
    marked = []
    asked = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            pytest.fail("local blockwise plan must bypass eager from_pretrained")

    def plan_eager_blockwise_fallback(prepared, targets, wrap_attrs):
        asked.append((prepared.descriptor.materialization_mode, targets, wrap_attrs))
        return SimpleNamespace(enabled=True)

    loader = SimpleNamespace(
        plan_eager_blockwise_fallback=plan_eager_blockwise_fallback,
        build_meta_transformer=lambda *args, **kwargs: meta_component,
        mark_local_blockwise=marked.append,
    )
    runner = SimpleNamespace(
        profile="fp4",
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp4": adapter},
        _loader=loader,
        settings=SimpleNamespace(
            fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"]}},
            gemm_targets=_BLOCKS,
        ),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )
    monkeypatch.setattr(transformer_load, "log", lambda message: None)

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result is meta_component
    assert marked == [meta_component]
    assert asked == [("post_load", ("blocks",), ("blocks",))]
    assert runner.quantization_ledger.already_quantized() == {"transformer.blocks"}


def test_build_transformer_preserves_aiter_native_streaming(monkeypatch):
    calls = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "loaded"

    adapter = _fp8_adapter("aiter", streams=True)
    sentinel = object()
    monkeypatch.setattr(adapter, "transformer_stream_config", lambda targets: sentinel)
    monkeypatch.setattr(transformer_load, "native_quantization_device_map", lambda *args: {"": 0})
    runner = SimpleNamespace(
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_BLOCKS),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "loaded"
    assert calls[0]["quantization_config"] is sentinel


def test_a_per_step_schedule_still_streams_a_component_that_takes_only_the_high_format(monkeypatch):
    """The schedule pairs the layers of the low format, and this component has none."""
    calls = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "loaded"

    high = _fp8_adapter("aiter", streams=True)
    sentinel = object()
    monkeypatch.setattr(high, "transformer_stream_config", lambda targets: sentinel)
    monkeypatch.setattr(transformer_load, "native_quantization_device_map", lambda *args: {"": 0})
    monkeypatch.setattr(transformer_load, "log", lambda message: None)
    runner = SimpleNamespace(
        profile="low=fp4,high=fp8",
        config=SimpleNamespace(use_hybrid_gemm_schedule=True),
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp4": _adapter("fp4", "aiter"), "fp8": high},
        settings=SimpleNamespace(
            fsdp_strategy={},
            gemm_targets=GemmTargets(
                transformer=Select(roots=("transformer.blocks", "transformer_2.blocks")),
                keep_high=Select(roots=("transformer_2.blocks",)),
            ),
        ),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )
    loader = loader_for(runner)

    transformer_load.load_transformer(loader, Wrapper, subfolder="transformer_2")
    transformer_load.load_transformer(loader, Wrapper, subfolder="transformer")

    assert calls[0]["quantization_config"] is sentinel
    assert calls[1]["quantization_config"] is None
    assert runner.quantization_ledger.already_quantized() == {"transformer_2.blocks"}


@pytest.mark.parametrize("format_name", ["fp4", "int8"])
def test_build_transformer_streams_native_fp4_and_int8_configs(monkeypatch, format_name):
    adapter = _adapter(format_name, "torchao", streams=True)
    sentinel = object()
    monkeypatch.setattr(adapter, "transformer_stream_config", lambda exclusions: sentinel)
    calls = []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "streamed"

    monkeypatch.setattr(
        transformer_load,
        "build_transformer_structure",
        lambda *args, **kwargs: SimpleNamespace(
            named_modules=lambda: [
                ("", object()),
                ("blocks", object()),
                ("blocks.0.proj", torch.nn.Linear(1024, 1024)),
            ],
            get_submodule=lambda name: object(),
        ),
    )
    monkeypatch.setattr(transformer_load, "native_quantization_device_map", lambda *args: {"": 0})
    runner = SimpleNamespace(
        profile=format_name,
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={format_name: adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_BLOCKS),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "streamed"
    assert calls[0]["quantization_config"] is sentinel
    assert calls[0]["device_map"] == {"": 0}
    assert runner.quantization_ledger.already_quantized() == {"transformer.blocks"}


def test_build_transformer_records_only_streamed_nvfp4_leaves(monkeypatch):
    adapter = _adapter("fp4", "torchao", streams=True)
    excluded = []
    monkeypatch.setattr(
        adapter, "transformer_stream_config", lambda exclusions: excluded.extend(exclusions) or object()
    )

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            return "streamed"

    structure = SimpleNamespace(
        named_modules=lambda: [
            ("", object()),
            ("blocks", object()),
            ("blocks.0.keep", torch.nn.Linear(16, 16)),
            ("blocks.0.override", torch.nn.Linear(16, 16)),
            ("input_proj", torch.nn.Linear(16, 16)),
        ],
        get_submodule=lambda name: object(),
    )
    monkeypatch.setattr(transformer_load, "build_transformer_structure", lambda *args, **kwargs: structure)
    monkeypatch.setattr(transformer_load, "native_quantization_device_map", lambda *args: {"": 0})
    runner = SimpleNamespace(
        profile="low=fp4,high=fp8",
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp4": adapter},
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=_CARVED),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    result = transformer_load.load_transformer(loader_for(runner), Wrapper)

    assert result == "streamed"
    # The layer that takes the high format stays for the conversion after the load.
    assert excluded == ["blocks.0.override", "input_proj"]
    assert runner.quantization_ledger.already_quantized() == {"transformer.blocks.0.keep"}


@pytest.mark.parametrize(
    ("targets", "config", "reason"),
    [
        (_BLOCKS, {"use_hybrid_gemm_schedule": True}, "per-step GEMM schedule"),
        (
            GemmTargets(transformer=Select(roots=("transformer.blocks",), only=("attn.to_qkv",))),
            {},
            "does not give all of them FP8",
        ),
    ],
)
def test_a_load_that_cannot_quantize_each_layer_during_the_load_converts_later(monkeypatch, targets, config, reason):
    calls, logs = [], []

    class Wrapper:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append(kwargs)
            return "loaded"

    monkeypatch.setattr(transformer_load, "log", logs.append)
    runner = SimpleNamespace(
        profile="low=fp8,high=fp6" if config else "fp8",
        _memory_efficient_fsdp_load=lambda: False,
        _replicated_broadcast_load=lambda: False,
        adapters={"fp8": _fp8_adapter("aiter", streams=True)},
        config=SimpleNamespace(**config),
        settings=SimpleNamespace(fsdp_strategy={}, gemm_targets=targets),
        _checkpoint_request=lambda name: CheckpointRequest("org/repo", subfolder=name),
    )

    assert transformer_load.load_transformer(loader_for(runner), Wrapper) == "loaded"

    assert calls[0]["quantization_config"] is None
    assert any("materialization=post_load" in message and reason in message for message in logs)
    assert runner.quantization_ledger.already_quantized() == set()


def _adapter(format_name, impl, **measured):
    """The adapter of one backend, with the given capability."""
    return adapter_class(format_name, impl)(Capability(available=True, **measured))


def _fp8_adapter(impl, **measured):
    return _adapter("fp8", impl, **measured)


def test_the_meta_text_encoder_swap_builds_the_declared_fp8_layout():
    """On the meta and broadcast paths, the swap places the AITER FP8 layout in a text encoder.

    The swap asks AITER for the fp8 dtype, so this test needs AITER.
    """
    fp8_dtype = pytest.importorskip("aiter").dtypes.fp8
    from xfuser.model_executor.layers.fp8_linear import xFuserFP8BlockScaleLinear

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False))

    with torch.device("meta"):
        encoder = Encoder()

    _fp8_adapter("aiter").apply_meta_layout(encoder, ["block"])

    swapped = encoder.block[0]
    assert isinstance(swapped, xFuserFP8BlockScaleLinear)
    # The plain TE layout the rank0 broadcast fills: fp8 param + fp32 scale.
    assert swapped.weight_fp8.dtype is fp8_dtype
    assert swapped.weight_scale.dtype is torch.float32


def _encoder_runner(*, fsdp_meta=False, replicated=False, adapter=None, **attributes):
    return SimpleNamespace(
        _replicated_broadcast_load=lambda: replicated,
        _memory_efficient_fsdp_load=lambda: fsdp_meta,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(gemm_targets=_ENCODER),
        **attributes,
    )


def _prepared(mode, config=None, message="descriptor", streamed=()):
    return SimpleNamespace(
        descriptor=SimpleNamespace(materialization_mode=mode, log_message=lambda: message),
        quantization_config=config,
        streamed_targets=tuple(streamed),
    )


def test_a_declared_encoder_with_no_targets_never_resolves_an_adapter():
    """A run that does not quantize the text encoder must not ask this machine for a backend."""

    def refuse(format_name):
        raise AssertionError(f"resolved an adapter for {format_name!r} with no encoder targets to place")

    # The model declares the encoder, and the run does not enable it.
    runner = _encoder_runner(adapter_for=refuse, enable=())

    assert text_encoder_plan.plan_text_encoders(loader_for(runner)) == ({}, None)


def test_eager_te_adapter_maps_multiple_components_and_logs_each(monkeypatch):
    logs = []
    sentinel = SimpleNamespace(quant_mapping={})
    adapter = _fp8_adapter("aiter")
    runner = SimpleNamespace(
        _replicated_broadcast_load=lambda: False,
        _memory_efficient_fsdp_load=lambda: False,
        adapters={"fp8": adapter},
        settings=SimpleNamespace(
            gemm_targets=GemmTargets(
                text_encoder=Select(
                    roots=(
                        "text_encoder.encoder.block",
                        "text_encoder_2.model.layers",
                    )
                )
            )
        ),
        _loader=SimpleNamespace(build_meta_component=lambda name, storage_layout=False: (name, storage_layout)),
    )
    calls = []

    def prepare(
        used_adapter, *, component_name, roots, leaf_format, whole, model_factory, stream_quant, supports_post_load
    ):
        calls.append(
            (
                used_adapter,
                component_name,
                tuple(roots),
                leaf_format(f"{roots[0]}.0.q"),
                leaf_format("embed_tokens"),
                whole,
                model_factory(),
                stream_quant,
                supports_post_load,
            )
        )
        return _prepared("streaming", f"{component_name}-config", f"{component_name} descriptor", roots)

    monkeypatch.setattr(text_encoder_plan, "prepare_text_encoder_load", prepare)
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.loading.text_encoder_adapter.TextEncoderFrameworkAdapter.pipeline_quantization_config",
        lambda self, mapping, existing=None: setattr(sentinel, "quant_mapping", dict(mapping)) or sentinel,
    )
    monkeypatch.setattr(text_encoder_plan, "log", logs.append)

    kwargs, config = text_encoder_plan.plan_text_encoders(loader_for(runner))

    assert kwargs == {}
    assert calls == [
        (adapter, "text_encoder", ("encoder.block",), "fp8", None, True, ("text_encoder", False), True, True),
        (adapter, "text_encoder_2", ("model.layers",), "fp8", None, True, ("text_encoder_2", False), True, True),
    ]
    assert config is sentinel
    assert config.quant_mapping == {
        "text_encoder": "text_encoder-config",
        "text_encoder_2": "text_encoder_2-config",
    }
    assert logs == [
        "text_encoder descriptor",
        "text_encoder_2 descriptor",
    ]
    assert runner.quantization_ledger.streamed_at("fp8") == {
        "text_encoder.encoder.block",
        "text_encoder_2.model.layers",
    }


@pytest.mark.parametrize("profile", ["fp4", "low=fp4,high=fp6"])
def test_a_non_fp8_run_still_stores_the_encoder_at_fp8(monkeypatch, profile):
    """The text-encoder loaders place FP8 only, so the plan gives the encoder FP8 in each run."""
    logs = []
    adapter = _fp8_adapter("aiter")
    runner = _encoder_runner(
        adapter=adapter,
        profile=profile,
        _loader=SimpleNamespace(build_meta_component=lambda name, storage_layout=False: object()),
    )
    observed = []

    def prepare(used_adapter, **kwargs):
        observed.append(used_adapter)
        return _prepared("post_load", message="text_encoder quantization: requested=fp8")

    monkeypatch.setattr(text_encoder_plan, "prepare_text_encoder_load", prepare)
    monkeypatch.setattr(text_encoder_plan, "log", logs.append)

    loader = loader_for(runner)
    text_encoder_plan.plan_text_encoders(loader)

    assert loader.quantization_plan.gemm_plan.format_for("text_encoder.encoder.block.0.attn.q") == "fp8"
    assert observed == [adapter]
    assert ("text_encoder", "fp8") in loader.quantization_ledger.described
    assert loader.quantization_ledger.already_quantized() == set()
    assert any("requested=fp8" in message for message in logs)


def test_meta_te_placement_disables_torchao_native_pipeline_streaming(
    monkeypatch,
):
    runner = _encoder_runner(
        fsdp_meta=True,
        adapter=_fp8_adapter("torchao"),
        _loader=SimpleNamespace(
            meta_te_kwargs=lambda: ({"text_encoder": "meta"}, None),
            build_meta_component=lambda name, storage_layout=False: object(),
            will_fill_blockwise=lambda name: False,
        ),
    )
    observed = []

    def prepare(adapter, **kwargs):
        observed.append((kwargs["stream_quant"], kwargs["supports_post_load"]))
        return _prepared("post_load")

    monkeypatch.setattr(text_encoder_plan, "prepare_text_encoder_load", prepare)
    monkeypatch.setattr(text_encoder_plan, "log", lambda message: None)

    kwargs, config = text_encoder_plan.plan_text_encoders(loader_for(runner))

    assert (kwargs, config) == ({"text_encoder": "meta"}, None)
    assert observed == [(False, False)]
    assert runner.quantization_ledger.streamed_at("fp8") == set()


def test_meta_te_placement_keeps_quantize_on_load_for_a_backend_with_the_meta_layout(monkeypatch):
    runner = _encoder_runner(
        replicated=True,
        adapter=_fp8_adapter("aiter"),
        _loader=SimpleNamespace(
            meta_te_kwargs_replicated=lambda config: ({"text_encoder": "meta"}, config),
            build_meta_component=lambda name, storage_layout=False: object(),
        ),
    )
    observed = []

    def prepare(adapter, **kwargs):
        observed.append((kwargs["stream_quant"], kwargs["supports_post_load"]))
        return _prepared("post_load")

    monkeypatch.setattr(text_encoder_plan, "prepare_text_encoder_load", prepare)
    monkeypatch.setattr(text_encoder_plan, "log", lambda message: None)

    text_encoder_plan.plan_text_encoders(loader_for(runner))

    assert observed == [(True, True)]


def test_a_blockwise_filled_text_encoder_needs_no_post_load_fallback(monkeypatch):
    """A blockwise fill quantizes each block before FSDP wraps it.

    Thus a backend that stores tensor subclasses can quantize a text encoder on the FSDP meta
    path, and the encoder must not go back to the whole-encoder load on rank 0.
    """
    runner = _encoder_runner(
        fsdp_meta=True,
        adapter=_fp8_adapter("torchao"),
        _loader=SimpleNamespace(
            meta_te_kwargs=lambda: ({"text_encoder": "meta"}, None),
            build_meta_component=lambda name, storage_layout=False: object(),
            will_fill_blockwise=lambda name: True,
        ),
    )
    runner.settings.fsdp_strategy = {"text_encoder": {"wrap_attrs": ["encoder.block"]}}

    monkeypatch.setattr(
        text_encoder_plan,
        "prepare_text_encoder_load",
        lambda *a, **k: pytest.fail("a blockwise-filled encoder was routed to the whole-encoder rank0 load"),
    )

    kwargs, config = text_encoder_plan.plan_text_encoders(loader_for(runner))

    assert (kwargs, config) == ({"text_encoder": "meta"}, None)
    # The ledger records the filled blocks, so the conversion after the load leaves them.
    assert ("text_encoder", "fp8") in runner.quantization_ledger.described
    assert runner.quantization_ledger.streamed_at("fp8") == {"text_encoder.encoder.block"}


def test_meta_fsdp_rejects_text_encoder_post_load_fallback():
    runner = _encoder_runner(
        fsdp_meta=True,
        adapter=_fp8_adapter("aiter", te_streams_reason="transformers>=5.0 is required"),
        _loader=SimpleNamespace(
            build_meta_component=lambda name, storage_layout=False: object(),
            will_fill_blockwise=lambda name: False,
        ),
    )

    with pytest.raises(RuntimeError, match="before allocation: transformers>=5.0 is required"):
        text_encoder_plan.plan_text_encoders(loader_for(runner))
