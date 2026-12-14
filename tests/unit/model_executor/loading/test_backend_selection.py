"""The selection of the quantization backends of a run, and the walk that converts a module."""

from types import SimpleNamespace

import pytest
from torch import nn

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.core.utils import runner_utils
from xfuser.model_executor.layers.hybrid_linear import xFuserHybridLinear
from xfuser.model_executor.models.runner_models.loading import backend_adapters, quant_adapter
from xfuser.model_executor.models.runner_models.loading.backend_selection import QuantizationBackends
from xfuser.model_executor.models.runner_models.loading.contracts import UnsupportedLoadContract
from xfuser.model_executor.models.runner_models.loading.quant_adapter import Capabilities, Capability, QuantAdapter
from xfuser.model_executor.models.runner_models.loading.quantization_ledger import QuantizationLedger
from xfuser.model_executor.quant.targets import GemmTargets, Select, resolve

BLOCKS = "transformer.blocks"
AVAILABLE = Capability(available=True, fsdp_safe=True)


def _plan(profile, *, keep_high=Select(), hybrid=False, roots=(BLOCKS,)):
    targets = GemmTargets(transformer=Select(roots=roots), keep_high=keep_high)
    return resolve(targets, GemmQuantizationSpec.parse(profile), hybrid=hybrid)


def _loader(plan, *, fully_shard_degree=1, fsdp_strategy=None, gemm_implementations=None, **config):
    model = SimpleNamespace(
        config=SimpleNamespace(fully_shard_degree=fully_shard_degree, **config),
        settings=SimpleNamespace(fsdp_strategy=fsdp_strategy or {}),
        capabilities=SimpleNamespace(gemm_implementations=gemm_implementations or {}),
    )
    return SimpleNamespace(
        model=model,
        quantization_plan=SimpleNamespace(gemm_plan=plan),
        quantization_ledger=QuantizationLedger(),
    )


class _Quantized(nn.Module):
    """Stands in for the layer that a backend makes from one linear layer."""

    def __init__(self, format_name, device):
        super().__init__()
        self.format_name = format_name
        self.device = device
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


class _Adapter(QuantAdapter):
    impl = "fake"

    def __init__(self, format_name, *, accepts=True, reason=None, **attributes):
        super().__init__(AVAILABLE)
        self.format_name = format_name
        self._accepts = accepts
        self._reason = reason
        for name, value in attributes.items():
            setattr(self, name, value)

    def accepts(self, linear):
        return self._accepts

    def unsupported_reason(self, config, plan):
        return self._reason

    def quantize_linear(self, linear, *, device):
        return _Quantized(self.format_name, device)


class _Backends(QuantizationBackends):
    """Backends whose adapters the test supplies, so that the walk runs without real kernels."""

    def __init__(self, loader, *adapters):
        super().__init__(loader)
        self.fakes = {adapter.format_name: adapter for adapter in adapters}

    def adapter_for(self, format_name):
        return self.fakes[format_name]


def _blocks():
    def block():
        return nn.ModuleDict(
            {
                "attn": nn.ModuleDict({"to_q": nn.Linear(8, 8), "to_out": nn.Linear(8, 8)}),
                "ff": nn.ModuleDict({"net": nn.ModuleList([nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8)])}),
                "norm": nn.LayerNorm(8),
            }
        )

    return nn.ModuleList([block(), block()])


def _formats(blocks):
    """The format of each converted layer, by its name below the blocks."""
    return {name: module.format_name for name, module in blocks.named_modules() if isinstance(module, _Quantized)}


def test_each_layer_takes_the_format_that_the_plan_gives_it():
    plan = _plan("low=fp4,high=fp8", keep_high=Select(roots=(f"{BLOCKS}.1",), suffixes=("net.2",)))
    backends = _Backends(_loader(plan), _Adapter("fp4"), _Adapter("fp8"))
    blocks = _blocks()

    counts = backends.quantize(blocks, BLOCKS, device="cuda:3")

    assert _formats(blocks) == {
        "0.attn.to_q": "fp4",
        "0.attn.to_out": "fp4",
        "0.ff.net.0": "fp4",
        "0.ff.net.2": "fp8",
        "1.attn.to_q": "fp8",
        "1.attn.to_out": "fp8",
        "1.ff.net.0": "fp8",
        "1.ff.net.2": "fp8",
    }
    assert counts == {"fp4": 3, "fp8": 5}
    assert blocks[0].attn.to_q.device == "cuda:3"
    assert isinstance(blocks[0].norm, nn.LayerNorm)


def test_a_run_without_a_format_converts_nothing():
    backends = _Backends(_loader(_plan("none")))
    blocks = _blocks()

    assert backends.quantize(blocks, BLOCKS, device="cuda:0") == {}
    assert _Backends(_loader(None)).quantize(blocks, BLOCKS, device="cuda:0") == {}
    assert isinstance(blocks[0].attn.to_q, nn.Linear)


def test_a_per_step_schedule_pairs_each_low_layer_with_a_high_layer():
    plan = _plan("low=fp4,high=fp8", keep_high=Select(roots=(f"{BLOCKS}.1",)), hybrid=True)
    backends = _Backends(_loader(plan), _Adapter("fp4"), _Adapter("fp8"))
    blocks = _blocks()

    backends.quantize(blocks, BLOCKS, device="cuda:0")

    pair = blocks[0].attn.to_q
    assert isinstance(pair, xFuserHybridLinear)
    assert pair.low_precision_linear.format_name == "fp4"
    assert pair.high_precision_linear.format_name == "fp8"
    # A layer that the model holds high has one precision at each step.
    assert isinstance(blocks[1].attn.to_q, _Quantized)
    assert blocks[1].attn.to_q.format_name == "fp8"


def test_the_two_layers_of_a_pair_come_from_the_same_weight():
    weights = []

    class Recording(_Adapter):
        def quantize_linear(self, linear, *, device):
            weights.append((self.format_name, linear.weight))
            linear.weight = None
            return super().quantize_linear(linear, device=device)

    backends = _Backends(_loader(_plan("low=fp4,high=fp8", hybrid=True)), Recording("fp4"), Recording("fp8"))
    model = nn.ModuleList([nn.ModuleDict({"proj": nn.Linear(8, 8)})])
    source = model[0].proj.weight

    backends.quantize(model, BLOCKS, device="cuda:0")

    assert [name for name, _ in weights] == ["fp4", "fp8"]
    assert all(weight is source for _, weight in weights)


@pytest.mark.parametrize("before_device_move", [True, False])
def test_a_backend_converts_on_the_side_of_the_device_move_that_it_states(before_device_move):
    plan = _plan("low=fp4,high=fp8", keep_high=Select(roots=(f"{BLOCKS}.1",)))
    host_side = _Adapter("fp4", converts_before_device_move=True)
    device_side = _Adapter("fp8", converts_before_device_move=False)
    backends = _Backends(_loader(plan), host_side, device_side)
    blocks = _blocks()

    counts = backends.quantize(blocks, BLOCKS, device="cuda:0", before_device_move=before_device_move)

    assert counts == ({"fp4": 4} if before_device_move else {"fp8": 4})
    assert isinstance(blocks[1 if before_device_move else 0].attn.to_q, nn.Linear)


def test_offload_evicts_only_the_layers_of_a_backend_that_evicts():
    plan = _plan("low=fp4,high=fp8", keep_high=Select(roots=(f"{BLOCKS}.1",)))
    backends = _Backends(_loader(plan), _Adapter("fp4", evicts_under_offload=True), _Adapter("fp8"))
    blocks = _blocks()

    backends.quantize(blocks, BLOCKS, device="cuda:0", offload=True)

    assert blocks[0].attn.to_q.moved_to == "cpu"
    assert blocks[1].attn.to_q.moved_to is None

    resident = _blocks()
    backends.quantize(resident, BLOCKS, device="cuda:0", offload=False)
    assert resident[0].attn.to_q.moved_to is None


def test_a_per_step_pair_follows_the_offload_and_placement_needs_of_both_backends(monkeypatch):
    evicted, moves = [], []
    monkeypatch.setattr(xFuserHybridLinear, "to", lambda self, device: evicted.append(device) or self)
    monkeypatch.setattr(runner_utils, "move_module_to_device", lambda module, device: moves.append(device))
    plan = _plan("low=fp4,high=fp8", hybrid=True)
    high = _Adapter("fp8", evicts_under_offload=True, moves_module_to_device=True)
    blocks = _blocks()

    _Backends(_loader(plan), _Adapter("fp4"), high).quantize(blocks, BLOCKS, device="cuda:1", offload=True)

    assert isinstance(blocks[0].attn.to_q, xFuserHybridLinear)
    linears = sum(isinstance(module, nn.Linear) for module in _blocks().modules())
    assert evicted == ["cpu"] * linears
    assert moves == ["cuda:1"]


def test_a_backend_with_tensor_subclass_weights_moves_the_converted_module(monkeypatch):
    moves = []
    monkeypatch.setattr(runner_utils, "move_module_to_device", lambda module, device: moves.append((module, device)))
    blocks = _blocks()

    _Backends(_loader(_plan("fp8")), _Adapter("fp8", moves_module_to_device=True)).quantize(
        blocks, BLOCKS, device="cuda:2"
    )
    assert moves == [(blocks, "cuda:2")]

    moves.clear()
    _Backends(_loader(_plan("fp8")), _Adapter("fp8")).quantize(_blocks(), BLOCKS, device="cuda:2")
    assert moves == []


def test_paths_that_the_load_quantized_are_left_unless_the_caller_owns_them():
    loader = _loader(_plan("fp4"))
    loader.quantization_ledger.record_streamed("transformer", ["blocks.0"], format_name="fp4")
    backends = _Backends(loader, _Adapter("fp4"))
    blocks = _blocks()

    assert backends.quantize(blocks, BLOCKS, device="cuda:0") == {"fp4": 4}
    assert isinstance(blocks[0].attn.to_q, nn.Linear)

    assert backends.quantize(blocks, BLOCKS, device="cuda:0", skip_recorded=False) == {"fp4": 4}
    assert isinstance(blocks[0].attn.to_q, _Quantized)


def test_a_layer_that_the_backend_does_not_accept_stays_in_full_precision():
    backends = _Backends(_loader(_plan("int8")), _Adapter("int8", accepts=False))
    blocks = _blocks()

    assert backends.quantize(blocks, BLOCKS, device="cuda:0") == {}
    assert isinstance(blocks[0].attn.to_q, nn.Linear)


def _capabilities(**available):
    """Records for the real registry: ``fp8_torchao=True`` makes that backend available."""
    records = {}
    for format_name, impl in quant_adapter.REGISTRY:
        ok = available.get(f"{format_name}_{impl}", False)
        records[(format_name, impl)] = (
            Capability(available=True, fsdp_safe=True) if ok else Capability(reason=f"no {impl} {format_name} here")
        )
    return Capabilities(records)


def test_the_first_available_implementation_stores_a_format():
    loader = _loader(_plan("fp8"))

    both = QuantizationBackends(loader, _capabilities(fp8_aiter=True, fp8_torchao=True))
    assert isinstance(both.adapter_for("fp8"), backend_adapters.AiterFp8Adapter)
    one = QuantizationBackends(loader, _capabilities(fp8_torchao=True))
    assert isinstance(one.adapter_for("fp8"), backend_adapters.TorchaoFp8Adapter)
    assert one.adapter_for("fp8") is one.adapter_for("fp8")
    assert one.adapter_for("none") is None


def test_a_format_that_nothing_can_store_is_refused_with_the_reason_of_each_implementation():
    backends = QuantizationBackends(_loader(_plan("fp4")), _capabilities())

    with pytest.raises(UnsupportedLoadContract) as refusal:
        backends.adapter_for("fp4")

    assert "asked for fp4" in str(refusal.value)
    assert "aiter: no aiter fp4 here" in str(refusal.value)
    assert "torchao: no torchao fp4 here" in str(refusal.value)


def test_a_model_can_limit_a_format_to_the_implementations_that_it_declares():
    capabilities = _capabilities(int8_aiter=True)
    torchao_only = QuantizationBackends(
        _loader(_plan("int8"), gemm_implementations={"int8": ("torchao",)}), capabilities
    )
    aiter_only = QuantizationBackends(_loader(_plan("int8"), gemm_implementations={"int8": ("aiter",)}), capabilities)

    with pytest.raises(UnsupportedLoadContract, match="aiter: .* does not declare this implementation"):
        torchao_only.adapter_for("int8")
    assert isinstance(aiter_only.adapter_for("int8"), backend_adapters.AiterInt8Adapter)
    assert torchao_only.impl_for("int8") is None


@pytest.mark.parametrize(
    ("fully_shard_degree", "wrap_attrs", "refused"),
    [(2, ["blocks"], True), (1, ["blocks"], False), (2, ["other_blocks"], False)],
)
def test_storage_that_fsdp_cannot_shard_is_refused_only_where_fsdp_wraps_it(fully_shard_degree, wrap_attrs, refused):
    unshardable = Capabilities(
        {
            ("fp8", "aiter"): Capability(reason="no"),
            ("fp8", "torchao"): Capability(available=True, fsdp_reason="no patches"),
        }
    )
    loader = _loader(
        _plan("fp8"),
        fully_shard_degree=fully_shard_degree,
        fsdp_strategy={"transformer": {"wrap_attrs": wrap_attrs}},
    )
    backends = QuantizationBackends(loader, unshardable)

    if refused:
        with pytest.raises(UnsupportedLoadContract, match="cannot be placed under FSDP2: no patches"):
            backends.adapter_for("fp8")
    else:
        assert backends.adapter_for("fp8").impl == "torchao"


@pytest.mark.parametrize(
    ("prefers", "fully_shard_degree", "row_scales"),
    [(True, 1, True), (True, 2, False), (False, 1, False)],
)
def test_torchao_fp8_takes_row_scales_where_preferred_and_not_under_fsdp2(
    monkeypatch, prefers, fully_shard_degree, row_scales
):
    monkeypatch.setattr(runner_utils, "prefers_fp8_row_scales", lambda: prefers)
    loader = _loader(
        _plan("fp8"),
        fully_shard_degree=fully_shard_degree,
        fsdp_strategy={"transformer": {"wrap_attrs": ["blocks"]}},
    )

    adapter = QuantizationBackends(loader, _capabilities(fp8_torchao=True)).adapter_for("fp8")

    assert isinstance(adapter, backend_adapters.TorchaoFp8Adapter)
    assert adapter.row_scales is row_scales


def test_preflight_selects_only_the_formats_that_some_module_takes():
    capabilities = _capabilities(fp4_aiter=True)
    unused_high = QuantizationBackends(_loader(_plan("low=fp4,high=fp6")), capabilities)
    used_high = QuantizationBackends(
        _loader(_plan("low=fp4,high=fp6", keep_high=Select(roots=(f"{BLOCKS}.0",)))), capabilities
    )

    unused_high.preflight()
    with pytest.raises(UnsupportedLoadContract, match="asked for fp6"):
        used_high.preflight()


def test_preflight_refuses_a_configuration_that_a_backend_cannot_run():
    refusing = _Backends(_loader(_plan("fp4")), _Adapter("fp4", reason="fp4 cannot run with this option"))
    with pytest.raises(UnsupportedLoadContract, match="fp4 cannot run with this option"):
        refusing.preflight()

    eager_only = _Adapter("fp4", eager_only_reason="fp4 requires eager materialization")
    _Backends(_loader(_plan("fp4")), eager_only).preflight()
    for option in (
        {"fully_shard_degree": 2},
        {"memory_efficient_sharding": True},
        {"memory_efficient_replicated_load": True},
    ):
        with pytest.raises(UnsupportedLoadContract, match="requires eager materialization"):
            _Backends(_loader(_plan("fp4"), **option), eager_only).preflight()


def test_a_component_names_its_first_format_and_its_targets():
    plan = _plan(
        "low=fp4,high=fp8",
        roots=(BLOCKS, "transformer.single_blocks", "transformer_2.blocks"),
        keep_high=Select(roots=("transformer_2.blocks", f"{BLOCKS}.0")),
    )
    low, high = _Adapter("fp4"), _Adapter("fp8")
    backends = _Backends(_loader(plan), low, high)

    assert backends.transformer_adapter("transformer") == (low, ("blocks", "single_blocks"))
    assert backends.transformer_adapter("transformer_2") == (high, ("blocks",))
    assert backends.transformer_adapter("text_encoder") == (None, ())
    assert _Backends(_loader(None)).transformer_adapter("transformer") == (None, ())
