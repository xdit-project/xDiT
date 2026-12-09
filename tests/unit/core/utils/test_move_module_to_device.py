"""``move_module_to_device``: ``Module.to`` normally, parameter by parameter for NVFP4 weights.

Moves to the ``meta`` device stand in for an accelerator: they change the device of every tensor
without needing hardware.
"""

import pytest
import torch

from xfuser.core.utils.runner_utils import (
    module_has_nvfp4_weights,
    move_module_to_device,
    quantize_linear_layers_to_nvfp4,
    route_module_to_through_tensor_moves,
)


@pytest.fixture
def module_to_calls(monkeypatch):
    """Record every ``Module.to`` call while still running it."""
    calls = []
    original = torch.nn.Module.to

    def spy(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", spy)
    return calls


def _nvfp4_weight():
    nvfp4_tensor = pytest.importorskip(
        "torchao.prototype.mx_formats.nvfp4_tensor", reason="torchao provides NVFP4Tensor"
    )
    weight = nvfp4_tensor.NVFP4Tensor.to_nvfp4(torch.randn(16, 32, dtype=torch.bfloat16))
    return torch.nn.Parameter(weight, requires_grad=False)


class _Block(torch.nn.Module):
    """Two linears whose weights can be set, plus a buffer."""

    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
        self.second = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
        self.register_buffer("scale", torch.ones(1))


def _nvfp4_block():
    block = _Block()
    block.first.weight = _nvfp4_weight()
    return block


def test_module_without_nvfp4_weights_goes_through_module_to(module_to_calls):
    block = _Block()
    assert not module_has_nvfp4_weights(block)

    moved = move_module_to_device(block, "meta")

    assert moved is block
    assert module_to_calls == [block]
    assert block.first.weight.device.type == "meta"
    assert block.scale.device.type == "meta"


def test_no_target_device_leaves_the_module_alone(module_to_calls):
    block = _Block()

    assert move_module_to_device(block, None) is block

    assert module_to_calls == []
    assert block.first.weight.device.type == "cpu"


def test_nvfp4_module_moves_each_tensor_without_module_to(module_to_calls):
    block = _nvfp4_block()
    assert module_has_nvfp4_weights(block)
    nvfp4_type = type(block.first.weight)

    move_module_to_device(block, "meta")

    assert module_to_calls == []
    assert isinstance(block.first.weight, nvfp4_type)
    assert block.first.weight.device.type == "meta"
    assert not block.first.weight.requires_grad
    assert block.second.weight.device.type == "meta"
    assert block.scale.device.type == "meta"


def test_nvfp4_module_keeps_tensors_already_on_the_target():
    block = _nvfp4_block()
    first_weight, second_weight, scale = block.first.weight, block.second.weight, block.scale

    move_module_to_device(block, "cpu")

    assert block.first.weight is first_weight
    assert block.second.weight is second_weight
    assert block.scale is scale


def test_nvfp4_module_moves_only_the_tensors_that_are_off_target():
    block = _nvfp4_block()
    block.second.to("meta")
    on_target = block.second.weight

    move_module_to_device(block, "meta")

    assert block.second.weight is on_target
    assert block.first.weight.device.type == "meta"
    assert block.scale.device.type == "meta"


def test_nvfp4_module_keeps_tied_parameters_tied():
    block = _nvfp4_block()
    block.second.weight = block.first.weight
    tied_buffer = torch.ones(1)
    block.register_buffer("alias_a", tied_buffer)
    block.register_buffer("alias_b", tied_buffer)

    move_module_to_device(block, "meta")

    assert block.second.weight is block.first.weight
    assert block.first.weight.device.type == "meta"
    assert block.alias_a is block.alias_b
    assert block.alias_a.device.type == "meta"


def test_module_has_nvfp4_weights_ignores_a_look_alike_outside_torchao():
    class NVFP4Tensor(torch.Tensor):
        pass

    block = _Block()
    block.first.weight = torch.nn.Parameter(torch.randn(16, 32).as_subclass(NVFP4Tensor), requires_grad=False)

    assert NVFP4Tensor.__module__ == __name__
    assert not module_has_nvfp4_weights(block)


class _Stack(torch.nn.Module):
    """Three linears and a norm, all on the host, as an offloaded transformer reaches quantization."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16) for _ in range(3))
        self.norm = torch.nn.LayerNorm(16, dtype=torch.bfloat16)


@pytest.fixture
def quantized_layers(monkeypatch):
    """Stand in for torchao's ``quantize_``, whose NVFP4 config needs an sm100+ GPU.

    Each layer the filter accepts gets an NVFP4 weight on the host. Records the layer, the config,
    and which parameters were on the target device at that moment.
    """
    quant_api = pytest.importorskip("torchao.quantization.quant_api", reason="torchao provides quantize_")
    seen = []

    def quantize_(module, config, filter_fn):
        for fqn, submodule in list(module.named_modules()):
            if filter_fn(submodule, fqn):
                on_device = [name for name, param in module.named_parameters() if param.device.type == "meta"]
                seen.append((fqn, type(config).__name__, on_device))
                submodule.weight = _nvfp4_weight()

    monkeypatch.setattr(quant_api, "quantize_", quantize_)
    return seen


def test_quantization_moves_one_bf16_layer_at_a_time_then_the_rest(quantized_layers):
    stack = _Stack()

    quantize_linear_layers_to_nvfp4(stack, fp8_layers=("layers.2",), device="meta")

    assert quantized_layers == [
        ("layers.0", "NVFP4DynamicActivationNVFP4WeightConfig", ["layers.0.weight"]),
        ("layers.1", "NVFP4DynamicActivationNVFP4WeightConfig", ["layers.1.weight"]),
        ("layers.2", "Float8DynamicActivationFloat8WeightConfig", ["layers.2.weight"]),
    ]
    assert {param.device.type for param in stack.parameters()} == {"meta"}


def test_nvfp4_module_moves_under_inference_mode():
    """Under inference mode Tensor.to leaves an NVFP4 wrapper reporting its old device, and detaching
    a weight made outside inference mode raises."""
    block = _nvfp4_block()

    with torch.inference_mode():
        move_module_to_device(block, "meta")

    assert block.first.weight.device.type == "meta"
    assert block.first.weight.qdata.device.type == "meta"
    assert block.second.weight.device.type == "meta"


def test_routed_module_to_moves_nvfp4_weights_tensor_by_tensor(module_to_calls):
    block = _nvfp4_block()
    route_module_to_through_tensor_moves(block)

    with torch.inference_mode():
        assert block.to("meta") is block

    assert module_to_calls == []
    assert block.first.weight.device.type == "meta"
    assert block.first.weight.qdata.device.type == "meta"
    assert block.scale.device.type == "meta"


def test_routed_module_to_leaves_dtype_changes_to_module_to(module_to_calls):
    block = _Block()
    route_module_to_through_tensor_moves(block)

    block.to(torch.float32)

    assert module_to_calls == [block]
    assert block.first.weight.dtype == torch.float32
