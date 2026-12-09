"""The walk that replaces the linear layers of a module."""

import pytest
import torch
from torch import nn

from xfuser.model_executor.quant.linear_conversion import replace_linears, shared_linear


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(4, 4)
        self.attn.to_out = nn.ModuleList([nn.Linear(4, 4), nn.Dropout(0.0)])
        self.norm = nn.LayerNorm(4)
        self.proj = nn.Linear(4, 2, bias=False)


def test_each_linear_reaches_convert_with_its_relative_name():
    block = _Block()
    seen = []

    replaced = replace_linears(block, lambda linear, fqn: seen.append(fqn))

    assert seen == ["attn.to_q", "attn.to_out.0", "proj"]
    assert replaced == 0
    assert isinstance(block.attn.to_q, nn.Linear)


def test_a_returned_module_replaces_the_linear_and_none_keeps_it():
    block = _Block()
    marker = nn.Identity()

    replaced = replace_linears(block, lambda linear, fqn: marker if fqn == "attn.to_out.0" else None)

    assert replaced == 1
    assert block.attn.to_out[0] is marker
    assert isinstance(block.attn.to_q, nn.Linear)
    assert isinstance(block.proj, nn.Linear)


def test_an_in_place_conversion_counts_without_a_replacement():
    block = _Block()
    original = block.proj

    def convert(linear, fqn):
        linear.converted = True
        return linear

    assert replace_linears(block, convert) == 3
    assert block.proj is original and original.converted


def test_a_replaced_layer_is_not_converted_again():
    block = _Block()
    replace_linears(block, lambda linear, fqn: nn.Identity())

    assert replace_linears(block, lambda linear, fqn: pytest.fail(f"converted {fqn} again")) == 0


def test_a_torchao_quantized_linear_is_left():
    quant_api = pytest.importorskip("torchao.quantization.quant_api", reason="torchao quantizes the layer")
    granularity = pytest.importorskip("torchao.quantization.granularity")
    primitives = pytest.importorskip("torchao.quantization.quant_primitives")
    model = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
    quant_api.quantize_(
        model[0],
        quant_api.Int8DynamicActivationInt8WeightConfig(
            granularity=granularity.PerRow(),
            act_mapping_type=primitives.MappingType.SYMMETRIC,
            set_inductor_config=False,
        ),
    )
    seen = []

    replace_linears(model, lambda linear, fqn: seen.append(fqn))

    assert seen == ["1"]


def test_a_shared_linear_uses_the_same_parameters_and_survives_the_conversion_of_the_source():
    linear = nn.Linear(4, 3).eval()
    twin = shared_linear(linear)

    assert twin.weight is linear.weight and twin.bias is linear.bias
    assert twin.training is False
    assert (twin.in_features, twin.out_features) == (4, 3)

    weight = linear.weight
    linear.weight = None
    linear.bias = None

    assert twin.weight is weight
    assert torch.equal(twin(torch.ones(1, 4)), torch.nn.functional.linear(torch.ones(1, 4), weight, twin.bias))


def test_a_shared_linear_of_a_layer_without_bias_has_no_bias():
    twin = shared_linear(nn.Linear(4, 3, bias=False))

    assert twin.bias is None
