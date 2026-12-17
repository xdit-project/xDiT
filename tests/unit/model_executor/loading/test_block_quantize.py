"""The per-block quantization of a blockwise load, and the ledger records of that load."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.model_executor.models.runner_models.loading import blockwise_ownership, shard
from xfuser.model_executor.models.runner_models.loading.blockwise_ownership import (
    blockwise_owned_targets,
    record_blockwise_ownership,
)
from xfuser.model_executor.models.runner_models.loading.contracts import UnsupportedLoadContract
from xfuser.model_executor.models.runner_models.loading.quant_adapter import Capability, adapter_class
from xfuser.model_executor.models.runner_models.loading.quantization_ledger import QuantizationLedger
from xfuser.model_executor.quant.targets import GemmTargets, Select, resolve


@pytest.fixture(autouse=True)
def _cuda_device(monkeypatch):
    """Make get_device() name a CUDA device on a host without an accelerator."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: True)


def _loader(profile, *, roots=("transformer.blocks",), keep_high=Select(), refuse=None):
    """A loader whose backends record the adapters that are selected and the blocks that are converted."""
    plan = resolve(
        GemmTargets(transformer=Select(roots=roots), keep_high=keep_high),
        GemmQuantizationSpec.parse(profile),
    )
    selected, converted = [], []

    def adapter_for(format_name):
        if format_name == refuse:
            raise UnsupportedLoadContract(f"nothing here can store {format_name}")
        selected.append(format_name)

    def quantize(block, path, *, device, skip_recorded):
        converted.append((block, path, device, skip_recorded))

    loader = SimpleNamespace(
        quantization_plan=SimpleNamespace(gemm_plan=plan),
        backends=SimpleNamespace(adapter_for=adapter_for, quantize=quantize),
    )
    return loader, selected, converted


def test_a_component_that_the_run_does_not_quantize_gets_no_block_quantizer():
    unquantized, _, _ = _loader("none")
    other_component, _, _ = _loader("fp8", roots=("transformer_2.blocks",))
    other_blocks, _, _ = _loader("fp8", roots=("transformer.single_blocks",))
    no_plan = SimpleNamespace(quantization_plan=SimpleNamespace(gemm_plan=None))

    for loader in (unquantized, other_component, other_blocks, no_plan):
        assert shard.build_block_quantize_fn(loader, "transformer", ["blocks"], local_rank=0) is None


def test_each_block_is_converted_at_its_pipeline_path_without_the_ledger():
    loader, _, converted = _loader("fp8")
    blocks = [object(), object()]

    quantize = shard.build_block_quantize_fn(loader, "transformer", ["blocks"], local_rank=3)
    for index, block in enumerate(blocks):
        quantize(block, index)

    device = torch.device("cuda", 3)
    assert converted == [
        (blocks[0], "transformer.blocks.0", device, False),
        (blocks[1], "transformer.blocks.1", device, False),
    ]


@pytest.mark.parametrize("target", ["transformer", "transformer.blocks", "transformer.blocks.1.attn"])
def test_a_target_above_or_below_the_wrapped_blocks_still_converts_them(target):
    loader, _, converted = _loader("fp8", roots=(target,))

    quantize = shard.build_block_quantize_fn(loader, "transformer", ["blocks"], local_rank=0)
    quantize(object(), 1)

    assert [path for _, path, _, _ in converted] == ["transformer.blocks.1"]


def test_the_block_index_counts_through_all_wrap_attributes():
    loader, _, converted = _loader("int8", roots=("transformer",))
    component = SimpleNamespace(blocks=[object(), object()], refiner=[object(), object()])
    flattened = component.blocks + component.refiner

    quantize = shard.build_block_quantize_fn(
        loader, "transformer", ["blocks", "refiner"], local_rank=0, component=component
    )
    for index, block in enumerate(flattened):
        quantize(block, index)

    assert [path for _, path, _, _ in converted] == [
        "transformer.blocks.0",
        "transformer.blocks.1",
        "transformer.refiner.0",
        "transformer.refiner.1",
    ]
    with pytest.raises(ValueError, match="multiple wrap_attrs require the component"):
        shard.build_block_quantize_fn(loader, "transformer", ["blocks", "refiner"], local_rank=0)


@pytest.mark.parametrize("with_component", [True, False])
def test_a_stage_local_block_is_converted_at_its_checkpoint_path(with_component):
    loader, _, converted = _loader("fp8")
    # A PipeFusion stage keeps global block 7 as its local block 0.
    block = SimpleNamespace(_xfuser_checkpoint_fqn="blocks.7")
    component = SimpleNamespace(blocks=[block]) if with_component else None

    quantize = shard.build_block_quantize_fn(loader, "transformer", ["blocks"], local_rank=0, component=component)
    quantize(block, 0)

    assert [path for _, path, _, _ in converted] == ["transformer.blocks.7"]


def test_the_backends_of_the_wrapped_blocks_are_selected_before_the_fill():
    keep_high = Select(roots=("transformer.blocks.0", "transformer.single_blocks"))
    loader, selected, _ = _loader(
        "low=fp4,high=fp8", roots=("transformer.blocks", "transformer.single_blocks"), keep_high=keep_high
    )

    shard.build_block_quantize_fn(loader, "transformer", ["blocks"], local_rank=0)
    assert selected == ["fp4", "fp8"]

    selected.clear()
    shard.build_block_quantize_fn(loader, "transformer", ["single_blocks"], local_rank=0)
    assert selected == ["fp8"]

    refusing, _, _ = _loader("fp8", refuse="fp8")
    with pytest.raises(UnsupportedLoadContract, match="nothing here can store fp8"):
        shard.build_block_quantize_fn(refusing, "transformer", ["blocks"], local_rank=0)


@pytest.mark.parametrize(
    ("targets", "wrap_attrs", "owned"),
    [
        (("blocks",), ("blocks",), ("blocks",)),
        (("",), ("blocks", "single_blocks"), ("blocks", "single_blocks")),
        (("blocks.0.attn", "blocks.1"), ("blocks",), ("blocks.1", "blocks.0.attn")),
        (("blocks", "blocks.0.attn"), ("blocks",), ("blocks",)),
        (("encoder",), ("blocks",), ()),
    ],
)
def test_a_block_fill_owns_the_deeper_path_of_each_target_and_wrap_attribute(targets, wrap_attrs, owned):
    assert blockwise_owned_targets(targets, wrap_attrs) == owned


def _aiter_fp4():
    return adapter_class("fp4", "aiter")(Capability(available=True))


def test_a_blockwise_load_is_logged_and_recorded_for_each_format_of_the_component(monkeypatch):
    messages = []
    monkeypatch.setattr(blockwise_ownership, "log", messages.append)
    ledger = QuantizationLedger()

    descriptor = record_blockwise_ownership(
        ledger, _aiter_fp4(), "transformer", ("blocks",), ("blocks",), formats=("fp4", "fp8")
    )

    assert descriptor.materialization_mode == "blockwise"
    assert len(messages) == 1 and "materialization=blockwise" in messages[0]
    assert ledger.already_quantized() == {"transformer.blocks"}
    assert ledger.streamed_at("fp4") == {"transformer.blocks"}
    # The later conversion does not announce a format of this component again.
    assert not ledger.claim_description("transformer", format_name="fp4")
    assert not ledger.claim_description("transformer", format_name="fp8")
    assert ledger.claim_description("transformer_2", format_name="fp4")


def test_targets_outside_the_wrapped_blocks_are_left_for_the_later_conversion(monkeypatch):
    monkeypatch.setattr(blockwise_ownership, "log", lambda message: None)
    ledger = QuantizationLedger()

    descriptor = record_blockwise_ownership(
        ledger, _aiter_fp4(), "transformer", ("encoder",), ("blocks",), formats=("fp4", "fp8")
    )

    assert descriptor.materialization_mode == "post_load"
    assert "do not align" in descriptor.fallback_reason
    assert ledger.already_quantized() == set()
    assert ledger.claim_description("transformer", format_name="fp8")
