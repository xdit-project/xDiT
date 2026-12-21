"""Shared transformer helpers: the block hook that clears sequence-parallel pad rows serves every
wrapper's output layout, and the static block inputs and per-call cache keep what a model's steps
share."""

import pytest
import torch

from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    StaticBlockInputs,
    sp_pad_spans_ranks,
    zero_sp_pad_rows_hook,
)


def test_the_selected_output_is_cleared_and_the_other_streams_are_kept():
    # A double-stream block returns (text, image): only the image is ever padded.
    pad = {"local_rows": 2}
    hook = zero_sp_pad_rows_hook(pad, index=1)
    text, image = torch.ones(1, 3, 4), torch.ones(1, 5, 4)
    for rows in (2, 0, 1):
        pad["local_rows"] = rows
        output = (text.clone(), image.clone())
        hook(None, (), output)
        torch.testing.assert_close(output[0], text)
        torch.testing.assert_close(output[1][:, : 5 - rows], image[:, : 5 - rows])
        assert not output[1][:, 5 - rows :].any()


def test_a_block_returning_one_tensor_is_cleared_whole_when_an_index_is_selected():
    # FLUX.2 single-stream blocks return the joined [text, image] tensor.
    output = torch.ones(1, 6, 4)
    zero_sp_pad_rows_hook({"local_rows": 2}, index=1)(None, (), output)
    assert not output[:, -2:].any()
    assert output[:, :-2].eq(1).all()


def test_the_tokens_are_the_second_to_last_dimension():
    # Cosmos3's generation stream is [tokens, hidden], the others' [batch, tokens, hidden].
    gen = torch.ones(6, 4)
    zero_sp_pad_rows_hook({"local_rows": 1}, index=1)(None, (), (torch.ones(2, 4), gen))
    assert not gen[-1:].any()
    assert gen[:-1].eq(1).all()


@pytest.mark.parametrize(
    "seq_len,sp_size,spans",
    [(8, 4, False), (7, 4, False), (5, 8, True), (9, 8, True), (4225, 8, False), (1, 2, False)],
)
def test_the_pad_spans_ranks_when_it_is_longer_than_one_shard(seq_len, sp_size, spans):
    assert sp_pad_spans_ranks(seq_len, sp_size) is spans


def test_block_inputs_keep_one_static_address_per_shape():
    inputs = StaticBlockInputs()
    first = inputs("joint.cos", torch.ones(4, 2))
    second = inputs("joint.cos", torch.zeros(4, 2))
    other_shape = inputs("joint.cos", torch.zeros(5, 2))

    assert second.data_ptr() == first.data_ptr() and torch.equal(second, torch.zeros(4, 2))
    assert other_shape.data_ptr() != first.data_ptr()
    assert getattr(first, "_dynamo_static_input_type", None) == "unguarded"
    # CFG's two text lengths alternate without a new address.
    assert inputs("joint.cos", torch.ones(4, 2)).data_ptr() == first.data_ptr()


def test_block_inputs_keep_only_the_latest_shapes_per_name():
    inputs = StaticBlockInputs(shapes_per_name=2)
    first = inputs("txt.cos", torch.ones(1, 2))
    inputs("txt.cos", torch.ones(2, 2))
    inputs("txt.cos", torch.ones(3, 2))

    assert [tuple(buffer.shape) for buffer in inputs._buffers["txt.cos"]] == [(2, 2), (3, 2)]
    assert inputs("txt.cos", torch.ones(1, 2)).data_ptr() != first.data_ptr()
    inputs.clear()
    assert inputs._buffers == {}


def _plant(buffer):
    # Only StaticBlockInputs writes its buffers, so a value planted in one stays until it copies again.
    with torch.no_grad():
        buffer.fill_(-1)
    return buffer


@pytest.mark.parametrize(
    "next_source",
    ["another tensor", "the source modified", "after forget_sources", "with autograd"],
)
def test_block_inputs_copy_again_a_new_or_modified_source(next_source):
    inputs = StaticBlockInputs()
    source = torch.ones(4, 2)
    with torch.no_grad():
        buffer = _plant(inputs("joint.cos", source))
        assert inputs("joint.cos", source).eq(-1).all(), "the same, unmodified source is not copied again"
        if next_source == "another tensor":
            source = torch.ones(4, 2)
        elif next_source == "the source modified":
            source.add_(1)
        elif next_source == "after forget_sources":
            inputs.forget_sources()
    with torch.enable_grad() if next_source == "with autograd" else torch.no_grad():
        assert inputs("joint.cos", source) is buffer
    assert torch.equal(buffer, source)


def test_block_inputs_keep_an_inference_tensors_copy_by_identity():
    inputs = StaticBlockInputs()
    with torch.inference_mode():
        source = torch.ones(4, 2)
        _plant(inputs("joint.cos", source))
        assert inputs("joint.cos", source).eq(-1).all()
        assert torch.equal(inputs("joint.cos", torch.ones(4, 2)), source)


def test_block_inputs_keep_each_shapes_source_and_release_an_evicted_one():
    inputs = StaticBlockInputs(shapes_per_name=2)
    short, long = torch.ones(4, 2), torch.ones(5, 2)
    with torch.no_grad():
        _plant(inputs("txt.cos", short))
        inputs("txt.cos", long)
        # CFG's two text lengths alternate: each buffer keeps its own source.
        assert inputs("txt.cos", short).eq(-1).all()
        inputs("txt.cos", torch.ones(6, 2))  # evicts the buffer of `long`
        assert [held.shape for held, _ in inputs._sources.values()] == [(4, 2), (6, 2)]


def test_per_call_cache_keys_a_tuple_on_each_of_its_tensors():
    cache = PerCallCache()
    calls = []

    def compute(tables):
        calls.append(1)
        return tables[0] + tables[1]

    cos, sin = torch.ones(3), torch.zeros(3)
    with torch.no_grad():
        first = cache("rotary", (cos, sin), compute)
        assert cache("rotary", (cos, sin), compute) is first and len(calls) == 1
        cache("rotary", (cos, torch.zeros(3)), compute)
        assert len(calls) == 2, "a new tensor in the tuple"
        sin.add_(1)
        assert torch.equal(cache("rotary", (cos, sin), compute), torch.full((3,), 2.0)) and len(calls) == 3
        cache("rotary", (sin, cos), compute)
        assert len(calls) == 4, "the same tensors in another order"


def test_per_call_cache_recomputes_for_a_new_or_modified_source():
    cache = PerCallCache()
    calls = []

    def compute(x):
        calls.append(1)
        return x * 2

    ids = torch.ones(3)
    with torch.no_grad():
        first = cache("ids", ids, compute)
        assert cache("ids", ids, compute) is first and len(calls) == 1
        ids.add_(1)
        assert torch.equal(cache("ids", ids, compute), torch.full((3,), 4.0)) and len(calls) == 2
        cache("ids", torch.ones(3), compute)
        assert len(calls) == 3
    cache("ids", ids, compute)
    cache("ids", ids, compute)
    assert len(calls) == 5
    with torch.inference_mode():
        inference_ids = torch.ones(3)
        first = cache("ids", inference_ids, compute)
        assert cache("ids", inference_ids, compute) is first and len(calls) == 6


def test_per_call_cache_serves_both_cfg_branches():
    cache = PerCallCache(entries_per_name=2)
    calls = []

    def compute(x):
        calls.append(1)
        return x * 2

    conditional, unconditional, third = torch.ones(3), torch.zeros(3), torch.ones(4)
    with torch.no_grad():
        results = [cache("context", source, compute) for source in (conditional, unconditional) * 3]
        assert len(calls) == 2
        assert results[4] is results[0] and results[5] is results[1]
        cache("context", third, compute)
        cache("context", unconditional, compute)
        assert len(calls) == 3  # the third source evicted the oldest entry only
        cache("context", conditional, compute)
        assert len(calls) == 4
        cache.clear()
        cache("context", conditional, compute)
        assert len(calls) == 5
