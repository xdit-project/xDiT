"""Shared transformer helpers: the block hook that clears sequence-parallel pad rows serves every
wrapper's output layout, and the static block inputs and per-call cache keep what a model's steps
share."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.models.transformers import transformers_utils
from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    StaticBlockInputs,
    chunk_and_pad_sequence,
    halo_chunks,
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


def _halo_oracle(prefix_len, seq_len, world):
    """Each rank's (prefix rows, rows from the previous shard, rows of its own shard), from a label
    per row of [prefix, sequence]; None when a chunk needs anything else, or any length a pad."""
    if (prefix_len + seq_len) % world or seq_len % world:
        return None
    shard, chunk = seq_len // world, (prefix_len + seq_len) // world
    labels = [("prefix", row) for row in range(prefix_len)] + [
        ("shard", row // shard, row % shard) for row in range(seq_len)
    ]
    rows = []
    for rank in range(world):
        taken = labels[chunk * rank : chunk * (rank + 1)]
        prefix = [label for label in taken if label[0] == "prefix"]
        previous = [label[2] for label in taken if label[0] == "shard" and label[1] == rank - 1]
        own = [label[2] for label in taken if label[0] == "shard" and label[1] == rank]
        if len(prefix) + len(previous) + len(own) != len(taken):
            return None
        if previous != list(range(shard - len(previous), shard)) or own != list(range(len(own))):
            return None
        span = (prefix[0][1], prefix[-1][1] + 1) if prefix else (min(chunk * rank, prefix_len),) * 2
        rows.append((*span, len(previous), len(own)))
    return rows


@pytest.mark.parametrize("world", [2, 3, 4, 8])
def test_halo_chunks_match_a_labelling_of_every_row(world):
    eligible = declined = 0
    for prefix_len in range(0, 41):
        for seq_len in range(world, 161):
            expected = _halo_oracle(prefix_len, seq_len, world)
            actual = halo_chunks(prefix_len, seq_len, world)
            if expected is None:
                assert actual is None, (prefix_len, seq_len)
                declined += 1
                continue
            eligible += 1
            assert [(c.prefix_start, c.prefix_stop, c.received, c.own) for c in actual] == expected
            assert [c.sent for c in actual] == [c.received for c in actual[1:]] + [0]
    assert eligible and declined
    assert halo_chunks(80, 16384, 1) is None


@pytest.mark.parametrize(
    ("prefix_len", "seq_len", "world", "batch"),
    # FLUX.3 klein base at 2048x2048 over 4 ranks; 8 ranks; batch 2; a rank of text only; no prefix.
    [(80, 16384, 4, 1), (16, 128, 8, 1), (4, 6, 2, 2), (10, 4, 2, 1), (0, 8, 4, 1)],
)
def test_halo_chunk_is_the_chunk_of_the_gathered_sequence(monkeypatch, prefix_len, seq_len, world, batch):
    generator = torch.Generator().manual_seed(0)
    prefix = torch.randn(batch, prefix_len, 3, generator=generator)
    sequence = torch.randn(batch, seq_len, 3, generator=generator)
    shards = list(sequence.chunk(world, dim=1))
    chunks = halo_chunks(prefix_len, seq_len, world)
    group = object()
    sent = {}  # by rank: (its input split sizes, the rows it sent)
    current = {}

    def all_to_all_single(output, input, output_split_sizes, input_split_sizes, group):
        # The ranks run in order: the previous rank has sent, and this rank receives what it sent.
        assert group is current["group"]
        rank = current["rank"]
        sent[rank] = (list(input_split_sizes), input.clone())
        assert not any(size for index, size in enumerate(input_split_sizes) if index != rank + 1)
        assert not any(size for index, size in enumerate(output_split_sizes) if index != rank - 1)
        assert sum(output_split_sizes) == output.shape[0] and sum(input_split_sizes) == input.shape[0]
        if rank:
            splits, rows = sent[rank - 1]
            assert output_split_sizes[rank - 1] == splits[rank]
            output.copy_(rows)
        else:
            assert output.shape[0] == 0

    monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", all_to_all_single)
    monkeypatch.setattr(transformers_utils, "get_sp_group", lambda: SimpleNamespace(device_group=group))
    current["group"] = group
    stock = torch.cat([prefix, sequence], dim=1)
    for rank in range(world):
        current["rank"] = rank
        expected = transformers_utils.chunk_and_pad_sequence(stock, rank, world, 0, dim=1)
        actual = transformers_utils.halo_chunk(prefix, shards[rank], chunks, rank)
        assert torch.equal(actual, expected)
        # What a compiled consumer is guarded on: the view of a buffer of the whole length.
        assert (actual.shape, actual.stride(), actual.storage_offset()) == (
            expected.shape,
            expected.stride(),
            expected.storage_offset(),
        )
        assert actual._base.shape == stock.shape


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    ("prefix_lens", "seq_len", "sp_world"),
    [
        ((80, 80), 512, 4),
        ((80, 33), 512, 4),
        ((7, 4), 16, 2),
        ((5, 1), 8, 1),
        ((0, 3), 8, 2),
        ((40, 3), 16, 4),
        ((9, 2, 5), 24, 4),
    ],
    ids=["even", "two text lengths", "SP pad", "one SP rank", "no prefix", "ranks of prefix alone", "three branches"],
)
def test_dealt_chunks_are_the_chunks_of_each_branchs_whole_sequence(monkeypatch, prefix_lens, seq_len, sp_world, batch):
    world = sp_world * len(prefix_lens)
    prefixes, sequence = [torch.randn(batch, n, 3) for n in prefix_lens], torch.randn(batch, seq_len, 3)
    # First every rank's sends, then every rank's chunk from them.
    sends, recording, rank = {}, True, 0

    def all_to_all_single(output, input, output_split_sizes, input_split_sizes, group):
        assert input.shape[0] == sum(input_split_sizes) and output.shape[0] == sum(output_split_sizes)
        if recording:
            sends[rank] = input.split(input_split_sizes)
            return
        parts = [sends[sender][rank] for sender in range(world)]
        assert [len(part) for part in parts] == output_split_sizes
        output.copy_(torch.cat(parts))

    monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", all_to_all_single)
    monkeypatch.setattr(transformers_utils.dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(transformers_utils.dist, "get_rank", lambda group: rank)
    for recording in (True, False):
        for rank in range(world):
            branch, sp_rank = divmod(rank, sp_world)
            prefix = prefixes[branch]
            actual = transformers_utils.dealt_chunk(prefix, sequence[:, rank::world], prefix_lens, group=None)
            if not recording:
                pad = -(prefix_lens[branch] + seq_len) % sp_world
                expected = chunk_and_pad_sequence(torch.cat([prefix, sequence], dim=1), sp_rank, sp_world, pad, dim=1)
                assert torch.equal(actual, expected), f"rank {rank}"
                assert actual.stride() == expected.stride(), f"rank {rank}"
