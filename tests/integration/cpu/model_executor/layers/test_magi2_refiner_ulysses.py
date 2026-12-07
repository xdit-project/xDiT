"""Refiner GQA shards preserve type-zero windows across uneven sequence splits."""

from types import SimpleNamespace

import pytest


def _check_refiner(rank, world_size, init_method, results):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.layers import magi2_refiner_attention as refiner

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    groups = SimpleNamespace(ulysses_group=dist.group.WORLD, ulysses_world_size=world_size, ulysses_rank=rank)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(88)
    n = 259
    q, k, v = [torch.randn(1, n, h, 16, generator=gen).bfloat16() for h in (8, 4, 4)]
    q_ranges = torch.tensor([(0, 110), (110, n), (110, 212)], dtype=torch.int32)
    k_ranges = torch.tensor([(58, n), (0, 133), (170, n)], dtype=torch.int32)
    mask = torch.zeros(n, n, dtype=torch.bool)
    for (q0, q1), (k0, k1) in zip(q_ranges.tolist(), k_ranges.tolist()):
        mask[q0:q1, k0:k1] = True
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        attn_mask=mask,
        enable_gqa=True,
    )
    splits = [n // world_size + (i < n % world_size) for i in range(world_size)]
    part = slice(sum(splits[:rank]), sum(splits[: rank + 1]))
    # Execute the actual BlockMask and its edge predicate through the CPU reference.
    # The CUDA Triton compiled-kernel boundary has an independent accelerator check.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel_state, "_SP", groups)
        patch.setattr(refiner, "_compiled_attention", refiner.flex_attention)
        out = refiner.refiner_ulysses_attention(q[:, part], k[:, part], v[:, part], q_ranges, k_ranges, splits)
    torch.testing.assert_close(out.float(), ref.transpose(1, 2)[0, part], atol=0.008, rtol=0.015)
    results.put(("returned", rank, True))


@pytest.mark.gloo
def test_window_gqa_excludes_collective_padding(tmp_path, run_spawned):
    run_spawned(_check_refiner, f"file://{tmp_path / 'rendezvous'}", world_size=4)


def test_refiner_mask_with_transposed_query_blocks(monkeypatch):
    import torch

    from xfuser.model_executor.layers import magi2_refiner_attention as refiner

    monkeypatch.setattr(refiner, "_CAN_SKIP_Q_BLOCKS", False)
    q_ranges = torch.tensor([[0, 128], [128, 256], [256, 259]], dtype=torch.int32)
    k_ranges = torch.tensor([[256, 384], [258, 300], [384, 385]], dtype=torch.int32)
    mask = refiner._block_mask(q_ranges, k_ranges, 259, 385)
    assert mask is refiner._block_mask(q_ranges, k_ranges, 259, 385)
    assert mask.shape[-2:] == (259, 385)
    assert mask.full_q_num_blocks[0, 0].tolist() == [0, 0, 1, 1]
    assert mask.q_num_blocks[0, 0].tolist() == [0, 0, 1, 0]
    assert mask.full_q_indices[0, 0, 3, 0].item() == 2
    assert mask.q_indices[0, 0, 2, 0].item() == 1

    dense = torch.zeros(259, 385, dtype=torch.bool)
    for (q0, q1), (k0, k1) in zip(q_ranges.tolist(), k_ranges.tolist()):
        dense[q0:q1, k0:k1] = True
    generator = torch.Generator().manual_seed(73)
    q, k, v = [torch.randn(1, h, n, 16, generator=generator) for h, n in ((4, 259), (2, 385), (2, 385))]
    actual = refiner.flex_attention(q, k, v, block_mask=mask, enable_gqa=True)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense, enable_gqa=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_refiner_can_bind_before_runner_initializes_sequence_parallel(monkeypatch):
    import torch

    pytest.importorskip("magi_compiler")
    upstream = pytest.importorskip("inference.model.magi2_refiner")
    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.models.customized.magi2.refiner import install_refiner_attention

    monkeypatch.setattr(parallel_state, "_SP", None)
    # Use the native module boundary without allocating any checkpoint tensors.
    attention = upstream.Attention.__new__(upstream.Attention)
    torch.nn.Module.__init__(attention)
    attention.config = SimpleNamespace(use_local_attn=True)
    model = upstream.Transformer.__new__(upstream.Transformer)
    torch.nn.Module.__init__(model)
    model.block = upstream.TransformerBlock(SimpleNamespace(num_layers=0))
    model.attention = attention
    install_refiner_attention(model)

    # A compiled MAGI block triggers CUDA compilation even for an empty stack.
    # The bound native block can execute before the runner initializes the device.
    sample = torch.ones(2)
    torch.testing.assert_close(model.block(sample, *([None] * 7)), sample)

    monkeypatch.setattr(parallel_state, "_SP", SimpleNamespace(ring_world_size=2))
    with pytest.raises(ValueError, match="--ring_degree 1"):
        attention.window_attention_fn(*([None] * 10))
