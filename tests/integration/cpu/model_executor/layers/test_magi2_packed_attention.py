"""Compare distributed MAGI-2 attention to explicit packed softmax with zero-valued sinks."""

from types import SimpleNamespace

import pytest


def _check_attention(rank, world_size, init_method, results, ulysses, ring, backend):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.layers import magi2_cudnn
    from xfuser.model_executor.layers.magi2_attention import packed_attention_with_sinks

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    ulysses_group, ring_group = parallel_state._new_sequence_parallel_subgroups(
        [list(range(world_size))], ulysses, ring, "gloo"
    )
    groups = SimpleNamespace(
        ulysses_group=ulysses_group,
        ulysses_rank=dist.get_rank(ulysses_group),
        ulysses_world_size=ulysses,
        ring_group=ring_group,
        ring_rank=dist.get_rank(ring_group),
        ring_world_size=ring,
    )
    generator = torch.Generator().manual_seed(13)
    q, k, v = [torch.randn(1, 48, 4, 16, generator=generator).bfloat16() for _ in range(3)]
    sinks = torch.randn(2, 4, generator=generator) + 2.0
    # One example crosses a ring boundary; another occupies a single rank.
    # The last packed example emulates alignment padding.
    offsets = torch.tensor([0, 7, 33, 45, 48], dtype=torch.int32)
    chunk = 48 // world_size
    part = slice(rank * chunk, (rank + 1) * chunk)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel_state, "_SP", groups)
        if backend == "CUDNN":
            # Exercise both real Gloo exchanges around the device kernel boundary.
            patch.setattr(magi2_cudnn, "cudnn_attention", torch.ops.aten._scaled_dot_product_flash_attention_for_cpu)
            actual = magi2_cudnn.segmented_cudnn_r1(q[:, part].float(), k[:, part].float(), v[:, part], offsets, sinks)
        else:
            actual = packed_attention_with_sinks(
                q[:, part].transpose(1, 2), k[:, part].transpose(1, 2), v[:, part].transpose(1, 2), offsets, sinks
            ).transpose(1, 2)[0]

    scores = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2)) / 4
    sample = torch.bucketize(torch.arange(48), offsets[1:], right=True)
    scores.masked_fill_(sample[:, None] != sample[None, :], -torch.inf)
    extra = sinks.T[None, :, None, :].expand(1, 4, 48, 2)
    probs = torch.cat([scores, extra], dim=-1).softmax(-1)[..., :48]
    expected = (probs @ v.float().transpose(1, 2)).transpose(1, 2)[0, part]
    torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.01)
    results.put(("returned", rank, True))


@pytest.mark.gloo
@pytest.mark.parametrize(
    ("ulysses", "ring", "backend"),
    [(2, 1, "SDPA_FLASH"), (1, 2, "SDPA_FLASH"), (2, 2, "SDPA_FLASH"), (2, 1, "CUDNN")],
)
def test_packed_attention_keeps_samples_and_sinks_separate(tmp_path, run_spawned, ulysses, ring, backend):
    run_spawned(
        _check_attention, f"file://{tmp_path / 'rendezvous'}", world_size=ulysses * ring, args=(ulysses, ring, backend)
    )
