"""bf16 Ulysses exchanges on AITER's FlyDSL attention all-to-all, against the RCCL path."""

import contextlib

import pytest

pytestmark = [pytest.mark.multi_gpu, pytest.mark.rocm]

HEADS = 56  # MiniMax-H3
HEAD_DIM = 128


def _setup(rank, world_size, init_method):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=world_size)
    engine_config, _ = xFuserArgs(ulysses_degree=world_size, ulysses_a2a="flydsl").create_config()
    initialize_runtime_state(engine_config=engine_config)
    return torch.device("cuda", rank)


def _bhsd(seed, device, seq, heads=HEADS):
    """A ``[1, heads, seq, d]`` view of a contiguous ``[1, seq, heads, d]`` tensor, as MiniMax-H3 hands it to USP."""
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(1, seq, heads, HEAD_DIM, generator=generator, device=device, dtype=torch.bfloat16)
    return x.transpose(1, 2)


def _trio(seed, device, seq, heads=HEADS):
    import torch.distributed as dist

    base = 1000 * seed + 10 * dist.get_rank()
    return [_bhsd(base + role, device, seq, heads) for role in range(3)]


def _output(seed, device, seq, world_size, heads=HEADS):
    import torch.distributed as dist

    return _bhsd(1000 * seed + 10 * dist.get_rank(), device, seq * world_size, heads // world_size)


@contextlib.contextmanager
def _only_flydsl(flydsl_ulysses, calls):
    """Fail unless the body runs *calls* FlyDSL exchanges of each kind and the custom ops never fall back."""
    from collections import Counter
    from unittest import mock

    submit, used, fallbacks = flydsl_ulysses._submit, Counter(), []

    def counted(op, inputs, device):
        (kind,) = {key[0] for key, cached in flydsl_ulysses._OPS.items() if cached is op}
        used[kind] += 1
        return submit(op, inputs, device)

    def recorded(kind, rccl):
        def fallback(*args):
            fallbacks.append(kind)
            return rccl(*args)

        return fallback

    with (
        mock.patch.object(flydsl_ulysses, "_submit", counted),
        mock.patch.object(flydsl_ulysses, "_qkv_rccl", recorded("qkv", flydsl_ulysses._qkv_rccl)),
        mock.patch.object(flydsl_ulysses, "_out_rccl", recorded("out", flydsl_ulysses._out_rccl)),
    ):
        yield
    assert not fallbacks, f"fell back to RCCL: {fallbacks}"
    assert used == {"qkv": calls, "out": calls}, f"FlyDSL exchanges {dict(used)}, expected {calls} of each kind"


def _worker(rank, world_size, init_method):
    import torch

    from xfuser.core.distributed import flydsl_ulysses, get_runtime_state, get_ulysses_parallel_group
    from xfuser.model_executor.layers.usp import _combined_qkv_all_to_all, _ft_c_output_all_to_all

    device = _setup(rank, world_size, init_method)
    group = get_ulysses_parallel_group()
    try:
        assert flydsl_ulysses.selected()
        # Per destination, the output exchange cuts 256 and 200 tokens into three padded chunks
        # and 255 into three equal ones.
        with _only_flydsl(flydsl_ulysses, calls=3):
            for seq in (256, 255, 200):
                q, k, v = _trio(seq, device, seq)
                got = flydsl_ulysses.exchange(q, k, v, group)
                for role, (g, w) in enumerate(zip(got, _combined_qkv_all_to_all(q, k, v))):
                    assert g.shape == w.shape, (role, g.shape, w.shape)
                    assert torch.equal(g, w), f"seq={seq} role={'QKV'[role]} differs from RCCL"

                o = _output(seq, device, seq, world_size)
                got = flydsl_ulysses.output_exchange(o, group)
                want = _ft_c_output_all_to_all(o)
                assert got.shape == want.shape, (got.shape, want.shape)
                assert torch.equal(got, want), f"output exchange seq={seq} differs from RCCL"

        # Results are owned: later calls, which reuse both of the op's buffer parities, leave them intact,
        # also with one head per rank.
        with _only_flydsl(flydsl_ulysses, calls=12):
            for heads in (HEADS, world_size):
                kept = []
                for seed in range(2, 8):
                    q, k, v = _trio(seed, device, 256, heads)
                    o = _output(seed, device, 256, world_size, heads)
                    got = (*flydsl_ulysses.exchange(q, k, v, group), flydsl_ulysses.output_exchange(o, group))
                    want = (*(x.clone() for x in _combined_qkv_all_to_all(q, k, v)), _ft_c_output_all_to_all(o).clone())
                    kept.append((got, want))
                torch.cuda.synchronize()
                for seed, (got, want) in enumerate(kept, start=2):
                    assert all(torch.equal(g, w) for g, w in zip(got, want)), (
                        f"heads={heads}: call {seed} was overwritten"
                    )

        # Compiled as MiniMax-H3 runs it (fullgraph), with and without CUDA graphs. Inductor fuses
        # the pointwise stand-in for attention in fp32, unlike eager, so both sides are compiled.
        def block(q, k, v):
            q, k, v = flydsl_ulysses.exchange(q, k, v, group)
            return flydsl_ulysses.output_exchange(q * 2 + k - v, group)

        def block_rccl(q, k, v):
            q, k, v = _combined_qkv_all_to_all(q, k, v)
            return _ft_c_output_all_to_all(q * 2 + k - v)

        compiled_rccl = torch.compile(block_rccl, fullgraph=True)
        for mode in ("default", "reduce-overhead"):
            torch._dynamo.reset()
            compiled = torch.compile(block, fullgraph=True, mode=mode)
            with _only_flydsl(flydsl_ulysses, calls=10):
                for seed in range(10, 20):
                    torch.compiler.cudagraph_mark_step_begin()
                    q, k, v = _trio(seed, device, 256)
                    got = compiled(q, k, v).clone()
                    assert torch.equal(got, compiled_rccl(q, k, v)), (
                        f"compiled mode={mode} seed={seed} differs from RCCL"
                    )
    finally:
        torch.cuda.synchronize()
        get_runtime_state().destroy_distributed_env()


@pytest.mark.parametrize("world_size", [2, 4])
def test_flydsl_ulysses_matches_rccl(accelerator_ranks, world_size):
    pytest.importorskip("aiter.ops.flydsl.attention_a2a_intranode")
    accelerator_ranks(_worker, world_size=world_size)
