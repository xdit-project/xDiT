"""MAGI-2's SDMA exchanges (magi2/rocm/sdma.py) against the same exchanges over RCCL, exactly."""

import pytest

pytestmark = [pytest.mark.multi_gpu, pytest.mark.rocm]

H, D = 8, 128  # heads (divisible by every world size tested), head dim


def _worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import init_distributed_environment
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.magi2.rocm import options
    from xfuser.core.distributed.sdma import ulysses
    from xfuser.model_executor.models.magi2.rocm import sdma as magi2_sdma

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    group = dist.new_group(list(range(world_size)))
    previous = options.get()
    original_rccl = magi2_sdma._rccl
    try:
        options.set_options(options.Magi2Options(sdma=True))
        dev = torch.device("cuda", rank)
        P = world_size
        h = H // P
        g = torch.Generator(device=dev).manual_seed(100 + rank)

        def rand(*shape):
            return torch.randn(*shape, generator=g, device=dev, dtype=torch.bfloat16)

        def both(fn):
            """fn() on the SDMA transport, then with MAGI-2's RCCL switch on."""
            magi2_sdma._rccl = original_rccl
            sdma = fn()
            magi2_sdma._rccl = lambda: True
            try:
                rccl = fn()
            finally:
                magi2_sdma._rccl = original_rccl
            return sdma, rccl

        # A computation that depends on every row and head it gets, so a misrouted block shows.
        def rows_fn(x):  # [P*s, h', d] -> same
            return (x.float() * 2 + torch.arange(x.shape[0], device=dev)[:, None, None] * 1e-3).to(x.dtype)

        # 1. EP MoE round trip, return overlapped with `between`.
        S = 37
        x = rand(S, H, D)
        for _ in range(2):  # the second call reuses the buffers and routes
            (out, extra), (ref, ref_extra) = both(
                lambda: (magi2_sdma.moe_send(x, group), magi2_sdma.moe_finish_overlapped(group, rows_fn, lambda: 7))[1]
            )
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert extra == ref_extra == 7
        ref_moe = ref

        # 2. EP MoE from a peer-major send buffer, peer-major result.
        buf = rand(P, S, h * D)

        def peer_major_moe():
            magi2_sdma.moe_send_peer_major(buf, group, D)
            return magi2_sdma.moe_finish_peer_major(group, rows_fn, lambda: None)[0]

        out, ref = both(peer_major_moe)
        assert out.shape == (P, S, h * D) and ref.shape == (S, P * h * D)
        torch.testing.assert_close(out.permute(1, 0, 2).reshape(S, -1), ref, rtol=0, atol=0)

        # 3. Attention with K/V sent before Q, peer-major layouts.
        T = 29
        k, v, q = rand(P, T, h, D), rand(P, T, h, D), rand(P, T, h, D)

        def attend(qq, kk, vv, offset, heads):  # [P*T, h, d] each
            return (qq.float() + 2 * kk.float() - vv.float()).to(qq.dtype)

        def kv_first():
            return magi2_sdma.attention_kv_first_peer_major(lambda: (k, v), lambda: q, group, attend)

        (out, peers), (ref, ref_peers) = both(kv_first)
        assert peers == P and ref_peers == 1
        torch.testing.assert_close(out.permute(1, 0, 2, 3).reshape(T, H, D), ref, rtol=0, atol=0)

        # 3b. A one-group finish refused for an RCCL call leaves the call open: `finish` still completes it.
        magi2_sdma._rccl = lambda: True
        try:
            magi2_sdma.moe_send(x, group)
            try:
                ulysses.finish_peer_major(group, lambda v: v)
                raise AssertionError("finish_peer_major must refuse an RCCL call")
            except RuntimeError:
                pass
            torch.testing.assert_close(magi2_sdma.moe_finish(group, rows_fn), ref_moe, rtol=0, atol=0)
        finally:
            magi2_sdma._rccl = original_rccl

        # 3c. Ulysses attention through the exchange's own packing (the refiner, and attention without early K/V).
        qa, ka, va = rand(T, H, D), rand(T, H, D), rand(T, H, D)
        out, ref = both(lambda: magi2_sdma.attention(qa, ka, va, group, attend))
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

        # 4. Attention whose return trip is a packed uint8 buffer: block p goes to rank p.
        B = 3 * 128 + 5

        def pack(qq, kk, vv):
            out = torch.empty(P, B, dtype=torch.uint8, device=dev)
            for p in range(P):
                out[p] = (rank * 31 + p * 7 + torch.arange(B, device=dev)) % 251
            return out.view(-1)

        box = magi2_sdma.attention_kv_first_packed_return(lambda: (k, v), lambda: q, group, pack, B)
        for p in range(P):
            expected = (p * 31 + rank * 7 + torch.arange(B, device=dev)) % 251
            assert torch.equal(box[p].to(torch.int64), expected), f"block from rank {p}"
        torch.cuda.synchronize()
    finally:
        magi2_sdma._rccl = original_rccl
        options.set_options(previous)
        # The SDMA transport closes while its process groups are still alive.
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("world_size", [2, 4])
def test_magi2_sdma_exchanges_match_rccl(accelerator_ranks, world_size):
    """MAGI-2's MoE and attention exchanges on xDiT's SDMA transport give the RCCL result, peer-major
    layouts included, and the packed attention return lands each rank's block on its owner."""
    accelerator_ranks(_worker, world_size=world_size, timeout=900)
