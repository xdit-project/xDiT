"""Wan's FlyDSL QK norm and RoPE, writing Q/K packed for the SDMA Ulysses exchange."""

import pytest

pytestmark = [pytest.mark.multi_gpu, pytest.mark.rocm]


def _setup(rank, world_size, init_method):
    """One Ulysses group of every rank, with the runtime state the SDMA path reads."""
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=world_size)
    engine_config, _ = xFuserArgs(attention_backend="AITER", ulysses_degree=world_size).create_config()
    initialize_runtime_state(engine_config=engine_config)
    get_runtime_state().set_attention_backend("AITER")
    return torch.device("cuda", rank)


def _packed_worker(rank, world_size, init_method):
    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group
    from xfuser.core.distributed.sdma import ulysses
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import fused_qk_norm_rope, fused_qk_norm_rope_packed

    try:
        device = _setup(rank, world_size, init_method)
        generator = torch.Generator(device=device).manual_seed(rank)
        norm = torch.nn.RMSNorm(5120, eps=1e-6, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(5120, generator=generator, device=device, dtype=torch.bfloat16))
            for rows in (257, 1024, 257):
                query, key = [
                    torch.randn(1, rows, 5120, generator=generator, device=device, dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                angle = torch.randn(1, rows, 1, 128, generator=generator, device=device)
                rotary = angle.cos(), angle.sin()
                expected_q, expected_k = fused_qk_norm_rope(query, key, norm, norm, *rotary, 40)
                for peers in (2, 4, 8):
                    expected = ulysses.pack_group(
                        [
                            ulysses.pieces_from_heads(tensor.transpose(1, 2), peers, 0, 40 // peers)
                            for tensor in (expected_q, expected_k)
                        ]
                    )
                    actual = fused_qk_norm_rope_packed(query, key, norm, norm, *rotary, 40, peers)
                    torch.testing.assert_close(actual.reshape(-1), expected, rtol=0, atol=0)
                group = get_ulysses_parallel_group()
                exchange = ulysses.Exchange.make(
                    world_size, 1, 128, query.dtype, [rows] * 3, [40 // world_size] * 3, [(0, 0)] * 3, 1
                )
                ulysses.begin(group, exchange)
                packed_qk = fused_qk_norm_rope_packed(query, key, norm, norm, *rotary, 40, world_size)
                ulysses.send(group, 0, packed_qk, (0, 1))
                packed_value = ulysses.pack_group(
                    [ulysses.pieces_from_heads(expected_k.transpose(1, 2), world_size, 0, 40 // world_size)]
                )
                ulysses.send(group, 0, packed_value, (2,))
                output = ulysses.finish(group, lambda query, key, value: query * 2 + 1)
                torch.testing.assert_close(output, expected_q * 2 + 1, rtol=0, atol=0)
            norm.float()
            expected_q, expected_k = fused_qk_norm_rope(query, key, norm, norm, *rotary, 40)
            expected = ulysses.pack_group(
                [
                    ulysses.pieces_from_heads(tensor.transpose(1, 2), world_size, 0, 40 // world_size)
                    for tensor in (expected_q, expected_k)
                ]
            )
            actual = fused_qk_norm_rope_packed(query, key, norm, norm, *rotary, 40, world_size)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_packed_qk_matches_the_norm_rope_and_pack(accelerator_ranks):
    """Q/K normed, rotated and packed peer by peer in one kernel: as the unpacked kernel then
    the exchange's packing, and through a Q/K-first exchange."""
    accelerator_ranks(_packed_worker, world_size=2, timeout=600)


def _fp8_case(rows, heads):
    """Q/K projections, their norm and rotary tables, the layer's Q/K scales, and the device's FP8 format."""
    import torch

    from xfuser.model_executor.layers import fused_qk_norm_rope_wan_flydsl as fused

    fp8 = fused.FP8_FORMATS.get(fused._arch(torch.empty(0, device="cuda")))
    if fp8 is None or not fused.has_flydsl():
        pytest.skip("the FP8 mode runs on gfx950 and gfx942 with FlyDSL")
    generator = torch.Generator(device="cuda").manual_seed(0)
    width = heads * 128
    query, key = (
        torch.randn(1, rows, width, generator=generator, device="cuda", dtype=torch.bfloat16) * 3 for _ in "qk"
    )
    norm = torch.nn.RMSNorm(width, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(width, generator=generator, device="cuda") * 0.2 + 1)
    angle = torch.rand(1, rows, 1, 64, generator=generator, device="cuda").repeat_interleave(2, dim=-1) * 50
    scales = tuple(torch.tensor([s], device="cuda") for s in (0.01, 0.012))
    return query, key, norm, (angle.cos(), angle.sin()), scales, fp8


def _pack(tensors, peers, heads):
    from xfuser.core.distributed.sdma import ulysses

    return ulysses.pack_group([ulysses.pieces_from_heads(t.transpose(1, 2), peers, 0, heads // peers) for t in tensors])


def _quantized_fp64(x, norm, rotary, heads, scale, fp8_max):
    """The model's norm, RoPE and rotation in fp64, divided by the scale and clamped, not rounded to FP8."""
    import torch

    from xfuser.core.attention.numerics import hadamard

    x = x.double()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight.double()
    x = x.unflatten(-1, (heads, -1))
    cos, sin = (t.double() for t in rotary)
    even, odd = x[..., 0::2], x[..., 1::2]
    x = torch.stack((even * cos[..., 0::2] - odd * sin[..., 0::2], odd * cos[..., 1::2] + even * sin[..., 1::2]), -1)
    x = x.flatten(-2) @ hadamard.matrix(128, str(x.device)).double()
    return (x / scale.double()).clamp(-fp8_max, fp8_max)


@pytest.mark.parametrize(("rows", "heads", "peers"), [(1024, 40, 8), (257, 40, 2), (7, 16, 4)])
def test_quantized_packed_qk_matches_norm_rope_quantize_then_pack(rows, heads, peers):
    """FP8 Q/K as `fp8_comms.quantize_inputs` makes them from the BF16 kernel's result, packed peer by peer."""
    import torch

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import fp8_comms
    from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import (
        fused_qk_norm_rope,
        fused_qk_norm_rope_quant_packed,
    )

    query, key, norm, rotary, scales, (fp8_dtype, fp8_max) = _fp8_case(rows, heads)
    with torch.no_grad():
        q, k = fused_qk_norm_rope(query, key, norm, norm, *rotary, heads)
        call = fp8_comms.Fp8CommsCall(*scales, scales[1], scales[1])
        q8, k8, _ = fp8_comms.quantize_inputs(q, k, k, call, AttentionBackendType.AITER_FP8)
        want = _pack((q8, k8), peers, heads).double()
        exact = _pack(
            [_quantized_fp64(x, norm, rotary, heads, s, fp8_max) for x, s in zip((query, key), scales)], peers, heads
        )
        got = fused_qk_norm_rope_quant_packed(query, key, norm, norm, *rotary, heads, peers, scales, fp8_dtype)

    assert got is not None and got.dtype == fp8_dtype and got.numel() == want.numel()
    got = got.double()
    # One rounding to FP8: within 0.6 of an FP8 step of fp64 (3 mantissa bits; below the smallest
    # normal the step stays that of the lowest binade). The reference rounds to bf16 twice first.
    smallest = torch.finfo(fp8_dtype).smallest_normal
    step = 2 ** (torch.floor(torch.log2(exact.abs().clamp(min=smallest))) - 3)
    assert ((got - exact).abs() / step).max().item() < 0.6
    mismatched = (got != want).double().mean().item()
    assert mismatched < 0.1, f"{mismatched:.4f} of Q/K codes differ"
    assert (got - exact).abs().mean() <= (want - exact).abs().mean()


def test_quantized_packed_qk_under_torch_compile_matches_eager():
    import torch

    from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import fused_qk_norm_rope_quant_packed

    query, key, norm, rotary, scales, (fp8_dtype, _) = _fp8_case(1024, 40)

    def prologue(q, k):
        return fused_qk_norm_rope_quant_packed(q, k, norm, norm, *rotary, 40, 8, scales, fp8_dtype)

    with torch.no_grad():
        eager = prologue(query, key)
        compiled = torch.compile(prologue, fullgraph=True)(query, key)
    assert eager.dtype == fp8_dtype and torch.equal(compiled.view(torch.uint8), eager.view(torch.uint8))


def test_quantized_packed_qk_outside_the_envelope_returns_none():
    import torch

    from xfuser.model_executor.layers import fused_qk_norm_rope_wan_flydsl as fused

    query, key, norm, rotary, scales, (fp8_dtype, _) = _fp8_case(64, 40)
    other = next(dtype for dtype, _ in fused.FP8_FORMATS.values() if dtype != fp8_dtype)
    with torch.no_grad():
        for case in (
            dict(fp8_dtype=other),
            dict(scales=tuple(s.double() for s in scales)),
            dict(scales=scales[:1]),
            dict(world=1),
            dict(heads=20),
        ):
            args = dict(heads=40, world=8, scales=scales, fp8_dtype=fp8_dtype) | case
            assert fused.fused_qk_norm_rope_quant_packed(query, key, norm, norm, *rotary, **args) is None
