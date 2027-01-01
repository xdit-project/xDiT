"""Wan SDMA sends whole head groups on gfx942 and Q/K first elsewhere."""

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


def _configure(mode, head_groups, **options):
    """Make these the runtime's Ulysses all-to-all options (--ulysses_a2a, --ulysses_sdma_*); the host
    issues the sends unless `options` say otherwise."""
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import get_runtime_state

    config = UlyssesA2AConfig(mode, head_groups, **{"kernel_issue": "off", **options})
    get_runtime_state().runtime_config.ulysses_a2a = config


def _processor_worker(rank, world_size, init_method, backend):
    from types import SimpleNamespace

    import torch
    from diffusers.models.transformers.transformer_wan import WanAttention
    from xfuser.core.distributed import get_runtime_state
    from xfuser.core.distributed.sdma import ulysses
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.layers import usp_sdma
    from xfuser.model_executor.models.transformers.transformer_wan import (
        xFuserWanAttnProcessor,
        xFuserWanSdmaAttnProcessor,
    )

    graph = None
    original_send = ulysses.send
    sends = []

    def record_send(process_group, gi, packed, tensors=None):
        sends.append((gi, tuple(tensors) if tensors is not None else None))
        return original_send(process_group, gi, packed, tensors)

    try:
        device = _setup(rank, world_size, init_method)
        # gfx942 keeps the base path for head-group overlap. None sends the whole group.
        grouped = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx942"
        qk_first = [(0, (0, 1)), (0, (2,))]
        get_runtime_state().set_attention_backend(backend)
        torch.manual_seed(0)
        attn = WanAttention(256, heads=40, dim_head=128, processor=xFuserWanAttnProcessor()).to(device, torch.bfloat16)
        attn.eval()
        # As the runner prepares the transformer: the SDMA processor replaces the standard one.
        _configure("sdma", 1, overlap_qkv=True)
        usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
        assert type(attn.processor) is xFuserWanSdmaAttnProcessor
        generator = torch.Generator(device=device).manual_seed(rank)
        hidden = torch.randn(1, 257, 256, generator=generator, device=device, dtype=torch.bfloat16)
        angle = torch.randn(1, 257, 1, 128, generator=generator, device=device)
        rotary = angle.cos(), angle.sin()
        ulysses.send = record_send
        compiled = torch.compile(attn, fullgraph=True)
        with torch.no_grad():
            for run in (attn, compiled):
                _configure("packed", 1)
                expected = run(hidden, rotary_emb=rotary)
                _configure("sdma", 1, overlap_qkv=True)
                sends.clear()
                actual = run(hidden, rotary_emb=rotary)
                assert sends == ([(0, None)] if grouped else qk_first)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            _configure("sdma", 1, overlap_qkv=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = attn(hidden, rotary_emb=rotary)
            for repeat in range(3):
                hidden.copy_(torch.randn(hidden.shape, generator=generator, device=device, dtype=hidden.dtype))
                graph.replay()
                _configure("packed", 1)
                expected = attn(hidden, rotary_emb=rotary)
                torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            # Only the base path splits heads across the two groups.
            _configure("sdma", 2, overlap_qkv=True)
            sends.clear()
            actual = attn(hidden, rotary_emb=rotary)
            assert sends == ([(0, None), (1, None)] if grouped else qk_first)
            # FP8 attention quantizes each group separately. Match the effective group count.
            _configure("packed", 2 if grouped else 1)
            torch.testing.assert_close(actual, attn(hidden, rotary_emb=rotary), rtol=0, atol=0)
            # Unsupported: FP32 QK norms keep the usual path.
            attn.norm_q.to(torch.float32)
            attn.norm_k.to(torch.float32)
            _configure("sdma", 1, overlap_qkv=True)
            sends.clear()
            actual = attn(hidden, rotary_emb=rotary)
            assert sends == [(0, None)]
            _configure("sdma", 1)
            torch.testing.assert_close(actual, attn(hidden, rotary_emb=rotary), rtol=0, atol=0)
    finally:
        graph = None
        ulysses.send = original_send
        _configure("default", 2)
        torch.compiler.reset()
        torch.cuda.synchronize()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("backend", ["AITER_BF16", "AITER_FP8"])
def test_sdma_processor_send_order_and_packed_parity(accelerator_ranks, backend):
    """Check Wan SDMA sends and compare eager, compiled, and captured outputs with packed attention."""
    accelerator_ranks(_processor_worker, world_size=2, timeout=900, args=(backend,))
