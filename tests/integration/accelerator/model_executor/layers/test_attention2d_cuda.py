"""Real dense kernels and the public USP entry preserve 2D attention results."""

import pytest

pytestmark = [pytest.mark.nvidia, pytest.mark.multi_gpu]


def _worker(rank, world_size, init_method, ulysses, backend):
    import torch
    import torch.nn.functional as F

    from xfuser.config.args import xFuserArgs
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.model_executor.layers.usp import USP

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=ulysses, attn2d_row_degree=2, attn2d_col_degree=2)
    args = xFuserArgs(attention_backend=backend, ulysses_degree=ulysses, attn2d_row_degree=2, attn2d_col_degree=2)
    engine_config, _ = args.create_config()
    initialize_runtime_state(engine_config=engine_config)
    selected_backend = AttentionBackendType[backend]
    get_runtime_state().set_attention_backend(selected_backend)
    device = torch.device("cuda", rank)
    generator = torch.Generator(device=device).manual_seed(451)
    heads, length, chunk = 3 * ulysses, 17 * world_size, 17
    main = [
        torch.randn(2, heads, length, 64, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)
    ]
    joint = [torch.randn(2, heads, 5, 64, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    with torch.inference_mode():
        for valid_len in (length, length - 5, 1):
            for strategy in (None, "front", "rear"):
                local = [x[:, :, rank * chunk : (rank + 1) * chunk].contiguous() for x in main]
                reference_query = local[0]
                reference_key, reference_value = main[1][:, :, :valid_len], main[2][:, :, :valid_len]
                call = {}
                if strategy:
                    call = dict(joint_query=joint[0], joint_key=joint[1], joint_value=joint[2], joint_strategy=strategy)
                    pairs = [(joint[0], reference_query), (joint[1], reference_key), (joint[2], reference_value)]
                    reference_query, reference_key, reference_value = [
                        torch.cat(pair if strategy == "front" else pair[::-1], dim=2) for pair in pairs
                    ]
                actual = USP(*local, backend=selected_backend, attention_kwargs={"valid_kv_len": valid_len}, **call)
                expected = F.scaled_dot_product_attention(
                    reference_query.float(), reference_key.float(), reference_value.float()
                )
                torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)
                assert torch.isfinite(actual).all()


@pytest.mark.parametrize("ulysses", [1, 2])
@pytest.mark.parametrize("backend", ["SDPA_FLASH", "CUDNN"])
def test_attention2d_usp_matches_dense_cuda_attention(accelerator_ranks, ulysses, backend):
    accelerator_ranks(_worker, world_size=4 * ulysses, args=(ulysses, backend))
