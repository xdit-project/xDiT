"""A compiled SANA-Video 2.5 transformer runs every prompt length on the graphs of its first call.

Under CFG parallel, one rank group sees only the empty negative prompt until the first unguided step, where it gets
the prompt: if the graphs specialized on the first length they saw, that request would stop to recompile. A tiny
random model is compiled and called with prompts of 3, 7 and 9 tokens; the calls after the first must compile
nothing. Nothing is downloaded.
"""

import pytest

pytestmark = pytest.mark.accelerator


def _worker(rank, world_size, init_method, cache_dir):
    import os

    import torch
    import torch._dynamo
    import torch._dynamo.utils

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.customized.sana_video25 import (
        AudioTransformerConfig,
        SanaVideo25Transformer,
        SanaVideo25Vision,
    )

    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel()
    try:
        engine_config, _ = xFuserArgs(attention_backend="SDPA").create_config()
        initialize_runtime_state(engine_config=engine_config)
        get_runtime_state().set_attention_backend("SDPA")

        torch.manual_seed(0)
        video = dict(
            depth=2,
            hidden_size=64,
            num_heads=2,
            in_channels=4,
            linear_head_dim=32,
            softmax_head_dim=32,
            text_channels=24,
            text_group_channels=8,
            mlp_ratio=2.0,
            softmax_ratio=0.5,
            attn_res_block_size=1,
            max_rope_len=8,
        )
        audio = dict(
            latent_channels=4,
            hidden_size=32,
            depth=2,
            num_heads=2,
            video_hidden_size=64,
            text_channels=24,
            mlp_ratio=2.0,
        )
        model = SanaVideo25Transformer(SanaVideo25Vision(**video), AudioTransformerConfig(**audio)).cuda().eval()
        compiled = torch.compile(model)

        def call(length):
            mask = torch.zeros(1, 12, dtype=torch.bool, device="cuda")
            mask[:, :length] = True
            with torch.no_grad():
                compiled(
                    torch.randn(1, 4, 2, 3, 4, device="cuda"),
                    torch.randn(1, 5, 4, device="cuda"),
                    torch.tensor([0.7], device="cuda"),
                    torch.tensor([0.5], device="cuda"),
                    torch.randn(1, 12, 24, device="cuda") * mask[..., None],
                    mask,
                    torch.tensor([24.0], device="cuda"),
                )

        torch._dynamo.reset()
        call(3)
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        call(7)
        call(9)
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs
    finally:
        torch._dynamo.reset()
        destroy_model_parallel()
        destroy_distributed_environment()


def test_new_prompt_lengths_compile_nothing(accelerator_ranks, tmp_path):
    accelerator_ranks(_worker, world_size=1, init_filename="sana-video25-compile", args=(tmp_path / "inductor",))
