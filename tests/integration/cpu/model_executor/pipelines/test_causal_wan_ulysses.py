"""CausalWan gives the same video on one rank and under Ulysses, with the plain and the packed KV cache.

The self-attention cache of a rank holds every token of its share of the heads. Runs the whole pipeline with
tiny random transformers and VAE on CPU; nothing is downloaded.
"""

import traceback
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.gloo

_TOKENS_PER_FRAME = 16  # 64x64 pixels
_FRAMES = 33  # 9 latent frames; the first block shrinks to 1 and the last 2 frames are dropped: blocks of 1, 3, 3


def _pipeline():
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler

    from xfuser.model_executor.models.transformers.transformer_causal_wan import xFuserCausalWanTransformer3DWrapper
    from xfuser.model_executor.pipelines.pipeline_causal_wan import xFuserCausalWanPipeline

    def transformer(seed):
        torch.manual_seed(seed)
        return xFuserCausalWanTransformer3DWrapper(
            num_attention_heads=4,
            attention_head_dim=12,
            text_dim=32,
            freq_dim=32,
            ffn_dim=32,
            num_layers=2,
        ).eval()

    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval()
    pipe = xFuserCausalWanPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        scheduler=FlowMatchEulerDiscreteScheduler(),
        transformer=transformer(1),
        transformer_2=transformer(2),
        boundary_ratio=0.875,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _video(window_frames, packed_kv_format):
    import torch

    return _pipeline()(
        prompt_embeds=torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(3)),
        height=64,
        width=64,
        num_frames=_FRAMES,
        guidance_scale=0.0,
        generator=torch.Generator().manual_seed(4),
        num_frames_per_block=3,
        max_attention_size=window_frames * _TOKENS_PER_FRAME,
        dmd_denoising_steps=[1000, 850, 350],
        flow_shift=3,
        packed_kv_format=packed_kv_format,
    ).frames[0]


def _worker(rank, world_size, init_method, result_queue, window_frames, packed_kv_format):
    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import parallel_state, runtime_state

    try:
        with patch.object(parallel_state, "set_device"), patch.object(runtime_state, "_RUNTIME", None):
            parallel_state.init_distributed_environment(
                backend="gloo",
                world_size=world_size,
                rank=rank,
                local_rank=rank,
                distributed_init_method=init_method,
            )
            try:
                parallel_state.initialize_model_parallel(ulysses_degree=world_size, backend="gloo")
                args = xFuserArgs(attention_backend="SDPA", ulysses_degree=world_size)
                engine_config, _ = args.create_config()
                runtime_state.initialize_runtime_state(engine_config=engine_config)
                result_queue.put(("ok", rank, _video(window_frames, packed_kv_format)))
            finally:
                parallel_state.destroy_model_parallel()
                parallel_state.destroy_distributed_environment()
    except Exception:
        result_queue.put(("error", rank, traceback.format_exc()))


# The window holds every latent frame, or 5 so that the last block slides it.
@pytest.mark.parametrize("window_frames", [21, 5])
@pytest.mark.parametrize("packed_kv_format", [None, "bf16"])
def test_ulysses_matches_one_rank_with_the_plain_cache(cpu_ranks, tmp_path, window_frames, packed_kv_format):
    import numpy as np

    videos = {
        world_size: [
            video
            for _, _, video in cpu_ranks.run(
                _worker,
                f"file://{tmp_path / f'init-{world_size}'}",
                world_size=world_size,
                output_dir=tmp_path,
                args=(window_frames, kv_format),
            )
        ]
        for world_size, kv_format in ((1, None), (2, packed_kv_format))
    }
    (reference,) = videos[1]
    assert reference.std() > 0.01
    for video in videos[2]:
        np.testing.assert_allclose(video, reference, atol=1e-4)
