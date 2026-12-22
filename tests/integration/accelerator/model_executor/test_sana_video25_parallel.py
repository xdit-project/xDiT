"""SANA-Video 2.5's joint transformer gives the same velocities at every sequence-parallel layout.

A tiny randomly initialised SanaVideo25Transformer runs in fp32 once on a single rank and again sharded across
ranks, for the base and the few-step model. The 3 x 5 x 7 = 105 video tokens split evenly across neither 2 nor 4
ranks, so the trailing pad tokens must stay out of the linear-attention state that the ranks sum, out of the
softmax anchors' keys under Ulysses and Ring, and out of the video keys the audio stream gathers. The prompt
features are padded past the prompt's length (a prefix mask), as the text encoder returns them. Nothing is
downloaded.
"""

import pytest

from _spawn import spawn_accelerator_ranks

pytestmark = pytest.mark.multi_gpu

# Ring merges partial attention by log-sum-exp; SDPA_EFFICIENT returns it on every vendor.
BACKEND = "SDPA_EFFICIENT"

_VIDEO = dict(
    depth=4,
    hidden_size=128,
    num_heads=4,
    in_channels=8,
    linear_head_dim=32,
    softmax_head_dim=32,
    text_channels=48,
    text_group_channels=16,
    mlp_ratio=2.0,
    softmax_ratio=0.5,
    attn_res_block_size=2,
    max_rope_len=16,
)
_AUDIO = dict(
    latent_channels=8,
    hidden_size=48,
    depth=4,
    num_heads=3,
    video_hidden_size=128,
    text_channels=48,
    mlp_ratio=2.0,
)


def _outputs(device, fewstep):
    import torch

    from xfuser.model_executor.models.customized.sana_video25 import (
        AudioTransformerConfig,
        SanaVideo25Transformer,
        SanaVideo25Vision,
    )

    torch.manual_seed(0)
    model = SanaVideo25Transformer(SanaVideo25Vision(**_VIDEO), AudioTransformerConfig(**_AUDIO))
    if fewstep:
        model.enable_fewstep()
    with torch.no_grad():
        # Random gates, tables and residual mixing everywhere, so no path is a no-op.
        for name, parameter in model.named_parameters():
            parameter.normal_(0.0, 0.1)
            if "norm" in name:
                parameter.add_(1.0)
    model = model.to(device).eval()

    generator = torch.Generator().manual_seed(1)
    text_mask = torch.zeros(1, 10, dtype=torch.bool)
    text_mask[:, :7] = True
    inputs = dict(
        video=torch.randn(1, 8, 3, 5, 7, generator=generator),
        audio=torch.randn(1, 13, 8, generator=generator),
        video_sigma=torch.tensor([0.8]),
        audio_sigma=torch.tensor([0.6]),
        text=torch.randn(1, 10, 48, generator=generator) * text_mask[..., None],
        text_mask=text_mask,
        fps=torch.tensor([24.0]),
    )
    if fewstep:
        inputs.update(target_video_sigma=torch.tensor([0.0]), target_audio_sigma=torch.tensor([0.0]))
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    with torch.no_grad():
        return tuple(out.cpu() for out in model(**inputs))


def _worker(rank, world_size, init_method, ulysses_degree, ring_degree, reference_path):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=ulysses_degree, ring_degree=ring_degree)
    try:
        engine_config, _ = xFuserArgs(
            attention_backend=BACKEND, ulysses_degree=ulysses_degree, ring_degree=ring_degree
        ).create_config()
        initialize_runtime_state(engine_config=engine_config)
        get_runtime_state().set_attention_backend(BACKEND)
        device = torch.device(f"cuda:{rank}")
        outputs = {fewstep: _outputs(device, fewstep) for fewstep in (False, True)}
        if world_size == 1:
            torch.save(outputs, reference_path)
            return
        expected = torch.load(reference_path)
        for fewstep in (False, True):
            for actual, reference in zip(outputs[fewstep], expected[fewstep]):
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.fixture(scope="module")
def single_rank_output(tmp_path_factory):
    directory = tmp_path_factory.mktemp("single-rank")
    path = directory / "single_rank.pt"
    spawn_accelerator_ranks(_worker, directory, world_size=1, init_filename="sana-video25-1", args=(1, 1, path))
    return path


@pytest.mark.parametrize(("ulysses_degree", "ring_degree"), [(2, 1), (4, 1), (1, 2), (2, 2)])
def test_sequence_parallel_matches_a_single_rank(ulysses_degree, ring_degree, accelerator_ranks, single_rank_output):
    world_size = ulysses_degree * ring_degree
    accelerator_ranks(
        _worker,
        world_size=world_size,
        init_filename=f"sana-video25-u{ulysses_degree}r{ring_degree}",
        args=(ulysses_degree, ring_degree, single_rank_output),
    )


def _sample(device, cfg_split):
    """The base model's whole guided sampling loop, from noise to clean latents, on the tiny model."""
    import torch

    from xfuser.model_executor.models.customized.sana_video25 import (
        AudioTransformerConfig,
        AVSamplerConfig,
        SanaVideo25Transformer,
        SanaVideo25Vision,
    )
    from xfuser.model_executor.models.customized.sana_video25.sampler import initial_noise, sample_av

    torch.manual_seed(0)
    model = SanaVideo25Transformer(SanaVideo25Vision(**_VIDEO), AudioTransformerConfig(**_AUDIO))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.normal_(0.0, 0.1)
            if "norm" in name:
                parameter.add_(1.0)
    model = model.to(device).eval()

    generator = torch.Generator().manual_seed(1)
    text_mask, null_mask = torch.zeros(1, 10, dtype=torch.bool), torch.zeros(1, 10, dtype=torch.bool)
    text_mask[:, :7] = True
    null_mask[:, :3] = True
    text = torch.randn(1, 10, 48, generator=generator) * text_mask[..., None]
    null_text = torch.randn(1, 10, 48, generator=generator) * null_mask[..., None]
    video, audio = initial_noise((1, 8, 3, 5, 7), (1, 13, 8), seed=3, device=device)
    # Unshifted clock: the late steps leave the video guidance interval (sigma < 0.5) before the audio one
    # (sigma < 0.3), so the loop runs steps with both, one and no stream guided.
    cfg = AVSamplerConfig(steps=8, video_shift=1.0, audio_shift=1.0)
    return sample_av(
        model,
        video,
        audio,
        text.to(device),
        text_mask.to(device),
        null_text.to(device),
        null_mask.to(device),
        24,
        cfg,
        seed=3,
        cfg_split=cfg_split,
    )


def _cfg_worker(rank, world_size, init_method, ulysses_degree, reference_path):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.customized.sana_video25 import cfg_parallel_split

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    cfg_degree = 2 if world_size > 1 else 1
    initialize_model_parallel(classifier_free_guidance_degree=cfg_degree, ulysses_degree=ulysses_degree)
    try:
        engine_config, _ = xFuserArgs(
            attention_backend=BACKEND, ulysses_degree=ulysses_degree, use_cfg_parallel=cfg_degree > 1
        ).create_config()
        initialize_runtime_state(engine_config=engine_config)
        get_runtime_state().set_attention_backend(BACKEND)
        device = torch.device(f"cuda:{rank}")
        with torch.autocast("cuda", enabled=False):
            outputs = tuple(out.cpu() for out in _sample(device, cfg_parallel_split if cfg_degree > 1 else None))
        if world_size == 1:
            torch.save(outputs, reference_path)
            return
        for actual, reference in zip(outputs, torch.load(reference_path)):
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.fixture(scope="module")
def single_rank_sampling(tmp_path_factory):
    directory = tmp_path_factory.mktemp("single-rank-sampling")
    path = directory / "sampling.pt"
    spawn_accelerator_ranks(_cfg_worker, directory, world_size=1, init_filename="sana-video25-cfg1", args=(1, path))
    return path


@pytest.mark.parametrize("ulysses_degree", [1, 2])
def test_cfg_parallel_matches_the_sequential_guided_loop(ulysses_degree, accelerator_ranks, single_rank_sampling):
    accelerator_ranks(
        _cfg_worker,
        world_size=2 * ulysses_degree,
        init_filename=f"sana-video25-cfg2u{ulysses_degree}",
        args=(ulysses_degree, single_rank_sampling),
    )
