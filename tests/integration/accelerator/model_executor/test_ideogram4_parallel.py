"""Ideogram 4 sequence-parallel parity against stock diffusers on a tiny random transformer."""

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_ideogram4",
    reason="installed diffusers does not include Ideogram 4",
)

pytestmark = pytest.mark.multi_gpu

# SDPA refuses ring attention; the efficient kernel serves Ulysses and ring alike.
BACKEND = "SDPA_EFFICIENT"
NUM_HEADS = 8
# 6 text tokens behind 2 of left pad, and a 3x5 image: 21 tokens, which every degree pads.
TEXT_LEN = 6
MAX_TEXT_TOKENS = 8
IMAGE_GRID = (3, 5)


def _tiny_model(device):
    import torch
    from diffusers import Ideogram4Transformer2DModel

    torch.manual_seed(0)
    model = Ideogram4Transformer2DModel(
        in_channels=8,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=NUM_HEADS,
        intermediate_size=64,
        adaln_dim=32,
        llm_features_dim=32,
        mrope_section=(2, 2, 2),
    )
    with torch.no_grad():
        model.embed_image_indicator.weight.mul_(0.1)
    return model.float().to(device).eval()


def _inputs(device):
    import torch
    from diffusers import Ideogram4Pipeline

    position_ids, segment_ids, indicator = Ideogram4Pipeline._prepare_ids(
        [TEXT_LEN], IMAGE_GRID[0], IMAGE_GRID[1], MAX_TEXT_TOKENS, torch.device("cpu")
    )
    generator = torch.Generator().manual_seed(1)
    length = indicator.shape[1]
    inputs = {
        "hidden_states": torch.randn(1, length, 8, generator=generator),
        "timestep": torch.tensor([0.7]),
        "encoder_hidden_states": torch.randn(1, length, 32, generator=generator),
        "position_ids": position_ids,
        "segment_ids": segment_ids,
        "indicator": indicator,
    }
    return {name: value.to(device) for name, value in inputs.items()}


def _sp_worker(rank, world_size, init_method, ulysses_degree, ring_degree):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.transformers.transformer_ideogram4 import (
        get_ideogram4_transformer_wrapper_class,
    )

    try:
        torch.cuda.set_device(rank)
        init_distributed_environment(
            rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method
        )
        initialize_model_parallel(ulysses_degree=ulysses_degree, ring_degree=ring_degree)
        engine_config, _ = xFuserArgs(
            attention_backend=BACKEND, ulysses_degree=ulysses_degree, ring_degree=ring_degree
        ).create_config()
        initialize_runtime_state(engine_config=engine_config)
        get_runtime_state().set_attention_backend(BACKEND)
        device = torch.device(f"cuda:{rank}")

        stock = _tiny_model(device)
        wrapper = get_ideogram4_transformer_wrapper_class().from_config(stock.config).to(device).eval()
        wrapper.load_state_dict(stock.state_dict())
        wrapper._init_sp_state()

        inputs = _inputs(device)
        image = inputs["indicator"] == 2
        with torch.no_grad():
            reference = stock(**inputs).sample
            actual = wrapper(**inputs).sample
        torch.testing.assert_close(
            actual[image],
            reference[image],
            rtol=1e-4,
            atol=1e-4,
            msg=lambda m: f"Ulysses {ulysses_degree} x ring {ring_degree}: {m}",
        )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(("ulysses_degree", "ring_degree"), [(2, 1), (4, 1), (1, 2), (2, 2)])
def test_sequence_parallel_matches_single_gpu_diffusers(accelerator_ranks, ulysses_degree, ring_degree):
    accelerator_ranks(
        _sp_worker,
        world_size=ulysses_degree * ring_degree,
        timeout=300,
        args=(ulysses_degree, ring_degree),
    )
