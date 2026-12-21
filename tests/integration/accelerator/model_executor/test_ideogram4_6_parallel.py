"""Ideogram 4.6 sequence-parallel parity against stock diffusers on a tiny random transformer."""

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_ideogram4_6",
    reason="installed diffusers does not include Ideogram 4.6",
)

pytestmark = pytest.mark.multi_gpu

# SDPA refuses ring attention; the efficient kernel serves Ulysses and ring alike.
BACKEND = "SDPA_EFFICIENT"
# Divisible by every Ulysses degree tested, and the model's 18, which the processor pads at 4 and 8.
NUM_HEADS = 24
MODEL_HEADS = 18
# 7 text tokens and a 3x5 image (22 packed tokens), and with two references (2x3 and 1x7,
# 13 tokens) 35: the sequence needs SP padding at every degree but 2 without references.
TEXT_LEN = 7
IMAGE_GRID = (3, 5)
REFERENCE_GRIDS = ((2, 3), (1, 7))


def _tiny_model(device, num_heads=NUM_HEADS):
    import torch
    from diffusers import Ideogram46Transformer2DModel

    torch.manual_seed(0)
    model = Ideogram46Transformer2DModel(
        in_channels=8,
        ref_in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=num_heads,
        intermediate_size=64,
        adaln_dim=32,
        llm_features_dim=32,
        mrope_section=(2, 2, 2),
    )
    # Default-initialized embeddings are large enough to swamp the rest; keep every path visible.
    with torch.no_grad():
        model.embed_image_indicator.weight.mul_(0.1)
        model.reference_latent_indicator.weight.mul_(0.1)
    return model.float().to(device).eval()


def _inputs(device, with_references, batch_size=1):
    """A packed row as the pipeline builds it. Rows outside each role hold noise rather than the
    pipeline's zeros, which upstream masks: the wrapper must not read them either."""
    import torch
    from diffusers import Ideogram46Pipeline

    reference_grids = [list(REFERENCE_GRIDS) if with_references else []] * batch_size
    cond_len = TEXT_LEN + (sum(h * w for h, w in REFERENCE_GRIDS) if with_references else 0)
    position_ids, segment_ids, indicator = Ideogram46Pipeline._prepare_ids(
        [TEXT_LEN] * batch_size, reference_grids, IMAGE_GRID[0], IMAGE_GRID[1], cond_len, torch.device("cpu")
    )
    generator = torch.Generator().manual_seed(1)
    length = indicator.shape[1]
    inputs = {
        "hidden_states": torch.randn(batch_size, length, 8, generator=generator),
        "timestep": torch.full((batch_size,), 0.7),
        "encoder_hidden_states": torch.randn(batch_size, length, 32, generator=generator),
        "reference_hidden_states": torch.randn(batch_size, length, 16, generator=generator),
        "position_ids": position_ids,
        "segment_ids": segment_ids,
        "indicator": indicator,
    }
    return {name: value.to(device) for name, value in inputs.items()}


def _setup(rank, world_size, init_method, ulysses_degree, ring_degree=1):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        distributed_init_method=init_method,
    )
    initialize_model_parallel(ulysses_degree=ulysses_degree, ring_degree=ring_degree)
    engine_config, _ = xFuserArgs(
        attention_backend=BACKEND,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
    ).create_config()
    initialize_runtime_state(engine_config=engine_config)
    get_runtime_state().set_attention_backend(BACKEND)
    return torch.device(f"cuda:{rank}")


def _sp_worker(rank, world_size, init_method, ulysses_degree, ring_degree, num_heads):
    import torch

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
        get_ideogram46_transformer_wrapper_class,
    )

    try:
        device = _setup(rank, world_size, init_method, ulysses_degree, ring_degree)
        stock = _tiny_model(device, num_heads)
        wrapper = get_ideogram46_transformer_wrapper_class().from_config(stock.config).to(device).eval()
        wrapper.load_state_dict(stock.state_dict())

        # Alternating layouts on one wrapper, as guidance's two passes do, also checks that
        # the per-call cache keeps each call's layout to its own tensors.
        for with_references, batch_size in ((False, 1), (True, 1), (False, 1), (True, 2)):
            inputs = _inputs(device, with_references, batch_size)
            image = inputs["indicator"] == 2
            with torch.no_grad():
                reference = stock(**inputs).sample
                actual = wrapper(**inputs).sample
            torch.testing.assert_close(
                actual[image],
                reference[image],
                rtol=1e-4,
                atol=1e-4,
                msg=lambda m: (
                    f"Ulysses {ulysses_degree} x ring {ring_degree}, {num_heads} heads, references={with_references}, "
                    f"batch {batch_size}: {m}"
                ),
            )
            assert not actual[~image].any(), "rows other than the image's carry no prediction"
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    ("ulysses_degree", "ring_degree", "num_heads"),
    [
        (2, 1, NUM_HEADS),
        (3, 1, NUM_HEADS),
        (4, 1, NUM_HEADS),
        (8, 1, NUM_HEADS),
        (1, 2, NUM_HEADS),
        (2, 2, NUM_HEADS),
        (2, 4, NUM_HEADS),
        (4, 2, NUM_HEADS),
        # Head padding: 18 heads over 4 and 8 Ulysses ranks.
        (4, 1, MODEL_HEADS),
        (8, 1, MODEL_HEADS),
        (4, 2, MODEL_HEADS),
    ],
)
def test_sequence_parallel_matches_single_gpu_diffusers(accelerator_ranks, ulysses_degree, ring_degree, num_heads):
    accelerator_ranks(
        _sp_worker,
        world_size=ulysses_degree * ring_degree,
        timeout=300,
        args=(ulysses_degree, ring_degree, num_heads),
    )
