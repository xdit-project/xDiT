"""Compare the packed S2V visual stream with unmodified Diffusers on the same weights."""

import pytest

pytest.importorskip("diffusers.models.transformers.transformer_kandinsky_s2v")

pytestmark = pytest.mark.multi_gpu


def _worker(rank, world_size, init_method, ulysses, ring):
    import torch
    from diffusers.models.transformers.transformer_kandinsky_s2v import KandinskyS2VTransformer3DModel
    from diffusers.modular_pipelines.kandinsky_s2v.modular_pipeline import audio_rope_pos

    from xfuser.config import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.model_executor.models.transformers.transformer_kandinsky_s2v import (
        xFuserKandinskyS2VAttnProcessor,
        xFuserKandinskyS2VTransformer3DWrapper,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=ulysses, ring_degree=ring)
    config, _ = xFuserArgs(ulysses_degree=ulysses, ring_degree=ring).create_config()
    initialize_runtime_state(engine_config=config)
    get_runtime_state().set_attention_backend("SDPA_EFFICIENT")

    torch.manual_seed(7)
    model = (
        KandinskyS2VTransformer3DModel(
            in_visual_dim=4,
            out_visual_dim=4,
            in_text_dim=16,
            in_text_dim2=8,
            in_audio_dim=16,
            time_dim=32,
            model_dim=128,
            ff_dim=128,
            axes_dims=(16, 24, 24),
            num_text_blocks=1,
            num_audio_blocks=1,
            num_visual_blocks=2,
            audio_inject_layers=(0, 1),
        )
        .to(device)
        .eval()
    )

    def positions(t, stride):
        return [torch.arange(x, device=device) for x in (t, 8 // stride, 8 // stride)]

    # Nonzero memory at all three scales. The speech groups have unequal lengths,
    # and the second rank must index the original, unsplit audio embedding.
    inputs = dict(
        hidden_states=torch.randn(1, 4, 16, 16, 4, device=device),
        encoder_hidden_states=torch.randn(1, 7, 16, device=device),
        audio_hidden_states=torch.randn(1, 15, 16, device=device),
        reference_hidden_states=torch.randn(1, 1, 16, 16, 4, device=device),
        memory_hidden_states=tuple(torch.randn(1, t, 16, 16, 4, device=device) for t in (24, 4, 2)),
        timestep=torch.tensor([500.0], device=device),
        pooled_projections=torch.randn(1, 8, device=device),
        visual_rope_pos=positions(4, 1),
        reference_rope_pos=positions(1, 1),
        memory_rope_pos=(positions(6, 4), positions(2, 2), positions(2, 1)),
        text_rope_pos=torch.arange(7, device=device),
        audio_rope_pos=audio_rope_pos(15, 4, device),
    )
    with torch.no_grad():
        expected = model(**inputs).sample
        parallel = xFuserKandinskyS2VTransformer3DWrapper.from_config(model.config).to(device).eval()
        parallel.load_state_dict(model.state_dict())
        for block in parallel.visual_transformer_blocks:
            block.self_attention.set_processor(xFuserKandinskyS2VAttnProcessor())
        (actual,) = parallel(**inputs, return_dict=False)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("ulysses", "ring"), [(2, 1), (1, 2), (2, 2)])
def test_s2v_matches_unsharded_diffusers(accelerator_ranks, ulysses, ring):
    accelerator_ranks(_worker, world_size=ulysses * ring, timeout=300, args=(ulysses, ring))
