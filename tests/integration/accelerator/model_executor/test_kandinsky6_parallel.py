"""Kandinsky 6 CFG parallel against the stock diffusers pipeline on a tiny random transformer.

The stock ``Kandinsky6TI2VAPipeline`` runs both guidance branches on one rank. The xDiT pipeline
puts them on the two CFG ranks, with the video stream sharded over the rest. Both denoise
from the same latents with precomputed prompt embeddings and stop at the latents.
"""

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_kandinsky6",
    reason="installed diffusers does not include Kandinsky 6",
)

pytestmark = pytest.mark.multi_gpu

TEXT_DIM = 24
POOLED_DIM = 12
# 48x80 pixels -> a 6x10 latent -> 3x5 patches; 9 frames -> 3 latent frames: 45 video tokens,
# which Ulysses 2 and ring 2 both pad.
HEIGHT, WIDTH, NUM_FRAMES = 48, 80, 9
# With a reference image the pipeline appends it as one more latent frame: 13 frames -> 4 latent
# frames + 1 -> 75 tokens, padded too.
IMAGE_NUM_FRAMES = 13


def _tiny_transformer(device):
    import torch
    from diffusers.models.transformers.transformer_kandinsky6 import Kandinsky6Transformer3DModel

    torch.manual_seed(0)
    # The released fused-block layout, small, with a velocity head as in Kandinsky-6.0-Pro:
    # video 6 heads of 16, audio 3 heads of 16, two text and two fused blocks.
    return (
        Kandinsky6Transformer3DModel(
            in_visual_dim=4,
            out_visual_dim=4,
            in_text_dim=TEXT_DIM,
            in_text_dim2=POOLED_DIM,
            time_dim=32,
            model_dim=96,
            ff_dim=64,
            num_text_blocks=2,
            num_visual_blocks=2,
            axes_dims=(4, 6, 6),
            in_audio_dim=4,
            out_audio_dim=4,
            model_dim_a=48,
            ff_dim_a=32,
            audio_freqs_scaling=0.144,
            ca_rope=True,
            cross_gates=True,
            fix_modulation=True,
            visual_token_type_num_embeddings=2,
        )
        .to(device)
        .eval()
    )


def _setup(rank, world_size, init_method, ulysses_degree, ring_degree):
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
    initialize_model_parallel(classifier_free_guidance_degree=2, ulysses_degree=ulysses_degree, ring_degree=ring_degree)
    engine_config, _ = xFuserArgs(
        ulysses_degree=ulysses_degree, ring_degree=ring_degree, use_cfg_parallel=True
    ).create_config()
    initialize_runtime_state(engine_config=engine_config)
    # SDPA proper has no ring path; its memory-efficient kernel serves Ulysses and ring alike.
    get_runtime_state().set_attention_backend("SDPA_EFFICIENT")
    return torch.device(f"cuda:{rank}")


def _video_vae():
    from diffusers import AutoencoderKLHunyuanVideo

    # Diffusers' own tiny test VAE, with the 8x spatial and 4x temporal compression the pipeline reads.
    return AutoencoderKLHunyuanVideo(
        act_fn="silu",
        block_out_channels=[8, 8, 8],
        down_block_types=["HunyuanVideoDownBlock3D"] * 3,
        in_channels=3,
        latent_channels=4,
        layers_per_block=1,
        mid_block_add_attention=False,
        norm_num_groups=2,
        out_channels=3,
        scaling_factor=0.476986,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        up_block_types=["HunyuanVideoUpBlock3D"] * 3,
    )


def _pipeline(pipeline_class, transformer, with_video_vae=False):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, MMAudioVAE, MMAudioVocoder

    # Precomputed embeddings need no text encoders, and latent output no video VAE unless a
    # reference image is encoded. The pipeline sizes the audio latents from the audio VAE: these
    # are diffusers' own tiny test components.
    torch.manual_seed(0)
    video_vae = _video_vae().to(transformer.device) if with_video_vae else None
    audio_vae = MMAudioVAE(
        mel_bins=8,
        latent_channels=4,
        hidden_channels=8,
        channel_multipliers=(1, 2),
        layers_per_block=1,
        sample_rate=64,
        n_fft=16,
        hop_length=4,
    )
    vocoder = MMAudioVocoder(
        num_mels=8,
        upsample_initial_channel=8,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 3),),
    )
    return pipeline_class(
        transformer=transformer,
        vae=video_vae,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=5.0),
        audio_vae=audio_vae.to(transformer.device),
        vocoder=vocoder.to(transformer.device),
    )


def _cfg_worker(rank, world_size, init_method, ulysses_degree, ring_degree, with_image):
    import numpy as np
    import PIL.Image
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.transformers.transformer_kandinsky6 import (
        xFuserKandinsky6Transformer3DWrapper,
    )
    from xfuser.model_executor.pipelines.pipeline_kandinsky6 import xFuserKandinsky6TI2VAPipeline

    try:
        device = _setup(rank, world_size, init_method, ulysses_degree, ring_degree)
        stock = _tiny_transformer(device)
        wrapper = xFuserKandinsky6Transformer3DWrapper.from_config(stock.config).to(device).eval()
        incompatible = wrapper.load_state_dict(stock.state_dict(), strict=False)
        assert not incompatible.unexpected_keys
        assert all(key.endswith("._ones_weight") for key in incompatible.missing_keys)

        # The branches differ in text length, as a prompt and the default negative prompt do.
        generator = torch.Generator().manual_seed(1)
        embeds = {
            "prompt_embeds": torch.randn(1, 7, TEXT_DIM, generator=generator),
            "pooled_prompt_embeds": torch.randn(1, POOLED_DIM, generator=generator),
            "negative_prompt_embeds": torch.randn(1, 9, TEXT_DIM, generator=generator),
            "negative_pooled_prompt_embeds": torch.randn(1, POOLED_DIM, generator=generator),
        }
        embeds = {name: value.to(device) for name, value in embeds.items()}
        image = None
        if with_image:
            pixels = torch.randint(0, 256, (HEIGHT, WIDTH, 3), generator=generator, dtype=torch.uint8)
            image = PIL.Image.fromarray(np.asarray(pixels))

        def denoise(pipeline):
            return pipeline(
                **embeds,
                height=HEIGHT,
                width=WIDTH,
                num_frames=IMAGE_NUM_FRAMES if with_image else NUM_FRAMES,
                image=image,
                num_inference_steps=2,
                guidance_scale=4.0,
                generator=torch.Generator(device).manual_seed(0),
                output_type="latent",
                return_dict=False,
            )

        with torch.no_grad():
            expected = denoise(_pipeline(Kandinsky6TI2VAPipeline, stock, with_image))
            actual = denoise(_pipeline(xFuserKandinsky6TI2VAPipeline, wrapper, with_image))
        names = ("video", "audio")
        assert len(actual) == len(expected) == 2
        for name, a, e in zip(names, actual, expected):
            torch.testing.assert_close(
                a,
                e,
                rtol=1e-4,
                atol=1e-4,
                msg=lambda m, name=name: (
                    f"CFG 2 x Ulysses {ulysses_degree} x ring {ring_degree}, image={with_image}, {name}: {m}"
                ),
            )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    ("ulysses_degree", "ring_degree", "with_image"),
    [(1, 1, False), (2, 1, False), (1, 2, False), (2, 1, True)],
    ids=["cfg2", "cfg2-ulysses2", "cfg2-ring2", "cfg2-ulysses2-image"],
)
def test_cfg_parallel_matches_the_stock_pipeline(accelerator_ranks, ulysses_degree, ring_degree, with_image):
    accelerator_ranks(
        _cfg_worker,
        world_size=2 * ulysses_degree * ring_degree,
        timeout=300,
        args=(ulysses_degree, ring_degree, with_image),
    )
