"""Row-sharded VAE decode (xfuser.model_executor.layers.vae_sharded) against diffusers' own decode."""

import pytest

pytestmark = [pytest.mark.multi_gpu]

# family -> latent shape after the batch; the Qwen-Image VAEs decode one frame, the GroupNorm VAEs 2D images
_LATENTS = {
    "wan": (16, 3, 16, 24),
    "qwenimage": (16, 1, 16, 24),
    "qwenimage21": (16, 1, 16, 24),
    "hunyuanvideo15": (16, 3, 16, 24),
    "kl": (4, 16, 24),
    "flux2": (8, 16, 24),
}
_FAMILIES = list(_LATENTS)


def _small_vae(family):
    import torch

    torch.manual_seed(0)
    if family in ("wan", "qwenimage"):
        from diffusers import AutoencoderKLQwenImage, AutoencoderKLWan

        cls = AutoencoderKLWan if family == "wan" else AutoencoderKLQwenImage
        vae = cls(
            base_dim=32, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=1, temperal_downsample=[False, True, True]
        )
    elif family == "hunyuanvideo15":
        from diffusers import AutoencoderKLHunyuanVideo15

        # up blocks: two pixel-shuffle upsamplers in time and space, one in space only, one without upsampling
        vae = AutoencoderKLHunyuanVideo15(
            latent_channels=16,
            block_out_channels=(32, 64, 64, 64),
            layers_per_block=1,
            spatial_compression_ratio=8,
            temporal_compression_ratio=4,
        )
    elif family in ("kl", "flux2"):
        import diffusers

        # mid-block attention, two upsamplers, 1x1 shortcuts where the width changes
        cls = diffusers.AutoencoderKL if family == "kl" else diffusers.AutoencoderKLFlux2
        vae = cls(
            down_block_types=("DownEncoderBlock2D",) * 3,
            up_block_types=("UpDecoderBlock2D",) * 3,
            block_out_channels=(32, 64, 64),
            layers_per_block=1,
            latent_channels=_LATENTS[family][0],
            norm_num_groups=8,
        )
    else:
        from diffusers import AutoencoderKLQwenImage21

        # up blocks: two with a temporal DupUp shortcut (factor_t 2), one spatial only, one without upsampling
        vae = AutoencoderKLQwenImage21(
            base_dim=32,
            decoder_base_dim=48,
            z_dim=16,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            scale_factor_spatial=8,
        )
    for name, p in vae.named_parameters():  # non-trivial norm scales and biases
        if p.dim() <= 1 or p.shape[1:] == (1, 1, 1):
            scale = p.dim() > 1 or ("norm" in name and name.endswith("weight"))
            p.data.normal_(1.0 if scale else 0.0, 0.1)
    return vae.to(device="cuda", dtype=torch.bfloat16).eval()


def _worker(rank, world_size, init_method, family, halos):
    import torch
    import torch.distributed as dist

    from xfuser.model_executor.layers.vae_sharded import decode as wsd

    _small = lambda: _small_vae(family)  # noqa: E731
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=world_size)
    try:
        g = torch.Generator(device="cuda").manual_seed(1)
        z = torch.randn(1, *_LATENTS[family], device="cuda", dtype=torch.bfloat16, generator=g)
        # the reference is diffusers' decode in fp32: the sharded one rounds less often than diffusers' bf16 decode,
        # which is ~2% off fp32 on these small random GroupNorm VAEs
        with torch.inference_mode():
            ref = _small().float().decode(z.float()).sample
        outs = {}
        for halo in halos:
            vae = _small()
            assert wsd.install(vae, None, halo=halo) == halo
            with torch.inference_mode():
                for _ in range(2):  # a second decode reuses the history buffers and plans
                    out = vae.decode(z).sample.float()
            assert out.shape == ref.shape
            rel = float((out - ref).norm() / ref.norm())
            assert rel < 2e-2, f"{halo}: sharded decode differs from the fp32 decode by {rel:.3e}"
            outs[halo] = out
        if len(outs) == 2:
            a, b = outs.values()
            assert torch.equal(a, b), "the halo transports must give bitwise equal videos"
        vae = _small()
        assert not wsd.supports(_small().float()), "an fp32 VAE never shards: it must stay on DistVAE"
        wsd.install(vae, None, halo=halos[-1])
        with torch.inference_mode():
            first = vae.decode(z).sample
            # model CPU offload moves the weights off and back between runs: new storage, same video
            vae.to("cpu")
            vae.to("cuda")
            assert torch.equal(vae.decode(z).sample, first), "a decode after offload must not reuse stale weights"
            # the runners load their models under inference mode: inference-tensor weights decode the same
            loaded = _small()
            assert next(loaded.decoder.parameters()).is_inference()
            wsd.install(loaded, None, halo=halos[-1])
            assert torch.equal(loaded.decode(z).sample, first), "inference-tensor weights must decode the same"
            # a batch decodes sample by sample, exactly as the samples alone
            z2 = torch.cat([z, 0.5 * z])
            both = vae.decode(z2).sample
            assert torch.equal(both[0:1], vae.decode(z).sample)
            assert torch.equal(both[1:2], vae.decode(0.5 * z).sample)
            # bands of one or two latent rows (no interior rows to overlap the exchange with)
            zs = z[..., : 2 * world_size - 1, :]
            small_ref = _small().float().decode(zs.float()).sample
            small = vae.decode(zs).sample.float()
            rel = float((small - small_ref).norm() / small_ref.norm())
            assert rel < 2e-2, f"two-row bands differ from the fp32 decode by {rel:.3e}"
            # fewer latent rows than ranks: every rank runs diffusers' own decode (not bitwise against another
            # instance: with a cold cache MIOpen may time its way to other conv algorithms)
            zt = z[..., : world_size - 1, :]
            sharded, real = [], wsd._decode_band
            wsd._decode_band = lambda *a: sharded.append(1) or real(*a)
            try:
                own = vae.decode(zt).sample.float()
            finally:
                wsd._decode_band = real
            assert not sharded, "fewer latent rows than ranks must not take the sharded path"
            stock = _small().decode(zt).sample.float()
            assert float((own - stock).norm() / stock.norm()) < 2e-2
        # bound per instance: a fresh VAE still decodes with diffusers' own modules
        assert "forward" not in vars(_small().decoder.up_blocks[0].resnets[0])
        dist.barrier()
    finally:
        # SDMA peer groups hold their process groups: release them while those still exist
        from xfuser.core.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
        dist.destroy_process_group()


def _family(name):
    classes = {
        "qwenimage21": "AutoencoderKLQwenImage21",
        "hunyuanvideo15": "AutoencoderKLHunyuanVideo15",
        "flux2": "AutoencoderKLFlux2",
    }
    if name in classes:
        import diffusers

        if not hasattr(diffusers, classes[name]):
            pytest.skip(f"installed diffusers does not include {classes[name]}")
    return name


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("world_size", [2, 4])
def test_sharded_decode_over_nccl_matches_stock(accelerator_ranks, world_size, family):
    accelerator_ranks(_worker, world_size=world_size, timeout=600, args=(_family(family), ("nccl",)))


def _encode_worker(rank, world_size, init_method, halos):
    import torch
    import torch.distributed as dist

    from xfuser.model_executor.layers.vae_sharded import decode as wsd

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=world_size)
    try:
        # an I2V condition: one image frame, then zeros; 9 frames = a 1-frame and two 4-frame encoder calls
        g = torch.Generator(device="cuda").manual_seed(1)
        x = torch.zeros(1, 3, 9, 128, 192, device="cuda", dtype=torch.bfloat16)
        x[:, :, :1] = torch.rand(1, 3, 1, 128, 192, device="cuda", generator=g).mul(2).sub(1).to(x.dtype)
        x[:, :, 5:] = 0.5 * x[:, :, :1]  # frames past the temporal downsamples' first call are not all zero
        with torch.inference_mode():
            ref = _small_vae("wan").float().encode(x.float()).latent_dist.mean
        outs = {}
        for halo in halos:
            vae = _small_vae("wan")
            assert wsd.install(vae, None, halo=halo, encoder=True) == halo
            with torch.inference_mode():
                for _ in range(2):  # a second encode reuses the history buffers
                    out = vae.encode(x).latent_dist.mean.float()
            assert out.shape == ref.shape
            rel = float((out - ref).norm() / ref.norm())
            assert rel < 2e-2, f"{halo}: sharded encode differs from the fp32 encode by {rel:.3e}"
            outs[halo] = out
        if len(outs) == 2:
            a, b = outs.values()
            assert torch.equal(a, b), "the halo transports must give bitwise equal latents"
        with torch.inference_mode():
            # bands of one or two latent rows
            xs = x[..., : 8 * (2 * world_size - 1), :]
            small_ref = _small_vae("wan").float().encode(xs.float()).latent_dist.mean
            small = vae.encode(xs).latent_dist.mean.float()
            rel = float((small - small_ref).norm() / small_ref.norm())
            assert rel < 2e-2, f"two-row bands differ from the fp32 encode by {rel:.3e}"
            # fewer latent rows than ranks: every rank runs diffusers' own encode
            xt = x[..., : 8 * (world_size - 1), :]
            sharded, real = [], wsd._encode_band
            wsd._encode_band = lambda *a: sharded.append(1) or real(*a)
            try:
                own = vae.encode(xt).latent_dist.mean.float()
            finally:
                wsd._encode_band = real
            assert not sharded, "fewer latent rows than ranks must not take the sharded path"
            stock = _small_vae("wan").encode(xt).latent_dist.mean.float()
            assert float((own - stock).norm() / stock.norm()) < 2e-2
            # the decode installed with it still matches the decode installed alone
            z = torch.randn(1, *_LATENTS["wan"], device="cuda", dtype=torch.bfloat16, generator=g)
            alone = _small_vae("wan")
            wsd.install(alone, None, halo=halos[-1])
            assert torch.equal(vae.decode(z).sample, alone.decode(z).sample)
        dist.barrier()
    finally:
        from xfuser.core.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_sharded_encode_over_nccl_matches_stock(accelerator_ranks, world_size):
    accelerator_ranks(_encode_worker, world_size=world_size, timeout=600, args=(("nccl",),))


@pytest.mark.rocm
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("sdma", ["sdma", "sdma_kernel"])
def test_sharded_encode_over_sdma_matches_nccl_bitwise(accelerator_ranks, world_size, sdma):
    accelerator_ranks(_encode_worker, world_size=world_size, timeout=600, args=(("nccl", sdma),))


@pytest.mark.rocm
@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("sdma", ["sdma", "sdma_kernel"])
def test_sharded_decode_over_sdma_matches_nccl_bitwise(accelerator_ranks, world_size, sdma, family):
    accelerator_ranks(_worker, world_size=world_size, timeout=600, args=(_family(family), ("nccl", sdma)))
