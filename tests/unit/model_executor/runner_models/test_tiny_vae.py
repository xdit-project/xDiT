import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("use_parallel_vae", True),
        ("enable_tiling", True),
        ("enable_slicing", True),
        ("vae_tile_size_height", 128),
        ("vae_tile_size_width", 128),
        ("vae_tile_overlap_height", 0),
        ("vae_tile_overlap_width", 0),
    ],
)
def test_tiny_vae_rejects_incompatible_runner_flags_before_load(build_tiny_vae_runner, flag, value):
    with pytest.raises(ValueError, match=rf"--use_tiny_vae.*{flag}"):
        build_tiny_vae_runner(use_tiny_vae=True, **{flag: value})


def test_tiny_vae_variant_requires_opt_in(build_tiny_vae_runner):
    with pytest.raises(ValueError, match="--tiny_vae_variant requires --use_tiny_vae"):
        build_tiny_vae_runner(tiny_vae_variant="")


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("FLUX.1-Kontext-dev", {}),
        ("Wan2.1-I2V", {}),
        ("Wan2.2-I2V", {}),
        ("Wan2.2-Distilled-I2V", {}),
        ("Wan2.2-TI2V", {"task": "i2v"}),
        ("Wan2.1-VACE-14B", {}),
        ("Cosmos3-Super", {}),
        ("Cosmos3-Nano", {}),
        ("Hunyuanvideo-1.5", {"task": "i2v"}),
        ("Hunyuanvideo-1.5-Sparse", {"task": "i2v", "attention_backend": "FLEX_BLOCK_ATTN"}),
        ("Hunyuanvideo-1.5-Distilled", {"task": "i2v"}),
        ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v", {"task": "i2v"}),
        ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled", {"task": "i2v"}),
        ("Qwen-Image-Edit", {}),
        ("Qwen-Image-2.1", {}),
        ("MiniMax-H3-Ref2VA", {"task": "ref2va"}),
        ("SkyReels-V2-I2V-14B", {}),
        ("CausalWan", {"task": "i2v"}),
        ("LingBot-Video-MoE", {}),
        ("LingBot-Video-Dense", {}),
        ("Prism", {}),
        ("Kandinsky-6.0-Pro", {}),
        ("Kandinsky-6.0-Pro-distill", {}),
    ],
)
def test_tiny_vae_accepts_image_conditioned_runner_config(build_tiny_vae_runner, name, kwargs):
    build_tiny_vae_runner(name, use_tiny_vae=True, input_images=["ref.png"], **kwargs)


@pytest.mark.parametrize("name", ["LTX-2.5", "MAGI-2-preview", "MiniMax-H3-Image"])
def test_tiny_vae_is_refused_on_unsupported_runner(build_tiny_vae_runner, name):
    with pytest.raises(ValueError, match="does not support --use_tiny_vae"):
        build_tiny_vae_runner(name, use_tiny_vae=True)


@pytest.mark.parametrize("name", ["MiniMax-H3", "MiniMax-H3-Turbo"])
@pytest.mark.parametrize("task", ["i2va", "l2va", "fl2va"])
def test_h3_tiny_vae_accepts_image_conditioned_tasks(build_tiny_vae_runner, name, task, tmp_path):
    from PIL import Image

    image_path = tmp_path / "ref.png"
    Image.new("RGB", (32, 32)).save(image_path)
    images = [str(image_path)] * (2 if task == "fl2va" else 1)
    runner = build_tiny_vae_runner(name, use_tiny_vae=True, task=task, input_images=images)
    args = runner.preprocess_args({"prompt": "a lake", "task": task, "input_images": images})
    assert args["task"] == task
    assert len(args["input_images"]) == len(images)


def test_unknown_codec_is_refused_without_explicit_variant(build_tiny_vae_runner, monkeypatch):
    from xfuser.model_executor.models.runner_models.flux import xFuserFluxModel

    monkeypatch.setattr(xFuserFluxModel.settings, "tiny_vae", "unknown")
    with pytest.raises(ValueError, match="Unknown Tiny VAE codec 'unknown'"):
        build_tiny_vae_runner("FLUX.1-dev", use_tiny_vae=True)


@pytest.mark.parametrize(
    ("name", "variant", "kwargs"),
    [
        ("flux-3-image-klein", "super", {}),
        ("Hunyuanvideo-1.5", "preview", {"task": "t2v"}),
        ("Qwen-Image-2.1", "super", {}),
        ("MiniMax-H3", "tinier", {"task": "t2va"}),
    ],
)
def test_tiny_vae_variants_are_validated_by_runner(build_tiny_vae_runner, name, variant, kwargs):
    with pytest.raises(ValueError, match=f"Invalid --tiny_vae_variant {variant!r}"):
        build_tiny_vae_runner(name, use_tiny_vae=True, tiny_vae_variant=variant, **kwargs)


def test_tiny_vae_oom_guard_suggests_supported_options(build_tiny_vae_runner):
    runner = build_tiny_vae_runner(use_tiny_vae=True)

    class OutOfMemoryVAE:
        def decode(self, z):
            raise torch.OutOfMemoryError("allocation failed")

    vae = OutOfMemoryVAE()
    runner._vae_manager.enable_options([vae])
    with pytest.raises(torch.OutOfMemoryError, match="Tiny VAE decode ran out of memory") as error:
        vae.decode(torch.empty(0))
    assert "allocation failed" in str(error.value)
    assert "--enable_tiling" not in str(error.value)


@pytest.mark.parametrize("codec", ["taef1", "taesd3"])
def test_native_tiny_vae_clamps_inside_compiled_decoder(
    tiny_vae_module, tiny_vae_checkpoint, build_tiny_vae_runner, monkeypatch, codec
):
    from diffusers.models.autoencoders.vae import DecoderOutput

    def set_output_bias(state):
        bias_key = next(key for key in reversed(state) if key.startswith("decoder.") and key.endswith(".bias"))
        state[bias_key] = torch.tensor([-2.0, 0.75, 2.0])
        state[bias_key.removesuffix(".bias") + ".weight"].zero_()

    tiny_vae_checkpoint(codec, change=set_output_bias)
    vae = tiny_vae_module.build_tiny_vae(codec, dtype=torch.float32)
    z = torch.zeros(1, 16, 1, 1)
    expected = torch.tensor([-1.0, 0.5, 1.0]).reshape(1, 3, 1, 1).expand(1, 3, 8, 8)

    output = vae.decode(z, return_dict=True)
    assert isinstance(output, DecoderOutput)
    torch.testing.assert_close(output.sample, expected, rtol=0, atol=0)
    (sample,) = vae.decode(z, return_dict=False)
    torch.testing.assert_close(sample, expected, rtol=0, atol=0)

    compile_module = torch.compile
    compile_decoder = Mock(
        side_effect=lambda decoder, **kwargs: compile_module(decoder, backend="eager", fullgraph=True, **kwargs)
    )
    monkeypatch.setattr(torch, "compile", compile_decoder)
    decoder = vae.decoder
    build_tiny_vae_runner(use_tiny_vae=True)._vae_manager.compile_decoders([vae])
    assert compile_decoder.call_count == 1
    assert compile_decoder.call_args.args == (decoder,)
    assert vae.decoder is not decoder
    torch.testing.assert_close(vae.decoder(z), expected, rtol=0, atol=0)
    (sample,) = vae.decode(z, return_dict=False)
    torch.testing.assert_close(sample, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "codec,frames,channels,spatial,tokens",
    [
        ("taehv", 1, 16, 8, 1),
        ("taehv1_5", 81, 32, 16, 21),
        ("taew2_1", 5, 16, 8, 2),
        ("taew2_2", 81, 48, 16, 21),
    ],
)
def test_tiny_video_encode_returns_deterministic_latents(
    tiny_vae_module, tiny_vae_checkpoint, codec, frames, channels, spatial, tokens
):
    tiny_vae_checkpoint(codec)
    vae = tiny_vae_module.build_tiny_vae(codec, dtype=torch.float32)
    x = torch.rand(2, 3, frames, spatial, 2 * spatial).mul(2).sub(1)
    out = vae.encode(x)
    assert out.latents.shape == (2, channels, tokens, 1, 2)
    assert out.latent_dist.mode() is out.latent_dist.mean is out.latents
    generator = torch.Generator().manual_seed(42)
    assert out.latent_dist.sample(generator=generator) is out.latents
    (dist,) = vae.encode(x, return_dict=False)
    torch.testing.assert_close(dist.mode(), out.latents, rtol=0, atol=0)

    # Supplying the final repeated frames explicitly must give the same latents.
    padded = torch.cat((x, x[:, :, -1:].expand(-1, -1, 4 * tokens - frames, -1, -1)), dim=2)
    torch.testing.assert_close(vae.encode(padded).latents, out.latents, rtol=0, atol=0)


@pytest.mark.parametrize(
    "codec,variant,channels,spatial,batch,frames,expected",
    [
        ("taehv", "standard", 16, 8, 2, 2, 5),
        ("taehv1_5", "standard", 32, 16, 1, 1, 1),
        ("taehv1_5", "standard", 32, 16, 1, 32, 125),
        ("taehv1_5", "super", 32, 16, 1, 33, 129),
        ("taew2_1", "standard", 16, 8, 2, 2, 5),
        ("taew2_2", "standard", 48, 16, 2, 2, 5),
        ("taew2_2", "super", 48, 16, 2, 2, 5),
    ],
)
def test_video_tiny_vae_temporal_decode_and_channels_last(
    tiny_vae_module, tiny_vae_checkpoint, codec, variant, channels, spatial, batch, frames, expected
):
    from diffusers import ModelMixin
    from diffusers.models.autoencoders.vae import DecoderOutput

    tiny_vae_checkpoint(codec, variant)
    vae = tiny_vae_module.build_tiny_vae(
        codec,
        variant=variant,
        dtype=torch.float32,
    ).to(memory_format=torch.channels_last)
    assert isinstance(vae, ModelMixin)
    assert {tensor.device.type for tensor in (*vae.parameters(), *vae.buffers())} == {"cpu"}
    generator = torch.Generator().manual_seed(29)
    z = torch.randn(batch, channels, frames, 2, 3, generator=generator).contiguous(memory_format=torch.channels_last_3d)

    output = vae.decode(z)
    assert isinstance(output, DecoderOutput)
    assert output.sample.shape == (batch, 3, expected, 2 * spatial, 3 * spatial)
    assert output.sample.amin().item() == -1 and output.sample.amax().item() == 1
    (sample,) = vae.decode(z, return_dict=False)
    torch.testing.assert_close(sample, output.sample, atol=0, rtol=0)

    if batch == 2:
        different = vae.decode(torch.zeros_like(z)).sample
        assert not torch.equal(different, sample)
        torch.testing.assert_close(vae.decode(z).sample, sample, atol=0, rtol=0)


@pytest.mark.parametrize("variant", ["standard", "super"])
def test_video_tiny_vae_trims_the_three_leading_frames(tiny_vae_module, tiny_vae_checkpoint, variant):
    def positive_zero_bias(state):
        for key, tensor in state.items():
            state[key] = torch.zeros_like(tensor) if key.endswith(".bias") else torch.full_like(tensor, 0.05)

    tiny_vae_checkpoint("taehv1_5", variant, change=positive_zero_bias)
    vae = tiny_vae_module.build_tiny_vae("taehv1_5", variant=variant, dtype=torch.float32)
    z = torch.zeros(1, 32, 2, 1, 1)
    z[:, :, 1] = 1.0
    # Raw 4x causal decode yields four frames from z[0]==0 (value -1) followed by four from z[1]==1 (> -1).
    # Trimming the first three frames leaves raw frames [3, 4, 5, 6, 7]: only frame 0 is -1.
    (sample,) = vae.decode(z, return_dict=False)
    assert sample.shape == (1, 3, 5, 16, 16)
    assert torch.all(sample[:, :, 0] == -1)
    assert torch.all(sample[:, :, 1:] > -1)


@pytest.mark.parametrize(("codec", "channels"), [("taehv1_5", 32), ("taew2_2", 48)])
def test_video_tiny_vae_defaults_to_super(tiny_vae_module, tiny_vae_checkpoint, codec, channels):
    tiny_vae_checkpoint(codec, "super")
    vae = tiny_vae_module.build_tiny_vae(codec, dtype=torch.float32)
    out = vae.decode(torch.zeros(1, channels, 1, 2, 3), return_dict=False)[0]
    assert out.shape == (1, 3, 1, 32, 48)


@pytest.mark.parametrize(
    "change",
    [
        lambda state: state.pop("decoder.layers.0.weight"),
        lambda state: state.update({"decoder.layers.0.weight": torch.zeros(1)}),
        lambda state: state.update({"decoder.layers.99.weight": torch.zeros(1)}),
        lambda state: state.update({"decoder.unsafe.weight": torch.zeros(1)}),
        lambda state: state.pop("encoder.layers.0.weight"),
        lambda state: state.update({"encoder.layers.99.weight": torch.zeros(1)}),
    ],
)
def test_taef2_rejects_incomplete_or_incompatible_keys(tiny_vae_module, tiny_vae_checkpoint, change):
    tiny_vae_checkpoint("taef2", change=change)
    with pytest.raises(ValueError, match="Incompatible Tiny VAE checkpoint"):
        tiny_vae_module.build_tiny_vae("taef2")


@pytest.mark.parametrize("codec", ["taef1", "taesd3", "taehv", "taehv1_5", "taew2_1", "taew2_2"])
def test_tiny_vae_rejects_incomplete_weights(tiny_vae_module, tiny_vae_checkpoint, codec):
    def remove_decoder_weight(state):
        key = next(key for key in state if key.startswith("decoder.") and key.endswith(".weight"))
        del state[key]

    tiny_vae_checkpoint(codec, change=remove_decoder_weight)
    with pytest.raises(ValueError, match="Missing key"):
        tiny_vae_module.build_tiny_vae(codec)


@pytest.mark.parametrize("codec", ["taef1", "taesd3", "taef2"])
def test_hf_checkpoint_checks_cached_hash(tiny_vae_module, tmp_path, monkeypatch, codec):
    path = tmp_path / "corrupt.safetensors"
    path.write_bytes(b"corrupt")
    download = Mock(return_value=str(path))
    monkeypatch.setattr(tiny_vae_module, "hf_hub_download", download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tiny_vae_module.build_tiny_vae(codec)
    assert download.call_args.args[0] == f"madebyollin/{codec}"
    assert download.call_args.kwargs["local_files_only"] is True


def test_hf_checkpoint_downloads_and_checks_weights_after_cache_miss(tiny_vae_module, tiny_vae_checkpoint, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    path = tiny_vae_checkpoint("taef1")
    download = Mock(side_effect=[LocalEntryNotFoundError("cache miss"), path])
    monkeypatch.setattr(tiny_vae_module, "hf_hub_download", download)
    vae = tiny_vae_module.build_tiny_vae("taef1", dtype=torch.float32)
    assert vae.decode(torch.zeros(1, 16, 2, 3)).sample.shape == (1, 3, 16, 24)
    assert download.call_args_list[0].kwargs["local_files_only"] is True
    assert not download.call_args_list[1].kwargs.get("local_files_only")
    assert download.call_args_list[0].kwargs["revision"] == download.call_args_list[1].kwargs["revision"]


@pytest.mark.parametrize("variable", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_hf_checkpoint_cache_miss_respects_offline_mode(tiny_vae_module, monkeypatch, variable):
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.setenv(variable, "1")
    download = Mock(side_effect=LocalEntryNotFoundError("cache miss"))
    monkeypatch.setattr(tiny_vae_module, "hf_hub_download", download)
    with pytest.raises(LocalEntryNotFoundError, match="cache miss"):
        tiny_vae_module.build_tiny_vae("taeqi2_1")
    download.assert_called_once()
    assert download.call_args.kwargs["local_files_only"]


@pytest.mark.parametrize(
    "variant,filename", [("standard", "taehv1_5.safetensors"), ("super", "taehv1_5_super.safetensors")]
)
def test_video_weight_cache_verifies_download_and_reuse(
    tiny_vae_module, tiny_vae_checkpoint, monkeypatch, tmp_path, variant, filename
):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    family = "taehv1_5"
    payload = tiny_vae_checkpoint(family, variant, populate_cache=False).read_bytes()
    cache_root = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(cache_root))
    download = Mock(side_effect=[io.BytesIO(b"corrupt"), io.BytesIO(payload)])
    monkeypatch.setattr(tiny_vae_module, "urlopen", download)
    target = cache_root / "tiny_vae" / filename

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tiny_vae_module.build_tiny_vae(family, variant=variant)
    assert not target.exists()
    assert not list(target.parent.glob("*.tmp"))

    tiny_vae_module.build_tiny_vae(family, variant=variant)
    tiny_vae_module.build_tiny_vae(family, variant=variant)
    assert target.read_bytes() == payload
    assert download.call_count == 2
    assert download.call_args.args[0].endswith(f"/9055eee0391548d1787938d040a161cbe396bf98/safetensors/{filename}")

    target.write_bytes(b"corrupt cached weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tiny_vae_module.build_tiny_vae(family, variant=variant)
    assert download.call_count == 2


@pytest.mark.parametrize("variable", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
@pytest.mark.parametrize("value", ["1", " TrUe ", "YES", " on "])
def test_video_weight_cache_miss_respects_offline_mode(tiny_vae_module, monkeypatch, tmp_path, variable, value):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setenv(variable, value)
    target = tmp_path / "tiny_vae" / "taehv.safetensors"

    with pytest.raises(FileNotFoundError, match="offline mode") as error:
        tiny_vae_module.build_tiny_vae("taehv")

    assert str(target) in str(error.value)
    assert not target.parent.exists()
    assert not target.with_suffix(".safetensors.lock").exists()
    tiny_vae_module.urlopen.assert_not_called()


def test_video_weight_cache_reads_populated_checkpoint_without_locking(
    tiny_vae_module, tiny_vae_checkpoint, monkeypatch
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    family = "taehv1_5"
    variant = "super"
    target = tiny_vae_checkpoint(family, variant)
    target.parent.chmod(0o555)

    try:
        tiny_vae_module.build_tiny_vae(family, variant=variant)
        assert not target.with_suffix(target.suffix + ".lock").exists()
    finally:
        target.parent.chmod(0o755)


@pytest.fixture
def prepare_runner_load(monkeypatch):
    from diffusers import ModelMixin

    from xfuser.model_executor.models.runner_models.loading import meta_load

    def load_transformer(model_name, *, subfolder, **kwargs):
        assert subfolder in {"transformer", "transformer_2"}
        return torch.nn.Identity()

    monkeypatch.setattr(ModelMixin, "from_pretrained", load_transformer)

    def prepare(runner):
        world_size = runner.config.pipefusion_parallel_degree
        monkeypatch.setattr(meta_load, "get_world_group", lambda: SimpleNamespace(world_size=world_size))
        runner.loader.preflight(world_size=world_size)
        runner.engine_config = SimpleNamespace(runtime_config=SimpleNamespace())

    return prepare


@pytest.mark.parametrize("enable", [False, True])
def test_flux3_loads_only_the_selected_vae(
    build_tiny_vae_runner, tiny_vae_checkpoint, monkeypatch, prepare_runner_load, enable
):
    from diffusers import ModularPipeline

    if enable:
        tiny_vae_checkpoint("taef2")
    runner = build_tiny_vae_runner(use_tiny_vae=enable, vae_dtype="fp32")
    prepare_runner_load(runner)
    pipe = Mock()
    pipe.blocks.sub_blocks = {
        "text_encoder": SimpleNamespace(inputs=[SimpleNamespace(name="text_encoder_out_layers", default=[1])])
    }
    pipe.text_encoder = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=[])))
    monkeypatch.setattr(ModularPipeline, "from_pretrained", Mock(return_value=pipe))

    assert runner._load_model() is pipe
    loads = [call.kwargs["names"] for call in pipe.load_components.call_args_list]
    assert loads == ([["text_encoder", "tokenizer"]] if enable else [["text_encoder", "tokenizer"], ["vae"]])
    if enable:
        vae = pipe.update_components.call_args.kwargs["vae"]
        assert vae.dtype == torch.float32
        assert vae.decode(torch.zeros(1, 32, 1, 1)).sample.shape == (1, 3, 8, 8)


@pytest.mark.parametrize(
    "name,codec,pipeline_name,pp_degree,task",
    [
        ("FLUX.1-dev", "taef1", "FluxPipeline", 1, None),
        ("FLUX.1-dev", "taef1", "FluxPipeline", 2, None),
        ("FLUX.1-Kontext-dev", "taef1", "FluxKontextPipeline", 1, None),
        ("SD3.5", "taesd3", "StableDiffusion3Pipeline", 1, None),
        ("SD3.5", "taesd3", "StableDiffusion3Pipeline", 2, None),
        ("FLUX.2-dev", "taef2", "Flux2Pipeline", 1, None),
        ("FLUX.2-dev", "taef2", "Flux2Pipeline", 2, None),
        ("FLUX.2-klein-4B", "taef2", "Flux2KleinPipeline", 1, None),
        ("FLUX.2-klein-4B", "taef2", "Flux2KleinPipeline", 2, None),
        ("FLUX.2-klein-9B", "taef2", "Flux2KleinPipeline", 1, None),
        ("FLUX.2-klein-9B", "taef2", "Flux2KleinPipeline", 2, None),
        ("Z-Image", "taef1", "ZImagePipeline", 1, None),
        ("Z-Image-Turbo", "taef1", "ZImagePipeline", 1, None),
        ("Chroma1-HD", "taef1", "ChromaPipeline", 1, None),
        ("Lumina2", "taef1", "Lumina2Pipeline", 1, None),
        ("HunyuanVideo", "taehv", "HunyuanVideoPipeline", 1, None),
        ("Hunyuanvideo-1.5", "taehv1_5", "HunyuanVideo15Pipeline", 1, "t2v"),
        ("Wan2.1-T2V", "taew2_1", "WanPipeline", 1, None),
        ("Wan2.1-T2V-1.3B", "taew2_1", "WanPipeline", 1, None),
        ("Wan2.2-T2V", "taew2_1", "WanPipeline", 1, None),
        ("Wan2.2-TI2V", "taew2_2", "WanPipeline", 1, "t2v"),
        ("Qwen-Image", "taew2_1", "QwenImagePipeline", 1, None),
        ("Qwen-Image-Edit", "taew2_1", "QwenImageEditPipeline", 1, None),
        ("Qwen-Image-Edit", "taew2_1", "QwenImageEditPipeline", 2, None),
        ("Qwen-Image-2512", "taew2_1", "QwenImagePipeline", 2, None),
        ("Qwen-Image-2.1", "taeqi2_1", "QwenImage21Pipeline", 1, None),
        ("Qwen-Image-2.1-Turbo", "taeqi2_1", "QwenImage21Pipeline", 1, None),
        ("Krea-2-Raw", "taew2_1", "Krea2Pipeline", 1, None),
        ("Krea-2-Turbo", "taew2_1", "Krea2Pipeline", 1, None),
        ("SkyReels-V2-T2V-14B", "taew2_1", "SkyReelsV2Pipeline", 1, None),
        ("SkyReels-V2-I2V-14B", "taew2_1", "SkyReelsV2ImageToVideoPipeline", 1, None),
    ],
)
def test_runner_injects_tiny_vae(
    name,
    codec,
    pipeline_name,
    pp_degree,
    task,
    build_tiny_vae_runner,
    tiny_vae_checkpoint,
    monkeypatch,
    prepare_runner_load,
):
    import diffusers
    from xfuser.model_executor.models.runner_models import flux

    pipeline_cls = getattr(diffusers, pipeline_name, None)
    if pipeline_cls is None:
        pytest.skip(f"{pipeline_name} is unavailable in this Diffusers version")
    tiny_vae_checkpoint(codec)
    monkeypatch.setattr(flux.PACKAGES_CHECKER, "_on_rdna4", lambda: False)
    build_args = {"task": task} if task is not None else {}
    runner = build_tiny_vae_runner(name, use_tiny_vae=True, pipefusion_parallel_degree=pp_degree, **build_args)
    prepare_runner_load(runner)

    class PipelineLoadReached(Exception):
        pass

    # Stop at the Diffusers load boundary before pipeline initialization needs process groups.
    load = Mock(side_effect=PipelineLoadReached)
    monkeypatch.setattr(pipeline_cls, "from_pretrained", load)

    with pytest.raises(PipelineLoadReached):
        runner._load_model()
    load.assert_called_once()
    kwargs = load.call_args.kwargs
    expected_dtype = torch.float16 if pp_degree > 1 and (name.startswith("FLUX") or name == "SD3.5") else torch.bfloat16
    assert kwargs["vae"].dtype == kwargs["torch_dtype"] == expected_dtype


@pytest.mark.parametrize(
    "codec,latent_shape,output_shape",
    [
        ("taef1", (1, 16, 2, 3), (1, 3, 16, 24)),
        ("taesd3", (1, 16, 2, 3), (1, 3, 16, 24)),
        ("taef2", (1, 32, 2, 3), (1, 3, 16, 24)),
        ("taeqi2_1", (1, 64, 1, 2, 3), (1, 4, 1, 32, 48)),
        ("taeh3", (1, 24, 2, 2, 3), (1, 3, 5, 32, 48)),
        ("taehv", (1, 16, 2, 2, 3), (1, 3, 5, 16, 24)),
        ("taehv1_5", (1, 32, 2, 2, 3), (1, 3, 5, 32, 48)),
        ("taew2_1", (1, 16, 2, 2, 3), (1, 3, 5, 16, 24)),
        ("taew2_2", (1, 48, 2, 2, 3), (1, 3, 5, 32, 48)),
    ],
)
def test_tiny_vae_compile_executes_the_channels_last_decode(
    tiny_vae_module, tiny_vae_checkpoint, build_tiny_vae_runner, monkeypatch, codec, latent_shape, output_shape
):
    tiny_vae_checkpoint(codec)
    vae = tiny_vae_module.build_tiny_vae(codec, dtype=torch.float32)
    manager = build_tiny_vae_runner(use_tiny_vae=True)._vae_manager
    z = torch.zeros(latent_shape)
    assert all(t.device.type == "cpu" and not t.requires_grad for t in vae.parameters())
    assert not vae.training
    expected = vae.decode(z).sample
    compiled_outputs = []
    memory_format = torch.channels_last_3d if z.ndim == 5 else torch.channels_last

    class CompiledDecoder(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original

        def forward(self, latents):
            assert latents.is_contiguous(memory_format=memory_format)
            output = self.original(latents)
            compiled_outputs.append(output)
            return output

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: CompiledDecoder(module))
    manager.convert_to_channels_last([vae])
    manager.compile_decoders([vae])
    actual = vae.decode(z).sample
    assert actual.shape == output_shape
    assert len(compiled_outputs) == 1 and compiled_outputs[0] is actual
    torch.testing.assert_close(actual, expected)
