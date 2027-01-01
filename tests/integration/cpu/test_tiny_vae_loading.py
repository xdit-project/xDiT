import inspect
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image


@pytest.mark.parametrize(
    "pipeline_name,codec",
    [("FluxPipeline", "taef1"), ("FluxKontextPipeline", "taef1"), ("StableDiffusion3Pipeline", "taesd3")],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_local_pipeline_adopts_tiny_vae_without_full_vae_weights(
    tmp_path, tiny_vae_module, tiny_vae_checkpoint, pipeline_name, codec, dtype
):
    import diffusers
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipeline_cls = getattr(diffusers, pipeline_name)
    tiny_vae_checkpoint(codec)
    vae = tiny_vae_module.build_tiny_vae(codec, dtype=dtype)

    model_dir = tmp_path / "pipeline"
    FlowMatchEulerDiscreteScheduler().save_pretrained(model_dir / "scheduler")
    omitted = {
        name: None
        for name, parameter in inspect.signature(pipeline_cls).parameters.items()
        if parameter.default is inspect.Parameter.empty and name not in {"vae", "scheduler"}
    }
    model_index = dict.fromkeys(omitted, [None, None])
    model_index.update(
        _class_name=pipeline_name,
        scheduler=["diffusers", "FlowMatchEulerDiscreteScheduler"],
        vae=["diffusers", "AutoencoderKL"],
    )
    (model_dir / "model_index.json").write_text(json.dumps(model_index))

    pipe = pipeline_cls.from_pretrained(model_dir, local_files_only=True, torch_dtype=dtype, vae=vae, **omitted)

    assert isinstance(pipe.scheduler, FlowMatchEulerDiscreteScheduler)
    assert pipe.vae is vae
    sample = pipe.vae.decode(torch.zeros(1, 16, 1, 1, dtype=dtype)).sample
    assert sample.device.type == "cpu"
    assert sample.shape == (1, 3, 8, 8)
    assert sample.dtype == dtype

    pixels = torch.linspace(-1, 1, 3 * 16 * 24, dtype=dtype).reshape(1, 3, 16, 24)
    latents = pipe.vae.encode(pixels).latents
    assert latents.shape == (1, 16, 2, 3)
    assert latents.dtype == dtype
    if pipeline_name == "FluxKontextPipeline":
        actual = pipe._encode_vae_image(pixels, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(actual, latents, rtol=0, atol=0)


@pytest.mark.parametrize("with_image", [False, True])
def test_cosmos3_prepares_latents_with_tiny_vae(with_image):
    pytest.importorskip("diffusers.pipelines.cosmos.pipeline_cosmos3_omni")

    from xfuser.model_executor.models.runner_models.loading.tiny_vae import _WanTinyVAE
    from xfuser.model_executor.pipelines.pipeline_cosmos3_omni import get_cosmos3_pipeline_class

    class Tokenizer:
        eos_token_id = 2

        def convert_tokens_to_ids(self, token):
            return 1

    vae = _WanTinyVAE(48, 2, 16, "super").eval()
    pipe = get_cosmos3_pipeline_class()(
        transformer=None,
        text_tokenizer=Tokenizer(),
        vae=vae,
        scheduler=None,
        enable_safety_checker=False,
    )
    image = Image.new("RGB", (32, 16), color="white") if with_image else None
    rng = torch.Generator().manual_seed(17)
    latents, *_ = pipe.prepare_latents(
        image=image, num_frames=5, width=32, height=16, device=torch.device("cpu"), dtype=torch.float32, generator=rng
    )
    assert latents.shape == (1, 48, 2, 1, 2)
    if with_image:
        encoded = vae.encode(torch.ones(1, 3, 5, 16, 32)).latents
        torch.testing.assert_close(latents[:, :, :1], encoded[:, :, :1], rtol=0, atol=0)
    else:
        noise = torch.randn(latents.shape, generator=rng.manual_seed(17))
        torch.testing.assert_close(latents, noise, rtol=0, atol=0)


def test_kandinsky6_encodes_first_frame_with_tiny_vae():
    pytest.importorskip("diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va")

    from xfuser.model_executor.models.runner_models.loading.tiny_vae import _HunyuanTinyVAE
    from xfuser.model_executor.pipelines.pipeline_kandinsky6 import xFuserKandinsky6TI2VAPipeline

    vae = _HunyuanTinyVAE(16, 1, 8, "standard").eval()
    pipe = xFuserKandinsky6TI2VAPipeline(
        transformer=None,
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        scheduler=None,
    )
    image = Image.new("RGB", (32, 16), color="white")
    latents = pipe.encode_image(image, 16, 32, torch.device("cpu"), torch.float32, num_videos_per_prompt=2)
    assert (pipe.vae_scale_factor_spatial, pipe.vae_scale_factor_temporal) == (8, 4)
    assert latents.shape == (2, 2, 4, 16)
    torch.testing.assert_close(latents[0], latents[1], rtol=0, atol=0)


def test_flux_tiny_vae_runs_offline_in_the_modular_pipeline(tiny_vae_module, tiny_vae_checkpoint):
    from diffusers import ModelMixin
    from diffusers.models.autoencoders.vae import DecoderOutput

    flux = pytest.importorskip("diffusers.modular_pipelines.flux3.modular_pipeline")
    tiny_vae_checkpoint("taef2")
    vae = tiny_vae_module.build_tiny_vae("taef2", dtype=torch.bfloat16)
    assert isinstance(vae, ModelMixin)
    assert {tensor.device.type for tensor in (*vae.parameters(), *vae.buffers())} == {"cpu"}
    z = torch.linspace(-1, 1, 32 * 2 * 3).reshape(1, 32, 2, 3)
    assert vae.dtype == torch.bfloat16
    vae = vae.to(dtype=torch.float32, memory_format=torch.channels_last)
    assert vae.dtype == vae.bn.running_mean.dtype == vae.bn.running_var.dtype == torch.float32
    packed = torch.linspace(-1, 1, 128).reshape(1, 128, 1, 1)
    torch.testing.assert_close(vae.bn(packed), packed, rtol=0, atol=0)
    pipe = flux.Flux3ModularPipeline()
    pipe.update_components(vae=vae)
    assert pipe.vae is vae
    assert pipe.vae_scale_factor == 8
    assert vae.encode(torch.zeros(1, 3, 16, 24)).latent_dist.mode().shape == z.shape

    output = pipe.vae.decode(z)
    assert isinstance(output, DecoderOutput)
    assert output.sample.shape == (1, 3, 16, 24)
    (sample,) = pipe.vae.decode(z, return_dict=False)
    torch.testing.assert_close(output.sample, sample)
    assert sample.amin().item() == -1 and sample.amax().item() == 1
    assert torch.all(sample[:, 0] == -1) and torch.all(sample[:, 2] == 1)


@pytest.mark.parametrize("offload", [None, "sequential", "model", "group"])
def test_flux_tiny_vae_encodes_after_decoder_compile(
    tiny_vae_module, tiny_vae_checkpoint, build_tiny_vae_runner, monkeypatch, offload
):
    from accelerate import cpu_offload, cpu_offload_with_hook
    from diffusers.hooks import apply_group_offloading

    from xfuser.envs import _TORCH_GROUPNORM
    from xfuser.model_executor.models.runner_models import vae_manager

    class CPUGroupNorm(_TORCH_GROUPNORM):
        pass

    tiny_vae_checkpoint("taef2")
    vae = tiny_vae_module.build_tiny_vae("taef2", dtype=torch.float32)
    manager = build_tiny_vae_runner(use_tiny_vae=True)._vae_manager
    manager.convert_to_channels_last([vae])
    x = torch.rand(2, 3, 16, 32).mul(2).sub(1).contiguous(memory_format=torch.channels_last)
    expected = vae.encode(x).latents
    norms = {name: module for name, module in vae.encoder.named_modules() if type(module) is _TORCH_GROUPNORM}
    assert norms

    cpu = torch.device("cpu")
    if offload == "sequential":
        cpu_offload(vae, execution_device=cpu)
    elif offload == "model":
        cpu_offload_with_hook(vae, execution_device=cpu)
    elif offload == "group":
        apply_group_offloading(vae, onload_device=cpu, offload_type="leaf_level")

    monkeypatch.setattr(vae_manager, "aiter_group_norm", lambda: CPUGroupNorm)
    compile_module = torch.compile
    monkeypatch.setattr(torch, "compile", lambda decoder, **kwargs: compile_module(decoder, backend="eager", **kwargs))
    decoder = vae.decoder
    manager.compile_decoders([vae])

    assert vae.decoder is not decoder
    actual = vae.encode(x).latents
    assert actual.device == cpu
    torch.testing.assert_close(actual, expected)
    for name, norm in norms.items():
        current = vae.encoder.get_submodule(name)
        if offload in ("sequential", "group"):
            assert current is norm
        else:
            assert isinstance(current, CPUGroupNorm)


@pytest.mark.parametrize("variant", [None, "tinier"])
def test_qwen21_pipeline_decodes_rgba_with_compiled_tiny_vae(tiny_vae_module, tiny_vae_checkpoint, variant):
    qwen = pytest.importorskip("diffusers.pipelines.qwenimage21.pipeline_qwenimage21")
    tiny_vae_checkpoint("taeqi2_1", variant)
    vae = tiny_vae_module.build_tiny_vae("taeqi2_1", variant=variant, dtype=torch.float32)

    class Processor:
        tokenizer = SimpleNamespace(encode=lambda text: [1])

        def apply_chat_template(self, *args, **kwargs):
            return [[0]]

    pipe = qwen.QwenImage21Pipeline(scheduler=None, vae=vae, text_encoder=None, processor=Processor(), transformer=None)
    z = torch.zeros(1, pipe.latent_channels, 1, 2, 3)
    rgb = torch.rand(1, 3, 1, 32, 48).mul(2).sub(1)
    rgba = torch.cat((rgb, torch.ones_like(rgb[:, :1])), dim=1)
    rgb_latents = pipe._encode_vae_image(rgb, generator=None)
    assert rgb_latents.shape == z.shape
    torch.testing.assert_close(rgb_latents, pipe._encode_vae_image(rgba, generator=None), rtol=0, atol=0)
    expected = torch.tensor([-1.0, 0.5, 1.0, -0.5]).view(1, 4, 1, 1, 1).expand(1, 4, 1, 32, 48)
    torch.testing.assert_close(pipe.vae.decode(z).sample, expected, rtol=0, atol=0)

    pipe.vae.decoder.compile(backend="eager", fullgraph=True)
    (sample,) = pipe.vae.decode(z, return_dict=False)
    torch.testing.assert_close(sample, expected, rtol=0, atol=0)
    assert pipe.image_processor.postprocess(sample[:, :, 0], output_type="pil")[0].mode == "RGBA"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_h3_tiny_vae_decodes_chunked_rgb_through_diffusers(tiny_vae_module, tiny_vae_checkpoint, dtype):
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    h3 = pytest.importorskip("diffusers.modular_pipelines.minimax_h3.modular_pipeline")
    decoders = pytest.importorskip("diffusers.modular_pipelines.minimax_h3.decoders")
    tiny_vae_checkpoint("taeh3")
    vae = tiny_vae_module.build_tiny_vae("taeh3", dtype=dtype)
    step = decoders.MiniMaxH3VideoDecodeStep()
    pipe = h3.MiniMaxH3ModularPipeline(blocks=step)
    pipe.update_components(vae=vae)
    state = PipelineState(values={"latents": torch.zeros(1, 24, 37, 1, 1), "output_type": "pt"})
    _, state = step(pipe, state)

    expected = torch.tensor([0.0, 0.75, 1.0]).view(1, 1, 3, 1, 1).expand(1, 124, 3, 16, 16)
    torch.testing.assert_close(state.get("videos"), expected, rtol=0, atol=6e-8)


@pytest.mark.parametrize(("frames", "tokens"), [(1, 1), (22, 7), (124, 37)])
def test_h3_tiny_vae_encodes_diffusers_conditioning(tiny_vae_module, tiny_vae_checkpoint, frames, tokens):
    encoders = pytest.importorskip("diffusers.modular_pipelines.minimax_h3.encoders")
    tiny_vae_checkpoint("taeh3")
    vae = tiny_vae_module.build_tiny_vae("taeh3", dtype=torch.bfloat16)
    pixels = torch.randint(0, 256, (1, 3, frames, 16, 32), dtype=torch.uint8)
    latents = encoders.encode_vae_condition(vae, pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    expected = vae.encoder((pixels.float() / 255).bfloat16()).float()
    assert latents.shape == (1, 24, tokens, 1, 2)
    torch.testing.assert_close(latents, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "codec,pipeline_name,spatial_factor_field,spatial_factor",
    [
        ("taef1", "FluxPipeline", "vae_scale_factor", 8),
        ("taef1", "ZImagePipeline", "vae_scale_factor", 8),
        ("taef1", "ChromaPipeline", "vae_scale_factor", 8),
        ("taef1", "Lumina2Pipeline", "vae_scale_factor", 8),
        ("taesd3", "StableDiffusion3Pipeline", "vae_scale_factor", 8),
        ("taef2", "Flux2Pipeline", "vae_scale_factor", 8),
        ("taef2", "Flux2KleinPipeline", "vae_scale_factor", 8),
        ("taehv", "HunyuanVideoPipeline", "vae_scale_factor_spatial", 8),
        ("taehv1_5", "HunyuanVideo15Pipeline", "vae_scale_factor_spatial", 16),
        ("taew2_1", "WanPipeline", "vae_scale_factor_spatial", 8),
        ("taew2_2", "WanPipeline", "vae_scale_factor_spatial", 16),
        ("taew2_1", "QwenImagePipeline", "vae_scale_factor", 8),
        ("taew2_1", "Krea2Pipeline", "vae_scale_factor", 8),
        ("taew2_1", "SkyReelsV2Pipeline", "vae_scale_factor_spatial", 8),
    ],
)
def test_pipeline_accepts_tiny_vae(
    tiny_vae_module, tiny_vae_checkpoint, codec, pipeline_name, spatial_factor_field, spatial_factor
):
    import diffusers

    pipeline_type = getattr(diffusers, pipeline_name, None)
    if pipeline_type is None:
        pytest.skip(f"{pipeline_name} is unavailable in this Diffusers version")
    tiny_vae_checkpoint(codec)
    vae = tiny_vae_module.build_tiny_vae(codec)
    required = {
        name: None
        for name, param in inspect.signature(pipeline_type).parameters.items()
        if param.default is inspect.Parameter.empty
    }
    pipe = pipeline_type(**(required | {"vae": vae}))
    assert pipe.vae is vae
    assert getattr(pipe, spatial_factor_field) == spatial_factor


@pytest.mark.parametrize("name", ["MiniMax-H3", "VDN-H3", "MiniMax-H3-Ref2VA"])
def test_h3_runner_injects_video_tiny_vae_and_loads_audio_vae(
    build_tiny_vae_runner, tiny_vae_checkpoint, monkeypatch, tmp_path, name
):
    from diffusers import FlowMatchEulerDiscreteScheduler, ModularPipeline
    from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks
    from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec

    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )
    from xfuser.model_executor.models.transformers.vdn_minimax_h3 import transformer as vdn_transformer
    from xfuser.model_executor.models.transformers.vdn_minimax_h3 import window_softmax

    encoders = pytest.importorskip("diffusers.modular_pipelines.minimax_h3.encoders")
    monkeypatch.setattr(encoders, "get_qwen3vl_prompt_embeds", encoders.get_qwen3vl_prompt_embeds)
    monkeypatch.setattr(
        encoders, "_xfuser_broadcast_patched", getattr(encoders, "_xfuser_broadcast_patched", False), raising=False
    )
    monkeypatch.setattr(window_softmax, "_WINDOW_BACKEND", window_softmax._WINDOW_BACKEND)

    class Blocks(ModularPipelineBlocks):
        @property
        def expected_components(self):
            transformer_name = "transformer_ref" if name == "MiniMax-H3-Ref2VA" else "transformer"
            return [
                ComponentSpec(name=name, pretrained_model_name_or_path="local-test")
                for name in (transformer_name, "vae", "audio_vae", "text_encoder", "scheduler", "audio_scheduler")
            ]

    tiny_vae_checkpoint("taeh3")
    pipe = ModularPipeline(blocks=Blocks())
    components = {
        "audio_vae": torch.nn.Identity(),
        "text_encoder": torch.nn.Identity(),
        "scheduler": FlowMatchEulerDiscreteScheduler(),
        "audio_scheduler": FlowMatchEulerDiscreteScheduler(),
    }
    monkeypatch.setattr(ComponentSpec, "load", lambda spec, **kwargs: components[spec.name])
    monkeypatch.setattr(ModularPipeline, "from_pretrained", Mock(return_value=pipe))
    transformer = torch.nn.Identity()
    transformer.fuse_qkv_projections = Mock()
    if name == "VDN-H3":
        (tmp_path / "transformer").mkdir()
        transformer_cls = vdn_transformer.xFuserMiniMaxH3VDNTransformer3DWrapper
    else:
        transformer_cls = xFuserMiniMaxH3Transformer3DWrapper
    monkeypatch.setattr(transformer_cls, "from_pretrained", Mock(return_value=transformer))
    runner = build_tiny_vae_runner(name, use_tiny_vae=True, vdn_transformer_dir=str(tmp_path))

    assert runner._load_model() is pipe
    assert pipe.audio_vae is components["audio_vae"]
    assert pipe.vae.dtype == torch.bfloat16
    assert pipe.vae.decode(torch.zeros(1, 24, 2, 1, 1)).sample.shape == (1, 3, 5, 16, 16)


@pytest.mark.parametrize("enable", [False, True])
def test_moss_runner_only_loads_full_vae_when_tiny_vae_is_disabled(
    build_tiny_vae_runner, tiny_vae_checkpoint, monkeypatch, enable
):
    from xfuser.model_executor.pipelines import pipeline_moss_image as moss

    tiny_vae_checkpoint("taef2")
    transformer = torch.nn.Identity()
    transformer.config = SimpleNamespace(num_heads=1)
    transformer.fuse_qkv_projections = Mock()
    transformer.register_to_config = Mock()
    monkeypatch.setattr(moss.MOSSImageTransformer, "from_pretrained", Mock(return_value=transformer))
    monkeypatch.setattr(moss, "_load_tokenizer", Mock(return_value=None))
    monkeypatch.setattr(moss, "_load_text_encoder", Mock(return_value=torch.nn.Identity()))
    default_vae = torch.nn.Identity()
    load_vae = Mock(return_value=default_vae)
    monkeypatch.setattr(moss, "_load_vae", load_vae)

    pipe = build_tiny_vae_runner("MOSS-Image-Base", use_tiny_vae=enable)._load_model()
    if enable:
        load_vae.assert_not_called()
        assert pipe.vae.decode(torch.zeros(1, 32, 1, 1, dtype=torch.bfloat16)).sample.shape == (1, 3, 8, 8)
    else:
        load_vae.assert_called_once()
        assert pipe.vae is default_vae
