import importlib.util
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


@pytest.fixture
def build_ideogram46(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models import ideogram4_6  # noqa: F401  registers
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    runner = object.__new__(xFuserModelRunner)

    def _build(name="Ideogram-4.6", **config):
        return runner._select_model(name, xFuserArgs(model=name, **config))

    return _build


def _args(**overrides):
    args = {
        "prompt": ["a lighthouse"],
        "dataset_path": None,
        "height": None,
        "width": None,
        "num_inference_steps": 12,
        "guidance_scale": 1.0,
        "seed": 3,
        "input_images": [],
    }
    return {**args, **overrides}


@pytest.mark.parametrize(
    ("name", "checkpoint"),
    [
        ("Ideogram-4.6", "ideogram-ai/Ideogram-4.6-dev"),
        ("ideogram-ai/Ideogram-4.6-dev", "ideogram-ai/Ideogram-4.6-dev"),
        ("ideogram-ai/Ideogram-4.6-dev-fp8", "ideogram-ai/Ideogram-4.6-dev-fp8"),
    ],
)
def test_name_selects_its_checkpoint(build_ideogram46, name, checkpoint):
    model = build_ideogram46(name)

    assert model.loader.checkpoint_request().model_name_or_path == checkpoint


def test_batching_more_than_one_prompt_per_call_is_refused(build_ideogram46):
    with pytest.raises(ValueError, match="--batch_size must be 1"):
        build_ideogram46(batch_size=2)


def test_cfg_parallel_is_refused(build_ideogram46):
    with pytest.raises(ValueError, match="does not support use_cfg_parallel"):
        build_ideogram46(use_cfg_parallel=True)


@pytest.mark.parametrize(("ulysses_degree", "ring_degree"), [(2, 1), (3, 1), (4, 1), (6, 1), (8, 1), (2, 4), (1, 8)])
def test_ulysses_degrees_validate_whether_or_not_they_divide_the_heads(build_ideogram46, ulysses_degree, ring_degree):
    build_ideogram46(ulysses_degree=ulysses_degree, ring_degree=ring_degree)


@pytest.mark.parametrize(
    ("height", "width", "match"),
    [
        (1024, None, "both --height and --width"),
        (1000, 1024, "divisible by 16"),
        (240, 1024, "does not support 240x1024"),
        (4096, 4112, "does not support 4096x4112"),
        (256, 1664, "does not support 256x1664"),
    ],
)
def test_unsupported_sizes_are_refused_before_loading(build_ideogram46, height, width, match):
    model = build_ideogram46()

    with pytest.raises(ValueError, match=match):
        model._validate_args(_args(height=height, width=width))


@pytest.mark.parametrize(("height", "width"), [(None, None), (2048, 2048), (256, 1536), (4096, 4096), (1024, 6144)])
def test_supported_sizes_validate(build_ideogram46, height, width):
    build_ideogram46()._validate_args(_args(height=height, width=width))


def test_text_to_image_defaults_to_the_pipelines_size_and_an_edit_to_its_reference(build_ideogram46, tmp_path):
    model = build_ideogram46()
    reference = tmp_path / "reference.png"
    Image.new("RGB", (320, 256)).save(reference)

    text_to_image = model._preprocess_args_images(_args())
    edit = model._preprocess_args_images(_args(input_images=[str(reference)]))

    assert (text_to_image["height"], text_to_image["width"]) == (2048, 2048)
    assert (edit["height"], edit["width"]) == (None, None)
    assert edit["input_images"][0].size == (320, 256)


class _FakeTextEncoder:
    def __init__(self):
        self.adapters_enabled = False

    def enable_adapters(self):
        self.adapters_enabled = True

    def disable_adapters(self):
        self.adapters_enabled = False


class _FakePipe:
    """Records each image-pipeline call; the text encoder is the one the upsampler shares."""

    _execution_device = torch.device("cpu")

    def __init__(self):
        self.text_encoder = _FakeTextEncoder()
        self.releases = 0
        self.transformer = SimpleNamespace(release_step_constants=self._release)
        self.calls = []

    def _release(self):
        self.releases += 1

    def __call__(self, **kwargs):
        self.calls.append(
            {
                **kwargs,
                "generator_state": kwargs["generator"].get_state(),
                "adapters": self.text_encoder.adapters_enabled,
                "releases_before": self.releases,
            }
        )
        return SimpleNamespace(images=[Image.new("RGB", (64, 48))])


class _FakeUpsampler:
    """Draws its sampling seed from the generator it gets, as the magic-prompt blocks do."""

    def __init__(self, text_encoder):
        self.text_encoder = text_encoder
        self.calls = []

    def __call__(self, prompt, generator, output, **kwargs):
        assert self.text_encoder.adapters_enabled
        torch.randint(0, 2**62, (1,), generator=generator)
        self.calls.append({"prompt": prompt, **kwargs})
        return ['{"caption": "upsampled ' + prompt + '"}']


@pytest.fixture
def model_with_fakes(build_ideogram46):
    model = build_ideogram46()
    model.pipe = _FakePipe()
    model._prompt_upsampler = _FakeUpsampler(model.pipe.text_encoder)
    model._upsamples_prompts = True
    return model


def test_plain_prompts_are_upsampled_and_json_captions_are_not(model_with_fakes):
    caption = '{"caption": "a lighthouse"}'

    model_with_fakes._run_pipe(_args(prompt=["a lighthouse", caption], height=1024, width=1024))

    pipe_calls = model_with_fakes.pipe.calls
    assert [call["prompt"] for call in pipe_calls] == ['{"caption": "upsampled a lighthouse"}', caption]
    assert model_with_fakes._prompt_upsampler.calls == [{"prompt": "a lighthouse", "height": 1024, "width": 1024}]
    # The image pipeline refuses to encode prompts with the magic-prompt LoRA switched on.
    assert not any(call["adapters"] for call in pipe_calls)


def test_upsampling_leaves_the_image_noise_unchanged(model_with_fakes):
    model_with_fakes._run_pipe(_args(height=1024, width=1024))

    fresh = torch.Generator().manual_seed(_args()["seed"]).get_state()
    assert torch.equal(model_with_fakes.pipe.calls[0]["generator_state"], fresh)


def test_an_edit_passes_its_references_to_the_upsampler_and_the_pipeline(model_with_fakes):
    reference = Image.new("RGB", (320, 256))

    model_with_fakes._run_pipe(_args(input_images=[reference]))

    assert model_with_fakes._prompt_upsampler.calls == [{"prompt": "a lighthouse", "reference_images": [reference]}]
    call = model_with_fakes.pipe.calls[0]
    assert call["reference_images"] == [[reference]]
    assert (call["height"], call["width"]) == (None, None)


def test_each_prompt_frees_its_conditioning_before_the_next(model_with_fakes):
    model_with_fakes._run_pipe(_args(prompt=['{"a": 1}', '{"b": 2}'], height=1024, width=1024))

    assert [call["releases_before"] for call in model_with_fakes.pipe.calls] == [0, 1]
    assert model_with_fakes.pipe.releases == 2


class _FailingUpsampler(_FakeUpsampler):
    def __call__(self, prompt, generator, output, **kwargs):
        raise ValueError("no caption")


def test_an_upsampling_failure_is_raised_with_the_lora_off(model_with_fakes):
    model_with_fakes._prompt_upsampler = _FailingUpsampler(model_with_fakes.pipe.text_encoder)

    with pytest.raises(ValueError, match="no caption"):
        model_with_fakes._run_pipe(_args(height=1024, width=1024))

    assert not model_with_fakes.pipe.text_encoder.adapters_enabled
    assert model_with_fakes.pipe.calls == []


@pytest.mark.parametrize("rank", [0, 1])
def test_an_upsampling_failure_reaches_every_rank_of_the_replica(model_with_fakes, monkeypatch, rank):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    sent = {}

    def broadcast(value, coordinator):
        # The first rank's (caption, reason) is what every rank receives.
        if coordinator.rank_in_group == 0:
            sent["value"] = value
            return value
        return (None, "ValueError: no caption")

    monkeypatch.setattr(
        ideogram4_6, "get_model_replica_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=2)
    )
    monkeypatch.setattr(ideogram4_6, "_broadcast_object_in_group", broadcast)
    model_with_fakes._prompt_upsampler = _FailingUpsampler(model_with_fakes.pipe.text_encoder)

    expected = ValueError if rank == 0 else RuntimeError
    with pytest.raises(expected, match="no caption"):
        model_with_fakes._run_pipe(_args(height=1024, width=1024))
    if rank == 0:
        assert sent["value"] == (None, "ValueError: no caption")


def test_a_failed_upsampler_load_takes_the_lora_off_the_text_encoder(build_ideogram46, monkeypatch):
    pytest.importorskip("peft")
    import diffusers
    import peft.tuners.tuners_utils

    class _Encoder:
        def __init__(self):
            self.peft_config = {}

        def load_adapter(self, model_id, adapter_name, adapter_kwargs, hotswap=False):
            self.peft_config[adapter_name] = adapter_kwargs

        def delete_adapter(self, adapter_name):
            del self.peft_config[adapter_name]

    class _Upsampler:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def update_components(self, **kwargs):
            pass

        def load_components(self, **kwargs):
            pass

    def failing_cast(*args, **kwargs):
        raise RuntimeError("cast failed")

    monkeypatch.setattr(diffusers, "ModularPipeline", _Upsampler)
    monkeypatch.setattr(peft.tuners.tuners_utils, "cast_adapter_dtype", failing_cast)
    pipe = SimpleNamespace(text_encoder=_Encoder())

    with pytest.raises(RuntimeError, match="could not load the magic-prompt upsampler"):
        build_ideogram46()._load_prompt_upsampler(pipe, "ideogram-ai/Ideogram-4.6-dev")
    assert pipe.text_encoder.peft_config == {}


def test_prompt_upsampling_is_refused_by_a_model_without_an_upsampler(build_ideogram46):
    with pytest.raises(ValueError, match="does not support prompt_upsampling"):
        build_ideogram46("FLUX.3-image-klein", prompt_upsampling=True)


def test_without_prompt_upsampling_the_upsampler_never_loads(build_ideogram46, monkeypatch):
    model = build_ideogram46()
    monkeypatch.setattr(model, "_load_prompt_upsampler", lambda pipe, model_id: pytest.fail("loaded"))

    model._setup_prompt_upsampler()

    assert model._prompt_upsampler is None
    assert not model._upsamples_prompts


@pytest.mark.parametrize("rank", [0, 1])
def test_only_the_first_rank_of_a_replica_loads_the_upsampler(build_ideogram46, monkeypatch, rank):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    model = build_ideogram46(prompt_upsampling=True)
    model.pipe = _FakePipe()
    loads = []
    monkeypatch.setattr(model, "_load_prompt_upsampler", lambda pipe, model_id: loads.append(model_id) or "upsampler")
    monkeypatch.setattr(
        ideogram4_6, "get_model_replica_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=4)
    )
    # Every rank receives the first rank's result.
    monkeypatch.setattr(ideogram4_6, "_broadcast_object_in_group", lambda value, replica: (True, None))

    model._setup_prompt_upsampler()

    assert loads == (["ideogram-ai/Ideogram-4.6-dev"] if rank == 0 else [])
    assert model._prompt_upsampler == ("upsampler" if rank == 0 else None)
    assert model._upsamples_prompts


@pytest.mark.parametrize("rank", [0, 1])
def test_a_failed_upsampler_load_stops_every_rank(build_ideogram46, monkeypatch, rank):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    model = build_ideogram46(prompt_upsampling=True)
    model.pipe = _FakePipe()

    def failing_load(pipe, model_id):
        raise RuntimeError("--prompt_upsampling could not load the magic-prompt upsampler: no peft")

    monkeypatch.setattr(model, "_load_prompt_upsampler", failing_load)
    monkeypatch.setattr(
        ideogram4_6, "get_model_replica_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=2)
    )
    monkeypatch.setattr(
        ideogram4_6,
        "_broadcast_object_in_group",
        lambda value, replica: (None, "RuntimeError: could not load the magic-prompt upsampler"),
    )

    with pytest.raises(RuntimeError, match="could not load the magic-prompt upsampler"):
        model._setup_prompt_upsampler()


def test_a_rank_without_the_upsampler_uses_the_first_ranks_caption(model_with_fakes, monkeypatch):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    model_with_fakes._prompt_upsampler = None
    monkeypatch.setattr(ideogram4_6, "get_model_replica_group", lambda: SimpleNamespace(rank_in_group=1, world_size=2))
    monkeypatch.setattr(
        ideogram4_6, "_broadcast_object_in_group", lambda value, replica: ('{"caption": "leader"}', None)
    )

    model_with_fakes._run_pipe(_args(height=1024, width=1024))

    assert model_with_fakes.pipe.calls[0]["prompt"] == '{"caption": "leader"}'


def test_without_the_upsampler_prompts_are_encoded_as_given(model_with_fakes):
    model_with_fakes._prompt_upsampler = None
    model_with_fakes._upsamples_prompts = False

    model_with_fakes._run_pipe(_args(height=1024, width=1024))

    assert model_with_fakes.pipe.calls[0]["prompt"] == "a lighthouse"


needs_ideogram46 = pytest.mark.skipif(
    importlib.util.find_spec("diffusers.models.transformers.transformer_ideogram4_6") is None,
    reason="installed diffusers does not include Ideogram 4.6",
)


def _tiny_wrapper():
    from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
        get_ideogram46_transformer_wrapper_class,
    )

    return get_ideogram46_transformer_wrapper_class()(
        in_channels=8,
        ref_in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        intermediate_size=32,
        adaln_dim=16,
        llm_features_dim=24,
        mrope_section=(2, 2, 2),
    )


@needs_ideogram46
def test_the_wrapper_keeps_the_checkpoint_config_and_shares_one_processor():
    wrapper = _tiny_wrapper()

    rebuilt = type(wrapper).from_config(wrapper.config)

    assert rebuilt.config == wrapper.config
    assert rebuilt.config.ref_in_channels == 16
    assert {id(layer.attention.processor) for layer in rebuilt.layers} == {id(rebuilt._processor)}


def _packed_inputs(text_lengths, reference_grids, grid=(2, 3)):
    from diffusers import Ideogram46Pipeline

    reference_lengths = [sum(h * w for h, w in grids) for grids in reference_grids]
    cond_len = max(text + ref for text, ref in zip(text_lengths, reference_lengths))
    position_ids, segment_ids, indicator = Ideogram46Pipeline._prepare_ids(
        text_lengths, reference_grids, grid[0], grid[1], cond_len, torch.device("cpu")
    )
    batch, length = indicator.shape
    return {
        "hidden_states": torch.randn(batch, length, 8),
        "timestep": torch.full((batch,), 0.5),
        "encoder_hidden_states": torch.randn(batch, length, 24),
        "reference_hidden_states": torch.randn(batch, length, 16),
        "position_ids": position_ids,
        "segment_ids": segment_ids,
        "indicator": indicator,
    }


@needs_ideogram46
def test_a_batch_whose_prompts_differ_in_length_is_refused():
    inputs = _packed_inputs([3, 5], [[], []])

    with pytest.raises(ValueError, match="equal text and reference token counts"), torch.no_grad():
        _tiny_wrapper()(**inputs)


@needs_ideogram46
def test_a_row_packing_two_samples_is_refused():
    inputs = _packed_inputs([3], [[]])
    inputs["segment_ids"][0, -2:] = 2

    with pytest.raises(ValueError, match="one sample per packed row"), torch.no_grad():
        _tiny_wrapper()(**inputs)


@needs_ideogram46
def test_reference_rows_without_reference_latents_are_refused():
    inputs = _packed_inputs([3], [[(1, 2)]])
    inputs["reference_hidden_states"] = None

    with pytest.raises(ValueError, match="no `reference_hidden_states`"), torch.no_grad():
        _tiny_wrapper()(**inputs)


@pytest.fixture
def on_gfx950(monkeypatch):
    """A gfx950 host whose AITER serves MHA v4 BF16 at the head dims the test names."""
    from xfuser.core.attention.backends.aiter_mha_v4 import spec as mha_v4_spec
    from xfuser.model_executor.models.runner_models import ideogram4_6

    monkeypatch.setattr(ideogram4_6, "GFX950", SimpleNamespace(satisfied=lambda: True))

    def serve(head_dims, mha_v4_available=True, mha_v4_ring=True):
        # The runner reads the widths through its registry; the base model's head-dim check, the table.
        monkeypatch.setitem(mha_v4_spec.SERVED_HEAD_DIMS, "AITER_BF16", head_dims)
        mha_v4 = SimpleNamespace(
            accepts=SimpleNamespace(head_dims=lambda: head_dims),
            ring=SimpleNamespace(unmet=lambda: None if mha_v4_ring else "no MHA v4 LSE here"),
        )
        monkeypatch.setattr(ideogram4_6, "attention_registry", SimpleNamespace(get=lambda backend: mha_v4))

        def prefer(settings, kv_splits):
            assert kv_splits == "auto"
            if mha_v4_available:
                settings.default_attention_backend = "AITER_BF16"
                settings.default_mha_v4_kv_splits = kv_splits

        monkeypatch.setattr(ideogram4_6, "prefer_mha_v4", prefer)

    return serve


@pytest.mark.parametrize("layout", [{}, {"ulysses_degree": 8}])
def test_gfx950_defaults_to_mha_v4_where_it_serves_head_dim_256(build_ideogram46, on_gfx950, layout):
    on_gfx950((128, 256))

    config = build_ideogram46(**layout).config

    assert config.attention_backend == "AITER_BF16"
    assert config.mha_v4_kv_splits == "auto"


def test_ring_takes_the_memory_efficient_sdpa_kernel_where_mha_v4_has_no_ring_path(build_ideogram46, on_gfx950):
    on_gfx950((128, 256), mha_v4_ring=False)

    assert build_ideogram46(ring_degree=2).config.attention_backend == "SDPA_EFFICIENT"


@pytest.mark.parametrize(
    ("layout", "backend"),
    [({}, "SDPA"), ({"ulysses_degree": 2}, "SDPA"), ({"ring_degree": 2}, "SDPA_EFFICIENT")],
)
def test_gfx950_without_a_head_dim_256_row_defaults_to_the_sdpa_kernels(build_ideogram46, on_gfx950, layout, backend):
    on_gfx950((128,))

    assert build_ideogram46(**layout).config.attention_backend == backend


def test_gfx950_defaults_to_sdpa_when_mha_v4_is_unavailable(build_ideogram46, on_gfx950):
    on_gfx950((128, 256), mha_v4_available=False)

    assert build_ideogram46().config.attention_backend == "SDPA"


def test_a_named_attention_backend_is_kept_on_gfx950(build_ideogram46, monkeypatch):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    monkeypatch.setattr(ideogram4_6, "GFX950", SimpleNamespace(satisfied=lambda: True))

    assert build_ideogram46(attention_backend="AITER").config.attention_backend == "AITER"


def test_other_platforms_keep_the_global_default(build_ideogram46, monkeypatch):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    monkeypatch.setattr(ideogram4_6, "GFX950", SimpleNamespace(satisfied=lambda: False))

    assert build_ideogram46().config.attention_backend is None


def test_a_hybrid_attention_schedule_is_not_given_a_default_backend(build_ideogram46, monkeypatch):
    from xfuser.model_executor.models.runner_models import ideogram4_6

    monkeypatch.setattr(ideogram4_6, "GFX950", SimpleNamespace(satisfied=lambda: True))

    model = build_ideogram46(
        use_hybrid_attn_schedule=True,
        hybrid_attn_high_precision_backend="SDPA",
        hybrid_attn_low_precision_backend="AITER_FP8",
    )

    # create_config() refuses --attention_backend beside a hybrid schedule, and runs again at load.
    assert model.config.attention_backend is None


@pytest.mark.parametrize(("ulysses_degree", "heads"), [(1, 18), (6, 18), (4, 20), (8, 24)])
def test_runtime_state_sees_the_heads_the_processor_pads_to(build_ideogram46, ulysses_degree, heads):
    model = build_ideogram46(ulysses_degree=ulysses_degree)
    config = SimpleNamespace(in_channels=128, num_attention_heads=18, attention_head_dim=256)
    model.pipe = SimpleNamespace(transformer=SimpleNamespace(config=config), vae_scale_factor=8, patch_size=2)

    view = model._get_runtime_state_pipeline()

    assert view.transformer.config.num_attention_heads == heads
    assert view.vae_scale_factor == 16


@needs_ideogram46
def test_the_prompt_rows_are_marked_exact_for_a_block_selecting_backend(monkeypatch):
    """The prompt leads the joint sequence; references and image rows are left to the backend's routing."""
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY
    from xfuser.model_executor.models.transformers import transformer_ideogram4_6

    # The forward advances the per-step schedules; outside the runner there are none.
    monkeypatch.setattr(
        transformer_ideogram4_6, "get_runtime_state", lambda: SimpleNamespace(increment_step_counter=lambda: None)
    )

    wrapper = _tiny_wrapper()
    seen = []

    def attend(query, key, value, attention_kwargs=None, **_):
        seen.append(attention_kwargs)
        return torch.nn.functional.scaled_dot_product_attention(query, key, value)

    wrapper._processor.attention_function = attend
    inputs = _packed_inputs([3], [[(1, 2)]], grid=(2, 3))
    with torch.no_grad():
        wrapper(**inputs)

    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs[EXACT_KV_TOKENS_KEY] is kwargs[EXACT_Q_TOKENS_KEY]
        assert kwargs[EXACT_KV_TOKENS_KEY].tolist() == [True] * 3 + [False] * (2 + 6)
