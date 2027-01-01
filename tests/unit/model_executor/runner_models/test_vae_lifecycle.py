import copy
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from xfuser.model_executor.models.runner_models import base_model
from xfuser.model_executor.models.runner_models.base_model import xFuserModel
from xfuser.model_executor.models.runner_models.vae_manager import VAEManager
from xfuser.model_executor.pipelines.base_pipeline import xFuserPipelineBaseWrapper


class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.decoded = []

    def decode(self, z):
        self.decoded.append(z)
        return z


class Tiny3DVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(4, 4, kernel_size=3, padding=1)
        self.decoded = []

    def decode(self, z, return_dict=True):
        self.decoded.append(z)
        return z if return_dict else (z,)


class Pipe:
    def __init__(self, vae):
        self.vae = vae


class Staged:
    _decoding_vaes = xFuserModel._decoding_vaes
    _convert_vae_to_channels_last = xFuserModel._convert_vae_to_channels_last

    def __init__(self, first, second=None):
        self.pipe = Pipe(first)
        self.second_pipe = Pipe(second) if second is not None else None
        self._vae_manager = VAEManager(
            config=object(),
            capabilities=object(),
            settings=SimpleNamespace(model_output_type="image"),
        )


def test_decoding_vaes_accepts_any_number_of_pipeline_stages():
    manager = VAEManager(
        config=object(),
        capabilities=object(),
        settings=SimpleNamespace(model_output_type="image"),
    )
    first, second, third = TinyVAE(), TinyVAE(), TinyVAE()

    vaes = manager.decoding_vaes([Pipe(first), Pipe(second), Pipe(third), Pipe(first)])

    assert vaes == [first, second, third]


@pytest.mark.not_npu(reason="channels_last VAE memory format is disabled on NPU")
def test_channels_last_conversion_preserves_decode_output_for_every_stage():
    first, second = TinyVAE(), TinyVAE()
    staged = Staged(first, second)
    staged._convert_vae_to_channels_last()
    sample = torch.randn(1, 4, 8, 8)

    for vae in (first, second):
        assert torch.equal(vae.decode(sample), sample)
        assert vae.decoded[-1].is_contiguous(memory_format=torch.channels_last)


@pytest.mark.not_npu(reason="channels_last VAE memory format is disabled on NPU")
def test_channels_last_conversion_uses_3d_format_for_5d_latents_on_image_models():
    # Image models such as Qwen-Image and Qwen-Image-2.1 decode 5D [B, C, 1, H, W] latents through a 3D VAE.
    vae = Tiny3DVAE()
    manager = VAEManager(
        config=object(),
        capabilities=object(),
        settings=SimpleNamespace(model_output_type="image"),
    )
    manager.convert_to_channels_last([vae])
    assert vae.conv.weight.is_contiguous(memory_format=torch.channels_last_3d)

    positional = torch.randn(1, 4, 1, 8, 8)
    keyword = torch.randn(1, 4, 1, 8, 8)
    assert torch.equal(vae.decode(positional, return_dict=False)[0], positional)
    assert vae.decoded[-1].is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(vae.decode(z=keyword), keyword)
    assert vae.decoded[-1].is_contiguous(memory_format=torch.channels_last_3d)


def test_channels_last_qwen_image_vae_decodes_5d_latents():
    qwenimage_vae = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage")
    torch.manual_seed(0)
    vae = qwenimage_vae.AutoencoderKLQwenImage(base_dim=8, z_dim=4, num_res_blocks=1).double().eval()
    reference = copy.deepcopy(vae)
    manager = VAEManager(
        config=object(),
        capabilities=object(),
        settings=SimpleNamespace(model_output_type="image"),
    )
    manager.convert_to_channels_last([vae])

    latents = torch.randn(1, 4, 1, 4, 4, dtype=torch.float64)
    with torch.no_grad():
        actual = vae.decode(latents, return_dict=False)[0]
        expected = reference.decode(latents, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("vae_parallel_size", "expected_events"),
    [
        (0, ["post-load", "parallel", "options", "eval"]),
        (2, ["post-load", "options", "eval"]),
    ],
)
def test_initialize_sets_up_every_parallel_vae_before_enabling_options(
    monkeypatch,
    vae_parallel_size,
    expected_events,
):
    first, second = object(), object()
    events = []

    class Runner:
        initialize = xFuserModel.initialize
        _decoding_vaes = xFuserModel._decoding_vaes
        _wrapper_parallelizes_vae = xFuserModel._wrapper_parallelizes_vae
        # initialize() settles the GroupNorm binding before it loads the model.
        _uses_aiter_group_norm = xFuserModel._uses_aiter_group_norm
        _compiles_vae_decoder = xFuserModel._compiles_vae_decoder

        def __init__(self):
            self.engine = SimpleNamespace(runtime_config=SimpleNamespace())
            self.config = SimpleNamespace(
                use_parallel_vae=True,
                vae_parallel_size=vae_parallel_size,
                use_torch_compile=False,
                cache_method=None,
                ulysses_a2a="default",
                ulysses_sdma_kernel_issue="auto",
                ulysses_degree=1,
                create_config=lambda: (self.engine, None),
            )
            self.loader = mock.Mock()
            self._vae_manager = mock.Mock()
            self._vae_manager.decoding_vaes.side_effect = lambda pipes: [pipe.vae for pipe in pipes]

        def _load_model_checked(self):
            assert self.engine.runtime_config.runner_managed_parallel_vae is True
            assert self.engine.runtime_config.runner_managed_torch_compile is False
            return Pipe(first)

        def _get_runtime_state_pipeline(self):
            return self.pipe

        def _post_load_and_state_initialization(self, input_args):
            events.append("post-load")
            self.second_pipe = Pipe(second)

        def _enable_options(self):
            events.append("options")

        def _set_eval_mode(self):
            events.append("eval")

    runner = Runner()
    runner._vae_manager.setup_parallel_vae.side_effect = lambda vaes: events.append("parallel")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(base_model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(base_model, "get_world_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(base_model, "initialize_runtime_state", lambda *args: None)

    ops = getattr(torch._inductor.config, "custom_should_partition_ops", None)
    try:
        runner.initialize({})
    finally:
        if ops is not None:
            torch._inductor.config.custom_should_partition_ops = list(ops)

    assert events == expected_events
    if vae_parallel_size == 0:
        runner._vae_manager.setup_parallel_vae.assert_called_once_with([first, second])
    else:
        runner._vae_manager.setup_parallel_vae.assert_not_called()


@pytest.mark.parametrize("opts_in", [True, False])
def test_initialize_routes_a_single_rank_decode_without_the_parallel_vae(monkeypatch, opts_in):
    vae = object()

    class Runner:
        initialize = xFuserModel.initialize
        _decoding_vaes = xFuserModel._decoding_vaes
        _uses_aiter_group_norm = xFuserModel._uses_aiter_group_norm
        _compiles_vae_decoder = xFuserModel._compiles_vae_decoder

        def _decodes_vae_sharded_on_one_rank(self):
            return opts_in

        def __init__(self):
            self.engine = SimpleNamespace(runtime_config=SimpleNamespace())
            self.config = SimpleNamespace(
                use_parallel_vae=False,
                vae_parallel_size=0,
                use_torch_compile=False,
                cache_method=None,
                ulysses_a2a="default",
                ulysses_sdma_kernel_issue="auto",
                ulysses_degree=1,
                create_config=lambda: (self.engine, None),
            )
            self.loader = mock.Mock()
            self._vae_manager = mock.Mock()
            self._vae_manager.decoding_vaes.side_effect = lambda pipes: [pipe.vae for pipe in pipes if pipe]

        def _load_model_checked(self):
            return Pipe(vae)

        def _get_runtime_state_pipeline(self):
            return self.pipe

        def _post_load_and_state_initialization(self, input_args):
            pass

        def _enable_options(self):
            assert self._vae_manager.setup_single_rank_decode.call_count == opts_in

        def _set_eval_mode(self):
            pass

    runner = Runner()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(base_model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(base_model, "get_world_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(base_model, "initialize_runtime_state", lambda *args: None)

    ops = getattr(torch._inductor.config, "custom_should_partition_ops", None)
    try:
        runner.initialize({})
    finally:
        if ops is not None:
            torch._inductor.config.custom_should_partition_ops = list(ops)

    runner._vae_manager.setup_parallel_vae.assert_not_called()
    if opts_in:
        runner._vae_manager.setup_single_rank_decode.assert_called_once_with([vae])
    else:
        runner._vae_manager.setup_single_rank_decode.assert_not_called()


def test_only_the_measured_runners_decode_sharded_on_one_rank():
    from xfuser.model_executor.models.runner_models.causal_wan import xFuserCausalWanModel
    from xfuser.model_executor.models.runner_models.prism import xFuserPrismModel
    from xfuser.model_executor.models.runner_models.qwen import xFuserQwenImage21Model
    from xfuser.model_executor.models.runner_models.wan import xFuserWan21T2VModel, xFuserWan22T2VModel

    assert xFuserModel._decodes_vae_sharded_on_one_rank(object()) is False
    assert xFuserCausalWanModel._decodes_vae_sharded_on_one_rank(object()) is False
    assert xFuserPrismModel._decodes_vae_sharded_on_one_rank(object()) is False
    assert xFuserWan21T2VModel._decodes_vae_sharded_on_one_rank(object()) is True
    assert xFuserWan22T2VModel._decodes_vae_sharded_on_one_rank(object()) is True
    assert xFuserQwenImage21Model._decodes_vae_sharded_on_one_rank(object()) is True


class AutoencoderKLWan(TinyVAE):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Conv2d(4, 4, kernel_size=1)


class AutoencoderKL(AutoencoderKLWan):
    pass


@pytest.fixture
def sharded(monkeypatch):
    """The sharded decode module, with `install` recorded and every VAE supported."""
    from xfuser.model_executor.layers import vae_sharded
    from xfuser.model_executor.models.runner_models import vae_manager

    module = SimpleNamespace(installed=[], supports=lambda vae: True)

    def install(vae, group=None, halo="auto"):
        vae._xfuser_sharded_ctx = group
        module.installed.append((vae, group, halo))
        return halo

    module.install = install
    monkeypatch.setitem(sys.modules, "xfuser.model_executor.layers.vae_sharded.decode", module)
    monkeypatch.setattr(vae_sharded, "decode", module, raising=False)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(vae_manager, "device_arch", lambda: "gfx950:sramecc+:xnack-")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.delenv("XDIT_VAE_SHARDED_SINGLE_RANK", raising=False)
    return module


def _single_rank_manager(**config):
    defaults = dict(
        use_parallel_vae=False,
        enable_tiling=False,
        enable_group_cpu_offload=False,
        enable_sequential_cpu_offload=False,
    )
    return VAEManager(
        config=SimpleNamespace(**{**defaults, **config}),
        capabilities=object(),
        settings=SimpleNamespace(model_output_type="video"),
    )


def test_single_rank_decode_runs_the_measured_vaes_sharded_over_the_world_of_one(sharded):
    wan, image = AutoencoderKLWan(), AutoencoderKL()

    _single_rank_manager().setup_single_rank_decode([wan, image])

    assert sharded.installed == [(wan, torch.distributed.group.WORLD, "nccl")]


def test_single_rank_decode_gives_each_of_several_ranks_a_group_of_its_own(sharded, monkeypatch):
    own = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    new_subgroups = mock.Mock(return_value=(own, [own] * 4))
    monkeypatch.setattr(torch.distributed, "new_subgroups", new_subgroups)
    wan = AutoencoderKLWan()

    _single_rank_manager().setup_single_rank_decode([wan])

    new_subgroups.assert_called_once_with(group_size=1)
    assert sharded.installed == [(wan, own, "nccl")]


@pytest.mark.parametrize(
    "config",
    [
        {"use_parallel_vae": True},
        {"enable_tiling": True},
        {"enable_group_cpu_offload": True},
        {"enable_sequential_cpu_offload": True},
    ],
)
def test_single_rank_decode_keeps_its_own_decoder_where_the_sharded_decode_does_not_apply(sharded, config):
    _single_rank_manager(**config).setup_single_rank_decode([AutoencoderKLWan()])

    assert sharded.installed == []


def test_single_rank_decode_off_by_environment_on_cuda_or_without_support(sharded, monkeypatch):
    manager = _single_rank_manager()

    monkeypatch.setenv("XDIT_VAE_SHARDED_SINGLE_RANK", "0")
    manager.setup_single_rank_decode([AutoencoderKLWan()])
    monkeypatch.delenv("XDIT_VAE_SHARDED_SINGLE_RANK")
    sharded.supports = lambda vae: False
    manager.setup_single_rank_decode([AutoencoderKLWan()])
    sharded.supports = lambda vae: True
    monkeypatch.setattr(torch.version, "hip", None)
    manager.setup_single_rank_decode([AutoencoderKLWan()])

    assert sharded.installed == []


@pytest.mark.parametrize("arch", ["gfx942:sramecc+:xnack-", "gfx1201", ""])
def test_single_rank_decode_only_on_the_measured_architectures(sharded, monkeypatch, arch):
    from xfuser.model_executor.models.runner_models import vae_manager

    monkeypatch.setattr(vae_manager, "device_arch", lambda: arch)
    _single_rank_manager().setup_single_rank_decode([AutoencoderKLWan()])

    assert sharded.installed == []


def test_compile_decoders_leaves_a_single_rank_sharded_decoder_alone(sharded, monkeypatch):
    wan, image = AutoencoderKLWan(), AutoencoderKL()
    manager = _single_rank_manager()
    manager.setup_single_rank_decode([wan, image])
    decoders = wan.decoder, image.decoder

    class Compiled(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: Compiled(module))

    manager.compile_decoders([wan, image])

    assert wan.decoder is decoders[0]
    assert isinstance(image.decoder, Compiled) and image.decoder.module is decoders[1]


def test_runner_managed_parallel_vae_skips_legacy_pipeline_conversion():
    vae = object()

    class Wrapper(xFuserPipelineBaseWrapper):
        converted = False

        def _init_runtime_state(self, **kwargs):
            pass

        def _init_fast_attn_state(self, **kwargs):
            pass

        def use_naive_forward(self):
            return False

        def _convert_vae(self, candidate):
            self.converted = True
            return candidate

        def __call__(self):
            pass

    engine = SimpleNamespace(
        runtime_config=SimpleNamespace(
            use_parallel_vae=True,
            runner_managed_parallel_vae=True,
        ),
        parallel_config=SimpleNamespace(vae_parallel_size=0),
    )
    wrapper = Wrapper(
        SimpleNamespace(vae=vae, transformer=None, unet=None, scheduler=None),
        engine,
    )

    assert wrapper.module.vae is vae
    assert wrapper.converted is False


@pytest.mark.parametrize(("pp_size", "expected_empty_cache_calls"), [(1, 0), (2, 1)])
def test_vae_decode_releases_transformer_cache_first(
    pp_size,
    expected_empty_cache_calls,
):
    cache_manager = mock.Mock()

    with (
        mock.patch(
            "xfuser.core.cache_manager.cache_manager.get_cache_manager",
            return_value=cache_manager,
        ),
        mock.patch(
            "xfuser.model_executor.pipelines.base_pipeline.get_pipeline_parallel_world_size",
            return_value=pp_size,
        ),
        mock.patch.object(torch.cuda, "empty_cache") as empty_cache,
    ):
        xFuserPipelineBaseWrapper._release_transformer_kv_cache()

    cache_manager.clear.assert_called_once_with()
    assert empty_cache.call_count == expected_empty_cache_calls
