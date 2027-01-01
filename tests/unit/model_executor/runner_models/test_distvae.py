"""xDiT orchestration at the DistVAE boundary.

DistVAE owns adapter selection, tile planning, and tile distribution algorithms. These tests
cover only the xDiT policy that discovers VAEs, selects its runtime group, forwards CLI settings,
and presents decode failures.
"""

import os
from types import SimpleNamespace
from unittest import mock

import diffusers
import numpy as np
import pytest
import torch
import torch.nn as nn

from distvae.utils import ParallelContext
from distvae.vae import VAERowSplitError, parallel
from xfuser import envs
from xfuser.config import FlexibleArgumentParser, xFuserArgs
from xfuser.model_executor.pipelines import base_pipeline
from xfuser.model_executor.models.runner_models import base_model, vae_manager


class _TestRunner(base_model.xFuserModel):
    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _distributed_log_environment(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _runner(**config):
    runner = object.__new__(_TestRunner)
    defaults = {
        "enable_slicing": False,
        "enable_tiling": False,
        "vae_tile_size_height": None,
        "vae_tile_size_width": None,
        "vae_tile_overlap_height": None,
        "vae_tile_overlap_width": None,
        "enable_sequential_cpu_offload": False,
        "enable_model_cpu_offload": False,
        "use_parallel_vae": False,
    }
    defaults.update(config)
    runner.config = SimpleNamespace(**defaults)
    runner.capabilities = base_model.ModelCapabilities(
        use_parallel_vae=True,
        use_parallel_vae_encoder=True,
        enable_tiling=True,
        enable_slicing=True,
    )
    runner.settings = SimpleNamespace(model_name="test-model", valid_tasks=[])
    runner._vae_manager = vae_manager.VAEManager(runner.config, runner.capabilities, runner.settings)
    return runner


@pytest.mark.parametrize("add_args", [xFuserArgs.add_runner_args, xFuserArgs.add_cli_args])
def test_cli_propagates_vae_settings(add_args):
    parser = add_args(FlexibleArgumentParser(description="xDiT"))
    parsed = parser.parse_args(
        [
            "--model",
            "test-model",
            "--use-parallel-vae",
            "--enable_tiling",
            "--vae_tile_size_height",
            "320",
            "--vae_tile_size_width",
            "512",
            "--vae_tile_overlap_height",
            "32",
            "--vae_tile_overlap_width",
            "64",
        ]
    )

    config = xFuserArgs.from_cli_args(parsed)

    assert config.use_parallel_vae is True
    assert config.enable_tiling is True
    assert config.vae_tile_size_height == 320
    assert config.vae_tile_size_width == 512
    assert config.vae_tile_overlap_height == 32
    assert config.vae_tile_overlap_width == 64


@pytest.mark.parametrize("add_args", [xFuserArgs.add_runner_args, xFuserArgs.add_cli_args])
def test_vae_tile_settings_document_tiling_requirement(add_args):
    parser = add_args(FlexibleArgumentParser(description="xDiT"))
    tile_settings = [action for action in parser._actions if action.dest.startswith("vae_tile_")]

    assert len(tile_settings) == 4
    assert all("Requires --enable_tiling." in action.help for action in tile_settings)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            {"vae_tile_size_height": 320},
            "--vae_tile_size_height and --vae_tile_size_width must be provided together",
        ),
        (
            {"vae_tile_size_width": 512},
            "--vae_tile_size_height and --vae_tile_size_width must be provided together",
        ),
        (
            {"vae_tile_size_height": 0, "vae_tile_size_width": 512},
            "--vae_tile_size_height must be positive",
        ),
        (
            {"vae_tile_size_height": 320, "vae_tile_size_width": -1},
            "--vae_tile_size_width must be positive",
        ),
    ],
)
def test_rectangular_vae_tile_settings_are_validated(config, message):
    runner = _runner()

    with pytest.raises(ValueError, match=message):
        vae_manager.validate_vae_config(
            xFuserArgs(model="test-model", **config),
            runner.capabilities,
            runner.settings,
        )


@pytest.mark.parametrize(
    "config",
    [
        {"vae_tile_size_height": 320, "vae_tile_size_width": 512},
        {"vae_tile_overlap_height": 32, "vae_tile_overlap_width": 64},
    ],
)
def test_vae_tile_settings_require_tiling(config):
    runner = _runner()

    with pytest.raises(ValueError, match="require --enable_tiling"):
        vae_manager.validate_vae_config(
            xFuserArgs(model="test-model", **config),
            runner.capabilities,
            runner.settings,
        )


def test_rectangular_vae_tile_flag_does_not_enable_tiling():
    runner = _runner(vae_tile_size_height=320, vae_tile_size_width=None)

    assert runner._vae_manager._tiling_flag() is None


def test_tile_overlap_flag_does_not_enable_tiling():
    runner = _runner(vae_tile_overlap_height=32, vae_tile_overlap_width=64)

    assert runner._vae_manager._tiling_flag() is None


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            {"vae_tile_overlap_height": 32},
            "--vae_tile_overlap_height and --vae_tile_overlap_width must be provided together",
        ),
        (
            {"vae_tile_overlap_width": 64},
            "--vae_tile_overlap_height and --vae_tile_overlap_width must be provided together",
        ),
        (
            {"vae_tile_overlap_height": -1, "vae_tile_overlap_width": 64},
            "--vae_tile_overlap_height must be non-negative",
        ),
        (
            {"vae_tile_overlap_height": 32, "vae_tile_overlap_width": -1},
            "--vae_tile_overlap_width must be non-negative",
        ),
    ],
)
def test_per_axis_vae_tile_overlap_settings_are_validated(config, message):
    runner = _runner()

    with pytest.raises(ValueError, match=message):
        vae_manager.validate_vae_config(
            xFuserArgs(model="test-model", **config),
            runner.capabilities,
            runner.settings,
        )


def test_zero_overlap_is_valid_for_an_inactive_strip_axis():
    runner = _runner()
    config = xFuserArgs(
        model="test-model",
        enable_tiling=True,
        vae_tile_overlap_height=0,
        vae_tile_overlap_width=64,
    )

    vae_manager.validate_vae_config(config, runner.capabilities, runner.settings)


def test_enable_tiling_without_dimensions_keeps_native_window():
    vae = SimpleNamespace(enable_tiling=mock.Mock(), decode=mock.Mock())
    runner = _runner(enable_tiling=True)
    runner.pipe = SimpleNamespace(vae=vae)

    with (
        mock.patch.object(vae_manager.vae_tiling, "require_vae_support"),
        mock.patch.object(vae_manager.vae_tiling, "tile_shape", return_value=(512, 512)),
        mock.patch.object(vae_manager.vae_tiling, "apply_tile_plan") as apply,
        mock.patch.object(runner._vae_manager, "_apply_vae_tile_overlap"),
        mock.patch.object(runner._vae_manager, "_check_tiles_against_parallel_vae"),
        mock.patch.object(runner._vae_manager, "_install_vae_tiled_decode"),
        mock.patch.object(runner._vae_manager, "_install_vae_decode_guard"),
    ):
        runner._vae_manager.enable_options([vae])

    vae.enable_tiling.assert_called_once_with()
    apply.assert_not_called()


def test_pipeline_vae_conversion_accepts_raw_process_group():
    vae = SimpleNamespace()
    process_group = object()

    with (
        mock.patch.object(base_pipeline, "get_vae_parallel_group", return_value=process_group),
        mock.patch.object(base_pipeline, "parallelize_decoder") as parallelize_decoder,
    ):
        converted = base_pipeline.xFuserPipelineBaseWrapper._convert_vae(object(), vae)

    assert converted is vae
    parallelize_decoder.assert_called_once_with(vae, process_group)


def test_pipeline_vae_conversion_uses_runtime_vae_group():
    vae = SimpleNamespace()
    device_group = object()
    coordinator = SimpleNamespace(device_group=device_group)

    with (
        mock.patch.object(base_pipeline, "get_vae_parallel_group", return_value=coordinator),
        mock.patch.object(base_pipeline, "parallelize_decoder") as parallelize_decoder,
    ):
        converted = base_pipeline.xFuserPipelineBaseWrapper._convert_vae(object(), vae)

    assert converted is vae
    parallelize_decoder.assert_called_once_with(vae, device_group)


def test_parallel_setup_adapts_runtime_group_for_distvae():
    tiled, sharded = SimpleNamespace(use_tiling=True), SimpleNamespace()
    device_group = object()
    coordinator = SimpleNamespace(
        device_group=device_group,
        rank_in_group=1,
        world_size=3,
        ranks=[4, 7, 9],
    )
    runner = _runner(use_parallel_vae=True)
    runner.pipe = SimpleNamespace(vae=tiled)
    runner.second_pipe = SimpleNamespace(vae=sharded)

    with (
        mock.patch.object(vae_manager, "get_vae_parallel_group", return_value=coordinator),
        mock.patch.object(torch.distributed, "get_world_size", return_value=3),
        mock.patch.object(torch.distributed, "get_rank", return_value=1),
        mock.patch.object(
            vae_manager.vae_tiling,
            "supports_tile_parallel",
            side_effect=[True, False],
        ),
        mock.patch.object(vae_manager, "mark") as mark,
        mock.patch.object(
            vae_manager.vae_parallel,
            "parallelize_decoder",
            return_value="DecoderAdapter",
        ) as parallelize_decoder,
        mock.patch.object(
            vae_manager.vae_parallel,
            "parallelize_encoder",
            return_value="EncoderAdapter",
        ) as parallelize_encoder,
    ):
        runner._vae_manager.setup_parallel_vae([tiled, sharded])

    context = mark.call_args.args[1]
    assert mark.call_args.args[0] is tiled
    assert context == ParallelContext(
        group=device_group,
        rank=1,
        world_size=3,
        patch_dim=-2,
        global_ranks=(4, 7, 9),
    )
    parallelize_decoder.assert_called_once_with(sharded, device_group)
    assert parallelize_encoder.call_args_list == [
        mock.call(tiled, device_group),
        mock.call(sharded, device_group),
    ]


def test_sharded_setup_shards_the_wan_encoder_and_leaves_qwen_image_to_distvae():
    pytest.importorskip("triton")
    from xfuser.model_executor.layers.vae_sharded import decode as vae_sharded

    def fake_vae(class_name):
        vae = type(class_name, (), {})()
        vae.dtype, vae.config, vae.encoder = torch.bfloat16, SimpleNamespace(), nn.Identity()
        return vae

    wan, qwen = fake_vae("AutoencoderKLWan"), fake_vae("AutoencoderKLQwenImage")
    device_group = object()
    coordinator = SimpleNamespace(device_group=device_group, rank_in_group=0, world_size=2, ranks=[0, 1])
    runner = _runner(use_parallel_vae=True, parallel_vae_impl="sharded", enable_group_cpu_offload=False)

    with (
        mock.patch.object(vae_manager, "get_vae_parallel_group", return_value=coordinator),
        mock.patch.object(vae_sharded, "install", return_value="nccl") as install,
        mock.patch.object(
            vae_manager.vae_parallel, "parallelize_encoder", return_value="EncoderAdapter"
        ) as parallelize_encoder,
    ):
        runner._vae_manager.setup_parallel_vae([wan, qwen])

    assert [call.kwargs["encoder"] for call in install.call_args_list] == [True, False]
    parallelize_encoder.assert_called_once_with(qwen, device_group)


def test_parallel_setup_asks_for_tiling_when_only_whole_tiles_can_be_distributed():
    untiled = SimpleNamespace()
    coordinator = SimpleNamespace(device_group=object(), rank_in_group=0, world_size=2, ranks=[0, 1])
    runner = _runner(use_parallel_vae=True)

    with (
        mock.patch.object(vae_manager, "get_vae_parallel_group", return_value=coordinator),
        mock.patch.object(vae_manager.vae_tiling, "supports_tile_parallel", return_value=True),
        mock.patch.object(vae_manager.vae_parallel, "decoder_adapter_name", return_value=None),
        mock.patch.object(vae_manager.vae_parallel, "parallelize_decoder") as parallelize_decoder,
        pytest.raises(ValueError, match="whole tiles: add --enable_tiling"),
    ):
        runner._vae_manager.setup_parallel_vae([untiled])

    parallelize_decoder.assert_not_called()


def test_tile_overlap_is_applied_through_distvae():
    vae = SimpleNamespace()
    runner = _runner(
        vae_tile_overlap_height=32,
        vae_tile_overlap_width=64,
        height=320,
        width=1280,
    )
    overlap_plan = {
        "tile_overlap_factor_height": 0.0625,
        "tile_overlap_factor_width": 0.125,
    }

    with (
        mock.patch.object(
            vae_manager.vae_tiling,
            "tile_overlap",
            side_effect=[(128, 128), (32, 64)],
        ),
        mock.patch.object(
            vae_manager.vae_tiling,
            "tile_overlap_plan",
            return_value=overlap_plan,
        ) as tile_overlap_plan,
        mock.patch.object(vae_manager.vae_tiling, "apply_tile_plan") as apply,
    ):
        runner._vae_manager._apply_vae_tile_overlap(vae, (320, 1280))

    tile_overlap_plan.assert_called_once_with(vae, 32, 64, sample_shape=(320, 1280))
    apply.assert_called_once_with(vae, overlap_plan)


def test_tile_overlap_tracks_each_run_sample_shape():
    vae = SimpleNamespace()
    runner = _runner(
        vae_tile_overlap_height=32,
        vae_tile_overlap_width=64,
    )

    with mock.patch.object(runner._vae_manager, "_apply_vae_tile_overlap") as apply:
        runner._vae_manager.prepare_run([vae], {"height": 320, "width": 1280})
        runner._vae_manager.prepare_run([vae], {"height": 320, "width": 1280})
        runner._vae_manager.prepare_run([vae], {"height": 640, "width": 960})

    assert apply.call_args_list == [
        mock.call(vae, (320, 1280)),
        mock.call(vae, (640, 960)),
    ]


def test_tile_overlap_refuses_an_inexact_plan_without_mutating_the_vae():
    vae = SimpleNamespace()
    runner = _runner(
        vae_tile_overlap_height=33,
        vae_tile_overlap_width=65,
        height=1024,
        width=1024,
    )

    with (
        mock.patch.object(vae_manager.vae_tiling, "tile_shape", return_value=(512, 768)),
        mock.patch.object(
            vae_manager.vae_tiling,
            "tile_overlap_plan",
            return_value=None,
        ),
        mock.patch.object(vae_manager.vae_tiling, "apply_tile_plan") as apply,
    ):
        with pytest.raises(ValueError) as error:
            runner._vae_manager._apply_vae_tile_overlap(vae, (1024, 1024))

    assert "33x65 pixels" in str(error.value)
    assert "512x768" in str(error.value)
    apply.assert_not_called()


def test_rectangular_tile_shape_is_applied_exactly_through_distvae():
    vae = SimpleNamespace()
    runner = _runner(vae_tile_size_height=320, vae_tile_size_width=512)
    plan = {
        "tile_sample_min_height": 320,
        "tile_sample_min_width": 512,
        "tile_latent_min_height": 40,
        "tile_latent_min_width": 64,
    }

    with (
        mock.patch.object(vae_manager.vae_tiling, "tile_shape_plan", return_value=plan) as tile_shape_plan,
        mock.patch.object(vae_manager.vae_tiling, "apply_tile_plan") as apply,
    ):
        assert runner._vae_manager._apply_vae_tile_shape(vae) == (320, 512)

    tile_shape_plan.assert_called_once_with(vae, 320, 512)
    apply.assert_called_once_with(vae, plan)


def test_rectangular_tile_shape_refuses_a_non_exact_plan_actionably():
    vae = SimpleNamespace()
    runner = _runner(vae_tile_size_height=321, vae_tile_size_width=512)

    with mock.patch.object(vae_manager.vae_tiling, "tile_shape_plan", return_value=None):
        with pytest.raises(ValueError) as error:
            runner._vae_manager._apply_vae_tile_shape(vae)

    message = str(error.value)
    assert "--vae_tile_size_height 321" in message
    assert "--vae_tile_size_width 512" in message
    assert "exactly" in message


def test_rectangular_tile_shape_is_applied_to_every_staged_vae():
    first = SimpleNamespace(enable_tiling=mock.Mock(), decode=mock.Mock())
    second = SimpleNamespace(enable_tiling=mock.Mock(), decode=mock.Mock())
    runner = _runner(
        enable_tiling=True,
        vae_tile_size_height=320,
        vae_tile_size_width=512,
    )
    runner.pipe = SimpleNamespace(vae=first)
    runner.second_pipe = SimpleNamespace(vae=second)

    with (
        mock.patch.object(vae_manager.vae_tiling, "require_vae_support"),
        mock.patch.object(vae_manager.vae_tiling, "tile_shape", return_value=(512, 512)),
        mock.patch.object(
            runner._vae_manager,
            "_apply_vae_tile_shape",
            return_value=(320, 512),
        ) as apply_shape,
        mock.patch.object(runner._vae_manager, "_apply_vae_tile_overlap"),
        mock.patch.object(runner._vae_manager, "_check_tiles_against_parallel_vae"),
        mock.patch.object(runner._vae_manager, "_install_vae_tiled_decode"),
        mock.patch.object(runner._vae_manager, "_install_vae_decode_guard"),
    ):
        runner._vae_manager.enable_options([first, second])

    assert apply_shape.call_args_list == [mock.call(first), mock.call(second)]


def test_single_gpu_rectangular_scalar_vae_installs_undispatched_tiled_decode():
    vae = SimpleNamespace()
    runner = _runner(
        use_parallel_vae=False,
        vae_tile_size_height=320,
        vae_tile_size_width=512,
    )
    installed = mock.Mock()

    with (
        mock.patch.object(vae_manager.vae_tile_parallel, "context_of", return_value=None),
        mock.patch.object(vae_manager.vae_tiling, "tiled_decode_for", return_value=installed) as tiled_decode_for,
    ):
        runner._vae_manager._install_vae_tiled_decode(vae)

    tiled_decode_for.assert_called_once_with(vae)
    assert vae.tiled_decode is installed


def test_native_keyed_vae_keeps_its_tiled_decode_when_distvae_returns_none():
    native = mock.Mock()
    vae = SimpleNamespace(tiled_decode=native)
    runner = _runner(vae_tile_size_height=320, vae_tile_size_width=512)

    with (
        mock.patch.object(vae_manager.vae_tile_parallel, "context_of", return_value=None),
        mock.patch.object(vae_manager.vae_tiling, "tiled_decode_for", return_value=None) as tiled_decode_for,
    ):
        runner._vae_manager._install_vae_tiled_decode(vae)

    tiled_decode_for.assert_called_once_with(vae)
    assert vae.tiled_decode is native


def test_tiled_decode_install_uses_distvae_context_and_sharing():
    group = object()
    context = ParallelContext(
        group=group,
        rank=0,
        world_size=2,
        patch_dim=-2,
        global_ranks=(0, 1),
    )
    vae = SimpleNamespace()
    runner = _runner()
    installed = mock.Mock()

    with (
        mock.patch.object(vae_manager.vae_tile_parallel, "context_of", return_value=context),
        mock.patch.object(
            vae_manager.vae_tile_parallel,
            "sharing",
            return_value=("dispatch", "assemble"),
        ) as sharing,
        mock.patch.object(
            vae_manager.vae_tiling,
            "tiled_decode_for",
            return_value=installed,
        ) as tiled_decode_for,
    ):
        runner._vae_manager._install_vae_tiled_decode(vae)

    sharing.assert_called_once_with(context)
    tiled_decode_for.assert_called_once_with(vae, "dispatch", "assemble")
    assert vae.tiled_decode is installed


def test_parallel_vae_rank_hint_increases_only_the_sharded_tile_axis():
    vae = SimpleNamespace()
    runner = _runner(use_parallel_vae=True)

    def shape_plan(_vae, height, width):
        if width != 64 or height % 32:
            return None
        return {"rows": height // 64}

    def rows(_vae, plan=None):
        return 1 if plan is None else plan["rows"]

    with (
        mock.patch.object(vae_manager.vae_tile_parallel, "context_of", return_value=None),
        mock.patch.object(vae_manager, "get_vae_parallel_world_size", return_value=2),
        mock.patch.object(vae_manager, "latent_rows", side_effect=rows),
        mock.patch.object(vae_manager.vae_tiling, "tile_shape", return_value=(64, 64)),
        mock.patch.object(vae_manager.vae_tiling, "tile_shape_plan", side_effect=shape_plan) as tile_shape_plan,
    ):
        with pytest.raises(ValueError) as error:
            runner._vae_manager._check_tiles_against_parallel_vae(vae, (512, 512))

    assert "--vae_tile_size_height 128 --vae_tile_size_width 64" in str(error.value)
    assert tile_shape_plan.call_args_list[0] == mock.call(vae, 64, 64)


def test_parallel_vae_accepts_rectangular_tile_with_enough_latent_height():
    vae = SimpleNamespace(
        tile_sample_min_height=256,
        tile_sample_min_width=64,
        tile_latent_min_height=32,
        tile_latent_min_width=8,
    )
    runner = _runner(use_parallel_vae=True)

    with (
        mock.patch.object(vae_manager.vae_tile_parallel, "context_of", return_value=None),
        mock.patch.object(vae_manager, "get_vae_parallel_world_size", return_value=16),
    ):
        runner._vae_manager._check_tiles_against_parallel_vae(vae, native_shape=(512, 512))


def test_decode_guard_reports_rectangular_window_and_flags():
    original = mock.Mock(side_effect=RuntimeError("decoder padding failure"))
    vae = SimpleNamespace(decode=original)
    runner = _runner(
        vae_tile_size_height=320,
        vae_tile_size_width=512,
    )

    with mock.patch.object(vae_manager.vae_tiling, "is_tile_padding_error", return_value=True) as is_padding:
        runner._vae_manager._install_vae_decode_guard(vae, tile_shape=(320, 512))
        with pytest.raises(RuntimeError) as error:
            vae.decode(object())

    message = str(error.value)
    assert "320x512" in message
    assert "--vae_tile_size_height" in message
    assert "--vae_tile_size_width" in message
    is_padding.assert_called_once()


def test_decode_guard_suggests_complete_tiles_for_incompatible_row_sharding():
    vae = SimpleNamespace(
        config=SimpleNamespace(scale_factor_spatial=16),
        decode=mock.Mock(side_effect=VAERowSplitError(rows=45, factor=2)),
    )
    runner = _runner(use_parallel_vae=True)

    with mock.patch.object(vae_manager.vae_tiling, "supports_tile_parallel", return_value=True):
        runner._vae_manager._install_vae_decode_guard(vae)
        with pytest.raises(ValueError) as error:
            vae.decode(object())

    assert str(error.value) == (
        "Cannot row-shard 45 latent rows in the VAE decoder: this VAE processes rows "
        "in groups of 2, but 45 is not divisible by 2. Use an output height divisible "
        "by 32, enable --enable_tiling to distribute complete tiles instead, or disable "
        "--use_parallel_vae."
    )


def test_decode_oom_hint_reports_rectangular_window():
    vae = SimpleNamespace(use_tiling=True)
    runner = _runner()

    with mock.patch.object(vae_manager.vae_tiling, "tile_shape", return_value=(320, 512)):
        hint = runner._vae_manager._vae_decode_oom_hint(vae)

    assert "320x512" in hint
    assert "--vae_tile_size_height" in hint
    assert "--vae_tile_size_width" in hint
    assert "no single tile window" not in hint


class AiterGroupNorm(nn.Module):
    __module__ = "aiter.ops.groupnorm"


def _two_d_vae():
    return diffusers.AutoencoderKL(
        block_out_channels=[8, 8, 16, 16],
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=8,
        sample_size=32,
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
    )


def test_aiter_group_norm_hides_the_layers_distvae_shards():
    """Why a sharded run builds its VAE with the torch class."""
    vae = _two_d_vae()
    assert parallel.decoder_adapter_name(vae) == "DecoderAdapter"

    with mock.patch.object(nn, "GroupNorm", AiterGroupNorm):
        assert parallel.decoder_adapter_name(vae) is None


def test_binding_torch_group_norm_governs_what_is_built_next():
    with mock.patch.object(nn, "GroupNorm", AiterGroupNorm):
        envs.bind_group_norm(use_aiter=False)

        assert nn.GroupNorm is envs._TORCH_GROUPNORM


def test_asking_for_aiter_without_aiter_keeps_the_torch_class():
    with mock.patch.object(envs.PACKAGES_CHECKER, "packages_info", {"has_aiter": False}):
        envs.bind_group_norm(use_aiter=True)

        assert nn.GroupNorm is envs._TORCH_GROUPNORM


class _DecoderTree(nn.Module):
    """A nested module tree, standing in for a VAE decoder."""

    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(8, 8, 1), nn.GroupNorm(4, 8))


def test_decoder_compilation_covers_every_decoding_vae(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    runner = _runner()
    first, second = _DecoderTree(), _DecoderTree()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=first))
    runner.second_pipe = SimpleNamespace(vae=SimpleNamespace(decoder=second))

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: ("compiled", m, mode)) as compiled:
        runner._compile_vae_decoder()

    assert compiled.call_count == 2
    assert runner.pipe.vae.decoder == ("compiled", first, "default")
    assert runner.second_pipe.vae.decoder == ("compiled", second, "default")


@pytest.mark.parametrize(
    "kwargs, compile_kwargs",
    [
        ({}, {"mode": "default"}),
        ({"static_shapes": True}, {"mode": "default", "dynamic": False}),
    ],
)
def test_decoder_compile_arguments(kwargs, compile_kwargs):
    runner = _runner()
    tree = _DecoderTree()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=tree))

    with mock.patch.object(torch, "compile") as compiled:
        runner._vae_manager.compile_decoders(runner._decoding_vaes(), **kwargs)

    compiled.assert_called_once_with(tree, **compile_kwargs)


def test_hunyuanvideo_compiles_its_decoder_with_static_shapes_in_its_own_layout():
    from xfuser.model_executor.models.runner_models.hunyuan import xFuserHunyuanvideoModel

    runner = object.__new__(xFuserHunyuanvideoModel)
    runner._vae_manager = manager = mock.Mock()
    runner._decoding_vaes = lambda: ["vae"]

    runner._compile_vae_decoder()

    manager.compile_decoders.assert_called_once_with(["vae"], mode="default", static_shapes=True, tile_parallel=True)


def test_hunyuanvideo_15_prepares_its_decoder_for_dynamo():
    hunyuanvideo15_vae = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15")
    from xfuser.model_executor.models.runner_models.hunyuan import _causal_frame_mask, xFuserHunyuanvideo15Model

    upsample = hunyuanvideo15_vae.HunyuanVideo15Upsample(8, 8, add_temporal_upsample=np.bool_(True))
    attention = hunyuanvideo15_vae.HunyuanVideo15AttnBlock(8)
    vae = SimpleNamespace(decoder=nn.Sequential(upsample, attention))
    runner = object.__new__(xFuserHunyuanvideo15Model)
    runner.config = SimpleNamespace(use_tiny_vae=False)
    runner._vae_manager = manager = mock.Mock()
    runner._decoding_vaes = lambda: [vae]

    runner._compile_vae_decoder()

    # Dynamo traces a NumPy bool as a tensor, and the branch on it as data-dependent.
    assert upsample.add_temporal_upsample is True
    assert attention.prepare_causal_attention_mask is _causal_frame_mask
    assert hunyuanvideo15_vae.HunyuanVideo15AttnBlock(8).prepare_causal_attention_mask is not _causal_frame_mask
    manager.compile_decoders.assert_called_once_with(
        [vae], mode="default", nhwc_convs=True, static_shapes=True, tile_parallel=True
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_frame, n_hw, batch_size", [(1, 1, None), (3, 4, None), (5, 6, 2), (31, 9, 1)])
def test_hunyuanvideo_15_causal_frame_mask_matches_diffusers(n_frame, n_hw, batch_size, dtype):
    hunyuanvideo15_vae = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15")
    from xfuser.model_executor.models.runner_models.hunyuan import _causal_frame_mask

    expected = hunyuanvideo15_vae.HunyuanVideo15AttnBlock.prepare_causal_attention_mask(
        n_frame, n_hw, dtype, "cpu", batch_size=batch_size
    )
    mask = _causal_frame_mask(n_frame, n_hw, dtype, "cpu", batch_size=batch_size)

    assert mask.dtype == expected.dtype
    assert torch.equal(mask, expected)


@pytest.mark.parametrize(
    "whole_tiles, tile_parallel, compiles", [(False, True, False), (True, True, True), (True, False, False)]
)
def test_decoder_compilation_under_parallel_vae_takes_only_opted_in_whole_tile_decoders(
    whole_tiles, tile_parallel, compiles
):
    runner = _runner(use_parallel_vae=True)
    runner._vae_decoder_compile_options = lambda: {"tile_parallel": tile_parallel}
    tree = _DecoderTree()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=tree))
    if whole_tiles:
        vae_manager.vae_tile_parallel.mark(
            runner.pipe.vae, ParallelContext(group=None, rank=0, world_size=2, patch_dim=-2)
        )

    with mock.patch.object(torch, "compile", side_effect=lambda m, **kwargs: m) as compiled:
        runner._compile_vae_decoder()

    if compiles:
        # Each rank runs the unchanged decoder on its own tiles; they are exchanged outside it.
        compiled.assert_called_once()
        assert compiled.call_args.args[0] is tree
    else:
        # Without the runner's opt-in for its kind of parallel decode, the decoder stays eager.
        compiled.assert_not_called()
        assert runner.pipe.vae.decoder is tree


@pytest.mark.parametrize("distvae_decoder, compiles", [(True, True), (False, False)])
def test_decoder_compilation_under_parallel_vae_takes_only_distvae(distvae_decoder, compiles):
    runner = _runner(use_parallel_vae=True)
    tree = _DecoderTree()
    # Not marked: the sharded decode, a tile-parallel or a model-specific one.
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=tree))
    if distvae_decoder:
        runner.pipe.vae._xfuser_distvae_decoder = True

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m) as compiled:
        runner._vae_manager.compile_decoders(runner._decoding_vaes(), distvae=True)

    assert compiled.call_count == int(compiles)


@pytest.mark.parametrize("distvae, tile_parallel", [(True, False), (False, True)])
def test_decoder_compilation_under_parallel_vae_takes_each_decode_only_with_its_own_opt_in(distvae, tile_parallel):
    runner = _runner(use_parallel_vae=True)
    distvae_vae = SimpleNamespace(decoder=_DecoderTree(), _xfuser_distvae_decoder=True)
    tile_vae = SimpleNamespace(decoder=_DecoderTree())
    vae_manager.vae_tile_parallel.mark(tile_vae, ParallelContext(group=None, rank=0, world_size=2, patch_dim=-2))

    with mock.patch.object(torch, "compile", side_effect=lambda m, **kwargs: m) as compiled:
        runner._vae_manager.compile_decoders([distvae_vae, tile_vae], distvae=distvae, tile_parallel=tile_parallel)

    expected = distvae_vae if distvae else tile_vae
    assert [call.args[0] for call in compiled.call_args_list] == [expected.decoder]


class _ConfigProbe(nn.Module):
    """Records the compile config each call runs under."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(8, 8, 1)
        self.seen = []

    def forward(self, x):
        import torch._inductor.config as inductor_config

        self.seen.append(
            (
                torch._dynamo.config.enable_p2p_compilation,
                torch._dynamo.config.recompile_limit,
                inductor_config.inplace_buffers,
                os.environ.get("PYTORCH_MIOPEN_SUGGEST_NHWC"),
            )
        )
        return self.conv(x)


@pytest.mark.parametrize("hip", ["7.1.0", None])
def test_distvae_decoder_compiles_under_p2p_compilation_for_its_calls_alone(monkeypatch, hip):
    import torch._inductor.config as inductor_config

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.delenv("PYTORCH_MIOPEN_SUGGEST_NHWC", raising=False)
    runner = _runner(use_parallel_vae=True)
    decoder = _ConfigProbe()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=decoder, _xfuser_distvae_decoder=True))
    before = (
        torch._dynamo.config.enable_p2p_compilation,
        torch._dynamo.config.recompile_limit,
        inductor_config.inplace_buffers,
    )

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m):
        runner._vae_manager.compile_decoders(runner._decoding_vaes(), nhwc_convs=True, distvae=True)
    runner.pipe.vae.decoder(torch.zeros(1, 8, 2, 2, 2))
    with pytest.raises(RuntimeError):
        runner.pipe.vae.decoder(torch.zeros(1, 4, 2, 2, 2))

    # ROCm only: the in-place reduction race of pytorch/pytorch#210212. No NHWC for row bands.
    inplace = before[2] if hip is None else False
    assert decoder.seen == [(True, vae_manager._DISTVAE_RECOMPILE_LIMIT, inplace, None)] * 2
    assert decoder.conv.weight.is_contiguous()
    # Restored after each call, a failed one too, so nothing else compiles under it.
    assert (
        torch._dynamo.config.enable_p2p_compilation,
        torch._dynamo.config.recompile_limit,
        inductor_config.inplace_buffers,
    ) == before


class _InplaceProbe(nn.Module):
    """Records Inductor's ``inplace_buffers`` at each call."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 1)
        self.seen = []

    def forward(self, x):
        import torch._inductor.config as inductor_config

        self.seen.append(inductor_config.inplace_buffers)
        return self.conv(x)


@pytest.mark.parametrize("hip", ["7.1.0", None])
def test_compiled_decoder_runs_without_inplace_buffers_on_rocm(monkeypatch, hip):
    import torch._inductor.config as inductor_config

    monkeypatch.setattr(torch.version, "hip", hip)
    runner = _runner()
    decoder = _InplaceProbe()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=decoder))
    before = inductor_config.inplace_buffers

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m):
        runner._compile_vae_decoder()
    runner.pipe.vae.decoder(torch.zeros(1, 8, 2, 2))
    with pytest.raises(RuntimeError):
        runner.pipe.vae.decoder(torch.zeros(1, 4, 2, 2))

    # ROCm only: the in-place reduction race of pytorch/pytorch#210212.
    assert decoder.seen == [before if hip is None else False] * 2
    # Restored after each call, a failed one too, so nothing else compiles under it.
    assert inductor_config.inplace_buffers == before


@pytest.mark.parametrize(
    "use_parallel_vae, use_torch_compile, compiles_decoder, uses_aiter",
    [
        (False, False, False, True),
        (False, False, True, True),
        (False, True, False, True),
        # The two the torch class is for: DistVAE shards by that type, and
        # Inductor cannot fuse across AITER's custom op.
        (True, False, False, False),
        (False, True, True, False),
    ],
)
def test_which_group_norm_the_run_builds_its_model_with(
    use_parallel_vae, use_torch_compile, compiles_decoder, uses_aiter
):
    runner = _runner(use_parallel_vae=use_parallel_vae, use_torch_compile=use_torch_compile)
    runner._compiles_vae_decoder = lambda: compiles_decoder

    assert runner._uses_aiter_group_norm() is uses_aiter


def test_only_the_runners_that_measured_it_compile_their_decoder():
    from xfuser.model_executor.models.runner_models.flux import (
        xFuserFlux2Klein9BModel,
        xFuserFlux2Model,
        xFuserFluxModel,
    )
    from xfuser.model_executor.models.runner_models.flux3 import xFuserFlux3KleinBaseModel, xFuserFlux3KleinModel
    from xfuser.model_executor.models.runner_models.hunyuan import xFuserHunyuanvideo15Model, xFuserHunyuanvideoModel
    from xfuser.model_executor.models.runner_models.ideogram4 import xFuserIdeogram4Model
    from xfuser.model_executor.models.runner_models.qwen import xFuserQwenImageEditModel, xFuserQwenImageModel
    from xfuser.model_executor.models.runner_models.wan import xFuserWan22TI2VModel
    from xfuser.model_executor.models.runner_models.z_image import xFuserZImageModel

    assert base_model.xFuserModel._compiles_vae_decoder(object()) is False
    assert xFuserZImageModel._compiles_vae_decoder(object()) is True
    assert xFuserFlux2Klein9BModel._compiles_vae_decoder(object()) is True
    diffusers_pipeline = SimpleNamespace(config=SimpleNamespace(pipefusion_parallel_degree=1))
    pipefusion = SimpleNamespace(config=SimpleNamespace(pipefusion_parallel_degree=2))
    assert xFuserFluxModel._compiles_vae_decoder(diffusers_pipeline) is True
    assert xFuserFluxModel._compiles_vae_decoder(pipefusion) is False
    assert xFuserFlux2Model._compiles_vae_decoder(diffusers_pipeline) is True
    assert xFuserFlux2Model._compiles_vae_decoder(pipefusion) is False
    assert xFuserFlux3KleinModel._compiles_vae_decoder(object()) is True
    assert xFuserFlux3KleinBaseModel._compiles_vae_decoder(object()) is True
    assert xFuserIdeogram4Model._compiles_vae_decoder(object()) is True
    assert xFuserWan22TI2VModel._compiles_vae_decoder(object()) is True
    assert xFuserHunyuanvideoModel._compiles_vae_decoder(object()) is True
    assert xFuserHunyuanvideo15Model._compiles_vae_decoder(object()) is True
    assert xFuserQwenImageModel._compiles_vae_decoder(object()) is True
    assert xFuserQwenImageEditModel._compiles_vae_decoder(object()) is True


class _Decoder3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(8, 8, 3)
        self.seen_env = []

    def forward(self, x):
        self.seen_env.append(os.environ.get("PYTORCH_MIOPEN_SUGGEST_NHWC"))
        return self.conv(x)


@pytest.mark.parametrize(
    "hip, preset, env_in_call, channels_last",
    [
        ("7.1.0", None, "1", True),
        # The user's own setting stands, and only 1 turns NHWC on.
        ("7.1.0", "1", "1", True),
        ("7.1.0", "0", "0", False),
        # MIOpen only: elsewhere the decoder compiles as before.
        (None, None, None, False),
    ],
)
def test_nhwc_decoder_compilation(monkeypatch, hip, preset, env_in_call, channels_last):
    runner = _runner()
    decoder = _Decoder3d()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=decoder))
    if preset is None:
        monkeypatch.delenv("PYTORCH_MIOPEN_SUGGEST_NHWC", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_MIOPEN_SUGGEST_NHWC", preset)
    monkeypatch.setattr(torch.version, "hip", hip)

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m) as compile_:
        runner._vae_manager.compile_decoders(runner._decoding_vaes(), nhwc_convs=True)
    compile_.assert_called_once_with(decoder, mode="default")
    assert os.environ.get("PYTORCH_MIOPEN_SUGGEST_NHWC") == preset

    runner.pipe.vae.decoder(torch.zeros(1, 8, 3, 3, 3))

    assert decoder.seen_env == [env_in_call]
    # Only for the call: convolutions outside the decoder keep their layout.
    assert os.environ.get("PYTORCH_MIOPEN_SUGGEST_NHWC") == preset
    assert decoder.conv.weight.is_contiguous(memory_format=torch.channels_last_3d) is channels_last


class _OffloadVAE(diffusers.ModelMixin):
    def __init__(self, conv):
        super().__init__()
        self.decoder = nn.Sequential(conv)

    def decode(self, x):
        return self(x)

    def forward(self, x):
        return self.decoder(x)


class _OffloadPipeline(diffusers.DiffusionPipeline):
    model_cpu_offload_seq = "vae"

    def __init__(self, vae):
        super().__init__()
        self.register_modules(vae=vae)


@pytest.mark.parametrize(
    "conv_type, memory_format, dims", [(nn.Conv2d, torch.channels_last, 2), (nn.Conv3d, torch.channels_last_3d, 3)]
)
@pytest.mark.parametrize("offload", ["sequential", "group", "group-low-cpu-mem", "model", "none"])
@pytest.mark.parametrize("nhwc", [True, False], ids=["nhwc", "nhwc-disabled"])
def test_nhwc_decoder_weight_layout_during_offload_forward(monkeypatch, conv_type, memory_format, dims, offload, nhwc):
    import accelerate
    from diffusers import hooks
    from diffusers.hooks import group_offloading

    cpu = torch.device("cpu")
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    monkeypatch.setattr(vae_manager, "device_arch", lambda: "cpu")
    monkeypatch.setenv("PYTORCH_MIOPEN_SUGGEST_NHWC", "1" if nhwc else "0")
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)

    def apply_cpu_group_offloading(module, *, use_stream, record_stream, offload_type, offload_device=cpu, **kwargs):
        # Diffusers' public setup requires an accelerator for streamed offload.
        # Exercise its actual host snapshots and reload hooks with a CPU stream.
        assert record_stream == use_stream
        config = group_offloading.GroupOffloadingConfig(
            offload_type=group_offloading.GroupOffloadingType(offload_type),
            offload_device=offload_device,
            stream=torch.cpu.Stream() if use_stream else None,
            record_stream=False,
            **kwargs,
        )
        group_offloading._apply_group_offloading(module, config)

    if offload.startswith("group"):
        empty = torch.empty
        transfer = group_offloading.ModuleGroup._transfer_tensor_to_device
        monkeypatch.setattr(hooks, "apply_group_offloading", apply_cpu_group_offloading)
        monkeypatch.setattr(torch.Tensor, "pin_memory", torch.Tensor.clone)
        monkeypatch.setattr(
            torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, pin_memory=False, **kwargs)
        )
        # On a real accelerator .to(onload_device) copies out of Diffusers' per-stream
        # staging buffer; on CPU it is a no-op, so prefetching the next leaf overwrites
        # the active leaf's weights in place unless the mock clones the transfer.
        monkeypatch.setattr(
            group_offloading.ModuleGroup,
            "_transfer_tensor_to_device",
            lambda self, tensor, source_tensor, default_stream: transfer(
                self, tensor, source_tensor.clone(), default_stream
            ),
        )
        monkeypatch.setattr(torch.cpu.Stream, "synchronize", lambda stream: torch.cpu.synchronize(), raising=False)
    elif offload == "sequential":
        # The indexed CPU device supplied by Diffusers converts an Accelerate
        # Parameter into a plain Tensor on reload. Use the unindexed CPU device.
        cpu_offload = accelerate.cpu_offload
        monkeypatch.setattr(
            accelerate, "cpu_offload", lambda module, device, **kwargs: cpu_offload(module, cpu, **kwargs)
        )

    runner = _runner(
        use_torch_compile=True,
        enable_group_cpu_offload=offload.startswith("group"),
        group_offload_low_cpu_mem=offload == "group-low-cpu-mem",
        enable_sequential_cpu_offload=offload == "sequential",
        enable_model_cpu_offload=offload == "model",
    )
    runner._compiles_vae_decoder = lambda: True
    runner._vae_decoder_compile_options = lambda: {"nhwc_convs": True}
    runner._local_onload_device = lambda: cpu
    if conv_type is nn.Conv2d:
        # A real Diffusers encoder/decoder pair keeps streamed leaf offload.
        vae = diffusers.AutoencoderKL(block_out_channels=(8,), latent_channels=4, norm_num_groups=4).eval()
        conv = vae.decoder.conv_in
    else:
        conv = conv_type(4, 4, 3)
        vae = _OffloadVAE(conv)
    runner.pipe = _OffloadPipeline(vae)
    x = torch.ones(1, 4, *([4] * dims))

    def decode():
        output = vae.decode(x)
        return output.sample if conv_type is nn.Conv2d else output

    expected = decode()
    expected_stride = conv.weight.to(memory_format=memory_format if nhwc else torch.contiguous_format).stride()
    seen = []
    conv_forward = conv._conv_forward

    def record_layout(x, weight, bias):
        seen.append((weight.device, weight.stride()))
        return conv_forward(x, weight, bias)

    monkeypatch.setattr(conv, "_conv_forward", record_layout)
    runner._enable_options()
    if offload.startswith("group") and conv_type is nn.Conv2d:
        assert conv._diffusers_hook.get_hook("group_offloading").group.stream is not None
    runner._compile_vae_decoder()
    for _ in range(2):
        if offload == "model":
            runner.pipe.maybe_free_model_hooks()
        torch.testing.assert_close(decode(), expected)

    assert seen == [(cpu, expected_stride)] * 2


def test_nhwc_decoder_clears_the_variable_when_the_call_fails(monkeypatch):
    runner = _runner()
    decoder = _Decoder3d()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=decoder))
    monkeypatch.delenv("PYTORCH_MIOPEN_SUGGEST_NHWC", raising=False)
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m):
        runner._vae_manager.compile_decoders(runner._decoding_vaes(), nhwc_convs=True)

    with pytest.raises(RuntimeError):
        runner.pipe.vae.decoder(torch.zeros(1, 4, 3, 3, 3))

    assert "PYTORCH_MIOPEN_SUGGEST_NHWC" not in os.environ


def test_decoder_compilation_moves_the_eager_encoder_to_aiter_group_norm(monkeypatch):
    class AiterLike(envs._TORCH_GROUPNORM):
        pass

    runner = _runner()
    vae = _two_d_vae()
    runner.pipe = SimpleNamespace(vae=vae)
    monkeypatch.setattr(vae_manager, "aiter_group_norm", lambda: AiterLike)

    with mock.patch.object(torch, "compile", side_effect=lambda m, mode=None: m):
        runner._vae_manager.compile_decoders(runner._decoding_vaes())

    encoder_norms = [type(m) for m in vae.encoder.modules() if isinstance(m, envs._TORCH_GROUPNORM)]
    decoder_norms = [type(m) for m in vae.decoder.modules() if isinstance(m, envs._TORCH_GROUPNORM)]
    assert encoder_norms and set(encoder_norms) == {AiterLike}
    assert decoder_norms and set(decoder_norms) == {envs._TORCH_GROUPNORM}


@pytest.mark.parametrize("offload", ["group", "group-low-mem", "sequential", "pre", "post"])
def test_decoder_compilation_preserves_offloaded_or_hooked_encoder_group_norm(monkeypatch, offload):
    from accelerate import cpu_offload
    from diffusers.hooks import apply_group_offloading

    runner = _runner()
    cpu = torch.device("cpu")
    norm = envs._TORCH_GROUPNORM(2, 4)
    vae = nn.Module()
    vae.encoder = nn.Sequential(norm)
    vae.decoder = nn.Identity()
    if offload in ("group", "group-low-mem"):
        apply_group_offloading(
            vae, onload_device=cpu, offload_type="leaf_level", low_cpu_mem_usage=offload == "group-low-mem"
        )
        assert hasattr(norm, "_diffusers_hook") and norm.weight.device == cpu
    elif offload == "sequential":
        cpu_offload(vae, execution_device=cpu)
        assert hasattr(norm, "_hf_hook") and norm.weight.is_meta
    elif offload == "pre":
        norm.register_forward_pre_hook(lambda *_: None)
    elif offload == "post":
        norm.register_forward_hook(lambda *_: None)

    monkeypatch.setattr(vae_manager, "aiter_group_norm", lambda: envs._TORCH_GROUPNORM)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    runner._vae_manager.compile_decoders([vae])

    assert vae.encoder[0] is norm


def test_decoder_compilation_swaps_encoder_group_norm_under_model_offload(monkeypatch):
    from accelerate import cpu_offload_with_hook

    class AiterLike(envs._TORCH_GROUPNORM):
        pass

    vae = nn.Module()
    vae.encoder = nn.Sequential(envs._TORCH_GROUPNORM(2, 4))
    vae.decoder = nn.Identity()
    cpu_offload_with_hook(vae, execution_device=torch.device("cpu"))
    hook = vae._hf_hook

    monkeypatch.setattr(vae_manager, "aiter_group_norm", lambda: AiterLike)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    _runner()._vae_manager.compile_decoders([vae])

    assert type(vae.encoder[0]) is AiterLike
    assert vae._hf_hook is hook


class _AlreadyCompiled(nn.Module):
    """Stands in for ``torch._dynamo.OptimizedModule``, which is patched to it.

    Building a real one couples the test to Dynamo's constructor, which is not
    what is under test here -- the guard only asks whether the decoder is one.
    """


def test_decoder_compilation_skips_an_already_compiled_decoder():
    runner = _runner()
    already = _AlreadyCompiled()
    runner.pipe = SimpleNamespace(vae=SimpleNamespace(decoder=already))

    with (
        mock.patch.object(torch._dynamo, "OptimizedModule", _AlreadyCompiled),
        mock.patch.object(torch, "compile") as compiled,
    ):
        runner._compile_vae_decoder()

    compiled.assert_not_called()
    assert runner.pipe.vae.decoder is already
