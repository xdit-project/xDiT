from types import SimpleNamespace

import pytest

from xfuser import xFuserArgs
from xfuser.config.args import FlexibleArgumentParser
from xfuser.model_executor.models.runner_models import flux
from xfuser.model_executor.models.runner_models.flux import (
    xFuserFluxKontextModel,
    xFuserFluxModel,
)


def _runner(model_cls):
    model = object.__new__(model_cls)
    model.config = SimpleNamespace(batch_size=None)
    model.pipe = lambda **kwargs: SimpleNamespace(images=["image"])
    model._make_generator = lambda seed: None
    return model


def _input_args(size: int) -> dict:
    return {
        "height": size,
        "width": size,
        "prompt": "a cat",
        "image": None,
        "max_area": None,
        "num_inference_steps": 4,
        "guidance_scale": 3.5,
        "max_sequence_length": 512,
        "seed": 42,
    }


@pytest.mark.parametrize("model_cls", [xFuserFluxModel, xFuserFluxKontextModel])
@pytest.mark.parametrize(
    ("ulysses_degree", "size"),
    [
        (3, 1056),  # 66 token rows: divisible by 3, unlike the 1024 default
        (2, 1040),  # 65 token rows: the transformer pads the token sequence
    ],
)
def test_ulysses_runs_record_the_requested_size(monkeypatch, flux_runtime_state, model_cls, ulysses_degree, size):
    state = flux_runtime_state(sp_degree=ulysses_degree)
    monkeypatch.setattr(flux, "get_runtime_state", lambda: state)
    monkeypatch.setattr(flux, "get_pipeline_parallel_world_size", lambda: 1)

    output = _runner(model_cls)._run_pipe(_input_args(size))

    assert output.images == ["image"]
    assert (state.input_config.height, state.input_config.width) == (size, size)
    assert state.pp_patches_height is None  # the token sequence is sharded by the transformer, not by row patches


@pytest.fixture
def single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


@pytest.mark.parametrize("cache_flags", [("--cache_method", "teacache"), ("--use_teacache",)])
def test_flux1_rejects_teacache_with_block_level_group_offload(single_process, tmp_path, cache_flags):
    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    config = xFuserArgs.from_cli_args(
        parser.parse_args(
            [
                "--model",
                "FLUX.1-dev",
                "--output_directory",
                str(tmp_path),
                "--enable_group_cpu_offload",
                "--use_torch_compile",
                *cache_flags,
            ]
        )
    )

    with pytest.raises(ValueError, match=r"TeaCache.*block-level.*--enable_group_cpu_offload"):
        xFuserFluxModel(config)


@pytest.mark.parametrize("group_offload", [False, True], ids=["no-offload", "leaf-level"])
def test_flux1_accepts_teacache_without_block_level_group_offload(single_process, tmp_path, monkeypatch, group_offload):
    if group_offload:
        monkeypatch.setattr(xFuserFluxModel, "_block_level_offload_components", lambda self: [])
    config = xFuserArgs(
        model="FLUX.1-dev",
        output_directory=str(tmp_path),
        cache_method="teacache",
        enable_group_cpu_offload=group_offload,
    )

    assert xFuserFluxModel(config).pipe is None


@pytest.mark.parametrize(
    ("model_cls", "model"),
    [
        (flux.xFuserFlux2Model, "FLUX.2-dev"),
        (flux.xFuserFlux2Klein9BModel, "FLUX.2-klein-9B"),
        (flux.xFuserFlux2Klein4BModel, "FLUX.2-klein-4B"),
    ],
)
def test_flux2_pipefusion_accepts_parallel_vae(single_process, tmp_path, model_cls, model):
    # With --use_parallel_vae the wrapper broadcasts the latents and decodes on every
    # pipeline stage, the same path FLUX.1 PipeFusion already uses. Last-stage-only
    # decode is the non-parallel branch.
    runner = model_cls(
        xFuserArgs(
            model=model,
            pipefusion_parallel_degree=2,
            use_parallel_vae=True,
            output_directory=str(tmp_path),
        )
    )

    assert runner.config.pipefusion_parallel_degree == 2
    assert runner.config.use_parallel_vae is True


@pytest.mark.parametrize(
    "model_cls",
    [flux.xFuserFlux2Klein9BModel, flux.xFuserFlux2Klein4BModel],
)
def test_klein_compiles_the_text_encoder_but_offloads_it_leaf_level(model_cls):
    """Compilation reaches the encoder's nested blocks; block-level grouping does not.

    Klein declares its text-encoder blocks at ``model.layers``, which group
    offload only reaches by recursing, so the two policies name different
    components.
    """
    runner = object.__new__(model_cls)

    assert "text_encoder" in runner._get_compiled_pipe_components()
    assert runner._block_level_offload_components() == ["transformer"]
    assert model_cls.settings.fsdp_strategy["text_encoder"]["wrap_attrs"] == ["model.layers"]
