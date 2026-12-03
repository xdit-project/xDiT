from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from xfuser import xFuserArgs
from xfuser.model_executor.models.runner_models import magi2
from xfuser.model_executor.pipelines.pipeline_magi2 import Magi2RunOptions


def _model(tmp_path, **kwargs):
    kwargs.setdefault("num_iterations", 1)
    return magi2.xFuserMagi2PreviewModel(xFuserArgs(output_directory=str(tmp_path), **kwargs))


@pytest.mark.parametrize(
    "option", ["ring_degree", "data_parallel_degree", "pipefusion_parallel_degree", "fully_shard_degree"]
)
def test_unimplemented_parallel_layout_is_refused_before_loading(tmp_path, option):
    with pytest.raises(ValueError, match=option):
        _model(tmp_path, **{option: 2})


@pytest.mark.parametrize("backend", ["SDPA", "SDPA_FLASH"])
def test_generic_attention_cannot_silently_replace_native_sink_semantics(tmp_path, backend):
    with pytest.raises(ValueError, match="sink/varlen"):
        _model(tmp_path, attention_backend=backend)


@pytest.mark.parametrize("option", ["use_cfg_parallel", "use_vae_channels_last_format"])
def test_generic_cfg_and_vae_layout_options_do_not_override_native_semantics(tmp_path, option):
    with pytest.raises(ValueError, match=option):
        _model(tmp_path, **{option: True})


def test_landscape_defaults_map_250_input_frames_to_ten_seconds(tmp_path):
    model = _model(tmp_path)
    args = model.preprocess_args({"prompt": ["hello"]})
    assert (args["width"], args["height"], args["num_frames"]) == (896, 512, 250)
    with pytest.raises(ValueError, match="10-second"):
        model.preprocess_args({"prompt": "hello", "num_frames": 249})


def test_explicit_tasks_are_validated_and_i2v_requires_a_valid_image(tmp_path):
    with pytest.raises(ValueError, match="Supported tasks"):
        _model(tmp_path, task="refine")
    model = _model(tmp_path, task="i2v")
    with pytest.raises(ValueError, match="requires one"):
        model.preprocess_args({"prompt": "hello"})
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="valid image"):
        model.preprocess_args({"prompt": "hello", "input_images": [str(image_path)]})
    magi2.Image.new("RGB", (16, 16)).save(image_path)
    args = model.preprocess_args({"prompt": "hello", "input_images": [str(image_path)]})
    assert args["input_images"] == [str(image_path)]


def test_smoke_dimensions_and_primary_nfe_are_preserved(tmp_path):
    model = _model(tmp_path)
    args = model.preprocess_args({"prompt": "hello", "width": 448, "height": 256, "num_inference_steps": 1})
    assert (args["width"], args["height"], args["num_inference_steps"]) == (448, 256, 1)
    with pytest.raises(ValueError, match="guidance_scale"):
        model.preprocess_args({"prompt": "hello", "guidance_scale": 2.0})


def test_refiner_options_fail_before_loading_when_native_config_disables_refiner(monkeypatch, tmp_path):
    model = _model(tmp_path, ulysses_degree=4)
    monkeypatch.setenv("MAGI2_CONFIG", str(tmp_path / "native.json"))
    monkeypatch.setattr(magi2.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(magi2.torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(
        magi2,
        "load_native_config",
        lambda *_args: SimpleNamespace(evaluation_config=SimpleNamespace(use_magi2_refiner=False)),
    )
    monkeypatch.setattr(magi2, "load_run_options", lambda: Magi2RunOptions(refiner_width=896, refiner_height=512))
    with pytest.raises(ValueError, match="use_magi2_refiner"):
        model.initialize(model.preprocess_args({"prompt": "hello"}))


def test_native_facade_outputs_are_owned_by_global_rank_zero_without_reencoding(monkeypatch, tmp_path):
    model = _model(tmp_path)
    video = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    calls = []

    def run_offline(**kwargs):
        calls.append(kwargs)
        kwargs["save_path_prefix"].with_suffix(".mp4").write_bytes(b"native audiovisual artifact")

    def read_output(prefix):
        return prefix.with_suffix(".mp4"), video

    model.pipe = SimpleNamespace(run_offline=run_offline, read_output=read_output)
    model.native_config = SimpleNamespace(
        engine_config=SimpleNamespace(seed=42), evaluation_config=SimpleNamespace(use_magi2_refiner=True)
    )
    model.run_options = Magi2RunOptions()
    group = SimpleNamespace(rank=0, broadcast_object=lambda value: value, barrier=lambda: None)
    monkeypatch.setattr(magi2, "get_world_group", lambda: group)
    monkeypatch.setattr(magi2.torch.cuda, "synchronize", lambda: None)
    output, timings = model.run(model.preprocess_args({"prompt": "hello"}))
    assert len(timings) == 1
    assert output.videos[0] is video
    assert calls[0]["seconds"] == 10.0
    assert (calls[0]["preview_width"], calls[0]["preview_height"]) == (896, 512)
    assert (calls[0]["refiner_width"], calls[0]["refiner_height"]) == (1920, 1088)
    assert "magi2_refiner_num_inference_steps" not in calls[0]
    path = Path(output.native_video_path)
    model.save_output(output)
    assert path.read_bytes() == b"native audiovisual artifact"


def test_native_output_failure_is_not_reported_as_success(monkeypatch, tmp_path):
    model = _model(tmp_path)
    model.native_config = SimpleNamespace(
        engine_config=SimpleNamespace(seed=42), evaluation_config=SimpleNamespace(use_magi2_refiner=False)
    )
    model.run_options = Magi2RunOptions()

    def read_output(_prefix):
        raise FileNotFoundError("missing native result")

    model.pipe = SimpleNamespace(run_offline=lambda **_kwargs: None, read_output=read_output)
    monkeypatch.setattr(
        magi2,
        "get_world_group",
        lambda: SimpleNamespace(
            rank=0,
            broadcast_object=lambda value: value,
            barrier=lambda: None,
        ),
    )
    monkeypatch.setattr(magi2.torch.cuda, "synchronize", lambda: None)
    with pytest.raises(RuntimeError, match="missing native result"):
        model.run(model.preprocess_args({"prompt": "hello"}))
