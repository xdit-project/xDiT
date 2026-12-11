"""MAGI-2 Preview request handling at the optional upstream pipeline boundary."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _cuda_runner_names(monkeypatch):
    """On ROCm these names select runner_models/magi2.py; these tests are about the CUDA runner on any platform."""
    from xfuser.model_executor.models.runner_models import magi2_usp
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    for name, cls in {
        "MAGI-2-preview": magi2_usp.xFuserMagi2PreviewUSPModel,
        "sand-ai/MAGI-2-preview": magi2_usp.xFuserMagi2PreviewUSPModel,
        "MAGI-2-preview-1080p": magi2_usp.xFuserMagi2RefinedModel,
    }.items():
        monkeypatch.setitem(MODEL_REGISTRY, name, cls)


def test_runner_applies_guidance_and_resets_the_negative_prompt(monkeypatch, tmp_path):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model_name = "sand-ai/MAGI-2-preview"
    runner = MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, output_directory=str(tmp_path)))
    requests = []
    engine = SimpleNamespace(cfg_config=SimpleNamespace())

    def evaluate(**kwargs):
        requests.append((kwargs, engine.negative_prompt, engine.cfg_config.audio_txt_guidance_scale))
        return np.zeros((2, 4, 4, 3), dtype="uint8"), np.ones((5, 2), dtype="float32")

    engine.evaluate = evaluate
    runner.pipe = SimpleNamespace(evaluator=SimpleNamespace(inference_engine=engine))
    runner._default_negative_prompt = "checkpoint default"
    args = runner.preprocess_args({"prompt": ["a fox"], "seed": 42, "negative_prompt": "fog", "guidance_scale_2": 6.5})
    output = runner._run_pipe(args)
    runner._run_pipe(args | {"negative_prompt": None})

    assert requests[0][0] == {
        "prompt": "a fox",
        "image": None,
        "seconds": 10.0,
        "preview_width": 896,
        "preview_height": 512,
        "br_num_inference_steps": 100,
    }
    assert requests[0][1:] == ("fog", 6.5)
    assert requests[1][1] == "checkpoint default"
    assert output.audio.shape == (5, 2)
    assert output.videos[0].shape == (2, 4, 4, 3)
    with pytest.raises(ValueError, match="125"):
        runner.preprocess_args({"prompt": ["a fox"], "num_frames": 77})


@pytest.mark.parametrize("pipeline_fails", [False, True])
@pytest.mark.parametrize(("resolution", "width", "height"), [("272p", 448, 256), ("540p", 896, 512)])
def test_example_tears_down_collectively_only_after_success(
    monkeypatch, tmp_path, pipeline_fails, resolution, width, height
):
    import sys
    from unittest.mock import Mock

    from examples import magi2_preview_usp
    from xfuser.core import distributed

    collectives = Mock()
    pipeline = Mock()
    if pipeline_fails:
        pipeline.run_offline.side_effect = RuntimeError("VAE decode failed")

    entry = SimpleNamespace(RESOLUTION_PRESETS={"272p": {"pw": 448, "ph": 256}, "540p": {"pw": 896, "ph": 512}})
    monkeypatch.setitem(sys.modules, "inference.pipeline.entry", entry)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        ["magi2_preview_usp", "--resolution", resolution, "--prompt", "a fox", "--output", str(tmp_path / "fox")],
    )
    monkeypatch.setattr(distributed, "init_distributed_environment", Mock())
    monkeypatch.setattr(distributed, "initialize_model_parallel", Mock())
    factory = SimpleNamespace(load_preview_pipeline=Mock(return_value=pipeline))
    monkeypatch.setitem(sys.modules, "xfuser.model_executor.models.customized.magi2", factory)
    monkeypatch.setattr(magi2_preview_usp, "dist", collectives)
    monkeypatch.setattr(magi2_preview_usp, "torch", Mock())

    if pipeline_fails:
        with pytest.raises(RuntimeError, match="VAE decode failed"):
            magi2_preview_usp.main()
        collectives.barrier.assert_not_called()
        collectives.destroy_process_group.assert_not_called()
    else:
        magi2_preview_usp.main()
        collectives.barrier.assert_called_once_with()
        collectives.destroy_process_group.assert_called_once_with()
        assert pipeline.run_offline.call_args.kwargs["preview_width"] == width
        assert pipeline.run_offline.call_args.kwargs["preview_height"] == height
    factory.load_preview_pipeline.assert_called_once_with(1, resolution=resolution)


@pytest.mark.parametrize(
    ("model_name", "native_config", "expected_frames"),
    [
        ("sand-ai/MAGI-2-preview", None, 125),
        ("sand-ai/MAGI-2-preview", "native.json", 125),
        ("MAGI-2-preview", None, 125),
        ("MAGI-2-preview", "native.json", 125),
        ("MAGI-2-preview-1080p", "native.json", 249),
    ],
)
def test_model_alias_uses_usp_independent_of_native_configuration(
    monkeypatch, tmp_path, model_name, native_config, expected_frames
):
    from xfuser import xFuserArgs
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    if native_config:
        monkeypatch.setenv("MAGI2_CONFIG", native_config)
    else:
        monkeypatch.delenv("MAGI2_CONFIG", raising=False)
    config = xFuserArgs(model=model_name, output_directory=str(tmp_path))
    runner = xFuserModelRunner._select_model(None, model_name, config)
    assert runner.preprocess_args({"prompt": "a fox"})["num_frames"] == expected_frames


@pytest.mark.parametrize("model_name", ["MAGI-2-native", "MAGI-2-Preview"])
def test_removed_native_model_aliases_are_not_registered(monkeypatch, tmp_path, model_name):
    from xfuser import xFuserArgs
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = xFuserArgs(model=model_name, output_directory=str(tmp_path))
    with pytest.raises(ValueError, match="not found in registry"):
        xFuserModelRunner._select_model(None, model_name, config)


@pytest.mark.parametrize("written", ["muxed", "leftover_wav", "empty", "missing"])
def test_save_output_propagates_native_file_failures(monkeypatch, tmp_path, written):
    from pathlib import Path

    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    name = "MAGI-2-preview"
    runner = MODEL_REGISTRY[name](xFuserArgs(model=name, output_directory=str(tmp_path)))
    video = np.zeros((2, 4, 4, 3), dtype="uint8")
    audio = np.ones((5, 2), dtype="float32")

    def save(_video, prefix, **_kwargs):
        if written != "missing":
            Path(f"{prefix}.mp4").write_bytes(b"" if written == "empty" else b"sample")

    def mux(prefix, _audio, _sample_rate):
        if written == "leftover_wav":
            Path(f"{prefix}_audio.wav").write_bytes(b"audio")

    runner.pipe = SimpleNamespace(
        evaluator=SimpleNamespace(
            _save_video=save,
            _mux_audio=mux,
            inference_engine=SimpleNamespace(audio_vae=SimpleNamespace(sample_rate=44100)),
        )
    )
    output = SimpleNamespace(audio=audio, get_outputs=lambda: [(video, {"width": 4, "height": 4})])
    if written == "muxed":
        runner.save_output(output)
        assert next(tmp_path.glob("*.mp4")).read_bytes() == b"sample"
    else:
        with pytest.raises(RuntimeError, match="failed to mux" if written == "leftover_wav" else "nonempty video"):
            runner.save_output(output)
