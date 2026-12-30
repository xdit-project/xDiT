"""Offline checks for the image + speech CLI contract."""

import copy
import wave

import numpy as np
import pytest
from PIL import Image

from xfuser.config import xFuserArgs
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def _rank(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _runner(tmp_path, variant="Lite-distill", **kwargs):
    name = f"Kandinsky-S2V-1.0-{variant}"
    return MODEL_REGISTRY[name](xFuserArgs(model=name, output_directory=str(tmp_path), **kwargs))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"input_images": []}, "exactly one"),
        ({"input_images": ["a", "b"]}, "exactly one"),
        ({"input_audio": None}, "speech file"),
        ({"prompt": ["a", "b"]}, "single prompt"),
        ({"negative_prompt": ["blur"]}, "no negative prompt"),
        ({"guidance_scale": 4.0}, "guidance_scale"),
        ({"num_frames": 100}, "num_frames"),
        ({"height": 512}, "height and width"),
        ({"width": 513, "height": 512}, "multiples of 16"),
        ({"num_inference_steps": 0}, "denoising step"),
    ],
)
def test_invalid_requests_fail_before_loading_media(tmp_path, kwargs, message):
    args = {"input_images": ["image.png"], "input_audio": "speech.wav", **kwargs}
    with pytest.raises(ValueError, match=message):
        _runner(tmp_path).preprocess_args(args)


@pytest.mark.parametrize("negative", [[], [""], ["  "], ["blur", "noise"]])
def test_base_rejects_invalid_negative_prompt_before_loading_media(tmp_path, negative):
    args = {"input_images": ["ref.png"], "input_audio": "speech.wav", "negative_prompt": negative}
    with pytest.raises(ValueError, match="negative prompt"):
        _runner(tmp_path, "Lite").preprocess_args(args)


@pytest.mark.parametrize("call", ["preprocess_args", "run", "profile"])
def test_frame_rate_is_refused_although_the_runner_has_its_own_checks(tmp_path, call):
    """It saves at 25 fps. Its `_validate_args` replaces the shared one."""
    args = {"input_images": ["ref.png"], "input_audio": "speech.wav", "frame_rate": 12.0}
    with pytest.raises(ValueError, match="does not support --frame_rate 12"):
        getattr(_runner(tmp_path), call)(args)


def test_unsupported_dataset_is_rejected_before_opening_csv(tmp_path):
    with pytest.raises(ValueError, match="dataset"):
        _runner(tmp_path).preprocess_args({"dataset_path": str(tmp_path / "missing.csv")})


def test_lite_and_pro_have_different_head_counts(tmp_path):
    with pytest.raises(ValueError, match="ulysses_degree"):
        _runner(tmp_path, ulysses_degree=8)
    _runner(tmp_path, "Pro", ulysses_degree=8)
    with pytest.raises(ValueError, match="latent frames"):
        _runner(tmp_path, "Pro", ring_degree=3)


def test_cfg_parallel_needs_two_predictions(tmp_path):
    with pytest.raises(ValueError, match="use_cfg_parallel"):
        _runner(tmp_path, "Pro-distill", use_cfg_parallel=True)
    model = _runner(tmp_path, "Lite", use_cfg_parallel=True)
    with pytest.raises(ValueError, match="guidance_scale"):
        model.preprocess_args({"input_images": ["ref.png"], "input_audio": "speech.wav", "guidance_scale": 1})


@pytest.mark.parametrize("variant", ["Lite", "Lite-distill", "Pro", "Pro-distill"])
def test_speech_duration_and_reference_aspect_drive_the_request(tmp_path, variant):
    pytest.importorskip("diffusers.modular_pipelines.kandinsky_s2v.modular_pipeline")
    pytest.importorskip("librosa")
    with wave.open(str(tmp_path / "speech.wav"), "wb") as stream:
        stream.setparams((2, 2, 8000, 0, "NONE", ""))
        stream.writeframes(np.full((8000, 2), 4096, dtype="<i2").tobytes())
    Image.new("RGB", (240, 360)).save(tmp_path / "image.png")
    model = _runner(tmp_path, variant)
    args = model.preprocess_args(
        {
            "input_images": [str(tmp_path / "image.png")],
            "input_audio": str(tmp_path / "speech.wav"),
            "prompt": ["talking"],
        }
    )
    assert (args["height"], args["width"]) == (768, 512)
    assert args["prompt"] == "talking"
    assert copy.deepcopy(args)["input_audio"] is args["input_audio"]
    samples = np.frombuffer(args["input_audio"], dtype=np.float32)
    assert samples.shape == (16000,)
    np.testing.assert_allclose(samples[200:-200], 0.125, atol=1e-4)
