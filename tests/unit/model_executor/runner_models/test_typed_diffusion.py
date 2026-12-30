"""DiffusionOutput to typed outputs, and the default v2 path of a flag-based runner."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from xfuser.interface.request import GenerationRequest
from xfuser.model_executor.models.runner_models.base_model import DiffusionOutput
from xfuser.model_executor.models.runner_models.interface_model import TypedDiffusionModel, generation_interface


def test_one_image_and_one_video_keep_plain_names():
    image = DiffusionOutput(images=[Image.new("RGB", (4, 4))], pipe_args={}).to_model_output()
    video = DiffusionOutput(videos=np.zeros((3, 4, 4, 3)), pipe_args={}).to_model_output(fps=12)

    assert [item.name for item in image] == ["image"]
    assert [(item.name, item.fps) for item in video] == [("video", 12)]


def test_uint8_video_tensors_stay_uint8():
    frames = torch.full((3, 4, 4, 3), 200, dtype=torch.uint8)
    video = DiffusionOutput(videos=[frames], pipe_args={}).to_model_output(fps=24).get("video")
    assert video.frames.dtype == np.uint8 and video.frames.max() == 200


def test_one_video_with_one_audio_tensor_keeps_its_channels_together():
    output = DiffusionOutput(videos=np.zeros((3, 4, 4, 3)), pipe_args={})
    output.audio = torch.zeros(2, 80)
    output.audio_sample_rate = 16000

    items = output.to_model_output(fps=24)

    assert [item.name for item in items] == ["video", "audio"]
    assert np.asarray(items.get("audio").samples).shape == (2, 80)


def test_several_videos_with_audio_get_indexed_names():
    output = DiffusionOutput(videos=np.zeros((2, 3, 4, 4, 3)), pipe_args={})
    output.audio = [torch.zeros(1, 80), torch.ones(1, 80)]
    output.audio_sample_rate = 16000

    items = output.to_model_output(fps=24)

    assert [item.name for item in items] == ["video_0", "video_1", "audio_0", "audio_1"]
    assert items.get("audio_1").sample_rate == 16000
    assert np.asarray(items.get("audio_1").samples).max() == 1.0


class _Runner:
    """Stands in for an xFuserModel runner: records what the flag path receives."""

    settings = SimpleNamespace(fps=16)

    def __init__(self):
        self.config = SimpleNamespace(seed=42, prompt=None, height=480, width=832)
        self.calls = []

    def preprocess_args(self, args):
        return dict(args, num_inference_steps=args.get("num_inference_steps") or 50)

    def prepare_run(self, args):
        self.calls.append(("prepare", args["height"], args["width"]))

    def _run_pipe(self, args):
        self.calls.append(("run", args["prompt"], args["seed"], args["num_inference_steps"], args["height"]))
        return DiffusionOutput(videos=np.zeros((2, 2, 2, 3)), pipe_args=args)


class _TypedRunner(TypedDiffusionModel, _Runner):
    interface = generation_interface("Test generator.", "video")

    def __init__(self):
        _Runner.__init__(self)


def test_generation_request_runs_the_flag_path():
    runner = _TypedRunner()
    request = GenerationRequest.parse({"prompt": "a boat", "height": 256, "seed": 7})

    output = runner.infer(request)

    assert runner.calls == [("prepare", 256, 832), ("run", "a boat", 7, 50, 256)]
    assert [(item.name, item.fps) for item in output] == [("video", 16)]


@pytest.mark.parametrize("kind", ["image", "video"])
def test_joined_outputs_keep_their_own_arguments(kind):
    """A rank or a batch without output gives none of the items, so its arguments must not reach the next one's."""
    field = kind + "s"
    batches = [([], "a"), (["b0", "b1"], "b"), (None, "c"), (["d0"], "d")]
    outputs = [DiffusionOutput(**{field: items}, pipe_args={"prompt": prompt}) for items, prompt in batches]
    joined = DiffusionOutput.from_outputs(outputs, kind)
    assert [(item, args["prompt"]) for item, args in joined.get_outputs()] == [("b0", "b"), ("b1", "b"), ("d0", "d")]
    assert list(DiffusionOutput.from_outputs(outputs[:1], kind).get_outputs()) == []
