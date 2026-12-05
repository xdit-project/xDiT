"""LTX-2.5 hands the decoded video over as the float32 NumPy array diffusers' "np" output gives."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from xfuser.config import xFuserArgs
from xfuser.model_executor.models.runner_models import ltx


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def test_decoded_video_matches_the_diffusers_numpy_output(monkeypatch, tmp_path):
    pytest.importorskip("diffusers.pipelines.ltx2.utils", reason="installed diffusers does not include LTX-2")
    from diffusers.video_processor import VideoProcessor

    monkeypatch.setattr(ltx, "get_device_name", lambda: "cpu")
    model = ltx.xFuserLTX25DistilledVideoModel(xFuserArgs(model="LTX-2.5", task="t2v", output_directory=str(tmp_path)))
    torch.manual_seed(0)
    decoded = (torch.rand(1, 3, 5, 32, 48) * 2.4 - 1.2).to(torch.bfloat16)
    processor = VideoProcessor(vae_scale_factor=32)

    def decode(latents, output_type, **kwargs):
        return (processor.postprocess_video(decoded, output_type=output_type),)

    model.pipe = mock.Mock(return_value=(torch.zeros(1), torch.zeros(1)))
    model.pipe.audio_vae = SimpleNamespace(dtype=torch.float32, decode=lambda x, return_dict: (x,))
    model.pipe.vocoder = lambda mel: mel
    model.upsample_pipe = mock.Mock(return_value=(torch.zeros(1),))
    model.decode_pipe = mock.Mock(side_effect=decode)

    out = model._run_pipe(
        {"prompt": "a fox", "seed": 42, "height": 64, "width": 96, "num_frames": 5, "num_inference_steps": 8}
    )

    expected = processor.postprocess_video(decoded, output_type="np")
    assert out.videos[0].frames.dtype == np.float32
    np.testing.assert_array_equal(out.videos[0].frames, expected)
