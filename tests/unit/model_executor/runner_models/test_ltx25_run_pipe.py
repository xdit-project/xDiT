"""LTX-2.5's `_run_pipe` with stubbed pipelines: prompt encoding and the decoded video it hands over."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from xfuser.config import xFuserArgs
from xfuser.model_executor.models.runner_models import ltx

_ARGS = {"prompt": "a fox", "seed": 42, "height": 64, "width": 96, "num_frames": 5, "num_inference_steps": 8}


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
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
    model.pipe.encode_prompt = mock.Mock(return_value=("embeds", "mask", None, None))
    model.pipe.audio_vae = SimpleNamespace(dtype=torch.float32, decode=lambda x, return_dict: (x,))
    model.pipe.vocoder = lambda mel: mel
    model.upsample_pipe = mock.Mock(return_value=(torch.zeros(1),))
    model.decode_pipe = mock.Mock(side_effect=decode)
    return model, processor.postprocess_video(decoded, output_type="np")


def test_decoded_video_matches_the_diffusers_numpy_output(stubbed):
    model, expected = stubbed

    out = model._run_pipe(dict(_ARGS))

    assert out.videos[0].frames.dtype == np.float32
    np.testing.assert_array_equal(out.videos[0].frames, expected)


def test_both_stages_share_one_prompt_encoding(stubbed):
    model, _ = stubbed

    model._run_pipe(dict(_ARGS))

    model.pipe.encode_prompt.assert_called_once()
    assert model.pipe.encode_prompt.call_args.args[0] == "a fox"
    assert model.pipe.encode_prompt.call_args.kwargs["do_classifier_free_guidance"] is False
    for stage in model.pipe.call_args_list:
        assert "prompt" not in stage.kwargs
        assert stage.kwargs["prompt_embeds"] == "embeds"
        assert stage.kwargs["prompt_attention_mask"] == "mask"
