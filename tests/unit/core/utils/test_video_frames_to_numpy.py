"""video_frames_to_numpy gives what diffusers' "np" video output gives."""

import numpy as np
import torch
from diffusers.video_processor import VideoProcessor

from xfuser.core.utils.video_utils import video_frames_to_numpy


def test_matches_the_diffusers_numpy_output():
    processor = VideoProcessor(vae_scale_factor=8)
    torch.manual_seed(0)
    decoded = (torch.rand(2, 3, 5, 16, 24) * 2.4 - 1.2).to(torch.bfloat16)  # (B, C, T, H, W), as a VAE decodes

    out = video_frames_to_numpy(processor.postprocess_video(decoded, output_type="pt"))

    expected = processor.postprocess_video(decoded, output_type="np")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, expected)
