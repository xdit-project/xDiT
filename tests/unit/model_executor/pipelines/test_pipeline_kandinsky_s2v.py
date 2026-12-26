"""The two CFG ranks must select different text embeddings but use the same guided prediction."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.modular_pipelines.kandinsky_s2v.modular_pipeline")

from xfuser.model_executor.pipelines import pipeline_kandinsky_s2v as s2v  # noqa: E402


@pytest.mark.parametrize("rank", [0, 1])
def test_cfg_rank_matches_serial_guidance(rank, monkeypatch):
    positive = torch.tensor([2.0, -0.5])
    negative = torch.tensor([-1.0, 0.25])
    predictions = [positive, negative]

    def gather(local, separate_tensors):
        assert separate_tensors
        torch.testing.assert_close(local, predictions[rank])
        return predictions

    monkeypatch.setattr(s2v, "get_classifier_free_guidance_rank", lambda: rank)
    monkeypatch.setattr(s2v, "get_cfg_group", lambda: SimpleNamespace(all_gather=gather))
    guider = s2v.xFuserKandinskyS2VGuidance(guidance_scale=3.0)
    guider.set_state(step=0, num_inference_steps=49, timestep=torch.tensor([1000]))
    (branch,) = guider.prepare_inputs({"text": (positive, negative)})
    branch.noise_pred = branch.text
    expected = s2v.ClassifierFreeGuidance(guidance_scale=3.0).forward(positive, negative)
    torch.testing.assert_close(guider([branch]).pred, expected.pred)
