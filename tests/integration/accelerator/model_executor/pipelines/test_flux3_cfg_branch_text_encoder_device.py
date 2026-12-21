"""FLUX.3's text-encoder step under CFG parallel on one device, in bf16: each CFG rank's view, with the group stubbed.

The text each transformer call receives, and the latents of the call, must be bit for bit those of the stock
step under the same stubbed CFG group.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.modular_pipelines.flux3.encoders", reason="installed diffusers has no FLUX.3")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3-VL", allow_module_level=True)

from diffusers.guiders import ClassifierFreeGuidance  # noqa: E402

from tests.integration.flux3_cfg_text_pipeline import generate, tiny_pipeline  # noqa: E402
from xfuser.model_executor.pipelines import guiders  # noqa: E402
from xfuser.model_executor.pipelines.pipeline_flux3 import split_cfg_branches  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_computes_the_stock_steps_bits(monkeypatch, rank):
    monkeypatch.setattr(guiders, "get_classifier_free_guidance_world_size", lambda: 2)
    monkeypatch.setattr(guiders, "get_classifier_free_guidance_rank", lambda: rank)
    # The other rank's prediction: this rank's own, so a call runs on one device.
    monkeypatch.setattr(
        guiders, "get_cfg_group", lambda: SimpleNamespace(all_gather=lambda tensor, separate_tensors: [tensor, tensor])
    )

    def pipeline():
        pipe = tiny_pipeline(torch.device("cuda"), torch.bfloat16, ClassifierFreeGuidance(guidance_scale=3.5))
        pipe.update_components(guider=guiders.xFuserCFGParallelGuidance.from_config(pipe.guider.config))
        return pipe

    stock_latents, stock_encodes, stock_texts = generate(pipeline())
    pipe = pipeline()
    split_cfg_branches(pipe)
    latents, encodes, texts = generate(pipe)

    assert (stock_encodes, encodes) == (2, 1)
    assert len(texts) == len(stock_texts) == 3
    assert all(torch.equal(actual, expected) for actual, expected in zip(texts, stock_texts))
    assert torch.equal(latents, stock_latents) and torch.isfinite(latents).all()
