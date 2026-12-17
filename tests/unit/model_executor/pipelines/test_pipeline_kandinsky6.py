"""What each CFG rank of the Kandinsky 6 pipeline hands the stock pipeline, and how the branches mix.

CPU only: the stock ``__call__`` is replaced by a recorder that calls the transformer once,
as one denoising step of a guidance-free run does.
"""

import pytest

pytest.importorskip("diffusers.pipelines.kandinsky6")

import torch  # noqa: E402
from diffusers import Kandinsky6TI2VAPipeline  # noqa: E402

from xfuser.model_executor.pipelines import pipeline_kandinsky6  # noqa: E402
from xfuser.model_executor.pipelines.pipeline_kandinsky6 import xFuserKandinsky6TI2VAPipeline  # noqa: E402

UNCOND = (torch.tensor([1.0, 2.0]), torch.tensor([10.0]))
COND = (torch.tensor([3.0, 5.0]), torch.tensor([14.0]))


class _Transformer(torch.nn.Module):
    """Returns this rank's branch prediction (video, audio), as the transformer with return_dict=False."""

    def __init__(self, prediction):
        super().__init__()
        self.prediction = prediction

    def forward(self):
        return self.prediction


class _CfgGroup:
    def all_gather(self, tensor, separate_tensors):
        assert separate_tensors
        # Rank 0 holds the unconditional branch, rank 1 the conditional one.
        index = next(i for i, branch in enumerate((UNCOND, COND)) if any(tensor is t for t in branch))
        other = (UNCOND, COND)[1 - index]
        position = next(i for i, t in enumerate((UNCOND, COND)[index]) if t is tensor)
        gathered = [None, None]
        gathered[index], gathered[1 - index] = tensor, other[position]
        return gathered


def _stock_call(
    self,
    prompt=None,
    image=None,
    negative_prompt=None,
    guidance_scale=5.0,
    prompt_embeds=None,
    pooled_prompt_embeds=None,
    negative_prompt_embeds=None,
    negative_pooled_prompt_embeds=None,
    expand_prompts=False,
):
    self.recorded = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=guidance_scale,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
    )
    return self.transformer()


def _pipeline(monkeypatch, rank, world_size=2):
    monkeypatch.setattr(Kandinsky6TI2VAPipeline, "__call__", _stock_call)
    monkeypatch.setattr(pipeline_kandinsky6, "get_classifier_free_guidance_world_size", lambda: world_size)
    monkeypatch.setattr(pipeline_kandinsky6, "get_classifier_free_guidance_rank", lambda: rank)
    monkeypatch.setattr(pipeline_kandinsky6, "get_cfg_group", _CfgGroup)
    pipe = object.__new__(xFuserKandinsky6TI2VAPipeline)
    object.__setattr__(pipe, "transformer", _Transformer((UNCOND, COND)[rank]))
    return pipe


@pytest.mark.parametrize("rank", [0, 1])
def test_both_ranks_take_the_same_mixed_step(monkeypatch, rank):
    pipe = _pipeline(monkeypatch, rank)

    video, audio = pipe(prompt="a fox", guidance_scale=4.0)

    # uncond + 4 * (cond - uncond), per output, as the stock pipeline mixes them.
    assert torch.equal(video, torch.tensor([9.0, 14.0]))
    assert torch.equal(audio, torch.tensor([26.0]))
    assert pipe.recorded["guidance_scale"] == 1.0
    assert pipe.recorded["negative_prompt"] is None


def test_the_unconditional_rank_conditions_on_the_default_negative_prompt(monkeypatch):
    pipe = _pipeline(monkeypatch, rank=0)

    pipe(prompt=["a fox", "a cat"], guidance_scale=4.0)

    negative = xFuserKandinsky6TI2VAPipeline._DEFAULT_NEGATIVE_PROMPT
    assert pipe.recorded["prompt"] == [negative, negative]


def test_the_unconditional_rank_conditions_on_the_given_negative_prompt(monkeypatch):
    pipe = _pipeline(monkeypatch, rank=0)

    pipe(prompt="a fox", negative_prompt="blurry", guidance_scale=4.0)

    assert pipe.recorded["prompt"] == ["blurry"]


def test_the_conditional_rank_keeps_the_prompt(monkeypatch):
    pipe = _pipeline(monkeypatch, rank=1)

    pipe(prompt="a fox", negative_prompt="blurry", guidance_scale=4.0)

    assert pipe.recorded["prompt"] == "a fox"


def test_the_unconditional_rank_takes_the_negative_embeddings(monkeypatch):
    pipe = _pipeline(monkeypatch, rank=0)
    embeds = {name: torch.full((1, 2), float(i)) for i, name in enumerate(("p", "pp", "n", "np"))}

    pipe(
        prompt_embeds=embeds["p"],
        pooled_prompt_embeds=embeds["pp"],
        negative_prompt_embeds=embeds["n"],
        negative_pooled_prompt_embeds=embeds["np"],
        guidance_scale=4.0,
    )

    assert pipe.recorded["prompt"] is None
    assert pipe.recorded["prompt_embeds"] is embeds["n"]
    assert pipe.recorded["pooled_prompt_embeds"] is embeds["np"]
    assert pipe.recorded["negative_prompt_embeds"] is None


@pytest.mark.parametrize("world_size, guidance_scale", [(1, 4.0), (2, 1.0)])
def test_without_two_branches_the_stock_pipeline_runs_unchanged(monkeypatch, world_size, guidance_scale):
    pipe = _pipeline(monkeypatch, rank=0, world_size=world_size)

    output = pipe(prompt="a fox", negative_prompt="blurry", guidance_scale=guidance_scale)

    assert output is UNCOND
    assert pipe.recorded["prompt"] == "a fox"
    assert pipe.recorded["negative_prompt"] == "blurry"
    assert pipe.recorded["guidance_scale"] == guidance_scale


def test_prompt_expansion_is_refused(monkeypatch):
    pipe = _pipeline(monkeypatch, rank=0)

    with pytest.raises(ValueError, match="expand_prompts"):
        pipe(prompt="a fox", guidance_scale=4.0, expand_prompts=True)
