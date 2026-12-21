"""FLUX.3's text-encoder step under CFG parallel, on one CFG rank with the group stubbed.

The Qwen3-VL encode call is replaced by a recorder that returns one tensor per prompt, with a
length that depends on the prompt as the stock window's does.
"""

import logging

import pytest
import torch

pytest.importorskip("diffusers.modular_pipelines.flux3.encoders", reason="installed diffusers has no FLUX.3")

from diffusers.guiders import ClassifierFreeGuidance
from diffusers.modular_pipelines import SequentialPipelineBlocks
from diffusers.modular_pipelines.flux3.denoise import Flux3DenoiseStep
from diffusers.modular_pipelines.flux3.encoders import Flux3DistilledTextEncoderStep, Flux3TextEncoderStep
from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import PipelineState

from xfuser.core.utils import runner_utils
from xfuser.model_executor.pipelines import guiders
from xfuser.model_executor.pipelines.pipeline_flux3 import split_cfg_branches, xFuserFlux3TextEncoderStep

PROMPT = "a red fox in the snow"


@pytest.fixture
def encodes(monkeypatch):
    """The arguments of each encode call; each returns a tensor of its prompt's length."""
    calls = []

    def encode(**kwargs):
        calls.append(kwargs)
        prompt = kwargs["prompt"]
        return torch.full((1, 3 + len(prompt), 4), float(len(prompt)), device=kwargs["device"])

    monkeypatch.setattr(Flux3TextEncoderStep, "_get_qwen3_vl_prompt_embeds", staticmethod(encode))
    return calls


@pytest.fixture
def runner_log():
    """``read(level)``: the runner log's messages at ``level`` and above, logged during the test."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger, level = runner_utils.logger, runner_utils.logger.level
    logger.addHandler(handler)

    def read(at):
        return [record.getMessage() for record in records if record.levelno >= at]

    logger.setLevel(logging.INFO)
    yield read
    logger.setLevel(level)
    logger.removeHandler(handler)


def _cfg_rank(monkeypatch, rank, world_size=2):
    monkeypatch.setattr(guiders, "get_classifier_free_guidance_world_size", lambda: world_size)
    monkeypatch.setattr(guiders, "get_classifier_free_guidance_rank", lambda: rank)


def _pipeline(step, guider):
    # The denoise step brings the guider into the pipeline's components, as in the FLUX.3 blocks.
    blocks = SequentialPipelineBlocks.from_blocks_dict({"text_encoder": step, "denoise": Flux3DenoiseStep()})
    pipe = Flux3ModularPipeline(blocks=blocks)
    pipe.update_components(guider=guider)
    return pipe


def _encode(pipe, negative_prompt=None):
    state = PipelineState()
    state.set("prompt", PROMPT)
    state.set("negative_prompt", negative_prompt)
    pipe._blocks.sub_blocks["text_encoder"](pipe, state)
    return state.get("prompt_embeds"), state.get("negative_prompt_embeds")


@pytest.mark.parametrize("negative_prompt", [None, "blurry"])
@pytest.mark.parametrize("rank", [0, 1])
def test_each_rank_encodes_only_its_branch_prompt(monkeypatch, encodes, rank, negative_prompt):
    stock = _encode(
        _pipeline(Flux3TextEncoderStep(pad_multiple=8), ClassifierFreeGuidance(guidance_scale=3.5)), negative_prompt
    )
    stock_calls = list(encodes)
    encodes.clear()
    _cfg_rank(monkeypatch, rank)

    embeds = _encode(
        _pipeline(xFuserFlux3TextEncoderStep(pad_multiple=8), guiders.xFuserCFGParallelGuidance(guidance_scale=3.5)),
        negative_prompt,
    )

    # Rank 0 runs the conditional branch (the prompt), rank 1 the unconditional one.
    assert encodes == [stock_calls[rank]]
    assert torch.equal(embeds[rank], stock[rank])
    other = embeds[1 - rank]
    assert other.shape == embeds[rank].shape and other.dtype == embeds[rank].dtype
    assert torch.isnan(other).all()


@pytest.mark.parametrize(
    ("guider", "world_size", "prompts"),
    [
        (ClassifierFreeGuidance(guidance_scale=3.5), 2, [PROMPT, "blurry"]),
        (guiders.xFuserCFGParallelGuidance(guidance_scale=3.5), 1, [PROMPT, "blurry"]),
        # A disabled guider needs no unconditional branch; CFG parallel then fails at the first step.
        (guiders.xFuserCFGParallelGuidance(guidance_scale=1.0), 2, [PROMPT]),
    ],
    ids=["plain_guider", "one_cfg_rank", "guidance_off"],
)
def test_the_stock_step_runs_unless_cfg_parallel_splits_two_branches(monkeypatch, encodes, guider, world_size, prompts):
    expected = _encode(
        _pipeline(Flux3TextEncoderStep(), ClassifierFreeGuidance(guidance_scale=guider.guidance_scale)), "blurry"
    )
    encodes.clear()
    _cfg_rank(monkeypatch, 1, world_size)

    embeds = _encode(_pipeline(xFuserFlux3TextEncoderStep(), guider), "blurry")

    assert [call["prompt"] for call in encodes] == prompts
    for actual, reference in zip(embeds, expected):
        assert (actual is None and reference is None) or torch.equal(actual, reference)


def test_a_rank_logs_its_branch_once(monkeypatch, encodes, runner_log):
    _cfg_rank(monkeypatch, 1)
    pipe = _pipeline(xFuserFlux3TextEncoderStep(), guiders.xFuserCFGParallelGuidance(guidance_scale=3.5))

    _encode(pipe)
    _encode(pipe)

    assert runner_log(logging.INFO) == ["rank 0: FLUX.3 CFG parallel: this rank encodes the negative prompt only."]


def test_split_cfg_branches_swaps_the_guider_and_the_text_encoder_step():
    step = Flux3TextEncoderStep(pad_multiple=8)
    pipe = _pipeline(step, ClassifierFreeGuidance(guidance_scale=5.0))

    split_cfg_branches(pipe)

    assert type(pipe.guider) is guiders.xFuserCFGParallelGuidance
    assert pipe.guider.guidance_scale == 5.0
    # The pipeline runs its own block instance; it keeps the instance's settings.
    assert pipe._blocks.sub_blocks["text_encoder"] is step
    assert type(step) is xFuserFlux3TextEncoderStep and step.pad_multiple == 8


def test_another_text_encoder_step_is_kept_with_a_warning(runner_log):
    step = Flux3DistilledTextEncoderStep()
    pipe = _pipeline(step, ClassifierFreeGuidance(guidance_scale=3.5))

    split_cfg_branches(pipe)

    assert type(pipe.guider) is guiders.xFuserCFGParallelGuidance
    assert type(step) is Flux3DistilledTextEncoderStep
    (warning,) = runner_log(logging.WARNING)
    assert "Flux3DistilledTextEncoderStep" in warning
    assert "every rank encodes both the prompt and the negative prompt" in warning
