"""Replica noise ownership contract of a native SPD request, shared by the Gloo and device tests.

The pipeline is a small native flow loop whose prediction is local and depends only on its
state, so its output depends only on the noise the request starts from. Collectives, groups,
the request and the scheduler are real.
"""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from xfuser.core.distributed import parallel_state
from xfuser.core.spectral_progressive_diffusion import ScheduledPlanner, StageSettings
from xfuser.core.spectral_progressive_diffusion.hooks import spd_request


class FlowPipeline:
    """Native flow loop on ``device``; ``first_stage`` holds the latents its last call started from."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.scheduler = FlowMatchEulerDiscreteScheduler()
        self.first_stage = None

    def prepare_latents(self, generator):
        return torch.randn(1, 2, 8, 8, generator=generator, device=self.device)

    def __call__(
        self,
        generator,
        num_inference_steps=12,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
    ):
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        latents = self.first_stage = self.prepare_latents(generator)
        for step, timestep in enumerate(self.scheduler.timesteps):
            latents = self.scheduler.step(0.5 * latents, timestep, latents, return_dict=False)[0]
            if callback_on_step_end is not None:
                replacement = callback_on_step_end(self, step, timestep, {"latents": latents})
                latents = replacement.get("latents", latents)
        return latents


def run_request(pipe, seed):
    """One SPD request on ``pipe`` with a fresh generator; returns output, first stage and transitions."""
    conversions = []
    transitions = []

    def to_cells(pipe, latents, grid):
        conversions.append(grid)
        return latents

    with spd_request(
        pipe,
        solver="flow_euler",
        full_grid=lambda pipe, arguments: (8, 8),
        to_cells=to_cells,
        spd_planner=ScheduledPlanner(lambda pipe: 8),
        spd_settings=StageSettings((0.5, 1.0)),
        spd_on_transition=lambda transition: transitions.append(transition.index),
        generator=torch.Generator(device=pipe.device).manual_seed(seed),
    ) as call_kwargs:
        output = pipe(**call_kwargs)
    # Conversion at preparation and the transition only; ordinary steps stay local.
    assert len(conversions) == len(transitions) + 1 == 2
    assert tuple(output.shape) == (1, 2, 8, 8)
    assert output.device == pipe.first_stage.device == pipe.device
    assert not {"prepare_latents", "_xdit_spd_request"} & pipe.__dict__.keys()
    return output, pipe.first_stage, transitions


def replica_contract(rank, *, backend, dp, cfg, sp, device):
    """Check that a rank's requests start from its model replica owner's noise.

    Call after ``init_distributed_environment`` and before model-parallel groups exist. Each
    rank seeds its own draw; the owner is the first rank of its CFG x Ulysses replica (data
    parallel is the outermost dimension). Returns ``(owner, output, first_stage, transitions)``.
    """
    owner = rank - rank % (cfg * sp)
    pipe = FlowPipeline(device)
    # Without model-parallel groups a request keeps its own draw: this is the owner's request.
    reference, reference_first, reference_transitions = run_request(pipe, 37 + owner)
    parallel_state.initialize_model_parallel(
        backend=backend,
        data_parallel_degree=dp,
        classifier_free_guidance_degree=cfg,
        ulysses_degree=sp,
    )
    assert parallel_state.get_model_replica_group().ranks == list(range(owner, owner + cfg * sp))
    output, first_stage, transitions = run_request(pipe, 37 + rank)
    torch.testing.assert_close(first_stage, reference_first, rtol=0, atol=1e-6)
    torch.testing.assert_close(output, reference, rtol=0, atol=1e-6)
    assert transitions == reference_transitions
    repeated, repeated_first, repeated_transitions = run_request(pipe, 37 + rank)
    torch.testing.assert_close(repeated_first, first_stage, rtol=0, atol=0)
    torch.testing.assert_close(repeated, output, rtol=0, atol=0)
    assert repeated_transitions == transitions
    return owner, output, first_stage, transitions
