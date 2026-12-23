"""Training-free Spectral Progressive Diffusion (SPD): model-independent numerics and request lifecycle.

``numerics`` holds the DCT state operations, time alignment, stage planning and the
empirical spectrum evaluator; ``request`` drives one SPD request on a diffusers flow
scheduler. ``hooks`` scopes shared pipeline hooks around the caller's pipeline call. Runners supply
latent layouts, conditioning and measured coefficients.
"""

from .coarse_to_sparse import PowerLaw, plan_c2s
from .numerics import (
    EmpiricalSpectrum,
    Transition,
    align_time,
    dct_2d,
    dct_resize,
    expand_state,
    idct_2d,
    plan_transitions,
    retained_cutoff,
    stage_grids,
    transition_time,
)
from .request import SpdRequest, check_solver, reset_solver

__all__ = [
    "EmpiricalSpectrum",
    "PowerLaw",
    "SpdRequest",
    "Transition",
    "align_time",
    "check_solver",
    "dct_2d",
    "dct_resize",
    "expand_state",
    "idct_2d",
    "plan_c2s",
    "plan_transitions",
    "reset_solver",
    "retained_cutoff",
    "stage_grids",
    "transition_time",
]
