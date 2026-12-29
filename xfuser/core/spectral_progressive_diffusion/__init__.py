"""Training-free Spectral Progressive Diffusion (SPD): model-independent numerics, planning and request lifecycle.

``numerics`` holds the DCT state operations and time alignment; ``planner`` decides when a request
changes its grid; ``request`` drives one SPD request on a diffusers flow scheduler. ``hooks`` scopes
shared pipeline hooks around the caller's pipeline call. Runners supply latent layouts, conditioning
and their planner.
"""

from .numerics import (
    Transition,
    align_time,
    dct_2d,
    dct_resize,
    expand_state,
    idct_2d,
    shrink_state,
    stage_grids,
    transition_time,
)
from .planner import PowerLaw, PowerLawPlanner, ScheduledPlanner, StagePlanner, StageSettings
from .request import SpdRequest, check_solver, reset_solver

__all__ = [
    "PowerLaw",
    "PowerLawPlanner",
    "ScheduledPlanner",
    "SpdRequest",
    "StagePlanner",
    "StageSettings",
    "Transition",
    "align_time",
    "check_solver",
    "dct_2d",
    "dct_resize",
    "expand_state",
    "idct_2d",
    "reset_solver",
    "shrink_state",
    "stage_grids",
    "transition_time",
]
