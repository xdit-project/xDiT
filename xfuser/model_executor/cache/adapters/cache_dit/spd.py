"""Reset Cache-DiT state when SPD moves the latent to another grid."""

import copy
from typing import Callable, Optional

from xfuser.model_executor.cache.adapters.cache_dit.apply import _unwrap_fsdp


def spd_cache_transition_hook(*transformers) -> Optional[Callable[[object], None]]:
    """Check DBCache state for SPD and return the per-transition reset, or ``None``.

    Call it once before sampling with every transformer the pipeline can run,
    for example both Wan2.2 experts; ``None`` entries and uncached transformers
    are skipped. It raises for cache setups whose state SPD cannot reset. The
    returned hook takes the core ``Transition`` and must run before the next
    transformer call. For each Cache-DiT context it drops the residual buffers
    and calibrator history, which have the old grid shape, and forces full
    computes for the context's next ``max_warmup_steps`` own steps, or for all
    of them until the next transition when the grid is an intermediate one: its
    few steps set the layout, and a cached one there costs more likeness than
    time. Step counters, cached-step history and the configured mask stay
    unchanged, so each expert keeps its own invocation count wherever it
    re-enters.
    """
    cached = _contexts(transformers)
    if not cached:
        return None

    def reset(transition) -> None:
        for manager, names in cached:
            for name in names:
                _reset_context(manager.get_context(name), hold=not transition.last)

    return reset


def _contexts(transformers) -> list:
    """Check the DBCache state of each cached transformer for SPD; return its manager and context names."""
    cached = []
    for transformer in transformers:
        if transformer is None:
            continue
        transformer = _unwrap_fsdp(transformer)
        manager = getattr(transformer, "_context_manager", None)
        if manager is None:
            continue
        name = type(transformer).__name__
        names = getattr(transformer, "_context_names", None)
        config = (getattr(transformer, "_context_kwargs", None) or {}).get("cache_config")
        if not names or config is None or not hasattr(manager, "get_context"):
            raise RuntimeError(f"SPD cannot reset Cache-DiT on {name}: missing context names, config or get_context")
        if manager.persistent_context:
            raise ValueError(f"SPD needs per-request Cache-DiT contexts; {name} uses persistent contexts")
        if getattr(manager, "_xdit_pipefusion_patch_contexts_installed", False):
            raise ValueError("SPD does not support PipeFusion DBCache")
        if config.num_inference_steps is None:
            raise ValueError(f"SPD needs num_inference_steps in the DBCache config of {name}")
        if config.force_refresh_step_hint is not None or config.enable_seacache:
            raise ValueError("SPD does not support DBCache force_refresh_step_hint or SeaCache")
        cached.append((manager, list(names)))
    return cached


def _reset_context(context, hold: bool) -> None:
    context.clear_buffers()
    for calibrator in (
        context.calibrator,
        context.encoder_calibrator,
        context.cfg_calibrator,
        context.cfg_encoder_calibrator,
    ):
        if calibrator is not None:
            calibrator.reset_cache()

    # Steps in the mask compute fully. Every reset starts from the request's own config, so that a hold
    # ends at the next one; the copy leaves the shared config for later requests.
    context._xdit_spd_config = getattr(context, "_xdit_spd_config", context.cache_config)
    config = copy.deepcopy(context._xdit_spd_config)
    if config.steps_computation_mask is None:
        mask = [1 if step in context.warmup_steps else 0 for step in range(config.num_inference_steps)]
        config.steps_computation_policy = "dynamic"
    else:
        mask = list(config.steps_computation_mask)
    start = context.executed_steps  # this context's next own step index
    end = max(start + max(config.max_warmup_steps, 1), config.num_inference_steps if hold else 0)
    mask += [0] * max(end - len(mask), 0)
    mask[start:end] = [1] * (end - start)
    config.steps_computation_mask = mask
    context.cache_config = config
