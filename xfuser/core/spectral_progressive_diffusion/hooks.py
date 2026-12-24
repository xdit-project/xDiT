"""Spectral Progressive Diffusion (SPD) on unchanged diffusers pipeline loops.

``spd_request`` scopes one SPD request around a caller's unchanged pipeline call.
Without SPD, or with scales ``[1.0]``, it installs nothing. With SPD it runs one
``SpdRequest`` through request-local hooks: ``prepare_latents`` keeps the native noise
draw and returns its first-stage truncation. A native step callback or modular
loop block enters stage ``k`` after step
``k - 1``. This patches the native schedule in place so the loop's
timesteps, expert choice and ``scheduler.step`` see the aligned time. Every hook is
removed on exit; one request per pipeline at a time.

The model integration supplies only what differs between native pipelines: the
solver contract, the full integration-space grid of a request, conversions when
the native latents are not that grid itself, and extra request hooks (for example
position IDs or a schedule shift that the native loop derives from the latents).
"""

import contextlib
import functools
import inspect
import math

import torch

from xfuser.core.attention.sparsity.window import attention_window

from .numerics import dct_resize
from .request import SpdRequest

_MISSING = object()


@contextlib.contextmanager
def override(obj, name: str, value):
    """Set an instance attribute for one request, then restore what was there."""
    previous = obj.__dict__.get(name, _MISSING)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if previous is _MISSING:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


@contextlib.contextmanager
def transformer_pre_hook(pipe, hook, *, names=("transformer", "transformer_2")):
    """Register a keyword forward pre-hook on each present pipeline transformer in ``names`` for one request."""
    handles = []
    try:
        for name in names:
            if getattr(pipe, name, None) is not None:
                handles.append(getattr(pipe, name).register_forward_pre_hook(hook, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


class _AfterBlock:
    """A modular pipeline block that runs its native block, then ``after``; other attributes are the native block's."""

    def __init__(self, block, after):
        self.block, self.after = block, after

    def __call__(self, components, state, **loop_kwargs):
        components, state = self.block(components, state, **loop_kwargs)
        self.after(components, state, **loop_kwargs)
        return components, state

    def __getattr__(self, name):
        if name == "block":
            raise AttributeError(name)
        return getattr(self.block, name)


@contextlib.contextmanager
def after_blocks(pipe, block_type, after):
    """Call ``after(components, state, **loop_kwargs)`` after every ``block_type`` block of a modular pipeline.

    Composite blocks read their ``sub_blocks`` when they run, so the native blocks are swapped for
    wrappers in ``pipe._blocks`` for one request and put back on exit. Loop blocks pass their
    ``BlockState`` and ``i``/``t`` keywords. A block wrapped again runs the earlier ``after`` first.
    """
    found = []

    def native(block):
        while isinstance(block, _AfterBlock):
            block = block.block
        return block

    def collect(parent):
        for name, block in parent.sub_blocks.items():
            if isinstance(native(block), block_type):
                found.append((parent.sub_blocks, name, block))
            else:
                collect(block)

    collect(pipe._blocks)
    if not found:
        raise ValueError(f"{type(pipe).__name__} has no {block_type.__name__} block")
    try:
        for blocks, name, block in found:
            blocks[name] = _AfterBlock(block, after)
        yield
    finally:
        for blocks, name, block in found:
            blocks[name] = block


def resize_condition(clean, mask, grid):
    """A clean condition and its mask on stage grid ``grid``.

    Clean latents keep a constant field's value; the mask must be constant over each spatial
    plane (for example one value per frame) and keeps that value.
    """
    constant = mask[..., :1, :1]
    if not torch.equal(mask, constant.expand_as(mask)):
        raise ValueError("SPD supports only condition masks constant over each frame; this mask varies in space")
    return dct_resize(clean, grid, amplitude=True), constant.expand(*mask.shape[:-2], *grid)


def channel_condition_hooks(pipe, request, current_grid, key, mask_channels):
    """Image condition at the current grid for a loop that appends it to the latents channels.

    Native ``prepare_latents`` returns the noise and a full-grid condition: ``mask_channels``
    per-frame mask channels, each constant over its plane, then clean image latents. The loop
    concatenates it to the latents at every step, so the loop gets an empty 1-D condition,
    which ``torch.cat`` skips, and the transformer keyword ``key`` gets the condition at the
    current grid: masks by their constant value, clean latents by amplitude-scaled DCT resizing.
    """
    prepare, conditions = pipe.prepare_latents, {}

    def prepare_without_condition(*args, **kw):
        latents, condition = prepare(*args, **kw)
        conditions[request.grids[-1]] = condition
        return latents, condition.new_empty(0)

    def append_condition(_module, args, kw):
        grid = current_grid()
        if grid not in conditions:
            native = conditions[request.grids[-1]]
            mask, clean = native[:, :mask_channels], native[:, mask_channels:]
            clean, mask = resize_condition(clean, mask, grid)
            conditions[grid] = torch.cat([mask, clean], dim=1)
        latents = kw[key]
        kw[key] = torch.cat([latents, conditions[grid].to(latents.dtype)], dim=1)
        return args, kw

    return [override(pipe, "prepare_latents", prepare_without_condition), transformer_pre_hook(pipe, append_condition)]


def check_full_size_noise(name, latents, full_hw, dims):
    """Refuse caller-supplied noise that is not the full-size ``dims``-D draw ending in ``full_hw``."""
    if latents is not None and (latents.dim() != dims or tuple(latents.shape[-2:]) != tuple(full_hw)):
        raise ValueError(f"{name} SPD latents must be full-size {dims}-D noise ending in {tuple(full_hw)}")


def check_static_shift(name, scheduler):
    """Refuse a dynamic shift that the native loop would derive from the reduced first-stage latents."""
    if scheduler.config.get("use_dynamic_shifting"):
        raise ValueError(
            f"{name} SPD supports static-shift schedules only; the native shift follows the reduced latents"
        )


def patch_token_cells(pipe, tokens, cells_hw):
    """Row-major (B, h*w, 4C) 2x2 patch tokens to (B, C, 2h, 2w) cells."""
    patches = tokens.transpose(1, 2).unflatten(2, (cells_hw[0] // 2, cells_hw[1] // 2))
    return torch.pixel_shuffle(patches, 2)


def cell_patch_tokens(pipe, cells):
    return torch.pixel_unshuffle(cells, 2).flatten(2).transpose(1, 2)


def current_grid_metadata(pipe, request, current_grid, key, build):
    """Replace one transformer keyword with ``build(grid, native)`` below full size.

    Cache the replacement per grid for one request. The native loop must keep the
    metadata's batch, device, dtype and reference rows fixed within that request.
    The model supplies the builder and owns its target/reference layout.
    """
    metadata = {}

    def current_metadata(_module, args, kw):
        grid = current_grid()
        if grid == request.grids[-1]:
            return None
        if grid not in metadata:
            metadata[grid] = build(grid, kw[key])
        kw[key] = metadata[grid]
        return args, kw

    return transformer_pre_hook(pipe, current_metadata)


@contextlib.contextmanager
def image_window(pipe, request, spectrum, scale, tokens="hidden_states", ids="img_ids"):
    """Attend within ``scale`` times the C2S window at every step, for a square row-major image.

    A window over the flattened tokens is local along one axis only, so odd steps pass the image
    column by column: its tokens and position ids are transposed on entry and the output back.
    The window never holds fewer tokens than the smallest stage's grid.
    """
    transposed_ids, transposed = {}, False

    def flip(tensor, side, dim):
        return tensor.unflatten(dim, (side, side)).transpose(dim, dim + 1).flatten(dim, dim + 1)

    def enter(_module, args, kw):
        nonlocal transposed
        if kw.get("image_cond_hidden_states") is not None:
            raise ValueError("--spd_window does not support reference images yet; set it to 0.")
        index, sigma = request.step
        side = math.isqrt(kw[tokens].shape[1])
        floor = (request.smallest_grid[0] // 2) ** 2 / side
        window.set(side, scale * max(spectrum.window(sigma, side), floor))
        transposed = index % 2 == 1
        if transposed:
            kw[tokens] = flip(kw[tokens], side, 1).contiguous()
            native = kw[ids]
            if side not in transposed_ids:
                transposed_ids[side] = flip(native, side, native.dim() - 2).contiguous()
            kw[ids] = transposed_ids[side]
        return args, kw

    def leave(_module, _args, output):
        if not transposed:
            return None
        sample = output[0]
        sample = flip(sample, math.isqrt(sample.shape[1]), 1).contiguous()
        if isinstance(output, tuple):
            return (sample, *output[1:])
        output.sample = sample
        return output

    with attention_window() as window, transformer_pre_hook(pipe, enter):
        handle = pipe.transformer.register_forward_hook(leave)
        try:
            yield
        finally:
            handle.remove()


@contextlib.contextmanager
def observe_native_steps(pipe, kwargs, *, arguments, prepared, stepped, blocks=None):
    """Yield the keyword arguments for ``pipe(**kwargs)``, with observers on its native step boundary.

    The caller makes the call inside the ``with`` block. Observers get the pipeline whose loop
    runs (the target):

    - ``arguments(target, values)``: once, before the latents are prepared. ``values`` are the bound
      native call arguments, or the live ``state.values`` after the ``prepare_type`` block. It returns
      context managers to enter for the rest of the request, or None.
    - ``prepared(target, latents)``: the prepared latents (the first item when ``prepare_latents``
      returns a tuple); it returns their replacement, or None to keep them.
    - ``stepped(target, done, latents)``: the loop latents after ``done`` completed native steps; it
      returns their replacement, or None to keep them.

    For a pipeline call, use its native ``callback_on_step_end`` and refuse a caller callback.
    ``blocks=(prepare_type, step_type)`` is for a diffusers modular pipeline: the
    observers run after its native ``prepare_type`` block and after every ``step_type`` loop block.
    """
    with contextlib.ExitStack() as stack:

        def observe_arguments(values):
            for context in arguments(pipe, values) or ():
                stack.enter_context(context)

        if blocks is not None:
            prepare_type, step_type = blocks

            def after_prepare(components, state):
                observe_arguments(state.values)
                latents = prepared(pipe, state.get("latents"))
                if latents is not None:
                    state.set("latents", latents)

            def after_step(components, block_state, i, t):
                latents = stepped(pipe, i + 1, block_state.latents)
                if latents is not None:
                    block_state.latents = latents

            stack.enter_context(after_blocks(pipe, prepare_type, after_prepare))
            stack.enter_context(after_blocks(pipe, step_type, after_step))
            yield kwargs
            return
        call = inspect.signature(type(pipe).__call__).bind(pipe, **kwargs)
        call.apply_defaults()
        if "callback_on_step_end" not in call.arguments:
            raise ValueError("SPD needs callback_on_step_end or modular pipeline blocks")
        if call.arguments.get("callback_on_step_end") is not None:
            raise ValueError("SPD uses callback_on_step_end for its stage transitions; pass no other callback")
        prepare = pipe.prepare_latents

        def prepare_observed(*args, **kw):
            result = prepare(*args, **kw)
            latents = prepared(pipe, result[0] if isinstance(result, tuple) else result)
            if latents is None:
                return result
            return (latents, *result[1:]) if isinstance(result, tuple) else latents

        stack.enter_context(override(pipe, "prepare_latents", prepare_observed))
        observe_arguments(call.arguments)

        def after_step(_pipe, step, timestep, tensors):
            latents = stepped(pipe, step + 1, tensors["latents"])
            return {} if latents is None else {"latents": latents}

        yield dict(kwargs, callback_on_step_end=after_step, callback_on_step_end_tensor_inputs=["latents"])


def _identity_latents(pipe, latents, grid=None):
    return latents


def share_replica_noise(noise):
    """Share full noise across model ranks within each independent DP sample."""
    from xfuser.core.distributed import get_model_replica_group, model_parallel_is_initialized

    if model_parallel_is_initialized():
        return get_model_replica_group().broadcast(noise.contiguous(), src=0)
    return noise


_ACTIVE_REQUEST_ATTR = "_xdit_spd_request"


@contextlib.contextmanager
def spd_request(
    pipe,
    *,
    solver,
    full_grid,
    to_cells=_identity_latents,
    to_latents=_identity_latents,
    hooks=None,
    spd_scales=None,
    spd_tolerance=0.01,
    spd_power=None,
    spd_on_transition=None,
    spd_transition_step=None,
    spd_c2s=None,
    spd_window=0,
    spd_full_steps=0,
    divisors: tuple[int, int] = (2, 2),
    blocks=None,
    **kwargs,
):
    """Yield the keyword arguments for ``pipe(**kwargs)``, with SPD when ``spd_scales`` has reduced stages.

    The caller makes the call inside the ``with`` block; this context only installs and
    removes request-local hooks. Without SPD, or with scales ``[1.0]``, it yields ``kwargs``
    unchanged and installs nothing. With SPD it uses ``callback_on_step_end``
    or modular loop blocks. On normal exit it checks that the request reached
    its full-resolution stage. Diagnostics go to ``pipe.spd_diagnostics``.

    Integration callables, all given the pipeline whose loop runs (the target):

    - ``solver``: a diffusers flow contract name.
    - ``full_grid(target, arguments)``: full integration grid ``(H, W)`` from the bound native
      call arguments, before prompt encoding; refuses unsupported requests.
    - ``to_cells(target, latents, grid)`` / ``to_latents(target, cells)``: native latents at
      integration grid ``grid`` to ``(..., H, W)`` cells and back (default: they are the same).
    - ``hooks(target, arguments, request, current_grid)``: extra context managers for the
      request; ``current_grid()`` is the integration grid of the current stage.
    - ``spd_transition_step(target)``: choose the expansion step from the native schedule for
      a two-stage request. This is an alternative to a measured spectrum.
    - ``spd_c2s``: a ``PowerLaw`` that plans the stages as Coarse-to-Sparse Diffusion does, with
      ``spd_window`` times its attention window at every step (0: the backend's own attention).
      The first ``spd_full_steps`` steps run at full size.

    ``prepare_latents`` may return the latents or a tuple whose first item is the latents.
    Other tuple items must stay valid at every stage grid; the integration owns resizing
    grid-dependent conditioning. ``divisors`` defines the native spatial packing constraints.

    ``blocks=(prepare_type, step_type)`` is for a diffusers modular pipeline, whose block
    tree resolves sizes and draws the noise inside the call. After the native ``prepare_type``
    block, ``arguments`` is the live ``state.values`` mapping. The request is planned and
    the hooks are entered before the first ``to_cells`` conversion of the drawn ``latents``. After the
    native loop block ``step_type`` of step ``i``, its loop ``latents`` enter stage ``i + 1``.
    """
    if spd_scales is None or tuple(spd_scales) == (1.0,):
        if _ACTIVE_REQUEST_ATTR not in pipe.__dict__:  # an off call inside a running request keeps its diagnostics
            pipe.spd_diagnostics = None
        yield kwargs
        return
    if _ACTIVE_REQUEST_ATTR in pipe.__dict__:
        raise RuntimeError("an SPD request is already running on this pipeline")
    request = grid = None
    pipe.spd_diagnostics = None
    with contextlib.ExitStack() as stack:
        stack.enter_context(override(pipe, _ACTIVE_REQUEST_ATTR, True))

        def start(target, arguments):
            nonlocal request, grid
            if request is not None:
                raise RuntimeError("an SPD request prepares its latents once")
            request = SpdRequest(
                target.scheduler,
                solver,
                full_grid(target, arguments),
                spd_scales,
                spd_tolerance,
                spd_power,
                spd_on_transition,
                divisors,
                transition_step=None if spd_transition_step is None else functools.partial(spd_transition_step, target),
                c2s=spd_c2s,
                full_steps=spd_full_steps if spd_c2s is not None else 0,
            )
            grid = request.grids[0]
            contexts = [] if hooks is None else list(hooks(target, arguments, request, lambda: grid))
            if spd_window:
                # After the model's hooks, which cut the position ids to the stage.
                contexts.append(image_window(target, request, spd_c2s, spd_window))
            return contexts

        def first_stage(target, latents):
            noise = share_replica_noise(to_cells(target, latents, request.grids[-1]))
            # Hand the loop contiguous latents, as its native draw: DCT results are transposed
            # views, and native loops pass latents to NCCL/RCCL collectives, which refuse those.
            return to_latents(target, request.start(noise)).contiguous()

        def enter_stage(target, index, latents):
            nonlocal grid
            if not request.due(index):
                return None
            cells = request.enter(index, to_cells(target, latents, grid))
            grid = tuple(cells.shape[-2:])
            pipe.spd_diagnostics = request.diagnostics()  # plan and transitions so far, e.g. for decode-time traces
            return to_latents(target, cells).contiguous()

        boundary = observe_native_steps(
            pipe, kwargs, arguments=start, prepared=first_stage, stepped=enter_stage, blocks=blocks
        )
        yield stack.enter_context(boundary)
    if request is None or not request.finished:
        raise RuntimeError("the SPD request stopped before its full-resolution stage; its output is incomplete")
