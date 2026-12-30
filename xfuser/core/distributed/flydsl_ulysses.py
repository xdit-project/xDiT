"""USP's Ulysses all-to-alls on AITER's FlyDSL ``AttentionA2AIntraNodeOp`` (``--ulysses_a2a flydsl``).

Lossless bf16, so the output matches RCCL bit for bit. ``unsupported_reason`` decides which calls
qualify; the rest stay on RCCL with a one-time warning.
"""

import inspect
import socket
from typing import Optional

import torch
import torch.distributed as dist

from xfuser import envs
from xfuser.core.distributed.runtime_state import get_runtime_state, runtime_state_is_initialized
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)
_warned = set()

WORLD_SIZES = (2, 4)
_HEAD_DIM = 128
_ARCHS = ("gfx942", "gfx950")
# Interconnects the transport is benchmarked on; it runs on others with a warning.
_LINKS = ("pcie",)

# Keyed by (kind, ranks, device, shape), kind being "qkv" or "out". Each attention shape takes one
# op of each kind, and each op holds fine-grained IPC receive buffers until shutdown, so at most
# XDIT_FLYDSL_ULYSSES_MAX_SHAPES ops of each kind per Ulysses group are built.
_OPS = {}
# Keys whose op AITER failed to build. Not retried: every attempt is a collective.
_FAILED = set()
_OP_ARGS = ("rank", "world_size", "shape", "group", "quant", "return_packed", "inbox_memory")
_OP_METHODS = ("submit_role", "close")
_CPU_GROUPS = {}
_SIDE_STREAMS = {}


def selected() -> bool:
    if not runtime_state_is_initialized():
        return False
    config = getattr(get_runtime_state().runtime_config, "ulysses_a2a", None)
    return getattr(config, "mode", None) == "flydsl"


# The same compilation without CUDA graphs.
_WITHOUT_CUDAGRAPHS = {"reduce-overhead": "default", "max-autotune": "max-autotune-no-cudagraphs"}


def compile_mode(mode: str) -> str:
    """The torch.compile mode for a transformer whose Ulysses attention takes this path: without
    CUDA graphs. The exchanges are issued from the host, so with graphs Inductor splits the graph
    at each one, two per attention. On MiniMax-H3 that costs more than the graphs save."""
    if mode not in _WITHOUT_CUDAGRAPHS or not selected():
        return mode
    warn_once(logger, f"--ulysses_a2a flydsl: compiling the transformer with mode {_WITHOUT_CUDAGRAPHS[mode]!r}.")
    return _WITHOUT_CUDAGRAPHS[mode]


def _env(name: str) -> str:
    return envs.environment_variables[name]().strip()


def max_shapes() -> int:
    raw = _env("XDIT_FLYDSL_ULYSSES_MAX_SHAPES")
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"XDIT_FLYDSL_ULYSSES_MAX_SHAPES must be a positive integer; got {raw!r}")
    return value


def _link() -> str:
    """``"xgmi"`` or ``"pcie"``; raises when neither the KFD topology nor AITER_FLY_AR_LINK tells."""
    from aiter.ops.flydsl.allreduce_policy import detect_link

    return detect_link()


def _missing_api(op_class) -> list[str]:
    """What _op uses of AITER's op that *op_class* lacks."""
    parameters = inspect.signature(op_class).parameters
    missing = [f"argument {name}" for name in _OP_ARGS if name not in parameters]
    return missing + [f"method {name}()" for name in _OP_METHODS if not callable(getattr(op_class, name, None))]


def preflight(group: dist.ProcessGroup) -> None:
    """Collectively check, before the model runs, that every rank of every Ulysses group can run
    the FlyDSL all-to-all, and that the ranks of each group set the same
    XDIT_FLYDSL_ULYSSES_MAX_SHAPES: a rank that builds an op for a shape its peers refuse would
    wait in AITER while they wait in RCCL. Raises on all ranks otherwise."""
    error = limit = None
    try:
        if torch.version.hip is None:
            raise RuntimeError("needs ROCm")
        from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp

        missing = _missing_api(AttentionA2AIntraNodeOp)
        if missing:
            raise RuntimeError(f"needs AITER with ROCm/aiter#7469; AttentionA2AIntraNodeOp lacks {', '.join(missing)}")
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        if arch not in _ARCHS:
            raise RuntimeError(f"needs {' or '.join(_ARCHS)}, found {arch}")
        limit = max_shapes()
    except Exception as exc:  # noqa: BLE001 - reported collectively below
        error = f"{type(exc).__name__}: {exc}"
    if not dist.is_initialized():
        ranks = [(error, socket.gethostname(), (0,), limit)]
    else:
        ranks = [None] * dist.get_world_size()
        group_ranks = tuple(dist.get_process_group_ranks(group))
        dist.all_gather_object(ranks, (error, socket.gethostname(), group_ranks, limit))
    failures = [f"rank {r}: {e}" for r, (e, *_) in enumerate(ranks) if e is not None]
    for members in sorted({m for _, _, m, _ in ranks}):
        if len({ranks[r][1] for r in members}) > 1:
            failures.append(f"Ulysses ranks {list(members)} span several hosts")
        limits = {r: ranks[r][3] for r in members if ranks[r][0] is None}
        if len(set(limits.values())) > 1:
            values = ", ".join(f"rank {r}: {n}" for r, n in limits.items())
            failures.append(f"Ulysses ranks {list(members)} set XDIT_FLYDSL_ULYSSES_MAX_SHAPES differently ({values})")
    if failures:
        raise RuntimeError("--ulysses_a2a flydsl cannot run: " + "; ".join(failures))
    if not dist.is_initialized() or dist.get_rank(group) == 0:
        _warn_if_untested_link()


def _warn_if_untested_link() -> None:
    """The link only affects speed: the output matches RCCL bit for bit on any link."""
    try:
        link = _link()
    except Exception as exc:  # noqa: BLE001 - only decides whether to warn
        logger.warning(f"--ulysses_a2a flydsl: cannot tell the GPU link type ({exc}); it is benchmarked on PCIe only")
        return
    if link not in _LINKS:
        logger.warning(
            f"--ulysses_a2a flydsl on {link} links: untested there (benchmarked on {' and '.join(_LINKS)} only) "
            "and may be slower than --ulysses_a2a default"
        )


def unsupported_reason(
    query,
    key,
    value,
    *,
    world_size: int,
    ring_world_size: int,
    joint_strategy,
    extra_inputs,
    head_balanced: bool,
    kv_head_repeat: int,
) -> Optional[str]:
    """Why this USP call cannot take the FlyDSL exchange, or None if it can."""
    if world_size not in WORLD_SIZES:
        return f"Ulysses degree {world_size}"
    if ring_world_size > 1:
        return "ring attention"
    if joint_strategy:
        return "joint tensors"
    if extra_inputs:
        return "extra Ulysses inputs"
    if head_balanced:
        return "head balancing"
    if kv_head_repeat > 1 or not query.shape == key.shape == value.shape:
        return "Q/K/V of different shapes"
    if query.dim() != 4 or query.shape[0] != 1:
        return "batch size other than 1"
    if query.shape[3] != _HEAD_DIM:
        return f"head dim {query.shape[3]}"
    if query.shape[1] % world_size:
        return f"{query.shape[1]} heads over {world_size} ranks"
    if not query.dtype == key.dtype == value.dtype == torch.bfloat16:
        return f"dtype {query.dtype}"
    return None


def warn_fallback(reason: str) -> None:
    if reason not in _warned:
        _warned.add(reason)
        logger.warning(f"--ulysses_a2a flydsl: this attention uses the default all-to-all ({reason})")


# Lets torch.compile run the warning after the graph instead of breaking it.
_reorderable = getattr(torch._dynamo.config, "reorderable_logging_functions", None)
if _reorderable is not None:
    _reorderable.add(warn_fallback)


def output_unsupported_reason(out, world_size: int) -> Optional[str]:
    """Why a ``[1, H/P, S, d]`` attention output cannot take the FlyDSL exchange, or None."""
    if out.dtype != torch.bfloat16:
        return f"output dtype {out.dtype}"
    if out.dim() != 4 or out.shape[0] != 1 or out.shape[3] != _HEAD_DIM:
        return f"output shape {tuple(out.shape)}"
    if out.shape[2] % world_size:
        return f"output length {out.shape[2]} over {world_size} ranks"
    return None


def _group(group_name: str) -> dist.ProcessGroup:
    return dist.distributed_c10d._resolve_process_group(group_name)


def _cpu_group(ranks):
    group = _CPU_GROUPS.get(ranks)
    if group is None:
        group = dist.new_group(ranks=list(ranks), backend="gloo", use_local_synchronization=True)
        _CPU_GROUPS[ranks] = group
    return group


def _op(kind, group, shape, device):
    """The cached op of *kind* (``"qkv"`` or ``"out"``) for *shape*, or None to use RCCL.

    Every rank of *group* reaches the same answer: they see the same shapes in the same order with
    the same shape limit, which preflight checks, and fall back from a failed build only when
    AITER rejected the arguments (``ValueError``), which every rank checks alike before AITER
    allocates. Any other failure stops the run.
    """
    ranks = tuple(dist.get_process_group_ranks(group))
    shape = tuple(shape)
    key = (kind, ranks, device.index, shape)
    op = _OPS.get(key)
    if op is not None or key in _FAILED:
        return op
    limit = max_shapes()
    if sum(k[:2] == (kind, ranks) for k in _OPS) >= limit:
        warn_fallback(
            f"more than {limit} attention shapes; {kind} shape {shape} uses the default all-to-all. "
            "Raise XDIT_FLYDSL_ULYSSES_MAX_SHAPES to allow more"
        )
        return None
    from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp

    try:
        op = AttentionA2AIntraNodeOp(
            rank=dist.get_rank(group),
            world_size=len(ranks),
            shape=shape,
            group=_cpu_group(ranks),
            quant=None,
            return_packed=False,
            inbox_memory="finegrained",
        )
    except ValueError as exc:
        _FAILED.add(key)
        warn_fallback(f"AITER could not build the {kind} op for shape {shape}: {type(exc).__name__}: {exc}")
        return None
    except Exception as exc:
        raise RuntimeError(f"--ulysses_a2a flydsl: AITER failed to build the {kind} op for shape {shape}") from exc
    _OPS[key] = op
    logger.info(f"FlyDSL Ulysses all-to-all: bf16 {kind} op for shape {shape} on {len(ranks)} ranks")
    return op


def _submit(op, inputs, device):
    """One trio on a side stream, since the op needs all its calls on one stream. Returns the op's
    receive buffers, ready on the current stream; the op rewrites them two calls later."""
    main = torch.cuda.current_stream(device)
    side = _SIDE_STREAMS.get(device.index)
    if side is None:
        side = _SIDE_STREAMS[device.index] = torch.cuda.Stream(device=device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        for role, x in enumerate(inputs):
            received = op.submit_role(role, x)
    main.wait_stream(side)
    return received


def _qkv_rccl(q, k, v, group):
    world = group.size()
    b, s, h, d = q.shape
    send = torch.stack([q, k, v]).view(3, b, s, world, h // world, d).permute(3, 0, 1, 2, 4, 5).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    # One copy per role: the outputs of a custom op must not share storage.
    return [
        recv[:, role].transpose(0, 1).clone(memory_format=torch.contiguous_format).view(b, world * s, h // world, d)
        for role in range(3)
    ]


def _out_rccl(o, group):
    world = group.size()
    b, s, hl, d = o.shape
    send = o.reshape(b, world, s // world, hl, d).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.permute(1, 2, 0, 3, 4).reshape(b, s // world, world * hl, d)


_HOST_ISSUED = (torch.Tag.cudagraph_unsafe,) if hasattr(torch.Tag, "cudagraph_unsafe") else ()
# The ops are tagged cudagraph_unsafe, so reaching them under capture means the tag was not honored.
_CAPTURED = "called during CUDA graph capture"


@torch.library.custom_op("xfuser::flydsl_ulysses_qkv", mutates_args=(), tags=_HOST_ISSUED)
def _flydsl_ulysses_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group_name: str) -> list[torch.Tensor]:
    """``[1, S/P, H, d]`` Q/K/V -> three contiguous ``[1, S, H/P, d]``."""
    group = _group(group_name)
    if torch.cuda.is_current_stream_capturing():
        warn_fallback(_CAPTURED)
        return _qkv_rccl(q, k, v, group)
    op = _op("qkv", group, q.shape, q.device)
    if op is None:
        return _qkv_rccl(q, k, v, group)
    world = group.size()
    b, s, h, d = q.shape
    received = _submit(op, [t.contiguous() for t in (q, k, v)], q.device)
    # Not contiguous(): with one head per rank it returns the op's buffer, rewritten two calls later.
    return [
        buf.view(b, h // world, s * world, d).transpose(1, 2).clone(memory_format=torch.contiguous_format)
        for buf in received
    ]


@_flydsl_ulysses_qkv.register_fake
def _(q, k, v, group_name):
    world = _group(group_name).size()
    b, s, h, d = q.shape
    return [q.new_empty(b, s * world, h // world, d) for _ in range(3)]


@torch.library.custom_op("xfuser::flydsl_ulysses_out", mutates_args=(), tags=_HOST_ISSUED)
def _flydsl_ulysses_out(o: torch.Tensor, group_name: str) -> torch.Tensor:
    """``[1, S, H/P, d]`` -> contiguous ``[1, S/P, H, d]``.

    The op splits its third dim across ranks and stacks its second by source rank, so the
    second dim holds the local heads and the third the tokens grouped by destination. Role j
    carries chunk j of every destination's tokens.
    """
    group = _group(group_name)
    if torch.cuda.is_current_stream_capturing():
        warn_fallback(_CAPTURED)
        return _out_rccl(o, group)
    world = group.size()
    _, s, hl, d = o.shape
    block = s // world
    c = -(-block // 3)
    op = _op("out", group, (1, hl, world * c, d), o.device)
    if op is None:
        return _out_rccl(o, group)
    # One pass from o into the role layout. The last chunk's padding tail is left unwritten: the
    # receiver drops it.
    roles = o.new_empty(3, 1, hl, world * c, d)
    dst = roles.view(3, hl, world, c, d).permute(2, 0, 3, 1, 4)  # [world, 3, c, hl, d]
    src = o.reshape(world, block, hl, d)
    full = block // c
    dst[:, :full].copy_(src[:, : full * c].view(world, full, c, hl, d))
    if block > full * c:
        dst[:, full, : block - full * c].copy_(src[:, full * c :])
    received = _submit(op, roles.unbind(0), o.device)
    chunks = [buf.view(1, c, world * hl, d)[:, : max(0, block - j * c)] for j, buf in enumerate(received)]
    return torch.cat(chunks, dim=1)


@_flydsl_ulysses_out.register_fake
def _(o, group_name):
    world = _group(group_name).size()
    b, s, hl, d = o.shape
    return o.new_empty(b, s // world, world * hl, d)


def exchange(query, key, value, group):
    """Ulysses input exchange, ``[1, H, S/P, d]`` -> ``[1, H/P, S, d]``, like ``usp._combined_qkv_all_to_all``."""
    outs = torch.ops.xfuser.flydsl_ulysses_qkv(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), group.group_name
    )
    return tuple(t.transpose(1, 2) for t in outs)


def output_exchange(out, group):
    """Ulysses output exchange, ``[1, H/P, S, d]`` -> ``[1, H, S/P, d]``, like ``usp._ft_c_output_all_to_all``."""
    return torch.ops.xfuser.flydsl_ulysses_out(out.transpose(1, 2), group.group_name).transpose(1, 2)


def shutdown() -> None:
    """Collectively close every op. Call on all ranks."""
    if not (_OPS or _CPU_GROUPS):
        return
    try:
        if _OPS:
            torch.cuda.synchronize()
        for op in _OPS.values():
            op.close()
    finally:
        _OPS.clear()
        _FAILED.clear()
        _SIDE_STREAMS.clear()
        if dist.is_initialized():
            for group in _CPU_GROUPS.values():
                dist.destroy_process_group(group)
        _CPU_GROUPS.clear()
