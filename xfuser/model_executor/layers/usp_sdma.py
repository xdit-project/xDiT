"""USP's Ulysses attention with the all-to-alls on SDMA copy engines (ROCm).

Selected with --ulysses_a2a sdma (the default is `default`: the process group's
all-to-all). --ulysses_sdma_head_groups (default 2, or 1 with 3 K/V heads per rank) splits each rank's heads into groups
whose exchanges overlap the other groups' attention; see xfuser/core/distributed/sdma/ulysses.py.
The options are the runtime config's `ulysses_a2a` (xfuser/config/ulysses_a2a.py); its
internal mode "packed" runs the same layout and head groups over the default all-to-all,
which tells the transport's share of a gain from the layout's.

USP hands its Ulysses calls to `run`, and the runner calls `prepare` once before
compiling. With --ulysses_sdma_overlap_qkv, `prepare` also swaps in the SDMA attention
processors that models register with `sdma_processor`: subclasses of their usual
processors that overlap the Q/K/V projection with the exchange, so the usual processors
carry no SDMA code. A call is three custom ops, opaque to torch.compile and chained by a token:
begin, one send per head group, and finish, which attends group by group with the
selected backend and returns the output. The packing of each group runs in traced code
between them, so Inductor writes it straight from the kernels producing Q/K/V; a model
can even produce each group separately (`grouped_qkv_attention`) so a group's exchange
overlaps the projection of the next. Work a block runs beside its attention on the same
input, such as FLUX.3's feed-forward, can be issued after the last send (`sdma_block`), so that
it runs while finish would otherwise wait for the exchange with nothing queued behind it.

The transport queues its copies from the host, so a CUDA graph would not replay them. The
runner compiles the transformer without CUDA graphs (`compile_mode`); its other components
keep theirs. Where --ulysses_sdma_overlap_qkv projects Q/K/V one head group at a time it also
compiles the transformer in Inductor's deterministic mode without persistent reductions
(`compile_kwargs`), so results repeat from run to run and do not depend on the resolution
compiled first. The ops are also tagged cudagraph_unsafe, so a model compiled with
graphs some other way runs them between graph partitions.

Where a kernel on the compute stream issues the copies instead (sdma/transport.py), a CUDA
graph captures a call like any other kernels and replays it, so the transformer keeps its
graphs, and the call goes through a second registration of the ops without the tag.
--ulysses_sdma_kernel_issue says who issues them: on, a kernel; off, the host; auto, the
default, a kernel where every rank can (`resolve_kernel_issue`, at startup), else the host.

The path covers Ulysses with joint tensors (front or rear), extra per-head inputs and
grouped-query K/V, with a dense backend. Ring attention, the PipeFusion KV cache, head
balancing, sparse backends, a trailing SP pad behind rear joint tensors and attention_kwargs
it does not forward stay on the default all-to-all. A call made while a CUDA graph is being
captured anyway (by torch.cuda.graph, or a torch without graph partitioning) exchanges the
packed tensors over the default all-to-all.

Under FP8 communication Q/K/V are quantized with the layer's scales before they are packed
(xfuser/core/distributed/fp8_comms.py), the output before it is sent back, so the exchange
itself is the same. Where Q/K/V are projected one head group at a time, that takes a kernel
that quantizes a group as it packs it (`grouped_qkv_attention`, `quant_pack`).
"""

from typing import Callable, Dict, List, Optional, Sequence
import math
import weakref

import torch
import torch.distributed as dist

from xfuser.config.ulysses_a2a import UlyssesA2AConfig
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY, AttentionBackendType, AttentionWindow
from xfuser.core.distributed import (
    get_ring_parallel_world_size,
    get_runtime_state,
    get_ulysses_parallel_world_size,
    get_world_group,
    is_attention2d_enabled,
    runtime_state_is_initialized,
)
import xfuser.core.distributed.fp8_comms as fp8
from xfuser.core.distributed.sdma import transport, ulysses
from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.layers.fp8_per_token_linear import (
    fp8_per_token_linear,
    gather_rows,
    xFuserFP8PerTokenLinear,
)
from xfuser.model_executor.layers.plain_linear import plain_linear
from xfuser.model_executor.layers.transposed_linear import TransposedLinear
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)

# Keys of attention_kwargs that dense backends read and the ops do not carry to them
# (they carry valid_kv_len, the varlen key packing and the attention window): a call that sets one stays on
# the default all-to-all. Every other key configures sparse backends, which never take this path.
_UNFORWARDED_KWARGS = ("attn_mask", "pre_quantized", "q_descale", "k_descale", "v_descale", "seqlens_k", "return_lse")


_DEFAULT = UlyssesA2AConfig()
_warned = set()
# Whether a kernel can issue every rank's sends, for --ulysses_sdma_kernel_issue auto: None until
# `resolve_kernel_issue` has asked, once per process.
_kernel_issue_available: Optional[bool] = None
# The same compilation without CUDA graphs.
_WITHOUT_CUDAGRAPHS = {"reduce-overhead": "default", "max-autotune": "max-autotune-no-cudagraphs"}


def _config() -> UlyssesA2AConfig:
    """The runtime config's Ulysses all-to-all options (the defaults before, or without, one)."""
    if not runtime_state_is_initialized():
        return _DEFAULT
    return getattr(get_runtime_state().runtime_config, "ulysses_a2a", _DEFAULT)


def _head_groups(*heads: int) -> int:
    """The head groups of a call with these heads per rank per tensor: as configured, else 2, or 1
    with 3 head units per rank (one K/V head with its query heads, so 3 heads without GQA; a 2 + 1
    split launches attention on heads that fill a GPU in about the time of all three)."""
    groups = _config().head_groups
    return groups if groups is not None else 1 if math.gcd(*heads) == 3 else 2


def selected() -> bool:
    """Whether Ulysses calls take this path (SDMA, or its layout over the default all-to-all)."""
    return _config().mode in ("sdma", "packed")


def uses_sdma() -> bool:
    """Whether Ulysses calls move their data with SDMA copies."""
    return _config().mode == "sdma"


def overlap_qkv() -> bool:
    return selected() and _config().overlap_qkv


def _kernel_issues(a2a: UlyssesA2AConfig) -> bool:
    """Whether a kernel issues the sends under `a2a`'s --ulysses_sdma_kernel_issue: on, or auto once
    `resolve_kernel_issue` found that a kernel can (until it has asked, the host). Every reader of
    the setting asks this: it is a string, and each of its values is true."""
    return a2a.kernel_issue == "on" or (a2a.kernel_issue == "auto" and bool(_kernel_issue_available))


def kernel_issued() -> bool:
    """Whether a kernel on the compute stream issues the SDMA copies, so that a CUDA graph replays
    them, rather than the host (`_kernel_issues`)."""
    return uses_sdma() and _kernel_issues(_config())


def resolve_kernel_issue(config: UlyssesA2AConfig, ulysses_degree: int) -> None:
    """Decide --ulysses_sdma_kernel_issue auto for this process, once. The runner calls this before
    its loader asks `issues_from_host` (xFuserModel.initialize); the runtime state, when it is
    created, before compilation or a call reads `kernel_issued`. A kernel issues the sends
    where it can on every rank (transport.kernel_issue_unavailable); else the host does, and each
    rank warns once why. Only SDMA over more than one Ulysses rank sends anything, so only then does
    it ask.

    Asking is collective over all ranks; every rank asks, as the condition reads only the config.
    The ranks agree on one way: a mix of ways across ranks is untested. transport.group_for refuses
    a change of way only within one process, so it would not catch a mix."""
    global _kernel_issue_available
    if config.mode != "sdma" or config.kernel_issue != "auto" or ulysses_degree <= 1:
        return
    if _kernel_issue_available is not None:
        return
    reasons = [transport.kernel_issue_unavailable()]
    if dist.is_initialized():
        # Over the world's gloo group: a first collective on the default group would set up a
        # device communicator of its own, which holds device memory for the rest of the run.
        world = get_world_group()
        mine, reasons = reasons[0], [None] * world.world_size
        dist.all_gather_object(reasons, mine, group=world.cpu_group)
    _kernel_issue_available = all(why is None for why in reasons)
    if _kernel_issue_available:
        log("--ulysses_sdma_kernel_issue auto: a kernel issues the SDMA sends.")
        return
    ranks: Dict[str, List[str]] = {}
    for rank, why in enumerate(reasons):
        if why is not None:
            ranks.setdefault(why, []).append(str(rank))
    whys = "; ".join(f"rank{'s' * (len(which) > 1)} {', '.join(which)}: {why}" for why, which in ranks.items())
    logger.warning(f"--ulysses_sdma_kernel_issue auto: the SDMA sends are issued from the host: {whys}")


def issues_from_host(a2a: Optional[UlyssesA2AConfig] = None, ulysses_degree: Optional[int] = None) -> bool:
    """Whether the transport issues its copies from the host, across more than one Ulysses rank:
    SDMA whose sends no kernel issues (`_kernel_issues`). The runtime config's options by default;
    the runner passes its own config's before the runtime state exists, to know whether the
    transformer will compile with CUDA graphs (xFuserModel._transformer_records_cudagraphs)."""
    a2a = a2a or _config()
    if a2a.mode != "sdma" or _kernel_issues(a2a):
        return False
    return (get_ulysses_parallel_world_size() if ulysses_degree is None else ulysses_degree) > 1


def compile_mode(mode: str) -> str:
    """The torch.compile mode for a component whose Ulysses attention takes this path: without
    CUDA graphs when the transport issues its copies from the host. With graphs, Inductor runs
    the ops between graph partitions, which costs a step more than the graphs save."""
    if mode not in _WITHOUT_CUDAGRAPHS or not issues_from_host():
        return mode
    warn_once(logger, f"--ulysses_a2a sdma: compiling the transformer with mode {_WITHOUT_CUDAGRAPHS[mode]!r}.")
    return _WITHOUT_CUDAGRAPHS[mode]


def compile_kwargs(mode: str, module: torch.nn.Module) -> Dict[str, object]:
    """torch.compile's `mode` and `options` (it takes one or the other) for `module`, a component
    whose Ulysses attention takes this path: `compile_mode`, and where `prepare` set attention
    modules up to project Q/K/V per head group, that mode's options plus Inductor's deterministic
    mode, without persistent reductions. The per-group Q/K norm is a reduction whose block size,
    and so summation order, Inductor otherwise picks by timing, anew in every run. It also makes
    that kernel persistent or looped (another summation order) by the sequence length it compiles
    first, and its cache serves that graph to every length: always looped, a resolution has one
    image whichever was compiled first, and the kernel is no slower. A component that projects
    all heads at once under the option (Q/K sent first, CPU offload) has no such kernel and
    compiles as without it.
    Set per compilation: Dynamo rewrites the global flag. Older torch compiles as before. So does
    the layout over the default all-to-all with CUDA graphs; kernel-issued sends keep the graphs
    in the options (`triton.cudagraphs`)."""
    mode = compile_mode(mode)
    grouped = any(getattr(m, "_xfuser_sdma_qkv_layout", None) is not None for m in module.modules())
    if not grouped or (mode in _WITHOUT_CUDAGRAPHS and not kernel_issued()):
        return {"mode": mode, "options": None}
    if not hasattr(torch._inductor.config, "deterministic"):
        return {"mode": mode, "options": None}
    options = {**torch._inductor.list_mode_options(mode), "deterministic": True}
    return {"mode": None, "options": {**options, "triton.persistent_reductions": False}}


def call_reason(
    *,
    backend,
    ring_world_size: int,
    joint_strategy,
    has_kv_cache: bool,
    head_balanced: bool,
    attention_kwargs,
    is_causal: bool = False,
) -> Optional[str]:
    """Why a Ulysses call with these settings cannot take the SDMA path, or None if it can."""
    if torch.version.hip is None:
        return "the SDMA all-to-all needs ROCm"
    if ring_world_size > 1:
        return "ring attention"
    if joint_strategy not in (None, "front", "rear"):
        return f"joint strategy {joint_strategy!r}"
    if has_kv_cache:
        return "PipeFusion KV cache"
    if head_balanced:
        return "head balancing"
    spec = attention_registry.find(backend)
    if spec is None or spec.sparsity is not None:
        return f"backend {getattr(backend, 'name', backend)} is not a dense backend"
    kwargs = attention_kwargs or {}
    unforwarded = [k for k in _UNFORWARDED_KWARGS if kwargs.get(k) is not None]
    if unforwarded:
        return f"attention_kwargs {unforwarded}"
    if joint_strategy and kwargs.get("valid_kv_len") is not None:
        if joint_strategy == "rear":
            return "a trailing SP pad behind rear joint tensors"
        if is_causal or kwargs.get("indices_k") is not None:
            return "a trailing SP pad with joint tensors and causal attention or packed keys"
    return None


def unsupported_reason(query, key, value, *, extra_inputs, fp8_comms=None, **settings) -> Optional[str]:
    """Why this USP call cannot take the SDMA path, or None if it can (settings: `call_reason`'s)."""
    reason = call_reason(**settings)
    if reason is not None:
        return reason
    tensors = [query, key, value, *(x for _, x in extra_inputs)]
    if len({(x.shape[0], x.shape[3], x.dtype) for x in tensors}) != 1 or key.shape != value.shape:
        return "tensors of different batch, head dim or dtype"
    if any(x.shape != query.shape for _, x in extra_inputs):
        return "extra inputs not shaped like the query"
    if extra_inputs and fp8_comms is not None:
        return "FP8 communication with extra inputs"
    return None


def run(
    query,
    key,
    value,
    *,
    group: dist.ProcessGroup,
    backend,
    dropout_p,
    is_causal,
    attention_kwargs,
    extra_inputs,
    joint_key,
    joint_value,
    joint_strategy,
    kv_head_repeat: int,
    **settings,
):
    """USP's Ulysses attention on this path; returns its output, or None when the call stays on
    the default all-to-all (warning once per reason). Inputs are USP's [b, H, s, d] after its
    joint handling: Q carries the joint rows, and `joint_key` / `joint_value` are this rank's
    head slice. `settings` are `call_reason`'s other arguments."""
    if dist.get_world_size(group) <= 1:
        return None
    reason = unsupported_reason(
        query,
        key,
        value,
        backend=backend,
        joint_strategy=joint_strategy,
        extra_inputs=extra_inputs,
        attention_kwargs=attention_kwargs,
        is_causal=is_causal,
        **settings,
    )
    if reason is not None:
        warn_fallback(reason)
        return None
    return attention(
        query,
        key,
        value,
        backend=backend,
        dropout_p=dropout_p,
        is_causal=is_causal,
        attention_kwargs=attention_kwargs,
        group=group,
        extra_inputs=extra_inputs,
        joint_key=joint_key if joint_strategy else None,
        joint_value=joint_value if joint_strategy else None,
        joint_strategy=joint_strategy,
        kv_head_repeat=kv_head_repeat,
        scales=settings.get("fp8_comms"),
    )


def warn_fallback(reason: str) -> None:
    if reason not in _warned:
        _warned.add(reason)
        logger.warning(f"Ulysses all-to-all {_config().mode}: this attention uses the default all-to-all ({reason})")


# Dynamo drops a logging call traced inside a compiled region; registered here, the call
# runs after the graph instead, without a graph break.
_reorderable = getattr(torch._dynamo.config, "reorderable_logging_functions", None)
if _reorderable is not None:
    _reorderable.add(warn_fallback)


def _backend_name(backend) -> str:
    return backend.name if isinstance(backend, AttentionBackendType) else str(backend)


def _reserved(joint_rows: int, joint_strategy, tensors: int):
    """Inbox rows each exchanged tensor keeps for this rank's joint K/V."""
    kv = (joint_rows, 0) if joint_strategy == "front" else (0, joint_rows)
    return [(0, 0), kv, kv] + [(0, 0)] * (tensors - 3)


def staged(stages, spec, *, group: dist.ProcessGroup, beside=None, **finish_kwargs):
    """A call whose packed tensors are sent stage by stage, each as soon as it exists, so its
    copies overlap what the next stage computes; returns `finish`'s output.

    `stages`: (head group, the group's tensors the stage sends, in order (empty: the rest),
    `produce(token)`) in send order. `produce` returns the stage's packed tensor in the wire's
    dtype; `token` is None for the first stage, else the previous send's, for the ops that must
    run after that send (`after`). The call is opened on the first stage's tensor:
    under torch.compile it is armed once that exists, after the previous call.

    `beside(token)`, if given, issues work that does not need the exchange after the last send
    (`token`), so that it runs while the inputs land. It returns (module, x) for a module `order`
    registered, which finish runs on `x` once it has sent the outputs, so that it runs while the
    peers' outputs land (`finish`'s `project`). The call then returns (finish's output, module(x))."""
    begin_op, send, _ = _call_ops()
    token, packed = None, []
    for g, tensors, produce in stages:
        part = produce(token)
        if token is None:
            token = begin_op(part, spec, group.group_name, _config().mode)
        token = send(token, part, g, list(tensors), group.group_name)
        packed.append(part)
    if beside is not None:
        finish_kwargs["project"] = beside(token)
    return finish(token, packed, spec, group=group, **finish_kwargs)


def finish(
    token,
    packed,
    spec,
    *,
    backend,
    attention_kwargs,
    group: dist.ProcessGroup,
    joint_key=None,
    joint_value=None,
    extra_names=(),
    dropout_p=0.0,
    is_causal=False,
    kv_head_repeat=1,
    scales=None,
    dtype=None,
    project=None,
):
    """Attend and exchange back; returns USP's [b, H, s, d] (a transposed view of [b, s, H, d]).
    `scales`: an FP8 call's Q, K, V and output scales (`packed` is then FP8); the output is
    dequantized to `dtype`. `project`: (module, x) for a module `order` registered, which the call
    runs on `x` after it sends its last output and before it waits for the peers' outputs; it then
    returns (its output, module(x))."""
    kwargs = attention_kwargs or {}
    window = kwargs.get(ATTENTION_WINDOW_KEY)
    module, x = project if project is not None else (None, None)
    out, *projected = _call_ops()[2](
        token,
        packed,
        joint_key,
        joint_value,
        spec,
        ",".join(extra_names),
        kwargs.get("indices_k"),
        kwargs.get("cu_seqlens_k"),
        _backend_name(backend),
        float(dropout_p),
        bool(is_causal),
        kwargs.get("valid_kv_len"),
        kwargs.get("max_seqlen_k"),
        window.half if window is not None else None,
        window.text if window is not None else 0,
        int(kv_head_repeat),
        group.group_name,
        list(scales or ()),
        x,
        None if module is None else _anchor(module),
        0 if module is None else module.out_features,
    )
    if scales is not None:
        out = fp8.dequantize_output(out, scales.o_scale, dtype)
    out = out.transpose(1, 2)
    return out if project is None else (out, projected[0])


def attention(
    query,
    key,
    value,
    *,
    backend,
    dropout_p,
    is_causal,
    attention_kwargs,
    group: dist.ProcessGroup,
    extra_inputs=(),
    joint_key=None,
    joint_value=None,
    joint_strategy=None,
    kv_head_repeat: int = 1,
    scales=None,
):
    """USP's Ulysses attention through the SDMA ops. Inputs are USP's [b, H, s, d] after its joint
    handling (Q carries the joint rows; `joint_key` / `joint_value` are this rank's head slice).
    `scales`: the call's FP8 communication scales, if any."""
    world = dist.get_world_size(group)
    dtype = query.dtype
    if scales is not None:
        query, key, value = fp8.quantize_inputs(query, key, value, scales, backend)
    tensors = [query, key, value, *(x for _, x in extra_inputs)]
    joint_rows = joint_key.shape[2] if joint_key is not None else 0
    reserved = _reserved(joint_rows, joint_strategy, len(tensors))
    rows = [x.shape[2] for x in tensors]
    heads = [x.shape[1] // world for x in tensors]
    groups = _head_groups(*heads)
    spec = ulysses.encode(world, query.shape[0], query.shape[3], rows, heads, reserved, groups)
    stages, offsets = [], [0] * len(tensors)
    for g, sizes in enumerate(ulysses.head_split(heads, groups)):
        pieces = [ulysses.pieces_from_heads(x, world, o, h) for x, o, h in zip(tensors, offsets, sizes)]
        offsets = [o + h for o, h in zip(offsets, sizes)]
        stages.append((g, (), lambda token, pieces=pieces: ulysses.pack_group(pieces)))
    return staged(
        stages,
        spec,
        joint_key=joint_key,
        joint_value=joint_value,
        extra_names=[name for name, _ in extra_inputs],
        backend=backend,
        dropout_p=dropout_p,
        is_causal=is_causal,
        attention_kwargs=attention_kwargs,
        kv_head_repeat=kv_head_repeat,
        group=group,
        scales=scales,
        dtype=dtype,
    )


def _attend_fn(
    backend, dropout_p, is_causal, attention_kwargs, extra_names, joint_front, joint, kv_head_repeat, wire_scales=()
):
    """Run the backend on one head group as USP would after its input all-to-all. With
    `wire_scales` (`finish`) the group is FP8 and its output is quantized for the way back."""
    from xfuser.model_executor.layers import usp

    attention_function = usp._get_attention_function(backend=backend)
    valid = attention_kwargs["valid_kv_len"]
    if wire_scales:
        attention_kwargs = {**attention_kwargs, **fp8.prequantized_kwargs(*wire_scales[:3])}

    def attend(q, k, v, *extras):
        kwargs = dict(attention_kwargs)
        kwargs.update(zip(extra_names, extras))
        if valid is not None and not is_causal and not usp._backend_strips_sp_pad(backend, kwargs):
            if joint:
                # Front joint rows, then the main rows with their trailing pad: keep up to the pad.
                k, v = k[:, :, : joint_front + valid], v[:, :, : joint_front + valid]
            else:
                k, v, kwargs = usp._trim_trailing_kv_padding(k, v, kwargs, backend)
        if joint and valid is not None:
            # The pad is gone, and the joint rows must not be cropped by it again.
            kwargs["valid_kv_len"] = None
        if kv_head_repeat > 1:
            k, v = usp._repeat_kv_heads(k, v, kv_head_repeat)
        out, _ = attention_function(
            q, k, v, dropout_p=dropout_p, is_causal=is_causal, joint_attn_kwargs=None, attention_kwargs=kwargs
        )
        return fp8.quantize_output_eager(out, wire_scales[3]) if wire_scales else out

    return attend


def _group(name: str) -> dist.ProcessGroup:
    return dist.distributed_c10d._resolve_process_group(name)


# Host-issued copies: Inductor runs these ops between CUDA graph partitions instead of capturing
# them (where the tag exists; else a capture falls back to the default all-to-all in begin).
_HOST_ISSUED = (torch.Tag.cudagraph_unsafe,) if hasattr(torch.Tag, "cudagraph_unsafe") else ()
# A call's ops are registered twice: under their name with that tag, and under this suffix
# without it, for copies that a kernel issues and a CUDA graph therefore replays.
_KERNEL_ISSUED = "_kernel_issued"


def _call_op(name: str, fake, mutates_args=()):
    """Decorator registering a function as the call's op `name`, both ways (see _KERNEL_ISSUED)."""

    def register(fn):
        for suffix, tags in (("", _HOST_ISSUED), (_KERNEL_ISSUED, ())):
            op = torch.library.custom_op(f"xfuser::{name}{suffix}", mutates_args=mutates_args, tags=tags)(fn)
            op.register_fake(fake)
        return fn

    return register


def _call_ops():
    """A call's begin, send and finish ops for the way its copies are issued."""
    ops = torch.ops.xfuser
    if kernel_issued():
        return (
            ops.sdma_ulysses_begin_kernel_issued,
            ops.sdma_ulysses_send_kernel_issued,
            ops.sdma_ulysses_finish_kernel_issued,
        )
    return ops.sdma_ulysses_begin, ops.sdma_ulysses_send, ops.sdma_ulysses_finish


@_call_op("sdma_ulysses_begin", lambda ref, spec, group_name, mode: ref.new_empty(0))
def _sdma_ulysses_begin(ref: torch.Tensor, spec: List[int], group_name: str, mode: str) -> torch.Tensor:
    # The config, not the registration, says who issues: only the tag differs between the two.
    ulysses.begin(
        _group(group_name),
        ulysses.Exchange.decode(spec, ref.dtype),
        rccl=mode == "packed",
        kernel_issue=kernel_issued(),
    )
    return ref.new_empty(0)


# `packed` is declared mutated, and handed to finish as well, although neither op writes it:
# the engines read it until finish has waited for the peers' outputs, and only an op that
# uses it keeps torch.compile from recomputing it into a second buffer or reusing its memory
# (for the next group's pack, say) once send has returned.
@_call_op(
    "sdma_ulysses_send", lambda token, packed, group, tensors, group_name: token.new_empty(0), mutates_args=("packed",)
)
def _sdma_ulysses_send(
    token: torch.Tensor, packed: torch.Tensor, group: int, tensors: List[int], group_name: str
) -> torch.Tensor:
    # `tensors` empty: the rest of the group's tensors (ulysses.send).
    ulysses.send(_group(group_name), group, packed, tensors or None)
    return token.new_empty(0)


# Projections that run after a send. Inductor runs a GEMM, an extern kernel, as soon as its
# inputs exist: it would run every projection first (and fuse the groups' norm kernels into
# one) and start no send until the last one is done. `prepare` registers each such projection
# before compilation; the op runs it eagerly, whatever module or kernels it is made of. It is
# found by the address of a tensor its module owns: a graph input, where a key of its own would
# be a constant that differs per block, and every block would compile again.
_ORDERED: List[tuple] = []
# The anchors' addresses as `_project` last saw them, each mapped to its entry's index.
_AT: Dict[int, int] = {}


def _order(owner: torch.nn.Module, anchor: str, project=torch.nn.Module.__call__) -> None:
    """Register `project(owner, x)` for the op, found by `owner`'s tensor named `anchor`; `project(owner, x, x_scale)`
    for an `x` already quantized (`after`)."""
    _ORDERED.append((weakref.ref(owner), anchor, project))


def order(module: torch.nn.Module) -> None:
    """Register `module` for `after` and for `finish`'s `project`, which run `module(x)`."""
    # A plain tensor of its own: a quantized weight may be a tensor subclass (torchao's
    # Float8Tensor) that unwraps itself on its way into the op.
    device = next(t.device for t in (*module.parameters(), *module.buffers()))
    module.register_buffer("_xfuser_sdma_anchor", torch.empty(1, device=device), persistent=False)
    module._xfuser_sdma_after = "_xfuser_sdma_anchor"
    _order(module, module._xfuser_sdma_after)


def _anchor(module: torch.nn.Module) -> torch.Tensor:
    return getattr(module, module._xfuser_sdma_after)


def after(token, module: torch.nn.Module, x, x_scale=None):
    """`module(x)` after the send that returned `token` (a module `prepare` registered). With `x_scale`, `x` is the
    FP8 codes [..., K] of a bf16 input and `x_scale` its [rows, 1] row scales, which `module`, a per-token FP8
    linear, takes as they are."""
    return torch.ops.xfuser.sdma_ulysses_after(token, x, _anchor(module), module.out_features, x_scale)


def _project(x: torch.Tensor, anchor: torch.Tensor, x_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The registered projection that `anchor` finds, run on `x` (on its codes and row scales with `x_scale`)."""
    # Addresses as of this call: a loader or a move may have replaced the tensor since `prepare`.
    # A call reads the one entry `_AT` maps the address to, not every entry. The map is rebuilt
    # when the address is not in it, or its entry's owner is gone or its tensor has moved.
    address = anchor.data_ptr()
    for rebuild in (False, True):
        if rebuild:
            _AT.clear()
            for index, (ref, name, _) in enumerate(_ORDERED):
                tensor = getattr(ref(), name, None)
                if tensor is not None:
                    _AT.setdefault(tensor.data_ptr(), index)
        index = _AT.get(address)
        if index is not None and index < len(_ORDERED):
            ref, name, project = _ORDERED[index]
            owner = ref()
            tensor = getattr(owner, name, None)
            if tensor is not None and tensor.data_ptr() == address:
                return project(owner, x) if x_scale is None else project(owner, x, x_scale)
    raise LookupError("no SDMA projection is registered for this tensor")


@torch.library.custom_op("xfuser::sdma_ulysses_after", mutates_args=())
def _sdma_ulysses_after(
    token: torch.Tensor,
    x: torch.Tensor,
    anchor: torch.Tensor,
    out_features: int,
    x_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _project(x, anchor, x_scale)


@_sdma_ulysses_after.register_fake
def _(token, x, anchor, out_features, x_scale=None):
    return x.new_empty((*x.shape[:-1], out_features), dtype=_projected_dtype(x, x_scale))


def _projected_dtype(x: torch.Tensor, x_scale: Optional[torch.Tensor]) -> torch.dtype:
    """The dtype of a projection of `x`: its own, or the bf16 its FP8 codes stand for."""
    return x.dtype if x_scale is None else torch.bfloat16


def _finish_fake(
    token,
    packed,
    joint_key,
    joint_value,
    spec,
    extra_names,
    indices_k,
    cu_seqlens_k,
    backend,
    dropout_p,
    is_causal,
    valid_kv_len,
    max_seqlen_k,
    window_half,
    window_text,
    kv_head_repeat,
    group_name,
    wire_scales,
    project_input,
    project_anchor,
    project_features,
):
    world, batch, head_dim = spec[0], spec[1], spec[2]
    rows, heads = spec[5], spec[6]
    out = [token.new_empty(batch, rows, world * heads, head_dim)]
    if project_input is not None:
        out.append(project_input.new_empty(*project_input.shape[:-1], project_features))
    return out


@_call_op("sdma_ulysses_finish", _finish_fake)
def _sdma_ulysses_finish(
    token: torch.Tensor,
    packed: List[torch.Tensor],
    joint_key: Optional[torch.Tensor],
    joint_value: Optional[torch.Tensor],
    spec: List[int],
    extra_names: str,
    indices_k: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    backend: str,
    dropout_p: float,
    is_causal: bool,
    valid_kv_len: Optional[int],
    max_seqlen_k: Optional[int],
    window_half: Optional[torch.Tensor],
    window_text: int,
    kv_head_repeat: int,
    group_name: str,
    wire_scales: List[torch.Tensor],
    project_input: Optional[torch.Tensor],
    project_anchor: Optional[torch.Tensor],
    project_features: int,
) -> List[torch.Tensor]:
    # The attention output, then that of the projection `project_anchor` finds, if any (`finish`).
    exchange = ulysses.Exchange.decode(spec, token.dtype)
    joint_front = exchange.reserved[1][0]
    attend = _attend_fn(
        AttentionBackendType[backend],
        dropout_p,
        is_causal,
        {
            "valid_kv_len": valid_kv_len,
            "indices_k": indices_k,
            "cu_seqlens_k": cu_seqlens_k,
            "max_seqlen_k": max_seqlen_k,
            ATTENTION_WINDOW_KEY: None if window_half is None else AttentionWindow(window_half, window_text),
        },
        # Custom ops take no list of strings: the names travel comma-joined.
        extra_names.split(",") if extra_names else [],
        joint_front,
        joint_key is not None,
        kv_head_repeat,
        wire_scales,
    )
    local: Sequence[Optional[torch.Tensor]] = [None, joint_key, joint_value] + [None] * (exchange.tensors - 3)
    projected = []
    project = None if project_input is None else lambda: projected.append(_project(project_input, project_anchor))
    out = ulysses.finish(_group(group_name), attend, local, project)
    return [out, *projected]


# --- SDMA attention processors -----------------------------------------------------------------
#
# A model registers, for an attention processor class of its, a subclass that overlaps the
# Q/K/V projection with the exchange and otherwise runs the base class's path. Two kinds:
# - `sdma_grouped_qkv` (an attribute or property, true for the processors that use it):
#   Q/K/V are projected one head group at a time (`grouped_qkv_attention`), for models whose
#   QK norm and RoPE act per head. `prepare` copies each module's weight rows per group.
# - `sdma_qk_first(attn)` (a static check of the module): Q/K are sent before V is projected,
#   in one head group (`qk_first_attention`), for models whose QK norm spans every head.

_PROCESSORS: Dict[type, type] = {}


def _overlap_backend(backend, attention_kwargs, attn=None):
    """(The backend (`backend`, or the runtime's), the call's FP8 scales or None) of a call that
    overlaps its projection with the exchange, or None when it cannot: for a reason `call_reason`
    gives (warned), or under FP8 communication without the scales of `attn` (a path that does not
    quantize, or a calibration step, which USP's path observes)."""
    runtime = get_runtime_state()
    if backend is None:
        backend = runtime.attention_backend
    scales = None
    if runtime.fp8_comms is not None:
        scales = None if attn is None else fp8.synced_call(runtime.fp8_comms, attn, backend)
        if scales is None:
            return None
    reason = call_reason(
        backend=backend,
        ring_world_size=get_ring_parallel_world_size(),
        joint_strategy=None,
        has_kv_cache=False,
        head_balanced=runtime.runtime_config.use_sparseattn_head_balance,
        attention_kwargs=attention_kwargs,
    )
    if reason is not None:
        warn_fallback(reason)
        return None
    return backend, scales


def sdma_processor(base: type):
    """Class decorator registering an SDMA attention processor for `base`, its base class.

    `prepare` turns `base` instances into the subclass in place (models may share one
    processor instance across blocks and set its state per stage), so the subclass may add
    behaviour but no state of its own: no __init__."""

    def register(cls):
        if not issubclass(cls, base) or "__init__" in vars(cls):
            raise TypeError(f"{cls.__name__} must subclass {base.__name__} and add no __init__")
        _PROCESSORS[base] = cls
        return cls

    return register


# A model may also register, for a block class of its, a function that sets such a block up to
# issue work it runs beside its attention, on the same input, after the attention's last send
# (`staged`'s `beside`): FLUX.3's feed-forward. Until then, finish's waits for the exchange have
# nothing queued behind them. The function returns whether it set the block up.
_BLOCKS: Dict[type, Callable[[torch.nn.Module], bool]] = {}


def sdma_block(base: type):
    """Decorator registering `setup(block) -> bool` for the blocks of class `base`, which
    `prepare` calls on each after it has set up the attention modules."""

    def register(setup):
        _BLOCKS[base] = setup
        return setup

    return register


def prepare(pipe, components, *, cpu_offload: bool) -> None:
    """Set up the attention modules of `pipe`'s `components` for --ulysses_sdma_overlap_qkv,
    before compilation sees them: swap in the registered SDMA processors, and copy the Q/K/V
    weight rows per head group for those that project one group at a time. Then set up the
    blocks a model registered (`sdma_block`).

    Not the copies under CPU offload: the offload hooks, already set up, would not move them,
    and offloading is for the memory they would spend. Those modules then project Q/K/V for
    all heads at once, as without the option. Sending Q/K first copies nothing and still
    applies."""
    world = get_ulysses_parallel_world_size()
    if not overlap_qkv() or world <= 1:
        return
    for name in components:
        component = getattr(pipe, name, None)
        if not isinstance(component, torch.nn.Module):
            continue
        grouped = offloaded = qk_first = 0
        for attn in component.modules():
            processor = getattr(attn, "processor", None)
            sdma = _PROCESSORS.get(type(processor))
            if sdma is not None:
                processor.__class__ = sdma
            if getattr(processor, "sdma_grouped_qkv", False):
                if cpu_offload:
                    offloaded += 1
                else:
                    grouped += _prepare_grouped_qkv(attn, world)
                    if hasattr(attn, "shared_ulysses_degree"):
                        # Its calls run on this rank's Ulysses group or on every guidance branch's ranks.
                        attn._xfuser_sdma_qkv_shared = torch.nn.Module()
                        _prepare_grouped_qkv(attn, attn.shared_ulysses_degree, attn._xfuser_sdma_qkv_shared)
            check = getattr(processor, "sdma_qk_first", None)
            if check is not None and check(attn):
                order(attn.to_v)
                qk_first += 1
        beside = 0
        for block in list(component.modules()):
            setup = _BLOCKS.get(type(block))
            beside += setup is not None and setup(block)
        if grouped:
            log(f"{name}: {grouped} attention modules project Q/K/V one head group at a time.")
        if beside:
            # From every rank: each sets its own blocks up.
            log(
                f"{name}: {beside} blocks issue the work beside their attention after its last SDMA send.",
                log_from_all_processes=True,
            )
        if offloaded:
            log(f"{name}: {offloaded} attention modules project Q/K/V for all heads at once under CPU offload.")
        if qk_first:
            log(
                f"{name}: {qk_first} attention modules send Q/K before projecting V, in one head group "
                "(--ulysses_sdma_head_groups does not apply to them)."
            )


# --- Q/K/V projected one head group at a time -----------------------------------------------
#
# Each head group's Q/K/V come out of a GEMM over that group's weight rows, go through the
# model's per-head norm and RoPE, and are sent before the next group is projected, so the
# group's exchange overlaps the next projection. The weight rows are copied by `prepare`, before
# compilation, once per attention module and size of the Ulysses groups it runs on.

_GROUPED = "_xfuser_sdma_qkv"


def _linear_weight(module):
    """(weight as [out, in], whether it is stored transposed), or None unless `module` is a plain
    nn.Linear or one whose weight `transpose_plain_linears` stored transposed."""
    if plain_linear(module):
        return module.weight, False
    if type(module) is TransposedLinear:
        return module.weight.t(), True
    return None


def _qkv_parts(attn):
    """((weight, bias) of Q, K and V, whether their weights are stored transposed), or None unless
    they are plain (or transposed) nn.Linear layers of one shape and layout."""
    if getattr(attn, "fused_projections", False) and hasattr(attn, "to_qkv"):
        found = _linear_weight(attn.to_qkv)
        if found is None:
            return None
        (weight, transposed), bias = found, attn.to_qkv.bias
        n = weight.shape[0] // 3
        parts = [(weight[i * n : (i + 1) * n], None if bias is None else bias[i * n : (i + 1) * n]) for i in range(3)]
        return parts, transposed
    linears = [getattr(attn, name, None) for name in ("to_q", "to_k", "to_v")]
    found = [None if m is None else _linear_weight(m) for m in linears]
    if any(f is None for f in found) or len({f[1] for f in found}) != 1:
        return None
    if len({w.shape for w, _ in found}) != 1:
        return None
    return [(w, m.bias) for (w, _), m in zip(found, linears)], found[0][1]


def _quantized_qkv(attn, linear_type, weight_name):
    """Q, K and V as quantized `linear_type` linears of one shape, whose quantized weight
    `weight_name` is whole on this rank, or None."""
    linears = [getattr(attn, name, None) for name in ("to_q", "to_k", "to_v")]
    if not all(
        type(m) is linear_type
        and hasattr(m, weight_name)
        # Sharded (FSDP) weights are DTensors with placements, as in plain_linear.
        and not hasattr(getattr(m, weight_name), "placements")
        for m in linears
    ):
        return None
    if len({(m.in_features, m.out_features, m.bias is None) for m in linears}) != 1:
        return None
    return linears


def _mxfp6_qkv(attn):
    """Q, K and V as quantized MXFP6 linears of one shape, or None."""
    from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear

    return _quantized_qkv(attn, xFuserMXFP6Linear, "weight_packed")


def _fp8_qkv(attn):
    """Q, K and V as AITER per-token FP8 linears of one shape, or None."""
    return _quantized_qkv(attn, xFuserFP8PerTokenLinear, "weight_fp8")


# --- Q/K sent before V is projected ------------------------------------------------------------
#
# A model whose QK norm spans every head (Wan) cannot project one head group at a time, but it
# can send Q and K, with all heads, as soon as they are normed and rotated, and project V while
# they move.


def qk_first_attention(
    attn, ref, project_qk, project_v, *, heads, head_dim, backend, attention_kwargs, group: dist.ProcessGroup
):
    """Ulysses attention in one head group with Q/K sent before V is projected; returns USP's
    [b, H, s, d], or None when the call cannot take this path (the processor runs its usual one).

    `ref` is the [b, s, ...] input (batch, rows, dtype). `project_qk(scales, dtype)` returns Q and
    K packed peer by peer: for each rank p, Q's then K's [b, s, H/P, d] slice of rank p's heads;
    under FP8 communication (`scales`: Q's and K's, else None) quantized to `dtype` as
    `fp8_comms.quantize_inputs` with hadamard.rotate_qk would, or None to leave the call.
    `project_v(token)` returns V as [b, H, s, d]; it should project through
    `after(token, attn.to_v, ...)`, which keeps the projection after the Q/K send under
    torch.compile, whatever module `attn.to_v` is (`prepare` registers it).
    """
    # This fast path bypasses USP and cannot gather or merge Attention2D row/column shards.
    if is_attention2d_enabled() or not selected():
        return None
    world = dist.get_world_size(group)
    if world <= 1 or heads % world:
        return None
    found = _overlap_backend(backend, attention_kwargs, attn)
    if found is None:
        return None
    backend, scales = found
    wire_dtype = None if scales is None else fp8.hadamard_wire_dtype(backend)
    if scales is not None and wire_dtype is None:
        return None
    packed_qk = project_qk(None if scales is None else scales[:2], wire_dtype)
    if packed_qk is None:
        return None
    per_rank = heads // world

    def pack_v(token):
        value = project_v(token)
        if scales is not None:
            value = fp8.quantize_output(value, scales.v_scale)
        return ulysses.pack_group([ulysses.pieces_from_heads(value, world, 0, per_rank)])

    spec = ulysses.encode(world, ref.shape[0], head_dim, [ref.shape[1]] * 3, [per_rank] * 3, [(0, 0)] * 3, 1)
    stages = [(0, (0, 1), lambda token: packed_qk), (0, (2,), pack_v)]
    return staged(
        stages, spec, backend=backend, attention_kwargs=attention_kwargs, group=group, scales=scales, dtype=ref.dtype
    )


def _prepare_grouped_qkv(attn: torch.nn.Module, world: int, held: Optional[torch.nn.Module] = None) -> bool:
    """Copy the attention module's Q/K/V weight rows (packed ones for MXFP6 linears, FP8 ones with
    their scales for per-token FP8 linears) per head group, for `world` Ulysses ranks and the
    configured head groups, into `held` (the module itself by default); False if its projections
    cannot be split."""
    held = attn if held is None else held
    found = _qkv_parts(attn)
    mxfp6 = None if found is not None else _mxfp6_qkv(attn)
    fp8 = None if found is not None or mxfp6 is not None else _fp8_qkv(attn)
    heads = getattr(attn, "heads", None)
    if (found is None and mxfp6 is None and fp8 is None) or not heads or heads % world:
        return False
    if found is not None:
        parts, transposed = found
    elif mxfp6 is not None:
        parts, transposed = [(m.weight_packed, m.bias) for m in mxfp6], False
    else:
        parts, transposed = [(m.weight_fp8, m.bias) for m in fp8], False
    out_features = parts[0][0].shape[0] if mxfp6 is None else mxfp6[0].out_features
    head_dim = out_features // heads
    per_rank = heads // world
    sizes = ulysses.head_split((per_rank,), _head_groups(per_rank))
    device = parts[0][0].device
    if mxfp6 is not None:
        from xfuser.model_executor.layers.mxfp6_linear import gather_packed_rows, packed_row_gather_matches

        # A group's rows must fill whole 256-row tiles of AITER's packed layout.
        if any(3 * world * h * head_dim % 256 for (h,) in sizes):
            return False
        if not packed_row_gather_matches(device, mxfp6[0].in_features):
            warn_once(logger, "The installed AITER packs MXFP6 rows differently: Q/K/V stay one projection.")
            return False
    offset = 0
    with torch.no_grad():
        for g, (h,) in enumerate(sizes):
            rows = torch.tensor(
                [
                    (p * per_rank + offset + j) * head_dim + e
                    for p in range(world)
                    for j in range(h)
                    for e in range(head_dim)
                ],
                device=device,
            )
            bias = None if parts[0][1] is None else torch.cat([b.index_select(0, rows) for _, b in parts])
            if mxfp6 is not None:
                weight, scale = gather_packed_rows(
                    [(m.weight_packed, m.weight_scale, out_features, rows) for m in mxfp6]
                )
                held.register_buffer(f"{_GROUPED}_s{g}", scale, persistent=False)
            elif fp8 is not None:
                weight, scale = gather_rows(fp8, rows)
                held.register_buffer(f"{_GROUPED}_s{g}", scale, persistent=False)
            else:
                weight = torch.cat([w.index_select(0, rows) for w, _ in parts])
                if transposed:
                    weight = weight.t().contiguous()
            held.register_buffer(f"{_GROUPED}_w{g}", weight, persistent=False)
            held.register_buffer(f"{_GROUPED}_b{g}", bias, persistent=False)
            offset += h
    held._xfuser_sdma_qkv_layout = (world, sizes, head_dim)
    held._xfuser_sdma_qkv_transposed = transposed
    held._xfuser_sdma_qkv_format = "mxfp6" if mxfp6 is not None else "fp8" if fp8 is not None else None
    for g in range(len(sizes)):
        _order(held, f"{_GROUPED}_w{g}", lambda held, x, x_scale=None, g=g: _group_projection(held, x, g, x_scale))
    return True


def _held_for(attn, world):
    """The module holding the rows `_prepare_grouped_qkv` copied of `attn` for `world` ranks, or None."""
    for held in (attn, getattr(attn, "_xfuser_sdma_qkv_shared", None)):
        layout = getattr(held, "_xfuser_sdma_qkv_layout", None)
        if layout is not None and layout[0] == world:
            return held
    return None


def _group_projection(held, x, g, x_scale=None):
    """Head group `g`'s Q/K/V projection of `x`, from the rows `_prepare_grouped_qkv` copied; with `x_scale`, of the
    FP8 codes `x` and their row scales (per-token FP8 only)."""
    weight, bias = getattr(held, f"{_GROUPED}_w{g}"), getattr(held, f"{_GROUPED}_b{g}")
    if held._xfuser_sdma_qkv_format is None:
        return torch.nn.functional.linear(x, weight.t() if held._xfuser_sdma_qkv_transposed else weight, bias)
    scale = getattr(held, f"{_GROUPED}_s{g}")
    if held._xfuser_sdma_qkv_format == "fp8":
        return fp8_per_token_linear(x, weight, scale, bias, x_scale)
    world, sizes, head_dim = held._xfuser_sdma_qkv_layout
    out_features = 3 * world * sizes[g][0] * head_dim
    qkv = torch.ops.xfuser.mxfp6_gemm(x.reshape(-1, x.shape[-1]), weight, scale, out_features, x.shape[-1])
    qkv = qkv.reshape(*x.shape[:-1], out_features)
    return qkv if bias is None else qkv + bias


def grouped_qkv_attention(
    attn,
    hidden_states,
    norm_rope,
    *,
    backend,
    attention_kwargs,
    group: dist.ProcessGroup,
    pack=None,
    quant_pack=None,
    beside=None,
    x_scale=None,
):
    """Ulysses attention with Q/K/V projected one head group at a time; returns USP's [b, H, s, d],
    or None when the call cannot take this path (the processor then runs its usual one).
    `beside` is `staged`'s, for work the block runs on `hidden_states` beside the attention: the
    call then returns (that output, the work's output).

    `norm_rope(q, k, v)` takes one group's [b, s, h, d] projections, with every rank's heads of
    the group, and returns them normed and rotated, as the model does for all heads.
    `pack(qkv, world, head_dim)`, if given, replaces both `norm_rope` and `ulysses.pack_group` for
    a group: from the group's [b, s, 3 * h * d] projection it returns what they would give, up to
    rounding, or None to leave the group to them. Under FP8 communication the call takes this path
    only with `quant_pack(qkv, world, head_dim, scales, dtype)`, which then stands for `norm_rope`,
    the FP8 quantization and the packing of a group, for a backend whose Q/K rotation is
    hadamard.rotate_qk (`scales`: Q's, K's and V's; `dtype`: the FP8 one); a group it returns None
    for is quantized after `norm_rope`.

    With `x_scale`, `hidden_states` is the FP8 codes [b, s, K] of the bf16 input and `x_scale` its [b * s, 1] row
    scales, computed once: per-token FP8 Q/K/V then take them for every group instead of quantizing the input again.
    """
    if not overlap_qkv():
        return None
    world = dist.get_world_size(group)
    held = _held_for(attn, world)
    if held is None:
        return None
    found = _overlap_backend(backend, attention_kwargs, attn)
    if found is None:
        return None
    backend, scales = found
    wire_dtype = None
    if scales is not None:
        # Quantized in torch the groups cost more than one call on USP's path at large sizes.
        wire_dtype = None if quant_pack is None else fp8.hadamard_wire_dtype(backend)
        if wire_dtype is None:
            return None
    _, sizes, head_dim = held._xfuser_sdma_qkv_layout
    per_rank = sum(h for (h,) in sizes)
    batch, rows = hidden_states.shape[:2]
    groups = _head_groups(per_rank)
    if sizes != ulysses.head_split((per_rank,), groups):
        return None
    spec = ulysses.encode(world, batch, head_dim, [rows] * 3, [per_rank] * 3, [(0, 0)] * 3, groups)

    def produce(token, g):
        if token is None:
            qkv = _group_projection(held, hidden_states, g, x_scale)
        else:
            anchor = getattr(held, f"{_GROUPED}_w{g}")
            out_features = 3 * world * sizes[g][0] * head_dim
            qkv = torch.ops.xfuser.sdma_ulysses_after(token, hidden_states, anchor, out_features, x_scale)
        if scales is None:
            group_packed = None if pack is None else pack(qkv, world, head_dim)
        else:
            group_packed = quant_pack(qkv, world, head_dim, scales[:3], wire_dtype)
        if group_packed is not None:
            return group_packed
        q, k, v = (x.unflatten(-1, (-1, head_dim)) for x in qkv.chunk(3, dim=-1))
        q, k, v = norm_rope(q, k, v)
        if scales is not None:
            q, k, v = fp8.quantize_inputs(q, k, v, scales, backend)
        return ulysses.pack_group([ulysses.pieces_from_grouped(x, world) for x in (q, k, v)])

    return staged(
        [(g, (), lambda token, g=g: produce(token, g)) for g in range(len(sizes))],
        spec,
        backend=backend,
        attention_kwargs=attention_kwargs,
        group=group,
        beside=beside,
        scales=scales,
        dtype=_projected_dtype(hidden_states, x_scale),
    )
