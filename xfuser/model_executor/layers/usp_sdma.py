"""USP's Ulysses attention with the all-to-alls on SDMA copy engines (ROCm).

Selected with --ulysses_a2a sdma (the default is `default`: the process group's
all-to-all). --ulysses_sdma_head_groups (default 2) splits each rank's heads into groups
whose exchanges overlap the other groups' attention, and --ulysses_sdma_group_streams runs
each group's attention on a stream of its own; see xfuser/core/distributed/sdma/ulysses.py.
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
overlaps the projection of the next.

The transport queues its copies from the host, so a CUDA graph would not replay them. The
runner compiles the transformer without CUDA graphs (`compile_mode`); its other components
keep theirs. Where --ulysses_sdma_overlap_qkv projects Q/K/V one head group at a time it also
compiles the transformer in Inductor's deterministic mode without persistent reductions
(`compile_kwargs`), so results repeat from run to run and do not depend on the resolution
compiled first. The ops are also tagged cudagraph_unsafe, so a model compiled with
graphs some other way runs them between graph partitions.

With --ulysses_sdma_kernel_issue a kernel on the compute stream issues the copies instead
(sdma/transport.py). A CUDA graph then captures a call like any other kernels and replays it,
so the transformer keeps its graphs, and the call goes through a second registration of the
ops without the tag. --ulysses_sdma_transport mori (opt-in) runs the calls on MoRI's
SdmaAll2allvOp instead of xDiT's own library (sdma/mori_transport.py); its copies are always
issued by a kernel, so it implies --ulysses_sdma_kernel_issue.

The path covers Ulysses with joint tensors (front or rear), extra per-head inputs and
grouped-query K/V, with a dense backend. Ring attention, FP8 communication, the PipeFusion
KV cache, head balancing, sparse backends, a trailing SP pad behind rear joint tensors and
attention_kwargs it does not forward stay on the default all-to-all. A call made while a
CUDA graph is being captured anyway (by torch.cuda.graph, or a torch without graph
partitioning) exchanges the packed tensors over the default all-to-all.

FP8 communication travels only where Q/K/V are projected one head group at a time and the model
has a kernel that quantizes a group as it packs it (`grouped_qkv_attention`, `quant_pack`); the
output is quantized before it is sent back (xfuser/core/distributed/fp8_comms.py), so the
exchange itself is the same.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from xfuser.config.ulysses_a2a import UlyssesA2AConfig
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import (
    get_ring_parallel_world_size,
    get_runtime_state,
    get_ulysses_parallel_world_size,
    is_attention2d_enabled,
    runtime_state_is_initialized,
)
import xfuser.core.distributed.fp8_comms as fp8
from xfuser.core.distributed.sdma import ulysses
from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.layers.plain_linear import plain_linear
from xfuser.model_executor.layers.transposed_linear import TransposedLinear
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)

# Keys of attention_kwargs that dense backends read and the ops do not carry to them
# (they carry valid_kv_len and the varlen key packing): a call that sets one stays on
# the default all-to-all. Every other key configures sparse backends, which never take this path.
_UNFORWARDED_KWARGS = ("attn_mask", "pre_quantized", "q_descale", "k_descale", "v_descale", "seqlens_k", "return_lse")


_DEFAULT = UlyssesA2AConfig()
_warned = set()
# The same compilation without CUDA graphs.
_WITHOUT_CUDAGRAPHS = {"reduce-overhead": "default", "max-autotune": "max-autotune-no-cudagraphs"}


def _config() -> UlyssesA2AConfig:
    """The runtime config's Ulysses all-to-all options (the defaults before, or without, one)."""
    if not runtime_state_is_initialized():
        return _DEFAULT
    return getattr(get_runtime_state().runtime_config, "ulysses_a2a", _DEFAULT)


def selected() -> bool:
    """Whether Ulysses calls take this path (SDMA, or its layout over the default all-to-all)."""
    return _config().mode != "default"


def uses_sdma() -> bool:
    """Whether Ulysses calls move their data with SDMA copies."""
    return _config().mode == "sdma"


def overlap_qkv() -> bool:
    return selected() and _config().overlap_qkv


def sdma_transport() -> str:
    """The transport the SDMA copies run on (--ulysses_sdma_transport): rocr or mori."""
    return getattr(_config(), "transport", "rocr")


def kernel_issued() -> bool:
    """Whether a kernel on the compute stream issues the SDMA copies (--ulysses_sdma_kernel_issue,
    implied by the mori transport), so that a CUDA graph replays them, rather than the host."""
    return uses_sdma() and (_config().kernel_issue or sdma_transport() == "mori")


def compile_mode(mode: str) -> str:
    """The torch.compile mode for a component whose Ulysses attention takes this path: without
    CUDA graphs when the transport issues its copies from the host. With graphs, Inductor runs
    the ops between graph partitions, which costs a step more than the graphs save."""
    if mode not in _WITHOUT_CUDAGRAPHS or not uses_sdma() or kernel_issued():
        return mode
    if get_ulysses_parallel_world_size() <= 1:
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
    fp8_comms,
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
    if fp8_comms is not None:
        return "FP8 communication"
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


def unsupported_reason(query, key, value, *, extra_inputs, **settings) -> Optional[str]:
    """Why this USP call cannot take the SDMA path, or None if it can (settings: `call_reason`'s)."""
    reason = call_reason(**settings)
    if reason is not None:
        return reason
    tensors = [query, key, value, *(x for _, x in extra_inputs)]
    if len({(x.shape[0], x.shape[3], x.dtype) for x in tensors}) != 1 or key.shape != value.shape:
        return "tensors of different batch, head dim or dtype"
    if any(x.shape != query.shape for _, x in extra_inputs):
        return "extra inputs not shaped like the query"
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


def begin(query, rows, heads, reserved, group: dist.ProcessGroup):
    """Open a call: returns (token, the exchange's integer spec, per group per tensor heads)."""
    world = dist.get_world_size(group)
    config = _config()
    spec = ulysses.encode(world, query.shape[0], query.shape[3], rows, heads, reserved, config.head_groups)
    token = _call_ops()[0](query, spec, group.group_name, config.mode)
    return token, spec, ulysses.head_split(heads, config.head_groups)


def finish(
    token,
    packed,
    spec,
    *,
    joint_key,
    joint_value,
    extra_names,
    backend,
    dropout_p,
    is_causal,
    attention_kwargs,
    kv_head_repeat,
    group: dist.ProcessGroup,
    wire_scales: Sequence[torch.Tensor] = (),
):
    """Attend and exchange back; returns USP's [b, H, s, d] (a transposed view of [b, s, H, d]).
    `wire_scales`: an FP8 call's Q, K, V and output scales (`packed` is then FP8, and so is the
    output returned, for the caller to dequantize)."""
    kwargs = attention_kwargs or {}
    out = _call_ops()[2](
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
        int(kv_head_repeat),
        _config().group_streams,
        group.group_name,
        list(wire_scales),
    )
    return out.transpose(1, 2)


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
):
    """USP's Ulysses attention through the SDMA ops. Inputs are USP's [b, H, s, d] after its joint
    handling (Q carries the joint rows; `joint_key` / `joint_value` are this rank's head slice)."""
    world = dist.get_world_size(group)
    tensors = [query, key, value, *(x for _, x in extra_inputs)]
    joint_rows = joint_key.shape[2] if joint_key is not None else 0
    reserved = _reserved(joint_rows, joint_strategy, len(tensors))
    rows = [x.shape[2] for x in tensors]
    heads = [x.shape[1] // world for x in tensors]
    token, spec, sizes = begin(query, rows, heads, reserved, group)
    send = _call_ops()[1]
    offsets = [0] * len(tensors)
    packed = []
    for g, group_sizes in enumerate(sizes):
        pieces = [ulysses.pieces_from_heads(x, world, offsets[t], group_sizes[t]) for t, x in enumerate(tensors)]
        offsets = [o + h for o, h in zip(offsets, group_sizes)]
        packed.append(ulysses.pack_group(pieces))
        token = send(token, packed[-1], g, [], group.group_name)
    return finish(
        token,
        packed,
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
        transport_name=sdma_transport(),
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


# A head group's Q/K/V projection after the previous group's send. Inductor would otherwise
# run every group's GEMM first (it fuses the groups' norm kernels into one) and start no send
# until the last projection is done. The GEMM is an extern kernel under Inductor either way.
@torch.library.custom_op("xfuser::sdma_ulysses_linear", mutates_args=())
def _sdma_ulysses_linear(
    token: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return torch.nn.functional.linear(x, weight, bias)


@_sdma_ulysses_linear.register_fake
def _(token, x, weight, bias):
    return x.new_empty(*x.shape[:-1], weight.shape[0])


# The same for a group's MXFP6 rows; `x` is [rows, in_features].
@torch.library.custom_op("xfuser::sdma_ulysses_mxfp6_linear", mutates_args=())
def _sdma_ulysses_mxfp6_linear(
    token: torch.Tensor,
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    return torch.ops.xfuser.mxfp6_gemm(x, weight_packed, weight_scale, out_features, in_features)


@_sdma_ulysses_mxfp6_linear.register_fake
def _(token, x, weight_packed, weight_scale, out_features, in_features):
    return x.new_empty(x.shape[0], out_features)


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
    kv_head_repeat,
    concurrent,
    group_name,
    wire_scales,
):
    world, batch, head_dim = spec[0], spec[1], spec[2]
    rows, heads = spec[5], spec[6]
    return token.new_empty(batch, rows, world * heads, head_dim)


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
    kv_head_repeat: int,
    concurrent: bool,
    group_name: str,
    wire_scales: List[torch.Tensor],
) -> torch.Tensor:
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
        },
        # Custom ops take no list of strings: the names travel comma-joined.
        extra_names.split(",") if extra_names else [],
        joint_front,
        joint_key is not None,
        kv_head_repeat,
        wire_scales,
    )
    local: Sequence[Optional[torch.Tensor]] = [None, joint_key, joint_value] + [None] * (exchange.tensors - 3)
    return ulysses.finish(_group(group_name), attend, local, concurrent)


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
        fp8_comms=None,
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


def prepare(pipe, components, *, cpu_offload: bool) -> None:
    """Set up the attention modules of `pipe`'s `components` for --ulysses_sdma_overlap_qkv,
    before compilation sees them: swap in the registered SDMA processors, and copy the Q/K/V
    weight rows per head group for those that project one group at a time.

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
            check = getattr(processor, "sdma_qk_first", None)
            qk_first += check is not None and check(attn)
        if grouped:
            log(f"{name}: {grouped} attention modules project Q/K/V one head group at a time.")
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
# group's exchange overlaps the next projection. The weight rows are copied once per
# attention module by `prepare`, before compilation.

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


def _mxfp6_qkv(attn):
    """Q, K and V as quantized MXFP6 linears of one shape, or None."""
    from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear

    linears = [getattr(attn, name, None) for name in ("to_q", "to_k", "to_v")]
    if not all(
        type(m) is xFuserMXFP6Linear
        and hasattr(m, "weight_packed")
        # Sharded (FSDP) weights are DTensors with placements, as in plain_linear.
        and not hasattr(m.weight_packed, "placements")
        for m in linears
    ):
        return None
    if len({(m.in_features, m.out_features, m.bias is None) for m in linears}) != 1:
        return None
    return linears


# --- Q/K sent before V is projected ------------------------------------------------------------
#
# A model whose QK norm spans every head (Wan) cannot project one head group at a time, but it
# can send Q and K, with all heads, as soon as they are normed and rotated, and project V while
# they move.


def qk_first_attention(
    ref, project_qk, project_v, *, heads, head_dim, backend, attention_kwargs, group: dist.ProcessGroup
):
    """Ulysses attention in one head group with Q/K sent before V is projected; returns USP's
    [b, H, s, d], or None when the call cannot take this path (the processor runs its usual one).

    `ref` is the [b, s, ...] input (batch, rows, dtype). `project_qk()` returns Q and K packed
    peer by peer: for each rank p, Q's then K's [b, s, H/P, d] slice of rank p's heads.
    `project_v(token)` returns V as [b, H, s, d]; it should project through
    `torch.ops.xfuser.sdma_ulysses_linear(token, ...)`, which keeps the projection after the Q/K
    send under torch.compile.
    """
    # This fast path bypasses USP and cannot gather or merge Attention2D row/column shards.
    if is_attention2d_enabled() or not selected():
        return None
    world = dist.get_world_size(group)
    if world <= 1 or heads % world:
        return None
    found = _overlap_backend(backend, attention_kwargs)
    if found is None:
        return None
    backend, _ = found
    per_rank = heads // world
    spec = ulysses.encode(world, ref.shape[0], head_dim, [ref.shape[1]] * 3, [per_rank] * 3, [(0, 0)] * 3, 1)
    begin_op, send, _ = _call_ops()
    packed_qk = project_qk()
    # Opened on the packed Q/K: under torch.compile the call is armed once Q/K exist.
    token = begin_op(packed_qk, spec, group.group_name, _config().mode)
    token = send(token, packed_qk, 0, [0, 1], group.group_name)
    value = project_v(token)
    packed_v = ulysses.pack_group([ulysses.pieces_from_heads(value, world, 0, per_rank)])
    token = send(token, packed_v, 0, [2], group.group_name)
    return finish(
        token,
        [packed_qk, packed_v],
        spec,
        joint_key=None,
        joint_value=None,
        extra_names=[],
        backend=backend,
        dropout_p=0.0,
        is_causal=False,
        attention_kwargs=attention_kwargs,
        kv_head_repeat=1,
        group=group,
    )


def _prepare_grouped_qkv(attn: torch.nn.Module, world: int) -> bool:
    """Copy the attention module's Q/K/V weight rows (packed ones for MXFP6 linears) per head
    group, for `world` Ulysses ranks and the configured head groups; False if its projections
    cannot be split."""
    found = _qkv_parts(attn)
    mxfp6 = None if found is not None else _mxfp6_qkv(attn)
    heads = getattr(attn, "heads", None)
    if (found is None and mxfp6 is None) or not heads or heads % world:
        return False
    parts, transposed = found if found is not None else ([(m.weight_packed, m.bias) for m in mxfp6], False)
    out_features = parts[0][0].shape[0] if mxfp6 is None else mxfp6[0].out_features
    head_dim = out_features // heads
    per_rank = heads // world
    sizes = ulysses.head_split((per_rank,), _config().head_groups)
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
            if mxfp6 is None:
                weight = torch.cat([w.index_select(0, rows) for w, _ in parts])
                if transposed:
                    weight = weight.t().contiguous()
            else:
                weight, scale = gather_packed_rows(
                    [(m.weight_packed, m.weight_scale, out_features, rows) for m in mxfp6]
                )
                attn.register_buffer(f"{_GROUPED}_s{g}", scale, persistent=False)
            attn.register_buffer(f"{_GROUPED}_w{g}", weight, persistent=False)
            attn.register_buffer(f"{_GROUPED}_b{g}", bias, persistent=False)
            offset += h
    attn._xfuser_sdma_qkv_layout = (world, sizes, head_dim)
    attn._xfuser_sdma_qkv_transposed = transposed
    attn._xfuser_sdma_qkv_mxfp6 = mxfp6 is not None
    return True


def _mxfp6_group_projection(token, x, weight_packed, weight_scale, bias, out_features):
    """A head group's Q/K/V from its MXFP6 rows; after the previous group's send when `token`
    is given."""
    args = (x.reshape(-1, x.shape[-1]), weight_packed, weight_scale, out_features, x.shape[-1])
    if token is None:
        qkv = torch.ops.xfuser.mxfp6_gemm(*args)
    else:
        qkv = torch.ops.xfuser.sdma_ulysses_mxfp6_linear(token, *args)
    qkv = qkv.reshape(*x.shape[:-1], out_features)
    return qkv if bias is None else qkv + bias


def grouped_qkv_attention(
    attn, hidden_states, norm_rope, *, backend, attention_kwargs, group: dist.ProcessGroup, pack=None, quant_pack=None
):
    """Ulysses attention with Q/K/V projected one head group at a time; returns USP's [b, H, s, d],
    or None when the call cannot take this path (the processor then runs its usual one).

    `norm_rope(q, k, v)` takes one group's [b, s, h, d] projections, with every rank's heads of
    the group, and returns them normed and rotated, as the model does for all heads.
    `pack(qkv, world, head_dim)`, if given, replaces both `norm_rope` and `ulysses.pack_group` for
    a group: from the group's [b, s, 3 * h * d] projection it returns what they would give, up to
    rounding, or None to leave the group to them. Under FP8 communication the call takes this path
    only with `quant_pack(qkv, world, head_dim, scales, dtype)`, which then stands for `norm_rope`,
    the FP8 quantization and the packing of a group, for a backend whose Q/K rotation is
    hadamard.rotate_qk (`scales`: Q's, K's and V's; `dtype`: the FP8 one); a group it returns None
    for is quantized after `norm_rope`.
    """
    if not overlap_qkv():
        return None
    layout = getattr(attn, "_xfuser_sdma_qkv_layout", None)
    world = dist.get_world_size(group)
    if layout is None or layout[0] != world:
        return None
    found = _overlap_backend(backend, attention_kwargs, attn)
    if found is None:
        return None
    backend, scales = found
    wire_dtype = None
    if scales is not None:
        # Quantized in torch the groups cost more than the default all-to-all saves at large sizes.
        wire_dtype = None if quant_pack is None else fp8.hadamard_wire_dtype(backend)
        if wire_dtype is None:
            return None
    _, sizes, head_dim = layout
    if sizes != ulysses.head_split((sum(h for (h,) in sizes),), _config().head_groups):
        return None
    per_rank = sum(h for (h,) in sizes)
    # A view of hidden_states, not a new tensor: only that orders the call after the previous
    # block's, which Inductor could otherwise open while that one is still open.
    ref = hidden_states[:, :1, None, :1].expand(-1, -1, -1, head_dim)
    # The exchange takes its dtype from this tensor: FP8 under FP8 communication.
    token, spec, _ = begin(
        ref if scales is None else fp8.quantize_output(ref, scales.o_scale),
        [hidden_states.shape[1]] * 3,
        [per_rank] * 3,
        [(0, 0)] * 3,
        group,
    )
    send = _call_ops()[1]
    packed = []
    for g in range(len(sizes)):
        weight, bias = getattr(attn, f"{_GROUPED}_w{g}"), getattr(attn, f"{_GROUPED}_b{g}")
        if getattr(attn, "_xfuser_sdma_qkv_transposed", False):
            weight = weight.t()
        if getattr(attn, "_xfuser_sdma_qkv_mxfp6", False):
            scale = getattr(attn, f"{_GROUPED}_s{g}")
            out_features = 3 * world * sizes[g][0] * head_dim
            qkv = _mxfp6_group_projection(token if g else None, hidden_states, weight, scale, bias, out_features)
        elif g == 0:
            qkv = torch.nn.functional.linear(hidden_states, weight, bias)
        else:
            qkv = torch.ops.xfuser.sdma_ulysses_linear(token, hidden_states, weight, bias)
        if scales is None:
            group_packed = None if pack is None else pack(qkv, world, head_dim)
        else:
            group_packed = quant_pack(qkv, world, head_dim, scales[:3], wire_dtype)
        if group_packed is None:
            q, k, v = (x.unflatten(-1, (-1, head_dim)) for x in qkv.chunk(3, dim=-1))
            q, k, v = norm_rope(q, k, v)
            if scales is not None:
                q, k, v = fp8.quantize_inputs(q, k, v, scales, backend)
            group_packed = ulysses.pack_group([ulysses.pieces_from_grouped(x, world) for x in (q, k, v)])
        packed.append(group_packed)
        token = send(token, packed[-1], g, [], group.group_name)
    out = finish(
        token,
        packed,
        spec,
        joint_key=None,
        joint_value=None,
        extra_names=[],
        backend=backend,
        dropout_p=0.0,
        is_causal=False,
        attention_kwargs=attention_kwargs,
        kv_head_repeat=1,
        group=group,
        wire_scales=scales or (),
    )
    return out if scales is None else fp8.dequantize_output(out, scales.o_scale, hidden_states.dtype)
