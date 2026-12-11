"""Attention2D with the K/V gather fused into the MHA v4 kernels (ROCm gfx942/gfx950, experimental).

A transport for the Attention2D grid of ``--attn2d_row_degree R --attn2d_col_degree C`` (see
``attention2d.py``). After the Ulysses input exchange, `_attention2d_usp` hands a call that this
path covers to aiter's FusedGatherAttention (aiter.ops.fused_gather_attention) instead of the
generic gathers and merge: within a K/V group of R ranks each rank puts its K/V chunk to every
peer on SDMA copy engines while attention runs, the own chunk first and the remote chunks with a
kernel build whose workgroups wait for their head's chunks to land; within a Q group of C ranks
the ranks exchange Q chunks and send the partial outputs back, which are merged by LSE.

* The op runs on one group holding the grid of this rank's Ulysses index. Attention does not
  depend on the order of the keys, so it lays out its own R x C grid over those ranks: its K/V
  groups are R consecutive ranks, which must be on one host, and its Q groups the ranks with the
  same index in each K/V group. Each rank still returns the output of its own queries.
* AITER_FUSED_GATHER_CROSS (optional, "sdma" / "rdma"): transport within a Q group. Default: SDMA
  when the Q group is on one host, RDMA (MORI GDA) otherwise.
* Precision follows the attention backend: AITER_FP8, AITER_BF16FP8, AITER_I8FP8, AITER_MXFP8,
  AITER_F8F6, AITER_MXFP6, AITER_F6F6, AITER_F6F4 and AITER_MXFP4 / AITER_F4F4 run the op's recipe
  of the same MHA v4 row, which quantizes Q, K and V per call and moves them quantized (the
  per-tensor and per-channel scales agreed by an all-reduce over the grid); with MXFP6 or MXFP4 K
  or V the post-exchange local sequence must be a multiple of 128, which models that pad by
  `pad_multiple` (Wan, MiniMax-H3) make it. Other backends that do not quantize Q/K run it in
  bf16; other quantizing backends have no recipe here. The op offers only the recipes its GPU
  has (RECIPES): on gfx942, none with an MX format.

MORI_ENABLE_SDMA=1 and HSA_ENABLE_IPC_MODE_LEGACY=1 must be set; XDIT_ATTENTION2D_CHECK=1 raises
when a peer's K/V misses the arrival timeout (at a host sync per call). Calls this path does not
cover take the generic Attention2D path (warning once per reason). The op is opaque to
torch.compile and tagged cudagraph_unsafe: every call advances host-side arrival targets, which a
CUDA graph replay would not.
"""

import functools
import importlib.util
import inspect
import math
import os
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import (
    get_attention2d_col_group,
    get_attention2d_row_group,
    get_sp_group,
    get_ulysses_parallel_world_size,
    is_attention2d_enabled,
    model_parallel_is_initialized,
)
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)

_UNFORWARDED_KWARGS = (
    "attn_mask",
    "pre_quantized",
    "q_descale",
    "k_descale",
    "v_descale",
    "seqlens_k",
    "return_lse",
    "indices_q",
    "indices_k",
    "cu_seqlens_q",
    "cu_seqlens_k",
)
_CUSTOM_OP_OPTIONS = (
    {"tags": (torch.Tag.cudagraph_unsafe,)}
    if hasattr(torch, "Tag") and "tags" in inspect.signature(torch.library.custom_op).parameters
    else {}
)
# The op's quantized recipes, by the MHA v4 backend whose dense row they run.
_RECIPES = {
    # AITER_FP8's dense MHA v4 path: Hadamard-rotated Q/K and V, each FP8 with one scale.
    AttentionBackendType.AITER_FP8: "fp8",
    AttentionBackendType.AITER_BF16FP8: "bf16fp8",
    AttentionBackendType.AITER_I8FP8: "i8fp8",
    AttentionBackendType.AITER_MXFP8: "mxfp8",
    AttentionBackendType.AITER_F8F6: "f8f6",
    AttentionBackendType.AITER_MXFP6: "f6f8",
    AttentionBackendType.AITER_F6F6: "mxfp6",
    AttentionBackendType.AITER_F6F4: "f6f4",
    AttentionBackendType.AITER_MXFP4: "mxfp4",
    AttentionBackendType.AITER_F4F4: "mxfp4",
}
# Recipes with K or V laid out per 128-token tile, so a chunk must be whole tiles.
_TILED = ("f8f6", "f6f8", "mxfp6", "f6f4", "mxfp4")
_INSTANCES = {}
# Per-process values, kept here rather than in functools.cache: Dynamo traces through that cache
# and would rerun the computation (for the grid, a collective) inside every compiled frame.
_ONCE = {}
# Reading the timeout flag syncs the host on every call.
_CHECK_TIMEOUTS = os.environ.get("XDIT_ATTENTION2D_CHECK", "0") == "1"


class Plan(NamedTuple):
    """How `_attention2d_usp` runs a call: the op's recipe, or None with the reason for the
    generic path (None when the op does not exist on this platform)."""

    recipe: Optional[str]
    reason: Optional[str] = None


def _once(fn):
    """Compute `fn()` once, outside any compiled frame; a traced call reads the stored value."""

    @torch.compiler.disable
    def compute():
        _ONCE[fn.__name__] = fn()

    @functools.wraps(fn)
    def wrapper():
        if fn.__name__ not in _ONCE:
            compute()
        return _ONCE[fn.__name__]

    return wrapper


def selected() -> bool:
    return model_parallel_is_initialized() and is_attention2d_enabled()


def _grid_shape() -> tuple:
    """(R, C): the K/V group and Q group sizes of the grid."""
    return dist.get_world_size(get_attention2d_col_group()), dist.get_world_size(get_attention2d_row_group())


def grid_label() -> str:
    """The grid for output names, "a{R}x{C}", or "" without Attention2D."""
    if not selected():
        return ""
    rows, columns = _grid_shape()
    return f"a{rows}x{columns}"


@_once
def _available() -> bool:
    if torch.version.hip is None:
        return False
    try:
        return importlib.util.find_spec("aiter.ops.fused_gather_attention") is not None
    except ImportError:
        return False


@_once
def _recipes() -> tuple:
    """The recipes the installed aiter's FusedGatherAttention takes."""
    from aiter.ops import fused_gather_attention as op

    if hasattr(op, "RECIPES"):
        return op.RECIPES
    if "recipe" in inspect.signature(op.FusedGatherAttention).parameters:
        return ("bf16", "fp8", "i8fp8", "mxfp8", "mxfp6", "mxfp4")
    return ("bf16",)


@_once
def _grid() -> tuple:
    """(group, None or why the op cannot run on it): the grid of this rank's Ulysses index as one
    group, the SP ranks with its position modulo the Ulysses degree. Collective over the grid."""
    ranks = get_sp_group().ranks
    ulysses = get_ulysses_parallel_world_size()
    grid = ranks[ranks.index(dist.get_rank()) % ulysses :: ulysses]
    group = dist.new_group(grid, use_local_synchronization=True)
    hosts = [None] * len(grid)
    dist.all_gather_object(hosts, os.uname().nodename, group=group)
    kv_group = _grid_shape()[0]
    for start in range(0, len(grid), kv_group):
        if len(set(hosts[start : start + kv_group])) > 1:
            return group, f"its K/V groups of {kv_group} ranks span hosts"
    return group, None


@_once
def _grid_reason() -> Optional[str]:
    return _grid()[1]


def recipe_for(backend) -> Optional[str]:
    """The op's recipe for `backend`, or None when the backend quantizes in a way it has none for."""
    if backend in _RECIPES:
        return _RECIPES[backend]
    spec = attention_registry.find(backend)
    return None if spec is not None and spec.low_precision else "bf16"


def serves(backend) -> bool:
    """Whether the op has a recipe for `backend`, so Attention2D can take a backend whose output the
    generic path cannot merge (no LSE, as with MHA v4 on gfx942). A call the op leaves to that path
    still fails there."""
    return _available() and recipe_for(backend) in _recipes()


def pad_multiple(sp_world_size: int) -> int:
    """What a model pads its SP sequence to a multiple of: the SP world, or with a recipe laid out
    per 128-token tile, also a whole number of tiles per post-exchange chunk. Under an attention
    schedule, tiles whenever any scheduled backend needs them, so the length stays the same from
    step to step."""
    if not selected() or not _available():
        return sp_world_size
    from xfuser.core.distributed import get_runtime_state

    state = get_runtime_state()
    schedule = getattr(state, "attention_schedule", None)
    backends = schedule.backends if schedule is not None else (state.attention_backend,)
    if not any(recipe_for(backend) in _TILED for backend in backends):
        return sp_world_size
    rows, columns = _grid_shape()
    return math.lcm(sp_world_size, rows * columns * 128)


def plan(query, key, value, *, backend, joint: bool, kv_head_repeat: int, attention_kwargs) -> Plan:
    """Whether this path runs a call of `_attention2d_usp`, decided before the Ulysses exchange.
    query, key, value: the [b, H, s, d] inputs before the exchange; the op sees
    [b, H / ulysses, s * ulysses, d]."""
    if not _available():
        return Plan(None)
    if joint:
        return Plan(None, "joint attention tensors")
    spec = attention_registry.find(backend)
    if spec is not None and spec.sparsity is not None:
        return Plan(None, f"sparse backend {getattr(backend, 'name', backend)}")
    recipe = recipe_for(backend)
    if recipe is None:
        return Plan(None, f"backend {getattr(backend, 'name', backend)} quantizes in a way no recipe matches")
    if recipe not in _recipes():
        return Plan(None, f"the installed aiter's FusedGatherAttention has no {recipe} recipe")
    kwargs = attention_kwargs or {}
    unforwarded = [k for k in _UNFORWARDED_KWARGS if kwargs.get(k) is not None]
    if unforwarded:
        return Plan(None, f"attention_kwargs {unforwarded}")
    if kv_head_repeat != 1 or not (query.shape == key.shape == value.shape):
        return Plan(None, "Q and K/V of different shapes")
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        return Plan(None, f"dtype {query.dtype} (bf16 only)")
    if query.shape[3] != 128:
        return Plan(None, f"head dim {query.shape[3]} (128 only)")
    local_seq = query.shape[2] * get_ulysses_parallel_world_size()
    if recipe in _TILED and local_seq % 128:
        return Plan(None, f"the {recipe} recipe needs a post-exchange chunk that is a multiple of 128, not {local_seq}")
    valid_kv_len = kwargs.get("valid_kv_len")
    rows, columns = _grid_shape()
    if valid_kv_len is not None and not 0 <= rows * columns * local_seq - valid_kv_len < local_seq:
        return Plan(None, f"valid_kv_len {valid_kv_len} leaves padding beyond the last chunk")
    grid_reason = _grid_reason()
    if grid_reason is not None:
        return Plan(None, grid_reason)
    return Plan(recipe)


def warn_generic(reason: Optional[str]) -> None:
    if reason is not None:
        warn_once(logger, f"attention2D: {reason}; using the generic Attention2D path.")


def reserve_queues() -> None:
    """Create the op's SDMA queues now, before the weights are placed (collective). Host copies on
    side streams, as the replicated broadcast load makes, take SDMA queue slots that the op's
    setup needs once they are gone (aiter's reserve_sdma_queues)."""
    if not selected() or not _available():
        return
    _recipes()
    group, reason = _grid()
    _grid_reason()
    from aiter.ops import fused_gather_attention as op

    if reason is None and hasattr(op, "reserve_sdma_queues"):
        op.reserve_sdma_queues(group=group, node_size=_grid_shape()[0])


def _instance(heads: int, local_seq: int, recipe: str = "bf16"):
    key = (heads, local_seq, recipe)
    if key not in _INSTANCES:
        from aiter.ops.fused_gather_attention import FusedGatherAttention

        rows, columns = _grid_shape()
        logger.info(
            f"attention2D: {heads} heads x {local_seq} local tokens on a {rows}x{columns} grid, "
            f"fused K/V gather, {recipe}."
        )
        kwargs = {} if recipe == "bf16" else {"recipe": recipe}
        _INSTANCES[key] = FusedGatherAttention(heads, local_seq, group=_grid()[0], node_size=rows, **kwargs)
    return _INSTANCES[key]


def _check_timeouts(fga):
    if _CHECK_TIMEOUTS and fga.timed_out():
        raise RuntimeError("attention2D: a peer's K/V did not arrive within the timeout")


def _valid_kv_len(attention_kwargs) -> Optional[int]:
    valid_kv_len = (attention_kwargs or {}).get("valid_kv_len")
    return None if valid_kv_len is None else int(valid_kv_len)


@torch.library.custom_op("xfuser::attention2d", mutates_args=(), **_CUSTOM_OP_OPTIONS)
def _attention2d(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, valid_kv_len: Optional[int], recipe: str
) -> torch.Tensor:
    """[b, H, s, d] inputs -> contiguous [b, s, H, d] output."""
    b, h, s, d = query.shape
    fga = _instance(h, s, recipe)
    out = torch.empty((b, s, h, d), dtype=query.dtype, device=query.device)
    for i in range(b):
        q, k, v = (t[i] if t.stride(-1) == 1 else t[i].contiguous() for t in (query, key, value))
        fga(q, k, v, out[i], valid_kv_len=valid_kv_len, token_major=True)
    _check_timeouts(fga)
    return out


@_attention2d.register_fake
def _(query, key, value, valid_kv_len, recipe):
    b, h, s, d = query.shape
    return query.new_empty((b, s, h, d))


@torch.library.custom_op("xfuser::attention2d_wan", mutates_args=(), **_CUSTOM_OP_OPTIONS)
def _attention2d_wan(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    norm_k_weight: torch.Tensor,
    norm_k_eps: float,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    valid_kv_len: Optional[int],
) -> torch.Tensor:
    """Wan self-attention: query [b, s, H, d] already normed and rotated, key the raw [b, s, H*d]
    projection, value [b, s, H, d] -> contiguous [b, s, H, d]. K's RMSNorm + RoPE stores
    straight into the SDMA send buffer, head-major."""
    from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import wan_norm_rope_head_major_into

    b, s, h, d = query.shape
    fga = _instance(h, s)
    out = torch.empty((b, s, h, d), dtype=query.dtype, device=query.device)
    for i in range(b):
        k_buf = fga.next_k()
        wan_norm_rope_head_major_into(
            key[i : i + 1], norm_k_weight, norm_k_eps, freqs_cos, freqs_sin, h, k_buf.view(-1), k_buf.stride(0)
        )
        fga(
            query[i].transpose(0, 1),
            None,
            value[i].transpose(0, 1),
            out[i],
            valid_kv_len=valid_kv_len,
            token_major=True,
        )
    _check_timeouts(fga)
    return out


@_attention2d_wan.register_fake
def _(query, key, value, norm_k_weight, norm_k_eps, freqs_cos, freqs_sin, valid_kv_len):
    return torch.empty_like(query, memory_format=torch.contiguous_format)


def run(query, key, value, *, recipe: str, attention_kwargs) -> torch.Tensor:
    """A call `plan` accepted, on the post-exchange [b, H, s, d] inputs; returns a [b, H, s, d]
    view of token-major storage."""
    return _attention2d(query, key, value, _valid_kv_len(attention_kwargs), recipe).transpose(1, 2)


def wan_unsupported_reason(query, value, norm_k, heads: int, *, backend, attention_kwargs) -> Optional[str]:
    """Why a Wan self-attention call cannot take `wan_attention`, or None if it can. query /
    value: the raw [b, s, H*d] projections. Calls refused here go through USP, which may still run
    this path after its Ulysses exchange."""
    if not _available():
        return "the fused K/V gather is unavailable"
    if get_ulysses_parallel_world_size() != 1:
        return "Ulysses parallelism (K must go through the exchange)"
    recipe = recipe_for(backend)
    if recipe not in (None, "bf16"):
        return f"the {recipe} recipe quantizes K itself"
    q = query.unflatten(2, (heads, -1)).transpose(1, 2)
    v = value.unflatten(2, (heads, -1)).transpose(1, 2)
    reason = plan(q, q, v, backend=backend, joint=False, kv_head_repeat=1, attention_kwargs=attention_kwargs).reason
    if reason is None and (not isinstance(norm_k, torch.nn.RMSNorm) or norm_k.weight is None or norm_k.eps is None):
        reason = "a K norm other than an affine RMSNorm with explicit eps"
    return reason


def wan_attention(query, key, value, norm_k, rotary_emb, attention_kwargs) -> torch.Tensor:
    """Wan self-attention on this path (check `wan_unsupported_reason` first). query: [b, s, H, d]
    normed and rotated; key: the raw [b, s, H*d] projection, normed and rotated here into the
    send buffer; value: [b, s, H, d]. Returns [b, s, H, d]."""
    return _attention2d_wan(
        query,
        key,
        value,
        norm_k.weight,
        float(norm_k.eps),
        rotary_emb[0],
        rotary_emb[1],
        _valid_kv_len(attention_kwargs),
    )
