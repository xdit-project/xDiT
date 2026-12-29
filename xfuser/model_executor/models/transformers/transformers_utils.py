import functools
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
from torch._dynamo import mark_static_address

from xfuser.core.distributed import (
    get_sp_group,
)


def _version(tensor: torch.Tensor) -> int | None:
    # Inference tensors have no version counter.
    return None if tensor.is_inference() else tensor._version


class StaticBlockInputs:
    """Persistent buffers for the inputs every compiled block of a step reads.

    Compiled blocks that replay as CUDA/HIP graphs copy each input of unknown address into
    their own memory before every replay, so 28 blocks reading the same RoPE table copy it
    28 times. A buffer marked static keeps one address and is filled once per step instead;
    stream order keeps a later fill behind earlier readers.

    A buffer keeps the tensor it last copied, and is not filled again from that same,
    unmodified tensor: a call's RoPE tables, the same tensors on every step, are copied on
    its first step only. As in :class:`PerCallCache`, identity alone decides for an inference
    tensor, and autograd always copies. :meth:`forget_sources` drops the kept tensors.

    Each name keeps its ``shapes_per_name`` most recent shapes (two: CFG's branches may
    differ in text length). A graph replayed with a static input at a new address is
    recorded again, so a name that cycled through more shapes would re-record every call.
    """

    def __init__(self, shapes_per_name: int = 2):
        self.shapes_per_name = shapes_per_name
        self._buffers: dict[str, list[torch.Tensor]] = {}
        # id(buffer): the tensor the buffer last copied, and that tensor's version.
        self._sources: dict[int, tuple[torch.Tensor, int | None]] = {}

    def __call__(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """``tensor``, copied into the buffer that ``name`` keeps for its shape."""
        buffers = self._buffers.setdefault(name, [])
        for index, buffer in enumerate(buffers):
            if buffer.shape == tensor.shape and buffer.dtype == tensor.dtype and buffer.device == tensor.device:
                buffers.append(buffers.pop(index))
                break
        else:
            buffer = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
            mark_static_address(buffer)
            evicted = max(0, len(buffers) + 1 - self.shapes_per_name)
            for old in buffers[:evicted]:
                self._sources.pop(id(old), None)
            buffers[:] = [*buffers[evicted:], buffer]
        if torch.is_grad_enabled():
            self._sources.pop(id(buffer), None)
            buffer.copy_(tensor)
            return buffer
        version = _version(tensor)
        held = self._sources.get(id(buffer))
        if held is None or held[0] is not tensor or held[1] != version:
            buffer.copy_(tensor)
            self._sources[id(buffer)] = (tensor, version)
        return buffer

    def forget_sources(self) -> None:
        """Copy every buffer's next tensor, and release the tensors they last copied."""
        self._sources.clear()

    def clear(self) -> None:
        self._buffers.clear()
        self._sources.clear()


class PerCallCache:
    """``compute(source)``, reused while the steps of a call pass the same, unmodified ``source``.

    A denoise loop hands every step the same prompt embeddings and position ids, so what is
    derived from them (a text projection, RoPE tables) needs computing once per call, or once
    per branch under CFG: each name keeps its ``entries_per_name`` most recent sources. A
    source is a tensor or a tuple of tensors, each of which must be the same. An entry holds
    its sources, so a later tensor cannot reuse their identity; in-place writes bump their
    version. Inference tensors have no version counter, so for them identity alone decides,
    which needs a pipeline that never writes its conditioning in place. Autograd always
    recomputes. :meth:`clear` drops the entries, and with them the sources they hold.
    """

    def __init__(self, entries_per_name: int = 2):
        self.entries_per_name = entries_per_name
        self._entries: dict[str, list[tuple[tuple[torch.Tensor, ...], tuple[int | None, ...], Any]]] = {}

    def __call__(
        self,
        name: str,
        source: torch.Tensor | tuple[torch.Tensor, ...],
        compute: Callable[[Any], Any],
    ) -> Any:
        if torch.is_grad_enabled():
            return compute(source)
        tensors = source if isinstance(source, tuple) else (source,)
        versions = tuple(_version(tensor) for tensor in tensors)
        entries = self._entries.setdefault(name, [])

        def same(cached: tuple[torch.Tensor, ...]) -> bool:
            return len(cached) == len(tensors) and all(a is b for a, b in zip(cached, tensors))

        for cached, cached_versions, result in entries:
            if same(cached) and cached_versions == versions:
                return result
        result = compute(source)
        kept = [entry for entry in entries if not same(entry[0])]
        entries[:] = [*kept[max(0, len(kept) + 1 - self.entries_per_name) :], (tensors, versions, result)]
        return result

    def clear(self) -> None:
        self._entries.clear()


def chunk_and_pad_sequence(
    x: torch.Tensor, sp_world_rank: int, sp_world_size: int, pad_amount: int, dim: int
) -> torch.Tensor:
    if pad_amount > 0:
        if dim < 0:
            dim = x.ndim + dim
        pad_shape = list(x.shape)
        pad_shape[dim] = pad_amount
        x = torch.cat(
            [
                x,
                torch.zeros(
                    pad_shape,
                    dtype=x.dtype,
                    device=x.device,
                ),
            ],
            dim=dim,
        )
    x = torch.chunk(x, sp_world_size, dim=dim)[sp_world_rank]
    return x


def gather_and_unpad(x: torch.Tensor, pad_amount: int, dim: int) -> torch.Tensor:
    x = get_sp_group().all_gather(x, dim=dim)
    size = x.size(dim)
    return x.narrow(dim=dim, start=0, length=size - pad_amount)


@dataclass(frozen=True)
class HaloChunk:
    """Where one rank's chunk of ``[prefix, sequence]`` comes from, when every rank holds the
    whole prefix and an even shard of the sequence: prefix rows ``[prefix_start, prefix_stop)``,
    then the last ``received`` rows of the previous rank's shard, then the first ``own`` rows of
    this rank's. The rank sends the last ``sent`` rows of its shard to the next rank.

    With ``sequence_first`` the joint sequence is ``[sequence, suffix]`` and all of it is mirrored:
    the last ``own`` rows of this rank's shard, the first ``received`` rows of the next rank's,
    then suffix rows ``[prefix_start, prefix_stop)``; the rank sends the first ``sent`` rows of its
    shard to the previous rank."""

    prefix_start: int
    prefix_stop: int
    received: int
    own: int
    sent: int


def halo_chunks(
    prefix_len: int, seq_len: int, sp_world_size: int, sequence_first: bool = False
) -> list[HaloChunk] | None:
    """Each rank's :class:`HaloChunk` of ``[prefix, sequence]`` split evenly over the ranks, or of
    ``[sequence, suffix]`` with ``sequence_first`` (``prefix_len`` is then the suffix's length).

    None where the sequence or ``[prefix, sequence]`` needs an SP pad, or where a chunk takes
    rows other than the tail of the previous rank's shard and the head of its own.
    """
    world = sp_world_size
    if world < 2 or seq_len % world or (prefix_len + seq_len) % world:
        return None
    shard, chunk = seq_len // world, (prefix_len + seq_len) // world
    rows = []
    for rank in range(world):
        start, stop = chunk * rank, chunk * (rank + 1)
        first, last = max(start - prefix_len, 0), max(stop - prefix_len, 0)  # its rows of the sequence
        own_first = shard * rank
        if first == last:
            received = own = 0
        elif own_first - shard <= first <= own_first <= last <= own_first + shard:
            received, own = own_first - first, last - own_first
        else:
            return None
        rows.append((min(start, prefix_len), min(stop, prefix_len), received, own))
    sent = [row[2] for row in rows[1:]] + [0]
    chunks = [HaloChunk(*row, sent=rank_sent) for row, rank_sent in zip(rows, sent)]
    if sequence_first:
        # Read backwards, [sequence, suffix] is [prefix, sequence] with the ranks in reverse order.
        chunks = [
            HaloChunk(prefix_len - c.prefix_stop, prefix_len - c.prefix_start, c.received, c.own, c.sent)
            for c in reversed(chunks)
        ]
    return chunks


def halo_chunk(
    prefix: torch.Tensor, shard: torch.Tensor, chunks: list[HaloChunk], sp_rank: int, sequence_first: bool = False
) -> torch.Tensor:
    """This rank's chunk of ``[prefix, sequence]`` along dim 1, built from the whole ``prefix``
    it holds, its ``shard`` of the sequence, and the rows one all-to-all on the sequence-parallel
    group brings from the previous rank. Nothing else is exchanged. ``sequence_first``, given to
    ``halo_chunks`` too, is for ``[sequence, prefix]``: the rows then come from the next rank.

    The chunk equals ``chunk_and_pad_sequence(torch.cat([prefix, sequence], dim=1), sp_rank,
    world, 0, dim=1)``, and is the same view of a buffer of the whole length, so compiled
    consumers see the same sizes, strides and offset.
    """
    world, rows = len(chunks), chunks[sp_rank]
    batch, shard_len, channels = shard.shape
    # all_to_all_single splits dim 0, so the rows go first; at batch 1 this is a view of the tail.
    send = shard[:, : rows.sent] if sequence_first else shard[:, shard_len - rows.sent :]
    send = send.transpose(0, 1).contiguous()
    received = torch.empty((rows.received, batch, channels), dtype=shard.dtype, device=shard.device)
    input_splits, output_splits = [0] * world, [0] * world
    step = -1 if sequence_first else 1
    if rows.sent:
        input_splits[sp_rank + step] = rows.sent
    if rows.received:
        output_splits[sp_rank - step] = rows.received
    dist.all_to_all_single(
        received,
        send,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=get_sp_group().device_group,
    )
    joint = torch.empty((batch, prefix.shape[1] + shard_len * world, channels), dtype=shard.dtype, device=shard.device)
    out = chunk_and_pad_sequence(joint, sp_rank, world, 0, dim=1)
    parts = [prefix[:, rows.prefix_start : rows.prefix_stop], received.transpose(0, 1), shard[:, : rows.own]]
    if sequence_first:
        parts = [shard[:, shard_len - rows.own :], *parts[1::-1]]
    # Not torch.cat(out=): above batch 1 `out` is not contiguous, and Dynamo breaks the graph there.
    start = 0
    for part in parts:
        out[:, start : start + part.shape[1]].copy_(part)
        start += part.shape[1]
    return out


@dataclass(frozen=True)
class DealtChunk:
    """Where one rank's chunk of ``[prefix, sequence]`` comes from, when every rank holds its guidance branch's whole
    prefix and the sequence, the same in every branch, is dealt row by row over the ranks of all branches: prefix rows
    ``[prefix_start, prefix_stop)``, then the sequence's rows ``[start, stop)``, ``received[j]`` of them from rank j. The
    rank sends ``sent[j]`` rows of its shard to rank j; those to one branch's ranks are the shard, front to back."""

    prefix_start: int
    prefix_stop: int
    start: int
    stop: int
    received: tuple[int, ...]
    sent: tuple[int, ...]


def dealt_chunk_rows(prefix_lens: Sequence[int], seq_len: int, sp_world_size: int, rank: int) -> DealtChunk:
    """The :class:`DealtChunk` of rank ``rank`` of all branches' ranks, which follow one another branch by branch.
    ``prefix_lens``: each branch's prefix length. A chunk is an even share of ``[prefix, sequence]`` and its SP pad."""
    world_size = len(prefix_lens) * sp_world_size

    def held(dealt_to: int, row: int) -> int:
        """How many of the rows before `row` rank `dealt_to` holds."""
        return max(row - dealt_to + world_size - 1, 0) // world_size

    chunks = [-(-(prefix_len + seq_len) // sp_world_size) for prefix_len in prefix_lens]
    spans = [
        tuple(min(max(chunk * (r + end) - prefix_len, 0), seq_len) for end in (0, 1))
        for prefix_len, chunk in zip(prefix_lens, chunks)
        for r in range(sp_world_size)
    ]
    branch, sp_rank = divmod(rank, sp_world_size)
    start, stop = spans[rank]
    return DealtChunk(
        prefix_start=min(chunks[branch] * sp_rank, prefix_lens[branch]),
        prefix_stop=min(chunks[branch] * (sp_rank + 1), prefix_lens[branch]),
        start=start,
        stop=stop,
        received=tuple(held(j, stop) - held(j, start) for j in range(world_size)),
        sent=tuple(held(rank, b) - held(rank, a) for a, b in spans),
    )


@functools.lru_cache(maxsize=8)
def _dealt_order(start: int, stop: int, world_size: int, device: torch.device) -> torch.Tensor:
    """Where rows ``[start, stop)`` are among those that rank 0, then rank 1 and so on send of them."""
    rows = torch.arange(start, stop)
    order = torch.empty_like(rows)
    order[torch.cat([torch.nonzero(rows % world_size == j).flatten() for j in range(world_size)])] = rows - start
    return order.to(device)


def dealt_chunk(
    prefix: torch.Tensor, shard: torch.Tensor, prefix_lens: Sequence[int], group: dist.ProcessGroup
) -> torch.Tensor:
    """This rank's chunk of ``[prefix, sequence]`` along dim 1, from its guidance branch's whole ``prefix`` and the
    shards ``sequence[:, rank::world]`` that the ranks of ``group``, all branches' ranks, hold (:class:`DealtChunk`).

    One all-to-all brings the rows. Dealt row by row they come from every rank, over every link. The chunk equals
    ``chunk_and_pad_sequence(torch.cat([prefix, sequence], dim=1), sp_rank, sp_world_size, pad, dim=1)``, and is the
    same view of a buffer of the whole length, as ``halo_chunk``'s.
    """
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    branches = len(prefix_lens)
    sp_world_size = world // branches
    batch, shard_len, channels = shard.shape
    prefix_len, seq_len = prefix.shape[1], shard_len * world
    rows = dealt_chunk_rows(prefix_lens, seq_len, sp_world_size, rank)
    received = torch.empty((rows.stop - rows.start, batch, channels), dtype=shard.dtype, device=shard.device)
    dist.all_to_all_single(
        received,
        torch.cat([shard.transpose(0, 1)] * branches),
        output_split_sizes=list(rows.received),
        input_split_sizes=list(rows.sent),
        group=group,
    )
    pad = -(prefix_len + seq_len) % sp_world_size
    joint = torch.empty((batch, prefix_len + seq_len + pad, channels), dtype=shard.dtype, device=shard.device)
    out = chunk_and_pad_sequence(joint, rank % sp_world_size, sp_world_size, 0, dim=1)
    prefix_rows, end = rows.prefix_stop - rows.prefix_start, rows.prefix_stop - rows.prefix_start + len(received)
    out[:, :prefix_rows].copy_(prefix[:, rows.prefix_start : rows.prefix_stop])
    order = _dealt_order(rows.start, rows.stop, world, shard.device)
    out[:, prefix_rows:end].copy_(received.index_select(0, order).transpose(0, 1))
    out[:, end:].zero_()
    return out


def local_sp_pad_rows(seq_len: int, local_len: int, sp_rank: int) -> int:
    """How many of this rank's `local_len` rows are SP pad, for a real length `seq_len`.

    The pad trails the global sequence, so only the last ranks' chunks hold any.
    """
    return min(local_len, max(0, (sp_rank + 1) * local_len - seq_len))


def sp_pad_spans_ranks(seq_len: int, sp_size: int) -> bool:
    """Whether padding `seq_len` to a multiple of `sp_size` takes more than one shard.

    Then the pad sits on several ranks, and a layout that places something after each rank's
    image shard would put it between real tokens. It needs fewer tokens than about `sp_size`
    squared, so no real image reaches it.
    """
    return (-seq_len) % sp_size > -(-seq_len // sp_size)


def share_fused_weights(fused: torch.nn.Linear, parts) -> None:
    """Turn `parts` into views of `fused`, the linear that stacks their weights, so that fusing costs no memory.

    The parts compute what they did before; only their own copies of the weights are freed.
    """
    offset = 0
    for part in parts:
        rows = slice(offset, offset + part.out_features)
        part.weight.data = fused.weight.data[rows]
        if part.bias is not None:
            part.bias.data = fused.bias.data[rows]
        offset += part.out_features


# The fused projections an attention layer may hold, with the projections each one stacks.
_FUSED_PROJECTIONS = (
    ("to_qkv", ("to_q", "to_k", "to_v")),
    ("to_kv", ("to_k", "to_v")),
    ("to_added_qkv", ("add_q_proj", "add_k_proj", "add_v_proj")),
)


def fuse_plain_qkv_projections(model: torch.nn.Module, attention_types: tuple[type, ...] | None = None) -> int:
    """Fuse Q, K and V in the attention layers of `model` whose projections are all plain linears.

    A layer with a quantized, wrapped or sharded projection keeps its separate projections. The
    separate projections of a fused layer become views of the fused weights. Attention layers
    are the modules of `attention_types`, by default diffusers' `AttentionModuleMixin`; models
    built on diffusers' older `Attention` class pass that. Returns the number of layers fused.
    """
    from diffusers.models.attention import AttentionModuleMixin
    from xfuser.model_executor.layers.usp_sdma import plain_linear

    attention_types = attention_types or (AttentionModuleMixin,)
    fused = 0
    for module in model.modules():
        if not isinstance(module, attention_types):
            continue
        projections = [getattr(module, name, None) for names in _FUSED_PROJECTIONS for name in names[1]]
        plain = all(projection is None or plain_linear(projection) for projection in projections)
        if not plain or not plain_linear(getattr(module, "to_q", None)):
            continue
        module.fuse_projections()
        if not module.fused_projections:
            continue
        fused += 1
        for fused_name, names in _FUSED_PROJECTIONS:
            if hasattr(module, fused_name):
                share_fused_weights(getattr(module, fused_name), [getattr(module, name) for name in names])
    return fused


def fuse_projections(model: torch.nn.Module, **extra_passes) -> dict[str, int]:
    """Fuse Q, K and V of `model` (`fuse_plain_qkv_projections`), then run each model-specific pass.

    Each pass fuses other projections of one input and returns how many it fused. Returns the count
    of every pass by name, Q/K/V's as "qkv".
    """
    fused = {"qkv": fuse_plain_qkv_projections(model)}
    # Before the passes allocate: the freed Q/K/V copies would otherwise sit cached under them.
    torch.cuda.empty_cache()
    for name, fuse in extra_passes.items():
        fused[name] = fuse(model)
    return fused


def zero_sp_pad_rows(tensor: torch.Tensor, rows: int) -> None:
    """Clear a tensor's trailing `rows` SP pad rows in place; a no-op when `rows` is 0.

    The pad trails the token dimension, which is the second-to-last one of a
    [batch, tokens, hidden] or [tokens, hidden] stream.

    Shared by :func:`zero_sp_pad_rows_hook` and by callers that bypass the hook
    because they drive a block's internals rather than its forward -- Z-Image's
    pipelined stack runner is the one such caller today. Keeping the definition
    in one place means what "zeroed" means cannot drift between them.
    """
    if rows:
        tensor.narrow(-2, tensor.shape[-2] - rows, rows).zero_()


def zero_sp_pad_rows_hook(sp_pad: dict, index: int | None = None):
    """Forward hook keeping the SP pad rows of a block's output at zero.

    The pad rows never reach real tokens' attention once USP drops their keys,
    but what a block writes there still enters statistics taken across the
    rows of whole local tensors, which then apply to the real rows:
    - FP8-comms calibration: pad rows set the per-tensor V scale in some layers
      (a larger scale makes V coarser for every real token);
    - the step cache's residual difference;
    - cross-attention kernels that share a quantization scale across query
      rows: Sage (256-row Q blocks) and AITER FP8 (one Q scale per tensor).
    The list spans features and backends, so the zeroing is not gated on them;
    missing one would fail silently. It only runs on a rank holding pad rows,
    and costs nothing measurable: under torch.compile it fuses into the block's
    last pointwise op, eagerly it is ~5 us per block.

    A hook rather than a line in forward's loop, so it also runs when a step
    cache iterates the blocks itself. ``sp_pad["local_rows"]`` is the number of
    trailing rows to clear along the second-to-last dimension (the tokens of a
    [batch, tokens, hidden] or [tokens, hidden] stream), set by the wrapper on
    every forward.
    ``index`` selects the one output tensor that carries the padded stream; by
    default every tensor a block returns is cleared (a VACE block returns its
    conditioning states with its control states, and both are added to the main
    stream), and a tensor that is None is skipped.

    A hook only fires for callers that go through ``Module.__call__``. A runner
    that drives a block's internals directly steps around it and has to clear
    the pad rows itself with :func:`zero_sp_pad_rows` -- see
    ``_run_modulated_stack`` in the Z-Image transformer.
    """

    def hook(module, args, output):
        rows = sp_pad["local_rows"]
        if not rows:
            return
        if index is not None:
            tensors = (output[index] if isinstance(output, tuple) else output,)
        else:
            tensors = output if isinstance(output, tuple) else (output,)
        for tensor in tensors:
            if tensor is not None:
                zero_sp_pad_rows(tensor, rows)

    return hook
