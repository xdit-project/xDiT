"""Ulysses attention with its all-to-alls on the SDMA engines, pipelined over head groups.

Ulysses sends each rank's Q/K/V for head block p to rank p, which then attends over
the whole sequence for its heads and sends each rank's rows back. This does both
exchanges over a peer transport (interface.py; transport.py moves the data on the
SDMA engines) and splits each rank's heads into head groups: group g's attention starts once group g's tensors have landed, while
later groups are still moving, and its output is pushed back as soon as it is done,
while later groups attend.

What one call exchanges is an `Exchange`: tensors with their own row counts and head
counts (Q first). That covers joint-text attention (Q carries the joint rows), K/V
with fewer heads (grouped-query attention), and extra per-head tensors that ride
with Q. Head groups split the heads in units that keep every tensor's heads whole.

A call is `begin`, then `send` once per head group with that group's packed tensor
(`pack_group`), then `finish`, which attends group by group and returns the output.
The steps are separate so the packing, or even the projection that produces a group,
can run in between (and be fused there by torch.compile).

Layouts, for P ranks, batch b, head dim d; tensor t has s_t rows on this rank and
h_tg heads in group g:

- packed group g (this rank's): [P][t][b][s_t][h_tg][d], so the rows for each peer
  are one contiguous run.
- inbox (shared), group g, tensor t: [b][R_t][h_tg][d] with R_t = P * s_t plus rows
  reserved for this rank's own joint K/V. Rank r's block lands at its row offset, so
  each tensor is bshd over the whole sequence, which is the layout attention kernels
  read: nothing is unpacked before attention.
- attention output of group g: bshd [b][P * s_q][h_qg][d]: the rows rank p gets back
  are one contiguous [s_q, h_qg, d] block per batch item.
- out inbox (shared): [g][P][b][s_q][h_qg][d], unpacked with one copy per group into
  the [b, s_q, H, d] output, which the output projection reads as [b, s_q, H * d].

Each send is a transport route: the copies to every peer, described as (inbox, offset)
pairs. Group g's input signals on channel g, sent with its last part (the transport's
ordering contract covers the earlier parts), and its output on channel MAX_HEAD_GROUPS + g.

A call's inputs may instead travel packed (`PackedWire`): Q, K and V each in the receive buffers
of a registered format (`register_packed_format`), such as a quantized attention's, which the
call's attention reads. A packed send is one tensor's staging image, every destination's part in
the receivers' layout, and its copies are the byte ranges the format gives for this rank. The
output travels dense as before.

Ordering needs no barrier after the first call: each rank pushes a call's data only
once its stream has received every peer's output of its previous call, and a peer
sends that output only after its attention, which reads its inbox, is done, and
after this rank's earlier pushes into it have landed. So the inboxes and the signals
(consumed by the waits) are free whenever they are written. That holds as long as
every Ulysses attention of the group goes through this module, and because a channel
always means the same thing: an input channel is never an output channel. For the same
reason a packed tensor is free to reuse once `finish` has returned (the call holds it
until then: under torch.compile its producer's buffer may be freed as soon as `send`
returns), and an attention output is held until the next call, unless the transport
waits at the end of the call until the engines have read it (`Call.end`): a call that a
CUDA graph captured can hold nothing past its end.
"""

import functools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from xfuser.core.distributed.sdma import interface, transport, unpack
from xfuser.logger import init_logger

logger = init_logger(__name__)

# What `attend` gets: one head group's tensors, each a [b, h, rows, d] view of a bshd
# tensor (Q, K, V, then the extras); it returns the group's attention output as
# [b, h_q, rows_q, d].
Attend = Callable[..., torch.Tensor]

# Head groups at most: each has an input and an output channel, fixed across calls.
MAX_HEAD_GROUPS = 16


def split_heads(heads: int, groups: int) -> List[int]:
    """Sizes of `groups` head groups covering `heads` heads, as even as possible, larger first."""
    groups = max(1, min(groups, heads, MAX_HEAD_GROUPS))
    return [heads // groups + (1 if i < heads % groups else 0) for i in range(groups)]


def head_split(heads: Sequence[int], groups: int) -> Tuple[Tuple[int, ...], ...]:
    """Per head group, each tensor's heads per rank in it: the groups split the heads in units
    that keep every tensor whole (one unit is one K/V head and its query heads)."""
    units = math.gcd(*heads)
    return tuple(tuple(u * h // units for h in heads) for u in split_heads(units, groups))


def encode(world, batch, head_dim, rows, heads, reserved, head_groups, wire=None) -> List[int]:
    """An exchange as integers, for a custom op's arguments (its dtype travels with a tensor)."""
    out = [world, batch, head_dim, head_groups, len(rows)]
    for r, h, (before, after) in zip(rows, heads, reserved):
        out += [r, h, before, after]
    if wire is not None:
        out += [list(_FORMATS).index(wire.format), -1 if wire.valid_kv_len is None else wire.valid_kv_len]
    return out


def _prefix(sizes):
    out = [0]
    for size in sizes:
        out.append(out[-1] + size)
    return out


@dataclass(frozen=True)
class PackedRange:
    """`length` bytes from `stage` in a destination's part of the sender's staging image to `recv`
    in the receiver's `region` buffer ("payload" or "scale")."""

    region: str
    stage: int
    recv: int
    length: int


@dataclass(frozen=True)
class PackedLayout:
    """One tensor's buffers in a packed format, as one sender fills them: the receiver's payload
    and scale buffers (`scale_view_bytes` of the scale buffer form its view), the bytes of each
    destination's part of the staging image, and the ranges each part copies. A format may return
    any object with these attributes."""

    payload_bytes: int
    scale_bytes: int
    scale_view_bytes: int
    stage_bytes: int
    ranges: Tuple[PackedRange, ...]


# Formats a packed call can carry, by name: (rank, world, rows, heads, valid_kv_len) -> the
# layouts of Q, K and V that `rank` fills, with `rows` tokens per rank and `heads` heads before
# the exchange. Every process registers the same formats in the same order.
_FORMATS: Dict[str, Callable[[int, int, int, int, Optional[int]], Sequence[PackedLayout]]] = {}


def register_packed_format(name: str, layouts: Callable[[int, int, int, int, Optional[int]], Sequence[PackedLayout]]):
    """Make format `name` available to packed calls; registering a name again keeps the first."""
    _FORMATS.setdefault(name, layouts)


@dataclass(frozen=True)
class PackedWire:
    """Q, K and V in the buffers of packed format `format`; K and V trimmed to `valid_kv_len`
    tokens for formats that trim them."""

    format: str
    valid_kv_len: Optional[int] = None

    def layouts(self, rank: int, world: int, rows: int, heads: int):
        """Q's, K's and V's layout of the buffers that `rank` fills."""
        return _layouts(self.format, rank, world, rows, heads, self.valid_kv_len)


@functools.lru_cache(maxsize=None)
def _layouts(name, rank, world, rows, heads, valid_kv_len):
    return tuple(_FORMATS[name](rank, world, rows, heads, valid_kv_len))


def _align(value: int, to: int = 256) -> int:
    return (value + to - 1) // to * to


@dataclass(frozen=True)
class Exchange:
    """The tensors one Ulysses call exchanges, and how they are split into head groups.

    `rows[t]` is tensor t's rows on this rank and `heads[t]` its heads per rank (Q is
    tensor 0). `reserved[t]` is (rows before, rows after) kept in tensor t's inbox for
    this rank's own rows, such as the joint-text K/V that every rank holds. With `wire`
    the inputs travel packed (Q, K and V of one shape, nothing reserved, batch one); `dtype`
    is then the output's.
    """

    world: int
    batch: int
    head_dim: int
    dtype: torch.dtype
    rows: Tuple[int, ...]
    heads: Tuple[int, ...]
    reserved: Tuple[Tuple[int, int], ...]
    head_groups: int
    wire: Optional[PackedWire] = None
    # Derived in __post_init__.
    sizes: Tuple[Tuple[int, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "sizes", head_split(self.heads, self.head_groups))
        if self.wire is not None and (
            self.tensors != 3
            or len(set(self.rows)) != 1
            or len(set(self.heads)) != 1
            or any(self.reserved[t] != (0, 0) for t in range(3))
            or self.batch != 1
        ):
            raise ValueError("a packed exchange carries Q, K and V of one shape, batch one, nothing reserved")

    @staticmethod
    def make(world, batch, head_dim, dtype, rows, heads, reserved, head_groups, wire=None) -> "Exchange":
        return _exchange(world, batch, head_dim, dtype, tuple(rows), tuple(heads), tuple(reserved), head_groups, wire)

    def encode(self) -> List[int]:
        return encode(
            self.world, self.batch, self.head_dim, self.rows, self.heads, self.reserved, self.head_groups, self.wire
        )

    @staticmethod
    def decode(spec: Sequence[int], dtype: torch.dtype) -> "Exchange":
        world, batch, head_dim, head_groups, n = spec[:5]
        per = [spec[5 + 4 * t : 9 + 4 * t] for t in range(n)]
        wire = None
        if len(spec) > 5 + 4 * n:
            index, valid = spec[5 + 4 * n :]
            wire = PackedWire(list(_FORMATS)[index], None if valid < 0 else valid)
        return Exchange.make(
            world,
            batch,
            head_dim,
            dtype,
            [p[0] for p in per],
            [p[1] for p in per],
            [(p[2], p[3]) for p in per],
            head_groups,
            wire,
        )

    @property
    def groups(self) -> int:
        return len(self.sizes)

    @property
    def tensors(self) -> int:
        return len(self.rows)

    def head_offset(self, g: int, t: int) -> int:
        return sum(self.sizes[i][t] for i in range(g))

    def inbox_rows(self, t: int) -> int:
        return self.world * self.rows[t] + sum(self.reserved[t])

    def piece_elems(self, g: int, t: int) -> int:
        """Elements of tensor t's [b, s_t, h_tg, d] piece for one peer in group g."""
        return self.batch * self.rows[t] * self.sizes[g][t] * self.head_dim

    def peer_elems(self, g: int) -> int:
        return sum(self.piece_elems(g, t) for t in range(self.tensors))

    def inbox_elems(self, g: int, t: int) -> int:
        return self.batch * self.inbox_rows(t) * self.sizes[g][t] * self.head_dim

    @functools.cached_property
    def inbox_offsets(self) -> List[List[int]]:
        """Element offset of (group, tensor) in the inbox."""
        flat = _prefix([self.inbox_elems(g, t) for g in range(self.groups) for t in range(self.tensors)])
        return [[flat[g * self.tensors + t] for t in range(self.tensors)] for g in range(self.groups)]

    def out_block_elems(self, g: int) -> int:
        """One batch item's [s_q, h_qg, d] block of group g's output."""
        return self.rows[0] * self.sizes[g][0] * self.head_dim

    @functools.cached_property
    def out_offsets(self) -> List[int]:
        return _prefix([self.world * self.batch * self.out_block_elems(g) for g in range(self.groups)])

    def packed(self, g: int, rank: int):
        """A packed exchange's Q, K and V layouts of group g's buffers that `rank` fills."""
        return self.wire.layouts(rank, self.world, self.rows[0], self.world * self.sizes[g][0])

    @functools.cached_property
    def packed_offsets(self) -> Tuple[List[List[Tuple[int, int]]], int]:
        """Per group and tensor, the byte offsets of its payload and its scales in a packed inbox,
        and the inbox's bytes. The receive buffers' sizes are the same for every sender."""
        offsets, at = [], 0
        for g in range(self.groups):
            row = []
            for layout in self.packed(g, 0):
                payload = at
                at = _align(at + layout.payload_bytes)
                row.append((payload, at))
                at = _align(at + layout.scale_bytes)
            offsets.append(row)
        return offsets, at


_exchanges: Dict[tuple, Exchange] = {}


def _exchange(*key) -> Exchange:
    if key not in _exchanges:
        _exchanges[key] = Exchange(*key)
    return _exchanges[key]


def pieces_from_heads(x: torch.Tensor, world: int, offset: int, count: int) -> torch.Tensor:
    """Heads p * H/P + offset .. + count of `x` ([b, H, s, d], any strides) for every rank p, as a
    [P, b, s, count, d] view: one group's piece of one tensor, in `pack_group`'s order."""
    b, heads, s, d = x.shape
    return x.view(b, world, heads // world, s, d)[:, :, offset : offset + count].permute(1, 0, 3, 2, 4)


def pieces_from_grouped(x: torch.Tensor, world: int) -> torch.Tensor:
    """A group's tensor computed on its own as [b, s, P * h, d] (heads ordered by rank) as the
    [P, b, s, h, d] view `pack_group` takes."""
    b, s, heads, d = x.shape
    return x.view(b, s, world, heads // world, d).permute(2, 0, 1, 3, 4)


def pack_group(pieces: Sequence[torch.Tensor]) -> torch.Tensor:
    """A head group's packed tensor: per peer, every tensor's [b, s_t, h_tg, d] piece in turn.

    `pieces[t]` is [P, b, s_t, h_tg, d] with any strides. Traced by torch.compile, this is
    one `cat` that Inductor writes straight from the kernels producing the pieces; eager,
    one copy per tensor into the result.
    """
    P = pieces[0].shape[0]
    if torch.compiler.is_compiling():
        return torch.cat([p.reshape(P, -1) for p in pieces], dim=1).reshape(-1)
    sizes = [p[0].numel() for p in pieces]
    out = torch.empty(P * sum(sizes), dtype=pieces[0].dtype, device=pieces[0].device)
    rows = out.view(P, -1)
    start = 0
    for piece, n in zip(pieces, sizes):
        rows[:, start : start + n].view(piece.shape).copy_(piece)
        start += n
    return out


class _Call:
    """One open call on a Ulysses group, from `begin` to `finish`."""

    def __init__(self, exchange, call: Optional[interface.Call]):
        # `call` is the transport's, or None over RCCL.
        self.exchange, self.call, self.rccl = exchange, call, call is None
        # The packed tensors sent, held until `finish` returns: the transport reads them until
        # every peer has the data, which this rank knows only once the peers' outputs are back.
        self.packed: List[torch.Tensor] = []
        self.sent = 0  # head groups sent completely
        self.next_tensor = 0  # the first tensor of the current group not sent yet
        # Over RCCL: the current group's parts, joined per peer once the group is complete.
        self.parts: List[torch.Tensor] = []
        self.groups: List[torch.Tensor] = []


class _State:
    """Per Ulysses group: the open call and the attention outputs held for one call."""

    def __init__(self):
        self.open: Optional[_Call] = None
        self.held: List[torch.Tensor] = []
        # The ways (over RCCL or not) CUDA graphs have captured kernel-issued calls, as logged.
        self.captures: set = set()


# Keyed by the group's ranks, as transport.group_for shares its buffers. A call that runs over
# RCCL never creates the transport: under CUDA graph trees its first allocations would land in
# the graph pool and outlive the graph.
_states: Dict[tuple, _State] = {}
_state_keys: Dict[dist.ProcessGroup, tuple] = {}
_side_streams: Dict[torch.device, List[torch.cuda.Stream]] = {}


def _state(process_group: dist.ProcessGroup) -> _State:
    key = _state_keys.get(process_group)
    if key is None:
        key = _state_keys[process_group] = tuple(dist.get_process_group_ranks(process_group))
    state = _states.get(key)
    if state is None:
        state = _states[key] = _State()
    return state


def reset() -> None:
    """Forget the open calls and the held outputs of every group, before the groups are destroyed."""
    _states.clear()
    _state_keys.clear()


def _streams(device: torch.device, count: int) -> List[torch.cuda.Stream]:
    """`count` side streams on `device`, the first at high priority."""
    streams = _side_streams.setdefault(device, [])
    while len(streams) < count:
        streams.append(torch.cuda.Stream(device=device, priority=-1 if not streams else 0))
    return streams


def _buffer_bytes(ex: Exchange):
    """The element size, and the bytes the exchange needs of the inbox and of the outbox."""
    elt = torch.empty((), dtype=ex.dtype).element_size()
    if ex.wire is not None:
        return elt, ex.packed_offsets[1], ex.out_offsets[-1] * elt
    inbox = ex.inbox_offsets[-1][-1] * elt + ex.inbox_elems(ex.groups - 1, ex.tensors - 1) * elt
    return elt, inbox, ex.out_offsets[-1] * elt


def _buffers(g: interface.PeerTransport, ex: Exchange):
    elt, inbox, outbox = _buffer_bytes(ex)
    return g.buffer("ulysses_inbox", inbox), g.buffer("ulysses_outbox", outbox), elt


def _capturable(process_group: dist.ProcessGroup, ex: Exchange) -> bool:
    """Whether a CUDA graph can capture a call of `ex` on the group's kernel-issued transport:
    the transport exists and its buffers hold the exchange (creating either is collective host
    work, which a capture would not replay). A call run once outside the capture leaves both."""
    if not transport.has_group(process_group):
        return False
    g = transport.group_for(process_group)
    _, inbox, outbox = _buffer_bytes(ex)
    return g.has_buffer("ulysses_inbox", inbox) and g.has_buffer("ulysses_outbox", outbox)


def _in_copies(g, ex, gi, tensors, inbox, elt):
    """Per peer, the copies of group gi's `tensors` from their packed tensor into the peer's inbox."""
    if ex.wire is not None:
        return [_packed_copies(ex, gi, tensors, g.rank, p, inbox) for p in g.peers]
    r, b, d = g.rank, ex.batch, ex.head_dim
    offsets = ex.inbox_offsets[gi]
    # The packed tensor holds each peer's pieces of `tensors` in turn.
    peer_elems = sum(ex.piece_elems(gi, t) for t in tensors)
    copies = []
    for p in g.peers:
        mine, start = [], 0
        for t in tensors:
            h, s, R = ex.sizes[gi][t], ex.rows[t], ex.inbox_rows(t)
            block = s * h * d
            before = ex.reserved[t][0]
            for bi in range(b):
                src = (p * peer_elems + start + bi * block) * elt
                mine.append((src, inbox, (offsets[t] + (bi * R + before + r * s) * h * d) * elt, block * elt))
            start += ex.piece_elems(gi, t)
        copies.append(mine)
    return copies


def _out_copies(g, ex, gi, outbox, elt):
    """Per peer, the copies of its rows of group gi's attention output into its out inbox."""
    P, r, b, d = g.world, g.rank, ex.batch, ex.head_dim
    h, s = ex.sizes[gi][0], ex.rows[0]
    block = ex.out_block_elems(gi)
    return [
        [
            (
                ((bi * P * s + p * s) * h * d) * elt,
                outbox,
                (ex.out_offsets[gi] + (r * b + bi) * block) * elt,
                block * elt,
            )
            for bi in range(b)
        ]
        for p in g.peers
    ]


def begin(process_group: dist.ProcessGroup, exchange: Exchange, rccl: bool = False, kernel_issue: bool = False) -> None:
    """Open a call on `process_group`. `kernel_issue`: the group's transport issues its sends by a
    kernel on the stream (transport.PeerGroup) rather than from the host.

    With `rccl` the call exchanges the same packed tensors with RCCL. So does a call made while a
    CUDA graph is being captured, unless the graph can replay it: host-issued sends would not be
    replayed, nor would the creation of a transport or of larger buffers (`_capturable`)."""
    state = _state(process_group)
    if state.open is not None:
        raise RuntimeError("an SDMA Ulysses call is already open on this group")
    world = dist.get_world_size(process_group)
    if exchange.world != world:
        raise ValueError(f"exchange for {exchange.world} ranks on a group of {world}")
    if not rccl and torch.cuda.is_current_stream_capturing():
        rccl = not (kernel_issue and _capturable(process_group, exchange))
        if kernel_issue and rccl not in state.captures:
            state.captures.add(rccl)
            ranks = dist.get_process_group_ranks(process_group)
            if rccl:
                logger.warning(
                    f"a CUDA graph captured an SDMA Ulysses call of group ranks {ranks} before a call outside a "
                    "capture had created its transport and buffers: that graph exchanges with RCCL"
                )
            else:
                logger.info(f"CUDA graphs capture the SDMA Ulysses calls of group ranks {ranks}")
    if rccl and exchange.wire is not None:
        raise NotImplementedError("a packed SDMA Ulysses call has no RCCL fallback; run one call outside a capture")
    if rccl:
        state.open = _Call(exchange, None)
        return
    state.open = _Call(exchange, transport.group_for(process_group, kernel_issue).begin())


def send(
    process_group: dist.ProcessGroup, gi: int, packed: torch.Tensor, tensors: Optional[Sequence[int]] = None
) -> None:
    """Push head group `gi`'s packed tensor (`pack_group`) once the stream has produced it.

    `tensors` sends only those of the group's tensors, the next ones in order (by default all
    that are left): a model can send Q and K as soon as they exist and V after it is projected.
    Only the send that completes the group sets its flags; the engines keep the group's parts in
    order, so the flag still lands after all of them.
    """
    state = _state(process_group)
    c = state.open
    if c is None or gi != c.sent:
        raise RuntimeError(f"SDMA Ulysses send of group {gi} out of order")
    ex = c.exchange
    tensors = tuple(range(c.next_tensor, ex.tensors)) if tensors is None else tuple(tensors)
    if not tensors or tensors != tuple(range(c.next_tensor, c.next_tensor + len(tensors))) or tensors[-1] >= ex.tensors:
        raise ValueError(f"group {gi}: send its tensors in order from {c.next_tensor}; got {tensors}")
    if ex.wire is not None and len(tensors) != 1:
        raise ValueError("a packed call sends each tensor's staging image on its own")
    last = tensors[-1] == ex.tensors - 1
    if c.rccl:
        c.parts.append(packed)
        if last:
            parts = [part.view(ex.world, -1) for part in c.parts]
            c.groups.append(parts[0].reshape(-1) if len(parts) == 1 else torch.cat(parts, dim=1).reshape(-1))
            c.parts = []
    else:
        g = transport.group_for(process_group)
        inbox, _, elt = _buffers(g, ex)
        route = g.route(
            (ex, "in", gi, tensors), lambda: _in_copies(g, ex, gi, tensors, inbox, elt), gi if last else None
        )
        try:
            c.call.send(route, packed, torch.cuda.current_stream())
        except BaseException:
            # The call cannot complete; later calls must still be able to open.
            state.open = None
            raise
        _copy_own(g, ex, gi, tensors, packed, inbox)
    c.packed.append(packed)
    c.next_tensor = 0 if last else tensors[-1] + 1
    c.sent += last


def _copy_own(g, ex, gi, tensors, packed, inbox):
    """This rank's own blocks of a send, on the stream."""
    if ex.wire is not None:
        for src, _, dst, nbytes in _packed_copies(ex, gi, tensors, g.rank, g.rank, inbox):
            inbox.local[dst : dst + nbytes].copy_(packed[src : src + nbytes])
        return
    P, r, b, d = g.world, g.rank, ex.batch, ex.head_dim
    mine = packed.view(P, -1)[r]
    offsets = ex.inbox_offsets[gi]
    start = 0
    for t in tensors:
        h, s, R, before = ex.sizes[gi][t], ex.rows[t], ex.inbox_rows(t), ex.reserved[t][0]
        n = ex.piece_elems(gi, t)
        _inbox(inbox, offsets[t], b, R, h, d, ex.dtype)[:, before + r * s : before + (r + 1) * s].copy_(
            mine[start : start + n].view(b, s, h, d)
        )
        start += n


def _inbox(buf, offset, b, rows, h, d, dtype):
    elt = torch.empty((), dtype=dtype).element_size()
    return buf.local[offset * elt : (offset + b * rows * h * d) * elt].view(dtype).view(b, rows, h, d)


def _packed_copies(ex, gi, tensors, rank, peer, inbox):
    """A packed send's copies to `peer`: the byte ranges `rank` fills in the peer's buffers, from
    the peer's part of the staging image."""
    (t,) = tensors
    layout = ex.packed(gi, rank)[t]
    payload, scale = ex.packed_offsets[0][gi][t]
    return [
        (
            peer * layout.stage_bytes + part.stage,
            inbox,
            (scale if part.region == "scale" else payload) + part.recv,
            part.length,
        )
        for part in layout.ranges
    ]


def _packed_views(ex, gi, inbox):
    """Group gi's packed Q, K and V as their attention reads them: (payload, scale) each, as
    views of the inbox; the scale's padding stays behind its view."""
    views = []
    for t, layout in enumerate(ex.packed(gi, 0)):
        payload, scale = ex.packed_offsets[0][gi][t]
        views.append(inbox.local[payload : payload + layout.payload_bytes])
        views.append(inbox.local[scale : scale + layout.scale_view_bytes])
    return views


def finish(
    process_group: dist.ProcessGroup,
    attend: Attend,
    local: Optional[Sequence[Optional[torch.Tensor]]] = None,
    concurrent: bool = False,
) -> torch.Tensor:
    """Attend group by group and exchange the output back; returns this rank's rows for every head
    as a contiguous [b, s_q, H, d].

    `local[t]`, if given, is this rank's own
    rows for tensor t's reserved inbox rows, [b, heads[t], before + after, d], heads split by
    group like the exchanged ones. With `concurrent`, each head group attends on a stream of its
    own (the first at high priority), so a group whose data has landed fills the GPU while the
    one before it drains: fewer heads per kernel leave more of its last wave idle.
    """
    state = _state(process_group)
    c = state.open
    if c is None or c.sent != c.exchange.groups:
        raise RuntimeError("SDMA Ulysses finish before every group was sent")
    state.open = None
    if c.rccl:
        return _finish_rccl(process_group, c.exchange, c.groups, attend, local)
    g = transport.group_for(process_group)
    ex, P, r, b, d, G = c.exchange, g.world, g.rank, c.exchange.batch, c.exchange.head_dim, c.exchange.groups
    inbox, outbox, elt = _buffers(g, ex)
    stream = torch.cuda.current_stream()
    # A CUDA graph capture records the capturing stream: a captured call attends on it.
    concurrent = concurrent and not torch.cuda.is_current_stream_capturing()
    if concurrent:
        ready = torch.cuda.Event()
        ready.record(stream)
        side = _streams(stream.device, G)
    held = []
    for gi in range(G):
        group_stream = stream
        if concurrent:
            group_stream = side[gi]
            group_stream.wait_event(ready)
        with torch.cuda.stream(group_stream):
            c.call.wait(gi, group_stream)
            if ex.wire is not None:
                out = attend(*_packed_views(ex, gi, inbox), heads=ex.sizes[gi][0]).transpose(1, 2)
            else:
                out = attend(*_dense_views(ex, gi, inbox, local)).transpose(1, 2)
            if out.dtype != ex.dtype:
                out = out.to(ex.dtype)
            if not out.is_contiguous():
                out = out.contiguous()
            held.append(out)
            route = g.route((ex, "out", gi), lambda: _out_copies(g, ex, gi, outbox, elt), MAX_HEAD_GROUPS + gi)
            # On side streams the groups' sends are not in order: none is known to be the last.
            c.call.send(route, out, group_stream, last=gi == G - 1 and not concurrent)
            h, s = ex.sizes[gi][0], ex.rows[0]
            _outbox(outbox, ex, gi, elt)[r].copy_(out.view(b, P, s, h, d)[:, r])
    if concurrent:
        for gi in range(G):
            stream.wait_stream(side[gi])

    s = ex.rows[0]
    result = torch.empty(b, s, P, ex.heads[0], d, dtype=ex.dtype, device=inbox.local.device)
    for gi in range(G):
        c.call.wait(MAX_HEAD_GROUPS + gi, stream, last=gi == G - 1)
        unpack.place_heads(result, _outbox(outbox, ex, gi, elt), ex.head_offset(gi, 0))
    # Unless the transport waits for the engines to have read them, the outputs are held for one
    # call. The previous call's have been read by every peer's engines: each peer sent this
    # call's data only after receiving them, and the waits above are behind that data.
    state.held = [] if c.call.end(stream) else held
    return result.view(b, s, P * ex.heads[0], d)


def open_call_uses_sdma(process_group: dist.ProcessGroup) -> bool:
    """Whether the call open on `process_group` runs on the SDMA transport (False: none is open, or it
    runs over RCCL, e.g. inside a CUDA graph capture). `finish_peer_major` and `finish_packed` need one."""
    c = _state(process_group).open
    return c is not None and not c.rccl


def _take_one_group_call(process_group: dist.ProcessGroup, what: str):
    state = _state(process_group)
    c = state.open
    if c is None or c.sent != c.exchange.groups:
        raise RuntimeError(f"SDMA Ulysses {what} before every group was sent")
    state.open = None
    if c.rccl:
        raise RuntimeError(f"SDMA Ulysses {what} needs the SDMA transport, not RCCL (open_call_uses_sdma)")
    if c.exchange.groups != 1:
        raise ValueError(f"SDMA Ulysses {what} takes a call of one head group, not {c.exchange.groups}")
    g = transport.group_for(process_group)
    inbox, outbox, elt = _buffers(g, c.exchange)
    stream = torch.cuda.current_stream()
    c.call.wait(0, stream)
    ex = c.exchange
    views = [
        _inbox(inbox, off, ex.batch, ex.inbox_rows(t), ex.sizes[0][t], ex.head_dim, ex.dtype)
        for t, off in enumerate(ex.inbox_offsets[0])
    ]
    return state, c, g, outbox, elt, stream, views


def finish_peer_major(
    process_group: dist.ProcessGroup,
    compute: Callable[..., torch.Tensor],
    between: Optional[Callable[[], Any]] = None,
) -> Tuple[torch.Tensor, Any]:
    """Finish the open one-head-group call and leave the return trip in the outbox, without assembling it.

    `compute(*inputs)` gets each sent tensor's inbox, [b, P*s, h, d] (every rank's rows of this rank's
    heads), and returns the output for the first tensor's rows alike. Each rank's rows go back to it;
    `between()`, if given, runs after that send and before the wait for the peers' outputs, so it
    overlaps the return. Returns (out, what `between` returned): out is this rank's outbox, peer-major
    [P, b, s, h, d] (block p from rank p: its heads of this rank's rows), valid until the next call on
    the group. Over RCCL use `finish` (see `open_call_uses_sdma`).
    """
    state, c, g, outbox, elt, stream, views = _take_one_group_call(process_group, "finish_peer_major")
    ex, P, r = c.exchange, g.world, g.rank
    b, s, h, d = ex.batch, ex.rows[0], ex.sizes[0][0], ex.head_dim
    out = compute(*views)
    if out.dtype != ex.dtype:
        out = out.to(ex.dtype)
    if not out.is_contiguous():
        out = out.contiguous()
    route = g.route((ex, "out", 0), lambda: _out_copies(g, ex, 0, outbox, elt), MAX_HEAD_GROUPS)
    c.call.send(route, out, stream, last=True)
    box = _outbox(outbox, ex, 0, elt)
    box[r].copy_(out.view(b, P, s, h, d)[:, r])
    extra = between() if between is not None else None
    c.call.wait(MAX_HEAD_GROUPS, stream, last=True)
    # As in `finish`: unless the transport waited for the engines to read it, `out` is held for one call.
    state.held = [] if c.call.end(stream) else [out]
    return box, extra


def finish_packed(
    process_group: dist.ProcessGroup,
    compute_packed: Callable[..., torch.Tensor],
    block_bytes: int,
    between: Optional[Callable[[], Any]] = None,
) -> Tuple[torch.Tensor, Any]:
    """`finish_peer_major` whose return trip is a buffer the computation packs itself.

    `compute_packed(*inputs)` gets the inboxes as in `finish_peer_major` and returns a contiguous uint8
    buffer of P blocks of `block_bytes`, block p for rank p (e.g. a quantized output with its scales,
    fewer bytes than the rows). Each block reaches its rank as one copy. Returns (box, what `between`
    returned): box is this rank's outbox, uint8 [P, block_bytes] (block p from rank p), valid until the
    next call on the group. Needs the SDMA transport.
    """
    state, c, g, outbox, elt, stream, views = _take_one_group_call(process_group, "finish_packed")
    ex, P, r, B = c.exchange, g.world, g.rank, block_bytes
    if P * B > outbox.nbytes:
        raise ValueError(f"{P} blocks of {B} bytes exceed the exchange's outbox ({outbox.nbytes} bytes)")
    packed = compute_packed(*views)
    if packed.dtype != torch.uint8 or packed.numel() != P * B or not packed.is_contiguous():
        raise ValueError(f"compute_packed must return a contiguous uint8 buffer of {P} x {B} bytes")

    def copies():
        return [[(p * B, outbox, r * B, B)] for p in g.peers]

    route = g.route((ex, "out_packed", B), copies, MAX_HEAD_GROUPS)
    c.call.send(route, packed, stream, last=True)
    box = outbox.local[: P * B].view(P, B)
    box[r].copy_(packed.view(P, B)[r])
    extra = between() if between is not None else None
    c.call.wait(MAX_HEAD_GROUPS, stream, last=True)
    state.held = [] if c.call.end(stream) else [packed]
    return box, extra


def _outbox(outbox, ex, gi, elt):
    """Group gi's out inbox, [P][b][s_q][h_qg][d]."""
    P, b, s, h, d = ex.world, ex.batch, ex.rows[0], ex.sizes[gi][0], ex.head_dim
    start = ex.out_offsets[gi] * elt
    return outbox.local[start : start + P * b * s * h * d * elt].view(ex.dtype).view(P, b, s, h, d)


def _dense_views(ex, gi, inbox, local):
    """Group gi's tensors as [b, h, rows, d] views of their inboxes, with this rank's reserved rows."""
    b, d = ex.batch, ex.head_dim
    offsets = ex.inbox_offsets[gi]
    views = []
    for t in range(ex.tensors):
        h = ex.sizes[gi][t]
        x = _inbox(inbox, offsets[t], b, ex.inbox_rows(t), h, d, ex.dtype)
        before, after = ex.reserved[t]
        if local is not None and local[t] is not None and before + after:
            own = local[t][:, ex.head_offset(gi, t) : ex.head_offset(gi, t) + h].transpose(1, 2)
            if before:
                x[:, :before].copy_(own[:, :before])
            if after:
                x[:, ex.inbox_rows(t) - after :].copy_(own[:, before:])
        views.append(x.transpose(1, 2))
    return views


def _finish_rccl(process_group, ex, packed, attend, local):
    """`finish` for a call that exchanges its packed tensors with RCCL all-to-alls."""
    P, b, d = ex.world, ex.batch, ex.head_dim
    s = ex.rows[0]
    result = torch.empty(b, s, P, ex.heads[0], d, dtype=ex.dtype, device=packed[0].device)
    for gi in range(ex.groups):
        got = torch.empty_like(packed[gi])
        dist.all_to_all_single(got, packed[gi], group=process_group)
        rows = got.view(P, -1)
        views, start = [], 0
        for t in range(ex.tensors):
            h, st = ex.sizes[gi][t], ex.rows[t]
            n = ex.piece_elems(gi, t)
            x = rows[:, start : start + n].view(P, b, st, h, d).permute(1, 0, 2, 3, 4).reshape(b, P * st, h, d)
            before, after = ex.reserved[t]
            if local is not None and local[t] is not None and before + after:
                own = local[t][:, ex.head_offset(gi, t) : ex.head_offset(gi, t) + h].transpose(1, 2)
                x = torch.cat([own[:, :before], x, own[:, before:]], dim=1)
            views.append(x.transpose(1, 2))
            start += n
        out = attend(*views).transpose(1, 2).to(ex.dtype)
        h = ex.sizes[gi][0]
        back = out.reshape(b, P, s, h, d).permute(1, 0, 2, 3, 4).contiguous()
        returned = torch.empty_like(back)
        dist.all_to_all_single(returned, back, group=process_group)
        off = ex.head_offset(gi, 0)
        result[:, :, :, off : off + h].copy_(returned.permute(1, 2, 0, 3, 4))
    return result.view(b, s, P * ex.heads[0], d)


def attention(
    tensors: Sequence[torch.Tensor],
    attend: Attend,
    process_group: dist.ProcessGroup,
    head_groups: int = 2,
    concurrent: bool = False,
    reserved: Optional[Sequence[Tuple[int, int]]] = None,
    local: Optional[Sequence[Optional[torch.Tensor]]] = None,
    rccl: bool = False,
    kernel_issue: bool = False,
) -> torch.Tensor:
    """Ulysses attention over `process_group`: begin, pack and send every group, finish.

    `tensors` are this rank's [b, H_t, s_t, d] (any strides; Q first), all with one batch, head
    dim and dtype; every H_t must divide by the group size. Returns [b, s_q, H_q, d].
    """
    world = dist.get_world_size(process_group)
    q = tensors[0]
    ex = Exchange.make(
        world,
        q.shape[0],
        q.shape[3],
        q.dtype,
        [x.shape[2] for x in tensors],
        [x.shape[1] // world for x in tensors],
        reserved or [(0, 0)] * len(tensors),
        head_groups,
    )
    begin(process_group, ex, rccl, kernel_issue)
    for gi in range(ex.groups):
        pieces = [pieces_from_heads(x, world, ex.head_offset(gi, t), ex.sizes[gi][t]) for t, x in enumerate(tensors)]
        send(process_group, gi, pack_group(pieces))
    return finish(process_group, attend, local, concurrent)
