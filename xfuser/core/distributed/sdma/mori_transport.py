"""The SDMA transport on MoRI's SdmaAll2allvOp (--ulysses_sdma_transport mori; opt-in).

The same job as transport.py, the default, through MoRI instead of xDiT's own ROCr library:
each rank pushes into its peers' buffers on the SDMA copy engines, one engine queue per peer,
all peers at once, and uses no compute units, so compute that does not need the data runs
alongside. Its sends are always issued by a kernel on the stream.

`PeerGroup` implements interface.PeerTransport on one `mori.ops.sdma_all2allv.
SdmaAll2allvOp` per process group, which does the device work: a route is the op's
route (copies registered once, on the device), a send is one kernel on the stream that
posts the route's copies and a signal behind them on every peer's queue, a wait is one
kernel that holds the stream until every peer's signal has landed. Nothing is queued
from the host, so a CUDA graph that captured a call replays it.

What the transport adds to the op:
- Named buffers (`buffer`) are regions of the op's one symmetric buffer. A buffer that
  must grow re-creates the op, collectively, with room for every buffer, and rebuilds
  every route on it at once: a CUDA graph capture can then use them (uploading a route
  is a host-to-device copy, which a capture does not allow).
- The op counts one signal per send and peer, and a wait of a channel waits for the
  count the channel's latest send reached here: every rank must send the same sequence
  of channels. Routes without a signal therefore signal a channel no one waits on,
  and a call orders its sends across streams (a send waits for the call's previous
  send when it comes on another stream), so they leave every rank in the same order.
- `Call.end` waits until the engines have read every source of the call, so a call
  leaves nothing in use: the memory a graph gave it is free for what runs next.

Waits are bounded. A wait gives up after about XDIT_SDMA_WAIT_S seconds (default 30):
the op records the fault and lets the stream go on, so that call's data is incomplete,
and the group stays faulted. A watchdog thread polls each group's fault; by default
(`abort`) it logs and aborts the process, as NCCL's async error handling does. Tests can
call `set_on_timeout("raise")`: the next call on this process then raises instead.

The transport runs on the GPU architectures in VALIDATED_ARCHS; others need
XDIT_SDMA_ALLOW_UNTESTED=1. ROCm only, within one node. Needs MoRI with
`mori.ops.sdma_all2allv` (not in MoRI main yet: https://github.com/tjkemp/mori/tree/feat/sdma-all2allv-op),
built with SDMA (BUILD_CCO_SDMA=ON). MORI_ENABLE_SDMA defaults to 1 here.
"""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Hashable, List, Optional, Tuple

import torch
import torch.distributed as dist

import xfuser.envs as envs
from xfuser.logger import init_logger

logger = init_logger(__name__)

# GPU architectures the transport is validated on; others need XDIT_SDMA_ALLOW_UNTESTED=1.
VALIDATED_ARCHS = ("gfx950",)
_CHANNELS = 64
# Buffers grow in powers of two from this, so a growing exchange re-creates the op rarely.
_MIN_BUFFER = 2 << 20
# Polls of a peer's signal per second of XDIT_SDMA_WAIT_S (about 120 ns each on MI355X).
_POLLS_PER_S = 8_000_000

_groups: Dict[Tuple[int, ...], "PeerGroup"] = {}
_by_process_group: Dict[dist.ProcessGroup, "PeerGroup"] = {}
_init_lock = threading.Lock()
_watchdog = None
# Faults the watchdog has seen in raise mode, reported by the next call.
_faults: List[str] = []
_on_timeout = "abort"
# Test hook (debug_skip_send): (calls to begin before the one that skips, the send it skips).
_skip: Optional[List[int]] = None
_uploader: Optional[ThreadPoolExecutor] = None


def _upload(make, device: torch.device):
    """`make()` (a route: its table is a device tensor) on a thread of the transport's own.

    Under CUDA graph trees, a warm-up run allocates from the graph's memory pool on the thread
    that runs it, and a route outlives the graph: its table must come from the usual pool.
    """
    global _uploader
    if _uploader is None:
        _uploader = ThreadPoolExecutor(1, thread_name_prefix="xfuser-sdma-routes")

    def run():
        with torch.cuda.device(device):
            out = make()
            torch.cuda.current_stream().synchronize()
            return out

    return _uploader.submit(run).result()


def _env(name: str) -> str:
    return envs.environment_variables[name]().strip()


def wait_seconds() -> float:
    return float(_env("XDIT_SDMA_WAIT_S"))


def on_timeout() -> str:
    """What the watchdog does when a wait gave up: abort the process, or let the next call raise."""
    return _on_timeout


def set_on_timeout(mode: str) -> str:
    """Set `on_timeout` to "abort" (the default) or "raise" (tests); returns the previous mode."""
    global _on_timeout
    if mode not in ("abort", "raise"):
        raise ValueError(f"on_timeout must be abort or raise; got {mode!r}")
    previous, _on_timeout = _on_timeout, mode
    return previous


def _arch() -> str:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]


class SharedBuffer:
    """A region of the group's symmetric buffer: the same offset and size on every rank
    (interface.SymmetricBuffer). `local` is this rank's as a uint8 tensor.

    The group keeps one object per name: when it re-creates the op (a buffer grows), it points
    the same object at the new op's buffer, so a caller's handle stays valid, as with transport.py,
    where each buffer is an allocation of its own. Tensors taken from `local` before then are stale.
    """

    def __init__(self, op, name: str, offset: int, nbytes: int):
        self.name = name
        self._bind(op, offset, nbytes)

    def _bind(self, op, offset: int, nbytes: int) -> None:
        self.offset, self.nbytes = offset, nbytes
        self.local = op.buffer[offset : offset + nbytes]


class Route:
    """A route on the group's op (interface.Route), with its copies by buffer name, per peer
    rank (src offset, buffer name, offset, bytes), to make it again on a new op. `built`: made
    from the caller's build() on this op, not carried over from a re-created one."""

    def __init__(self, op, route, copies, channel, built):
        self.op, self.route, self.copies, self.channel, self.built = op, route, copies, channel, built


class PeerGroup:
    """Per process group (interface.PeerTransport): a MoRI communicator, the op on it, the
    named buffers in the op's buffer, and the routes registered on them."""

    channels = _CHANNELS
    # A kernel on the stream issues every send, so a CUDA graph capture replays them.
    host_issued = False

    def __init__(self, process_group: dist.ProcessGroup):
        arch = _arch()
        if arch not in VALIDATED_ARCHS and _env("XDIT_SDMA_ALLOW_UNTESTED") != "1":
            raise RuntimeError(
                f"the SDMA transport is validated on {', '.join(VALIDATED_ARCHS)}, not {arch}; "
                "set XDIT_SDMA_ALLOW_UNTESTED=1 to run it anyway"
            )
        os.environ.setdefault("MORI_ENABLE_SDMA", "1")
        try:
            from mori.cco import Communicator, UniqueId
            from mori.ops import sdma_all2allv  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "--ulysses_sdma_transport mori needs MoRI with mori.ops.sdma_all2allv, built with SDMA "
                "(BUILD_CCO_SDMA=ON); it is not in MoRI main yet: "
                f"https://github.com/tjkemp/mori/tree/feat/sdma-all2allv-op ({e})"
            ) from e

        self.process_group = process_group
        self.ranks = dist.get_process_group_ranks(process_group)
        self.rank, self.world = process_group.rank(), process_group.size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        # Peers in step order from this rank, so at each step every rank sends to a different peer.
        self.peers = [(self.rank + step) % self.world for step in range(1, self.world)]
        uid = [bytes(Communicator.get_unique_id()) if self.rank == 0 else None]
        dist.broadcast_object_list(uid, src=self.ranks[0], group=process_group, device=self.device)
        # The default flat VA per rank is the GPU's memory: any buffer fits.
        self.comm = Communicator.init(self.world, self.rank, UniqueId.from_bytes(uid[0]))
        self.op = None
        self._buffers: Dict[str, SharedBuffer] = {}
        self._routes: Dict[tuple, Route] = {}
        # Replaced ops, and the routes CUDA graphs still replay; kept until the group closes.
        self._captured: set = set()
        self._retired: list = []
        self.reported = False
        _start_watchdog()
        logger.info(f"SDMA transport for group ranks {self.ranks} on MoRI's SdmaAll2allvOp")

    def _agree(self, ok: bool) -> bool:
        flag = torch.tensor([int(ok)], device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.process_group)
        return bool(flag.item())

    def barrier(self) -> None:
        """Every rank's device work, and so every copy it waited for, is done past this point."""
        torch.cuda.synchronize()
        dist.barrier(group=self.process_group)
        torch.cuda.synchronize()

    def faulted(self) -> bool:
        """Whether a wait of the group's op gave up (no device sync)."""
        op = self.op
        try:
            return op is not None and op.faulted
        except RuntimeError:  # closed by another thread meanwhile
            return False

    def buffer(self, name: str, nbytes: int) -> SharedBuffer:
        """The buffer `name`, at least `nbytes`; collective when it must be (re)created."""
        if not self.has_buffer(name, nbytes):
            self._grow(name, nbytes)
        return self._buffers[name]

    def has_buffer(self, name: str, nbytes: int) -> bool:
        """Whether `buffer(name, nbytes)` returns without creating anything."""
        buf = self._buffers.get(name)
        return buf is not None and buf.nbytes >= nbytes

    def _grow(self, name: str, nbytes: int) -> None:
        """Re-create the op with room for every buffer and `name` of at least `nbytes`."""
        from mori.ops.sdma_all2allv import SdmaAll2allvOp

        if torch.cuda.is_current_stream_capturing():
            # Creating it is collective, and a capture would record that instead of running it.
            raise RuntimeError(
                f"the SDMA buffer {name!r} must be created or grown ({nbytes} bytes) while a CUDA graph is being "
                "captured; run the call once outside the capture first"
            )
        sizes = {n: b.nbytes for n, b in self._buffers.items()}
        sizes[name] = max(_MIN_BUFFER, 1 << (nbytes - 1).bit_length())
        old = self.op
        if old is not None:
            self.barrier()
            # Kept until the group closes, not freed now: CUDA graphs may replay its sends, and
            # on MI355X freeing an uncached window mid-run can leave stale lines in L2 that the
            # next op's window then reads (see parallel_state._evict_l2, which runs after close).
            self._retired.append(old)
        self.op = None
        # One more channel than the interface's: the one routes without a signal use.
        op = SdmaAll2allvOp(self.comm, sum(sizes.values()), channels=self.channels + 1, agree=self._agree)
        op.self_test()
        op.buffer.zero_()
        self.op, offset = op, 0
        for n, size in sizes.items():
            buf = self._buffers.get(n)
            if buf is None:
                self._buffers[n] = SharedBuffer(op, n, offset, size)
            else:
                buf._bind(op, offset, size)
            offset += size
        # Every buffer was re-created. Each route is carried over to the new op now, from its copies,
        # so a CUDA graph capture can send it (uploading one is a host-to-device copy, which a capture
        # does not allow); the next `route` outside a capture builds it again (interface.route).
        for key, route in list(self._routes.items()):
            self._routes[key] = self._upload_route(route.copies, route.channel, built=False)
            if id(route.op) in self._captured:
                self._retired.append(route)
        self.barrier()

    def _upload_route(self, copies, channel: int, built: bool) -> Route:
        """A route on the current op from copies by buffer name (see Route)."""
        from mori.ops.sdma_all2allv import Copy

        per_peer = [
            [Copy(src, self._buffers[name].offset + offset, nbytes) for src, name, offset, nbytes in peer]
            for peer in copies
        ]
        return Route(self.op, _upload(lambda: self.op.route(per_peer, channel), self.device), copies, channel, built)

    def route(self, key: Hashable, build, signal: Optional[int]) -> Route:
        """The route `key` (interface.PeerTransport.route) as a route of the op."""
        cached = self._routes.get((key, signal))
        capturing = torch.cuda.is_current_stream_capturing()
        if cached is not None and cached.op is self.op and (cached.built or capturing):
            return cached
        if capturing:
            raise RuntimeError(
                f"the SDMA route {key!r} must be made while a CUDA graph is being captured; run the call once "
                "outside the capture first"
            )
        copies = build()
        if len(copies) != len(self.peers):
            raise ValueError(f"a route needs the copies of each of the {len(self.peers)} peers")
        if signal is not None and not 0 <= signal < self.channels:
            raise ValueError(f"channel {signal} is not in [0, {self.channels})")
        by_rank: List[list] = [[] for _ in range(self.world)]
        for p, peer in zip(self.peers, copies):
            by_rank[p] = [(src, dst.name, offset, nbytes) for src, dst, offset, nbytes in peer]
        route = self._upload_route(by_rank, self.channels if signal is None else signal, built=True)
        self._routes[(key, signal)] = route
        return route

    def begin(self) -> "Call":
        """Open a call (interface.PeerTransport.begin)."""
        if on_timeout() == "raise":
            raise_if_waits_gave_up()
        return Call(self)

    def close(self) -> None:
        """Release the group's op and communicator; collective, and no CUDA graph that captured
        its sends may replay."""
        self.barrier()
        for op in [x for x in self._retired if not isinstance(x, Route)] + [self.op]:
            if op is not None:
                op.close()
        self.op, self._retired, self._routes, self._buffers = None, [], {}, {}
        self.comm.destroy()


def group_for(process_group: dist.ProcessGroup, kernel_issue: Optional[bool] = None) -> PeerGroup:
    """The PeerGroup of `process_group`, created (collectively) on first use. `kernel_issue`, as
    transport.group_for takes it: this transport always issues its sends by a kernel."""
    if kernel_issue is False:
        raise RuntimeError("the MoRI SDMA transport issues its sends by a kernel, not from the host")
    g = _by_process_group.get(process_group)
    if g is None:
        key = tuple(dist.get_process_group_ranks(process_group))
        with _init_lock:
            if key not in _groups:
                _groups[key] = PeerGroup(process_group)
            g = _by_process_group[process_group] = _groups[key]
    return g


def has_group(process_group: dist.ProcessGroup) -> bool:
    """Whether `process_group`'s PeerGroup exists already."""
    if process_group in _by_process_group:
        return True
    return tuple(dist.get_process_group_ranks(process_group)) in _groups


def close_all() -> None:
    """Release every PeerGroup of this process; collective over the ranks of each group.

    Call it before the process groups are destroyed. A PeerGroup keeps its process group, and
    group_for() gives the cached PeerGroup for the same ranks, so a parallel state set up again
    would get a PeerGroup on a destroyed group. The groups close in the order of their ranks, so
    a rank in several groups closes them in the same order as its peers. A group in which a wait
    gave up on any rank is dropped on every rank without releasing it: a peer's engines may still
    write into its buffer. (A wait is bounded, so no rank is stuck in the vote.)
    """
    groups = [_groups[key] for key in sorted(_groups)]
    _groups.clear()
    _by_process_group.clear()
    _faults.clear()
    for g in groups:
        if g._agree(not g.faulted()):
            g.close()
        else:
            logger.warning(f"SDMA waits of group ranks {g.ranks} gave up: dropping the group without releasing it")


def _timeout_message(g: PeerGroup) -> str:
    rank = dist.get_rank() if dist.is_initialized() else "?"
    return (
        f"rank {rank}: an SDMA wait of group ranks {g.ranks} gave up after about {wait_seconds():g} s; that "
        "call's data is incomplete, and the group's waits return at once from now on"
    )


def _check_groups() -> None:
    """Record each group whose op faulted, once: abort, or keep it for the next call to raise."""
    for g in list(_groups.values()):
        if g.reported or not g.faulted():
            continue
        g.reported = True
        message = _timeout_message(g)
        if on_timeout() == "abort":
            message += "; aborting"
            logger.error(message)
            print(message, file=sys.stderr, flush=True)
            os.abort()
        _faults.append(message)


def _start_watchdog() -> None:
    global _watchdog
    if _watchdog is not None:
        return

    def watch():
        while True:
            _check_groups()
            time.sleep(0.1)

    _watchdog = threading.Thread(target=watch, name="xfuser-sdma-watchdog", daemon=True)
    _watchdog.start()


def raise_if_waits_gave_up() -> None:
    """Raise if a bounded wait of an earlier call on this process ran out."""
    _check_groups()
    if _faults:
        message = _faults.pop(0)
        raise RuntimeError(message)


class Call:
    """One call (interface.Call): its sends leave in one order on every rank, whatever the
    streams they are on."""

    def __init__(self, g: PeerGroup):
        global _skip
        self._g = g
        self._sends = 0
        self._stream: Optional[torch.cuda.Stream] = None
        self._skip = None
        if _skip is not None:
            _skip[0] -= 1
            if _skip[0] <= 0:
                self._skip, _skip = _skip[1], None

    def _after_last_send(self, stream: torch.cuda.Stream) -> None:
        """Make `stream` wait for the call's last send if that was on another stream."""
        if self._stream is not None and self._stream != stream:
            event = torch.cuda.Event()
            event.record(self._stream)
            stream.wait_event(event)

    def send(self, route: Route, src: torch.Tensor, stream: torch.cuda.Stream, last: bool = False) -> None:
        self._after_last_send(stream)
        if torch.cuda.is_current_stream_capturing():
            # The graph replays this route on this op: both outlive their replacement.
            self._g._captured.add(id(route.op))
        if self._sends != self._skip:
            route.op.send(route.route, src, stream)
        self._sends += 1
        self._stream = stream

    def wait(self, channel: int, stream: torch.cuda.Stream, last: bool = False) -> None:
        from mori.ops.sdma_all2allv.op import WAIT_SPIN_LIMIT

        polls = min(WAIT_SPIN_LIMIT, max(1, int(wait_seconds() * _POLLS_PER_S)))
        self._g.op.wait(channel, spin_limit=polls, stream=stream)

    def end(self, stream: torch.cuda.Stream) -> bool:
        """Make `stream` wait until the engines have read every source the call sent."""
        if not self._sends:
            return False
        self._after_last_send(stream)
        self._g.op.quiet(stream)
        return True


def debug_skip_send(ahead: int, send: int) -> None:
    """Test hook: in the `ahead`-th call started from now (1: the next), the `send`-th send
    (from 0) is not posted, so the peers' waits for it give up."""
    global _skip
    _skip = [ahead, send]
