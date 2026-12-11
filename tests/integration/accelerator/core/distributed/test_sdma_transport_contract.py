"""The transport seam (xfuser/core/distributed/sdma/interface.py): what every PeerTransport does.

Each check runs on every transport in TRANSPORTS. A new transport (another engine, another
library) passes them before the Ulysses exchange may run on it; the exchange-level tests in
test_sdma_ulysses.py then cover what ulysses.py builds on top.
"""

import pytest

pytestmark = [pytest.mark.multi_gpu, pytest.mark.rocm]

# Bytes per sender in a receive buffer: a sender writes only its own slot at each peer.
SLOT = 1 << 16
BIG = 8 << 20


def _sdma_transport(kernel_issue):
    def make(group):
        from xfuser.core.distributed.sdma import transport

        return transport.group_for(group, kernel_issue)

    return make


def _mori_transport(group):
    from xfuser.core.distributed.sdma import mori_transport

    return mori_transport.group_for(group)


# name: (factory taking the process group, whether a CUDA graph replays its sends)
TRANSPORTS = {
    "sdma-host-issued": (_sdma_transport(False), False),
    "sdma-kernel-issued": (_sdma_transport(True), True),
    "mori": (_mori_transport, True),
}


def _mori_available():
    """Whether MoRI has the op the mori transport runs on; asked without a GPU."""
    import importlib.util

    try:
        return importlib.util.find_spec("mori.ops.sdma_all2allv") is not None
    except ImportError:
        return False


def _kernel_issue_built():
    """Whether the SDMA library has, or would be built with, the kernel-issued path; asked without
    a GPU (the test process starts no device context)."""
    import ctypes
    import os

    from xfuser.core.distributed.sdma import build

    prebuilt = os.environ.get("XDIT_SDMA_LIB")
    if prebuilt:
        return bool(ctypes.CDLL(prebuilt).sx_kernel_issue())
    return bool(build.thunk_flags(build.find_hipcc()))


@pytest.fixture(params=list(TRANSPORTS))
def transport_name(request):
    if request.param == "sdma-kernel-issued" and not _kernel_issue_built():
        pytest.skip("the SDMA transport library has no kernel-issued path here (no static KFD thunk)")
    if request.param == "mori" and not _mori_available():
        pytest.skip("MoRI with mori.ops.sdma_all2allv is not installed")
    return request.param


class _Seam:
    """A transport under test, with what every rank needs to know of the others."""

    def __init__(self, t, device):
        import torch.distributed as dist

        self.t, self.device = t, device
        orders = [None] * t.world
        dist.all_gather_object(orders, list(t.peers))
        # orders[p].index(r): where sender p lists rank r among its peers, so where its copies for r are.
        self.orders = orders

    def index_at(self, sender):
        return self.orders[sender].index(self.t.rank)

    def sync(self):
        """Every rank's device work done: the next call may write where this one was read."""
        import torch
        import torch.distributed as dist

        torch.cuda.synchronize()
        dist.barrier()


def _worker(rank, world_size, init_method, name, check):
    import torch

    from xfuser.core.distributed import (
        get_ulysses_parallel_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    torch.cuda.set_device(rank)
    try:
        init_distributed_environment(
            rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method
        )
        initialize_model_parallel(ulysses_degree=world_size)
        t = TRANSPORTS[name][0](get_ulysses_parallel_group())
        assert (t.rank, t.world) == (rank, world_size)
        assert sorted(t.peers + [t.rank]) == list(range(t.world)), t.peers
        assert t.host_issued != TRANSPORTS[name][1]
        check(_Seam(t, torch.device("cuda", rank)))
        torch.cuda.synchronize()
        torch.distributed.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _pattern(sender, call, nbytes, device, offset=0):
    """The bytes `sender` sends in `call`: different per sender, call and position."""
    import torch

    i = torch.arange(offset, offset + nbytes, device=device, dtype=torch.int64)
    return ((i * 7 + sender * 131 + call * 17) % 251).to(torch.uint8)


# (source offset, destination buffer, destination offset in the sender's slot, bytes); the source
# offset is shifted by 1000 per position in the sender's peer list, so a copy at the wrong peer shows.
_COPIES = [(0, "a", 0, 4096), (4099, "a", 4101, 1001), (9000, "b", 12000, 77)]


def _check_copies_land(s):
    """Several copies per peer, odd sizes and offsets, into two buffers, one signal behind them."""
    import torch

    t, stream = s.t, torch.cuda.current_stream()
    buffers = {name: t.buffer(f"contract-{name}", t.world * SLOT) for name in "ab"}
    nsrc = 9077 + 1000 * len(t.peers)

    def build():
        return [
            [(src + 1000 * i, buffers[b], t.rank * SLOT + dst, n) for src, b, dst, n in _COPIES]
            for i in range(len(t.peers))
        ]

    route = t.route("contract-copies", build, 3)
    # This rank's own buffer is its to write: mark the bytes no copy covers.
    buffers["a"].local.fill_(0xAB)
    s.sync()
    for call_index in range(4):
        src = _pattern(t.rank, call_index, nsrc, s.device)
        call = t.begin()
        call.send(route, src, stream, last=True)
        call.wait(3, stream, last=True)
        call.end(stream)
        torch.cuda.synchronize()
        for p in t.peers:
            shift = 1000 * s.index_at(p)
            for src_offset, b, dst, n in _COPIES:
                got = buffers[b].local[p * SLOT + dst : p * SLOT + dst + n]
                want = _pattern(p, call_index, n, s.device, src_offset + shift)
                assert torch.equal(got, want), (call_index, p, src_offset)
            # The bytes between two copies stay as they were.
            gap = buffers["a"].local[p * SLOT + 4096 : p * SLOT + 4101]
            assert bool((gap == 0xAB).all()), (call_index, p)
        s.sync()


def _check_signal_follows_earlier_sends(s):
    """A channel's signal lands after every copy sent to that peer before it in the call, from
    routes without a signal too: the waiting rank sees all of a large unsignalled send."""
    import torch

    t, stream = s.t, torch.cuda.current_stream()
    big = t.buffer("contract-big", t.world * BIG)
    small = t.buffer("contract-small", t.world * SLOT)
    quiet = t.route("contract-quiet", lambda: [[(0, big, t.rank * BIG, BIG)] for _ in t.peers], None)
    loud = t.route("contract-loud", lambda: [[(BIG, small, t.rank * SLOT, 64)] for _ in t.peers], 5)
    for call_index in range(8):
        src = _pattern(t.rank, call_index, BIG + 64, s.device)
        call = t.begin()
        call.send(quiet, src, stream)
        call.send(loud, src, stream, last=True)
        call.wait(5, stream, last=True)
        call.end(stream)
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(big.local[p * BIG : (p + 1) * BIG], _pattern(p, call_index, BIG, s.device)), (
                call_index,
                p,
            )
        s.sync()


def _check_channel_signalled_again(s):
    """A channel signalled twice in one call, the second time once every receiver's wait on it
    has passed (the barrier here; the exchange's protocol in ulysses.py): the second wait waits
    for the second signal. A wait on another channel is independent of both."""
    import torch
    import torch.distributed as dist

    t, stream = s.t, torch.cuda.current_stream()
    first = t.buffer("contract-first", t.world * BIG)
    second = t.buffer("contract-second", t.world * BIG)
    other = t.buffer("contract-other", t.world * SLOT)
    to_first = t.route("contract-to-first", lambda: [[(0, first, t.rank * BIG, BIG)] for _ in t.peers], 7)
    to_second = t.route("contract-to-second", lambda: [[(0, second, t.rank * BIG, BIG)] for _ in t.peers], 7)
    to_other = t.route("contract-to-other", lambda: [[(0, other, t.rank * SLOT, SLOT)] for _ in t.peers], 9)
    for call_index in range(4):
        a, b, c = (_pattern(t.rank, 3 * call_index + k, BIG, s.device) for k in range(3))
        call = t.begin()
        call.send(to_other, c, stream)
        call.send(to_first, a, stream)
        call.wait(7, stream)
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(first.local[p * BIG : (p + 1) * BIG], _pattern(p, 3 * call_index, BIG, s.device))
        dist.barrier()
        call.send(to_second, b, stream, last=True)
        call.wait(7, stream)
        call.wait(9, stream, last=True)
        call.end(stream)
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(second.local[p * BIG : (p + 1) * BIG], _pattern(p, 3 * call_index + 1, BIG, s.device))
            assert torch.equal(other.local[p * SLOT : (p + 1) * SLOT], _pattern(p, 3 * call_index + 2, SLOT, s.device))
        s.sync()


def _check_routes_cached_and_rebuilt(s):
    """A route is built once, and again only when a buffer it names was re-created; callers never
    see addresses, so the same key sends into the new buffer."""
    import torch

    t, stream = s.t, torch.cuda.current_stream()
    builds = []
    assert not t.has_buffer("contract-grow", SLOT)
    inbox = t.buffer("contract-grow", t.world * SLOT)
    assert t.has_buffer("contract-grow", t.world * SLOT)
    # A transport may round a buffer up (mori does): grow past what it holds.
    grown = 4 * inbox.nbytes
    assert not t.has_buffer("contract-grow", grown)

    def build():
        buf = t.buffer("contract-grow", t.world * SLOT)
        builds.append(buf.nbytes)
        slot = buf.nbytes // t.world
        return [[(0, buf, t.rank * slot, slot)] for _ in t.peers]

    for call_index, grow in enumerate([False, False, True, False]):
        if grow:
            inbox = t.buffer("contract-grow", grown)
        route = t.route("contract-grow", build, 11)
        slot = inbox.nbytes // t.world
        src = _pattern(t.rank, call_index, slot, s.device)
        call = t.begin()
        call.send(route, src, stream, last=True)
        call.wait(11, stream, last=True)
        call.end(stream)
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(inbox.local[p * slot : (p + 1) * slot], _pattern(p, call_index, slot, s.device))
        s.sync()
    assert len(builds) == 2, builds


def _check_end_frees_the_sources(s):
    """When `end` says the stream waited for the engines, the source can be overwritten on the
    stream right away; the peers still get what was sent."""
    import torch

    t, stream = s.t, torch.cuda.current_stream()
    inbox = t.buffer("contract-end", t.world * BIG)
    route = t.route("contract-end", lambda: [[(0, inbox, t.rank * BIG, BIG)] for _ in t.peers], 13)
    for call_index in range(6):
        last = call_index % 2 == 0
        src = _pattern(t.rank, call_index, BIG, s.device)
        call = t.begin()
        call.send(route, src, stream, last=last)
        call.wait(13, stream, last=last)
        released = call.end(stream)
        # A graph's memory is reused once the graph moves on, so sends a graph replays must free
        # their sources by the end of the call.
        assert released == (not t.host_issued), released
        if released:
            src.fill_(0xFF)
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(inbox.local[p * BIG : (p + 1) * BIG], _pattern(p, call_index, BIG, s.device)), (
                call_index,
                p,
            )
        s.sync()


def _check_replays_in_cuda_graphs(s):
    """A transport that issues its sends from the stream (host_issued False) replays a captured
    call: each replay sends what the source holds then."""
    import torch

    t = s.t
    inbox = t.buffer("contract-graph", t.world * SLOT)
    route = t.route("contract-graph", lambda: [[(0, inbox, t.rank * SLOT, SLOT)] for _ in t.peers], 15)
    src = _pattern(t.rank, 0, SLOT, s.device)

    def exchange():
        stream = torch.cuda.current_stream()
        call = t.begin()
        call.send(route, src, stream, last=True)
        call.wait(15, stream, last=True)
        call.end(stream)

    exchange()
    s.sync()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        exchange()
    s.sync()
    for replay in range(1, 6):
        src.copy_(_pattern(t.rank, replay, SLOT, s.device))
        graph.replay()
        torch.cuda.synchronize()
        for p in t.peers:
            assert torch.equal(inbox.local[p * SLOT : (p + 1) * SLOT], _pattern(p, replay, SLOT, s.device)), (replay, p)
        s.sync()
    del graph


@pytest.mark.parametrize("world_size", [2, 8])
@pytest.mark.parametrize(
    "check",
    [
        _check_copies_land,
        _check_signal_follows_earlier_sends,
        _check_channel_signalled_again,
        _check_routes_cached_and_rebuilt,
        _check_end_frees_the_sources,
    ],
    ids=lambda check: check.__name__[len("_check_") :],
)
def test_transport_contract(accelerator_ranks, transport_name, world_size, check):
    accelerator_ranks(_worker, world_size=world_size, timeout=300, args=(transport_name, check))


@pytest.mark.parametrize("world_size", [2, 8])
def test_transport_replays_in_cuda_graphs(accelerator_ranks, transport_name, world_size):
    if not TRANSPORTS[transport_name][1]:
        pytest.skip("its sends are queued from the host: a CUDA graph does not replay them")
    accelerator_ranks(_worker, world_size=world_size, timeout=300, args=(transport_name, _check_replays_in_cuda_graphs))
