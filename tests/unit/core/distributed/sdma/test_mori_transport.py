from types import SimpleNamespace

import pytest
import torch

from xfuser.core.distributed.sdma import mori_transport as transport


def test_an_unvalidated_architecture_needs_the_opt_in(monkeypatch):
    monkeypatch.setattr(transport, "_arch", lambda: "gfx1201")
    monkeypatch.delenv("XDIT_SDMA_ALLOW_UNTESTED", raising=False)
    with pytest.raises(RuntimeError, match="XDIT_SDMA_ALLOW_UNTESTED=1"):
        transport.PeerGroup(SimpleNamespace(rank=lambda: 0, size=lambda: 2))


class _Op:
    """Records the routes the op is asked for."""

    def __init__(self):
        self.routes = []

    def route(self, per_peer, channel):
        self.routes.append((per_peer, channel))
        return len(self.routes)


def _group(rank, world):
    pytest.importorskip("mori.ops.sdma_all2allv")
    g = object.__new__(transport.PeerGroup)
    g.rank, g.world, g.op = rank, world, _Op()
    g.peers = [(rank + step) % world for step in range(1, world)]
    g._routes, g._captured, g._retired = {}, set(), []
    g._buffers = {"inbox": SimpleNamespace(name="inbox", offset=4096)}
    g.device = None
    return g


@pytest.fixture(autouse=True)
def _no_upload_thread(monkeypatch):
    """No GPU here: routes are made in place."""
    monkeypatch.setattr(transport, "_upload", lambda make, device: make())


def test_routes_list_peers_by_rank_and_offset_into_the_buffer():
    g = _group(rank=1, world=3)
    inbox = g._buffers["inbox"]
    # Copies in `peers` order: rank 2, then rank 0.
    g.route("k", lambda: [[(0, inbox, 16, 8)], [(8, inbox, 32, 8), (16, inbox, 48, 8)]], 5)
    ((per_peer, channel),) = g.op.routes
    assert channel == 5
    assert per_peer[1] == []
    assert per_peer[2] == [(0, 4096 + 16, 8)]
    assert per_peer[0] == [(8, 4096 + 32, 8), (16, 4096 + 48, 8)]


def test_a_route_without_a_signal_signals_the_channel_no_one_waits_on():
    g = _group(rank=0, world=2)
    inbox = g._buffers["inbox"]
    g.route("k", lambda: [[(0, inbox, 0, 8)]], None)
    assert g.op.routes[0][1] == g.channels
    with pytest.raises(ValueError, match="channel"):
        g.route("bad", lambda: [[(0, inbox, 0, 8)]], g.channels)


def test_routes_are_cached_on_their_op(monkeypatch):
    g = _group(rank=0, world=2)
    inbox = g._buffers["inbox"]
    first = g.route("k", lambda: [[(0, inbox, 0, 8)]], 0)
    assert g.route("k", lambda: [[(0, inbox, 0, 8)]], 0) is first
    # A route on another op (the group re-created it) is made anew, but not in a capture.
    g.op = _Op()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="captured"):
        g.route("k", lambda: [[(0, inbox, 0, 8)]], 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert g.route("k", lambda: [[(0, inbox, 0, 8)]], 0).op is g.op


def test_debug_skip_send_counts_the_next_call_as_one(monkeypatch):
    monkeypatch.setattr(transport, "_skip", None)
    transport.debug_skip_send(2, 1)
    first, second, third = (transport.Call(None) for _ in range(3))
    assert (first._skip, second._skip, third._skip) == (None, 1, None)


@pytest.mark.parametrize("mode", ["abort", "raise"])
def test_on_timeout_modes(mode):
    previous = transport.set_on_timeout(mode)
    try:
        assert transport.on_timeout() == mode
    finally:
        transport.set_on_timeout(previous)
    with pytest.raises(ValueError):
        transport.set_on_timeout("hold")


def test_the_buffer_tensors_view_the_ops_buffer():
    op = SimpleNamespace(buffer=torch.arange(64, dtype=torch.uint8))
    buf = transport.SharedBuffer(op, "inbox", 16, 8)
    assert buf.local.tolist() == list(range(16, 24)) and buf.name == "inbox"


def test_without_mori_the_group_says_what_to_install(monkeypatch):
    import sys

    monkeypatch.setattr(transport, "_arch", lambda: "gfx950")
    monkeypatch.setitem(sys.modules, "mori.cco", None)
    with pytest.raises(RuntimeError, match="mori.ops.sdma_all2allv"):
        transport.PeerGroup(SimpleNamespace(rank=lambda: 0, size=lambda: 2))


def test_the_transport_never_issues_from_the_host():
    assert transport.PeerGroup.host_issued is False
    with pytest.raises(RuntimeError, match="by a kernel"):
        transport.group_for(object(), kernel_issue=False)


def test_ulysses_picks_the_transport_module_by_name():
    from xfuser.core.distributed.sdma import transport as rocr_transport
    from xfuser.core.distributed.sdma import ulysses

    assert ulysses.transport_module() is rocr_transport
    assert ulysses.transport_module("rocr") is rocr_transport
    assert ulysses.transport_module("mori") is transport
    with pytest.raises(ValueError, match="rocr"):
        ulysses.transport_module("nccl")
