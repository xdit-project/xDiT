"""The routes and waits a Ulysses exchange asks of its transport, on a recording fake."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.distributed.sdma import ulysses


class _Buffer:
    def __init__(self, name, nbytes):
        self.name, self.nbytes = name, nbytes
        self.local = torch.zeros(nbytes, dtype=torch.uint8)


class _Call:
    """Logs each send and wait, with "last" behind those the exchange marks as the call's last."""

    def __init__(self, log):
        self.log = log

    def send(self, route, src, stream, last=False):
        self.log.append(("send", route) + (("last",) if last else ()))

    def wait(self, channel, stream, last=False):
        self.log.append(("wait", channel) + (("last",) if last else ()))

    def end(self, stream):
        self.log.append(("end",))
        return False


class _Transport:
    """Two ranks; records every send as (copies with buffer names, signal) and every wait."""

    channels = 64
    host_issued = True

    def __init__(self, rank):
        self.rank, self.world, self.peers = rank, 2, [1 - rank]
        self.buffers = {}
        self.log = []

    def buffer(self, name, nbytes):
        if name not in self.buffers or self.buffers[name].nbytes < nbytes:
            self.buffers[name] = _Buffer(name, nbytes)
        return self.buffers[name]

    def has_buffer(self, name, nbytes):
        return name in self.buffers and self.buffers[name].nbytes >= nbytes

    def route(self, key, build, signal):
        return [[(src, dst.name, offset, n) for src, dst, offset, n in peer] for peer in build()], signal

    def begin(self):
        return _Call(self.log)


@pytest.fixture
def fake(monkeypatch):
    def install(rank):
        transport = _Transport(rank)
        group = object()
        monkeypatch.setattr(
            ulysses,
            "dist",
            SimpleNamespace(get_world_size=lambda g: 2, get_process_group_ranks=lambda g: [0, 1]),
        )
        monkeypatch.setattr(
            ulysses,
            "transport",
            SimpleNamespace(group_for=lambda g, kernel_issue=None: transport, PeerGroup=_Transport),
        )
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(ulysses, "_states", {})
        return transport, group

    return install


def _run(group, exchange, sends):
    ulysses.begin(group, exchange)
    for gi, tensors in sends:
        elems = sum(exchange.piece_elems(gi, t) for t in tensors or range(exchange.tensors)) * exchange.world
        ulysses.send(group, gi, torch.zeros(elems, dtype=exchange.dtype), tensors)
    ulysses.finish(group, lambda q, *rest: q)


def test_joint_text_split_send(fake):
    # Rank 1 of 2, bf16, head dim 2. Q: 3 rows, 2 heads; K/V: 2 rows, 1 head, behind one joint
    # row in front of their inbox. One head group, sent as Q/K and then V.
    transport, group = fake(1)
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [3, 2, 2], [2, 1, 1], [(0, 0), (1, 0), (1, 0)], 1)
    _run(group, exchange, [(0, (0, 1)), (0, (2,))])
    # Inbox: Q 6 rows x 2 heads x 2 at 0, K 5 x 1 x 2 at element 24, V at element 34 (bytes x2).
    # Rank 1's rows sit after rank 0's: Q row 3, K/V row 1 + 2 (behind the joint row).
    assert transport.log == [
        ("send", ([[(0, "ulysses_inbox", 24, 24), (24, "ulysses_inbox", 60, 8)]], None)),
        ("send", ([[(0, "ulysses_inbox", 80, 8)]], 0)),
        ("wait", 0),
        # Rank 0's 3 output rows, 2 heads, go to the second block of its out inbox.
        ("send", ([[(0, "ulysses_outbox", 24, 24)]], ulysses.MAX_HEAD_GROUPS), "last"),
        ("wait", ulysses.MAX_HEAD_GROUPS, "last"),
        ("end",),
    ]


def test_grouped_query_head_groups(fake):
    # Rank 0 of 2, bf16, head dim 2, 2 rows each. Q: 4 heads, K/V: 2 heads, in 2 head groups of
    # 2 Q heads and 1 K/V head.
    transport, group = fake(0)
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [2, 2, 2], [4, 2, 2], [(0, 0)] * 3, 2)
    _run(group, exchange, [(0, None), (1, None)])
    sends = [entry[1] for entry in transport.log if entry[0] == "send"]
    # Group 1: peer 1's Q, K, V pieces (8, 4, 4 elements) follow peer 0's 16 in the packed
    # tensor; in the inbox, group 1's Q, K, V start at elements 32, 48, 56 and rank 0's rows
    # come first.
    assert sends[1] == (
        [[(32, "ulysses_inbox", 64, 16), (48, "ulysses_inbox", 96, 8), (56, "ulysses_inbox", 112, 8)]],
        1,
    )
    # Group 1's output: peer 1's 2 rows after rank 0's 2, into group 1's out inbox (element 16).
    assert sends[3] == ([[(16, "ulysses_outbox", 32, 16)]], ulysses.MAX_HEAD_GROUPS + 1)
    waits = [entry[1] for entry in transport.log if entry[0] == "wait"]
    assert waits == [0, 1, ulysses.MAX_HEAD_GROUPS, ulysses.MAX_HEAD_GROUPS + 1]
    # Only the last group's output send and the wait for it are the call's last.
    for kind in ("send", "wait"):
        assert [entry[2:] for entry in transport.log if entry[0] == kind] == [()] * 3 + [("last",)]


def test_a_send_out_of_order_leaves_the_call_open(fake):
    transport, group = fake(0)
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [2, 2, 2], [2, 2, 2], [(0, 0)] * 3, 1)
    ulysses.begin(group, exchange)
    with pytest.raises(ValueError):
        ulysses.send(group, 0, torch.zeros(16, dtype=torch.bfloat16), (1,))
    assert transport.log == []
    ulysses.send(group, 0, torch.zeros(48, dtype=torch.bfloat16))
    ulysses.finish(group, lambda q, *rest: q)
    assert transport.log[-1] == ("end",)


def _two_range_format(rank, world, rows, heads, valid_kv_len):
    # Each sender: 8 payload bytes then 2 scale bytes per destination, landing at its rank's slot.
    ranges = (ulysses.PackedRange("payload", 0, rank * 8, 8), ulysses.PackedRange("scale", 8, rank * 2, 2))
    layout = ulysses.PackedLayout(
        payload_bytes=world * 8, scale_bytes=world * 2 + 4, scale_view_bytes=world * 2, stage_bytes=10, ranges=ranges
    )
    return [layout] * 3


def test_packed_exchange_routes_the_format_ranges(fake):
    transport, group = fake(1)
    ulysses.register_packed_format("test-two-ranges", _two_range_format)
    wire = ulysses.PackedWire("test-two-ranges", None)
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [2, 2, 2], [1, 1, 1], [(0, 0)] * 3, 1, wire)
    assert ulysses.Exchange.decode(exchange.encode(), torch.bfloat16) == exchange
    ulysses.begin(group, exchange)
    images = [torch.arange(20, dtype=torch.uint8) + 20 * t for t in range(3)]
    for t, image in enumerate(images):
        ulysses.send(group, 0, image, [t])
    # Each tensor's payload and scale buffers start on 256-byte boundaries: Q at 0 and 256, K at 512
    # and 768, V at 1024 and 1280. Rank 1 copies peer 0's part (the image's first 10 bytes) to its slot.
    assert [entry for entry in transport.log if entry[0] == "send"] == [
        ("send", ([[(0, "ulysses_inbox", 8, 8), (8, "ulysses_inbox", 258, 2)]], None)),
        ("send", ([[(0, "ulysses_inbox", 520, 8), (8, "ulysses_inbox", 770, 2)]], None)),
        ("send", ([[(0, "ulysses_inbox", 1032, 8), (8, "ulysses_inbox", 1282, 2)]], 0)),
    ]
    # Its own part (the image's last 10 bytes) is copied locally into its own slot.
    inbox = transport.buffers["ulysses_inbox"].local
    for t, image in enumerate(images):
        assert torch.equal(inbox[512 * t + 8 : 512 * t + 16], image[10:18])
        assert torch.equal(inbox[512 * t + 258 : 512 * t + 260], image[18:20])


def test_a_packed_exchange_carries_three_tensors_of_one_shape():
    ulysses.register_packed_format("test-two-ranges", _two_range_format)
    wire = ulysses.PackedWire("test-two-ranges", None)
    with pytest.raises(ValueError):
        ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [3, 2, 2], [1, 1, 1], [(0, 0)] * 3, 1, wire)


class _WholeGroups(ulysses.GroupFormat):
    """A head group in one image: a peer's part is 16 bytes a head and two ranges of it; logs what it is asked for."""

    def __init__(self, log, completes):
        self.log, self.all_first = log, completes

    def inbox_bytes(self, rows, heads, world):
        return 100 * heads

    def copies(self, rows, heads, world, sender, receiver):
        return [(1000 * receiver, 40 * sender, 16 * heads), (1000 * receiver + 500, 40 * sender + 20, rows)]

    def completes(self, rows):
        return self.all_first

    def complete(self, rows, heads, world, regions):
        self.log.append(("complete", rows, tuple(heads), tuple(len(region) for region in regions)))

    def attend(self, rows, region, heads, world):
        self.log.append(("attend", len(region), heads))
        return torch.zeros(1, heads, world * rows, 2, dtype=torch.bfloat16)


def test_a_group_format_has_no_own_region_in_a_capture_that_no_call_came_before(fake, monkeypatch):
    """The buffers are allocated and mapped outside a capture, by a first call."""
    transport, group = fake(0)
    ulysses.register_packed_format("test-first-call", _WholeGroups(transport.log, False))
    wire = ulysses.PackedWire("test-first-call")
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [2, 2, 2], [1, 1, 1], [(0, 0)] * 3, 1, wire)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(ulysses, "_capturable", lambda group, exchange: "ulysses_inbox" in transport.buffers)
    with pytest.raises(NotImplementedError):
        ulysses.own_region(group, exchange, 0)
    transport.buffer("ulysses_inbox", 4096), transport.buffer("ulysses_outbox", 4096)
    assert len(ulysses.own_region(group, exchange, 0)) == 100


@pytest.mark.parametrize("completes", [False, True])
def test_a_group_format_sends_each_group_in_one_image(fake, monkeypatch, completes):
    """One send a group, at the format's ranges; its own part is the producer's. A format that completes the operands
    gets every group's region behind all input waits, and one that does not attends as soon as a group is in."""
    transport, group = fake(0)
    monkeypatch.setattr(ulysses, "_FORMATS", {"whole": _WholeGroups(transport.log, completes)})
    # Rank 0 of 2, 3 heads per rank in groups of 2 and 1, 4 rows each.
    exchange = ulysses.Exchange.make(
        2, 1, 2, torch.bfloat16, [4] * 3, [3] * 3, [(0, 0)] * 3, 2, ulysses.PackedWire("whole")
    )
    assert exchange == ulysses.Exchange.decode(exchange.encode(), torch.bfloat16)
    ulysses.begin(group, exchange)
    with pytest.raises(ValueError):
        ulysses.send(group, 0, torch.zeros(1), tensors=(0,))
    for g in range(2):
        ulysses.send(group, g, torch.zeros(1))
    out = ulysses.finish(group, attend=None)

    sends = [
        ("send", ([[(1000, "ulysses_inbox", base, 16 * h), (1500, "ulysses_inbox", base + 20, 4)]], g))
        for g, (base, h) in enumerate(((0, 2), (256, 1)))
    ]
    attends = [("attend", 200, 2), ("attend", 100, 1)]
    inputs = [entry for entry in transport.log if entry[0] != "wait" or entry[1] < 2]
    inputs = [entry for entry in inputs if entry[0] != "send" or entry[1][1] in (0, 1)]
    waits = [("wait", 0), ("wait", 1)]
    if completes:
        expected = [*waits, ("complete", 4, (2, 1), (200, 100)), *attends]
    else:
        expected = [waits[0], attends[0], waits[1], attends[1]]
    assert inputs == [*sends, *expected, ("end",)]
    assert out.shape == (1, 4, 6, 2)


def test_a_step_runs_after_the_last_output_send_and_before_the_waits_for_the_outputs(fake):
    transport, group = fake(0)
    exchange = ulysses.Exchange.make(2, 1, 2, torch.bfloat16, [2, 2, 2], [2, 2, 2], [(0, 0)] * 3, 2)
    ulysses.begin(group, exchange)
    for gi in range(2):
        ulysses.send(group, gi, torch.zeros(24, dtype=torch.bfloat16))
    ulysses.finish(group, lambda q, *rest: q, before_output_waits=lambda: transport.log.append(("step",)))
    step = transport.log.index(("step",))
    assert transport.log[step - 1][0] == "send" and transport.log[step - 1][2:] == ("last",)
    assert transport.log[step + 1 :] == [
        ("wait", ulysses.MAX_HEAD_GROUPS),
        ("wait", ulysses.MAX_HEAD_GROUPS + 1, "last"),
        ("end",),
    ]


class _Group:
    group_name = "fake"


def test_work_beside_the_attention_runs_before_the_waits_for_the_outputs(fake, monkeypatch):
    """`staged`'s `beside`: finish runs its module once it has sent the last output, before it
    waits for the peers' outputs, so that the module's kernels fill those waits."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.layers import usp_sdma

    transport, _ = fake(0)
    group = _Group()
    monkeypatch.setattr(usp_sdma, "_group", lambda name: group)
    # Rank 0 of 2, bf16, head dim 2, 2 rows each; 2 heads per rank in 2 head groups.
    spec = ulysses.encode(2, 1, 2, [2, 2, 2], [2, 2, 2], [(0, 0)] * 3, 2)
    stages = [(g, (), lambda token: torch.randn(24).bfloat16()) for g in range(2)]
    module = torch.nn.Linear(4, 3, dtype=torch.bfloat16)
    usp_sdma.order(module)
    module.register_forward_hook(lambda *args: transport.log.append(("project",)))
    x = torch.randn(1, 2, 4, dtype=torch.bfloat16)

    out, projected = usp_sdma.staged(
        stages,
        spec,
        group=group,
        beside=lambda token: (module, x),
        backend=AttentionBackendType.SDPA,
        attention_kwargs=None,
    )

    # Inputs sent by groups 0 and 1, then each group waits for its inputs, attends and sends its
    # output; then the waits for every group's output.
    assert [entry[0] for entry in transport.log] == [
        "send",
        "send",
        "wait",
        "send",
        "wait",
        "send",
        "project",
        "wait",
        "wait",
        "end",
    ]
    assert transport.log[5][2:] == ("last",)
    assert out.shape == (1, 4, 2, 2)
    torch.testing.assert_close(projected, module(x), rtol=0, atol=0)
