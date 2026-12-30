"""The layout of FLUX.3's MXFP6 operands on the wire: no GPU, no kernel."""

import pytest
import torch

from xfuser.model_executor.layers.flux3_mxfp6_wire import layout as wire

SHAPES = [(4116, 3, 4), (4096, 3, 4), (2048, 2, 8), (1044, 1, 4), (128, 1, 2), (255, 2, 3)]


def _written(at, rank, peer):
    """[(byte in the image or inbox, a value that says whose and which it is)] of the part that the packing kernel
    writes for `peer`: from `steps`, as the kernel addresses it."""
    own, sizes = rank == peer, {"q": at.rows * at.heads * wire.Q_ROW, "qs": at.rows * at.heads * wire.SCALE_ROW}
    sizes["tail"] = at.heads * 2 * at.tail * wire.D * 2
    sizes.update(k=at.records * wire.K_REC, v=at.records * wire.V_REC, vs=at.records * wire.V_SREC)
    for number, piece in enumerate(wire.PIECES):
        by_rank, by_head, here = at.steps[piece]
        # The first exponent of a K record goes into the byte before it, its last byte being the next record's. The
        # first rank's first record has none before it.
        early = int(piece == "k")
        unread = int(piece == "k" and rank == 0)
        for head in range(at.heads if piece in ("k", "v", "vs") else 1):
            first = at.inbox[piece] + rank * by_rank + head * by_head if own else at.stage[piece] + head * here
            values = torch.arange(sizes[piece]) + 1 + (((rank * 8 + number) * 8 + head) << 32)
            yield first - early + unread, values[unread:]


@pytest.mark.parametrize(("rows", "heads", "world"), SHAPES)
def test_a_peers_part_lands_where_the_receiver_would_write_it(rows, heads, world):
    """Every byte of the first and the last rank's inbox has one writer, and holds what that rank wrote for it."""
    at = wire.Layout(rows, heads, world)
    for receiver in (0, world - 1):
        filled, inbox = torch.zeros(at.inbox_bytes, dtype=torch.int8), torch.zeros(at.inbox_bytes, dtype=torch.int64)
        for sender in range(world):
            if sender == receiver:
                spans = list(_written(at, sender, receiver))
            else:
                image = torch.zeros(world * at.stage_bytes, dtype=torch.int64)
                for first, values in _written(at, sender, receiver):
                    first += receiver * at.stage_bytes
                    image[first : first + len(values)] = values
                spans = [(dst, image[src : src + n]) for src, dst, n in at.copies(sender, receiver)]
            for first, values in spans:
                inbox[first : first + len(values)] = values
                filled[first : first + len(values)] += 1
        for sender in range(world):
            for (first, values), piece in _placed(at, sender):
                held = inbox[first : first + len(values)]
                assert torch.equal(held, values), (piece, sender)
        assert filled.max() == 1


def _placed(at, sender):
    """`sender`'s parts at their places in an inbox."""
    pieces = [p for p in wire.PIECES for _ in range(at.heads if p in ("k", "v", "vs") else 1)]
    return zip(_written(at, sender, sender), pieces)


@pytest.mark.parametrize(("rows", "heads", "world"), SHAPES)
def test_the_pieces_of_an_inbox_have_room_for_every_rank_and_for_what_the_attention_reads(rows, heads, world):
    """K and V hold a record for every 128 tokens of the sequence, those of the ranks' last rows included."""
    at = wire.Layout(rows, heads, world)
    records = heads * -(-world * rows // wire.TILE)
    tail = world * heads * 2 * (rows % wire.TILE) * wire.D * 2
    needs = [
        ("q", world * rows * heads * wire.Q_ROW),
        ("qs", -(-world * rows // 256) * 256 * heads * wire.SCALE_ROW),
        ("k", records * wire.K_REC + 256),
        ("v", records * wire.V_REC),
        ("vs", records * wire.V_SREC),
        ("tail", tail),
    ]
    ends = [at.inbox[piece] - (piece == "k") for piece, _ in needs[1:]] + [at.inbox_bytes]
    for (piece, nbytes), end in zip(needs, ends):
        assert at.inbox[piece] + nbytes <= end, piece


def test_the_regions_of_equal_head_groups_follow_one_another():
    """`convert_tail` takes them in one launch: a region's size is a multiple of the exchange's alignment."""
    assert all(wire.Layout(*shape).inbox_bytes % 256 == 0 for shape in SHAPES)


def test_a_rank_without_a_whole_record_has_no_layout():
    with pytest.raises(ValueError):
        wire.Layout(127, 1, 4)
