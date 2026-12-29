"""The layout of FLUX.3's MXFP6 operands on the wire: no GPU, no kernel."""

import pytest
import torch

from xfuser.model_executor.layers.flux3_mxfp6_wire import layout as wire

SHAPES = [(4116, 3, 4), (4096, 3, 4), (2048, 2, 8), (1044, 1, 4), (128, 1, 2), (255, 2, 3)]


def _own(at, rank):
    """[(first byte, bytes)] of what `rank` writes straight into its own inbox: its part of every piece."""
    r, h, spans = at.records, at.heads, []
    whole = {
        "q": at.rows * h * wire.Q_ROW,
        "qs": at.rows * h * wire.SCALE_ROW,
        "ks": r * wire.TILE * h * wire.SCALE_ROW,
    }
    whole["tail"] = h * 2 * at.tail * wire.D * 2
    for piece, nbytes in whole.items():
        spans.append((at.inbox[piece] + rank * at.steps[piece][0], nbytes))
    for piece, nbytes in (("k", r * wire.K_REC), ("v", r * wire.V_REC), ("vs", r * wire.V_SREC)):
        early = int(piece == "k" and rank > 0)
        late = int(piece == "k" and rank < at.world - 1)
        for head in range(h):
            first = at.inbox[piece] + rank * at.steps[piece][0] + head * at.steps[piece][1]
            spans.append((first - early, nbytes + early - late))
    return [span for span in spans if span[1]]


@pytest.mark.parametrize(("rows", "heads", "world"), SHAPES)
def test_every_rank_fills_its_own_bytes_of_an_inbox(rows, heads, world):
    """No byte comes from two ranks, and together they fill every whole record and every tail row."""
    at = wire.Layout(rows, heads, world)
    for receiver in (0, world - 1):
        filled = torch.zeros(at.inbox_bytes, dtype=torch.uint8)
        for sender in range(world):
            if sender == receiver:
                spans = _own(at, sender)
            else:
                copies = at.copies(sender, receiver)
                assert all(
                    receiver * at.stage_bytes <= s and s + n <= (receiver + 1) * at.stage_bytes for s, _, n in copies
                )
                spans = [(dst, n) for _, dst, n in copies]
            for first, nbytes in spans:
                filled[first : first + nbytes] += 1
        assert filled.max() == 1
        tokens, records = world * at.records * wire.TILE, world * at.records

        def full(piece, nbytes, offset=0):
            first = at.inbox[piece] + offset
            assert bool(filled[first : first + nbytes].all()), piece

        full("q", at.sequence * heads * wire.Q_ROW)
        full("qs", at.sequence * heads * wire.SCALE_ROW)
        full("ks", tokens * heads * wire.SCALE_ROW)
        full("tail", world * heads * 2 * at.tail * wire.D * 2)
        for head in range(heads):
            full("k", records * wire.K_REC, head * at.all_records * wire.K_REC)
            full("v", records * wire.V_REC, head * at.all_records * wire.V_REC)
            full("vs", records * wire.V_SREC, head * at.all_records * wire.V_SREC)


def test_the_regions_of_equal_head_groups_follow_one_another():
    """`convert_tail` takes them in one launch: a region's size is a multiple of the exchange's alignment."""
    assert all(wire.Layout(*shape).inbox_bytes % 256 == 0 for shape in SHAPES)


def test_a_rank_without_a_whole_record_has_no_layout():
    with pytest.raises(ValueError):
        wire.Layout(127, 1, 4)
