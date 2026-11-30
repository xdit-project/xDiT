"""The token-major send buffers of the Ulysses all-to-all (``ulysses_layout``).

Simulated ranks, no process group: sending Q/K/V in the layout, attending on each rank over what it
received and sending the outputs back must give the attention of the whole sequence.
"""

import pytest
import torch

from xfuser.model_executor.layers.ulysses_layout import from_send_layout, to_send_layout


def _exchange(sends):
    """all_to_all_single over simulated ranks: rank ``p`` receives chunk ``p`` of every rank, in rank order."""
    world = len(sends)
    return [torch.cat([sends[rank][p : p + 1] for rank in range(world)]) for p in range(world)]


def _attend(q, k, v):
    """Attention over ``[B, H, S, D]``, written out so the reference does not depend on a backend."""
    weights = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)
    return weights @ v


@pytest.mark.parametrize(
    "world, batch, local_len, heads, head_dim",
    [
        pytest.param(8, 2, 5, 30, 4, id="release-shape-30-heads-padded-to-32"),
        pytest.param(4, 2, 3, 30, 4, id="ulysses-4-padded"),
        pytest.param(8, 1, 4, 32, 8, id="batch-1-no-padding"),
        pytest.param(2, 3, 7, 5, 4, id="batch-3-odd-heads"),
    ],
)
def test_send_layout_gives_the_attention_of_the_whole_sequence(world, batch, local_len, heads, head_dim):
    torch.manual_seed(0)
    local_heads = -(-heads // world)
    q, k, v = (torch.randn(batch, world * local_len, heads, head_dim, dtype=torch.float64) for _ in range(3))
    expected = _attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    expected = expected.transpose(1, 2).flatten(2)

    received = []
    for x in (q, k, v):
        sends = [to_send_layout(x[:, r * local_len : (r + 1) * local_len], world) for r in range(world)]
        assert all(s.is_contiguous() and s.shape == (world, local_len, batch * local_heads, head_dim) for s in sends)
        received.append(_exchange(sends))

    outputs = []
    for rank in range(world):
        # What USP_bshd does on a rank: read the exchange as one BSHD tensor, attend, send token chunks back.
        q_r, k_r, v_r = (
            received[i][rank].view(1, world * local_len, batch * local_heads, head_dim).transpose(1, 2)
            for i in range(3)
        )
        out = _attend(q_r, k_r, v_r)
        outputs.append(out.transpose(1, 2).contiguous().view(world, local_len, batch * local_heads, head_dim))

    for rank, back in enumerate(_exchange(outputs)):
        got = from_send_layout(back, batch, heads)
        torch.testing.assert_close(got, expected[:, rank * local_len : (rank + 1) * local_len], rtol=0, atol=1e-12)


def test_send_layout_pads_with_zero_heads_on_the_last_rank():
    x = torch.randn(2, 3, 6, 4)
    send = to_send_layout(x, 4).view(4, 3, 2, 2, 4)  # [P, S/P, B, H'/P, D]
    assert torch.count_nonzero(send[3]) == 0  # heads 6 and 7 do not exist
    torch.testing.assert_close(send[1, :, 1], x[1, :, 2:4])


def test_batch_one_without_padding_is_a_regrouping_of_the_heads():
    x = torch.randn(1, 5, 8, 4)

    send = to_send_layout(x, 4)

    torch.testing.assert_close(send, x.view(5, 4, 2, 4).transpose(0, 1))
    torch.testing.assert_close(from_send_layout(send), x.flatten(2))


def test_from_send_layout_takes_a_view_that_is_not_contiguous():
    x = torch.randn(3, 5, 6, 4)
    send = to_send_layout(x, 2)
    strided = send.transpose(1, 2).contiguous().transpose(1, 2)
    assert not strided.is_contiguous()

    torch.testing.assert_close(from_send_layout(strided, batch=3), x.flatten(2))
