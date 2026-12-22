"""Call constraints keep symbolic key lengths symbolic when torch.compile traces them.

A model passes its varlen packing's ``max_seqlen_k`` into compiled blocks, where the length is a
symbolic int that changes with the prompt. A constraint that formats it into its reason makes it
concrete: the graph is guarded on that exact value and every new length compiles again.
"""

import torch
from torch._dynamo.testing import CompileCounter

from xfuser.core.attention.constraints import MIN_KEY_LENGTH, SAME_QKV
from xfuser.core.attention.spec import AttnCall, VarlenPacking

KEY_LEN = 256
# A short, a long and a short length: static graphs, then dynamic ones on each side of the threshold.
WARMUP_LENGTHS = (7, 180, 20)
# New lengths on both sides of the threshold, the threshold itself included.
NEW_LENGTHS = (230, 41, 99, 3, 150, 64, 65)


def _packing(valid):
    return VarlenPacking(
        indices_k=torch.arange(valid),
        cu_seqlens_k=torch.tensor([0, valid], dtype=torch.int32),
        max_seqlen_k=valid,
    )


def test_min_key_length_compiles_nothing_for_new_lengths():
    constraint = MIN_KEY_LENGTH(65)
    query = key = value = torch.zeros(1, 1, KEY_LEN, 8)

    def checked(x, packing):
        # Branch on the decision, as dispatch does when it picks the backend or its fallback.
        refused = constraint.unmet(query, key, value, AttnCall(varlen=packing)) is not None
        return x * 2 if refused else x * 3

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(checked, backend=counter)
    x = torch.ones(4)
    for valid in WARMUP_LENGTHS:
        expected = x * (2 if valid < 65 else 3)
        torch.testing.assert_close(compiled(x, _packing(valid)), expected)
    warmed = counter.frame_count

    for valid in NEW_LENGTHS:
        expected = x * (2 if valid < 65 else 3)
        torch.testing.assert_close(compiled(x, _packing(valid)), expected)

    assert counter.frame_count == warmed, (
        f"{counter.frame_count - warmed} more graphs for {len(NEW_LENGTHS)} new key lengths; "
        "the constraint pins the length in the graph"
    )


def test_eager_reasons_still_show_the_length():
    query = key = value = torch.zeros(1, 1, KEY_LEN, 8)

    reason = MIN_KEY_LENGTH(65).unmet(query, key, value, AttnCall(varlen=_packing(20)))

    assert reason == "needs at least 65 keys, got 20"


def test_same_qkv_compiles_nothing_for_new_key_lengths():
    """A refused call formats its shapes; a dynamic key length must stay symbolic in that message.

    A guard: on current torch an f-string of a shape tuple happens not to pin a symbolic length,
    but ``str()`` of it or a single formatted dimension does.
    """
    query = torch.zeros(1, 1, 32, 8)

    def checked(x, key):
        refused = SAME_QKV.unmet(query, key, key, AttnCall()) is not None
        return x * 2 if refused else x * 3

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(checked, backend=counter)
    x = torch.ones(4)

    def run(key_len):
        key = torch.zeros(1, 1, key_len, 8)
        # As a block whose key length varies, e.g. with the resolution: the length is dynamic.
        torch._dynamo.mark_dynamic(key, 2)
        torch.testing.assert_close(compiled(x, key), x * 2)

    run(40)
    warmed = counter.frame_count
    for key_len in (48, 56, 64, 72, 80):
        run(key_len)

    assert counter.frame_count == warmed, (
        f"{counter.frame_count - warmed} more graphs for 5 new key lengths; the reason pins the shape in the graph"
    )


def test_same_qkv_eager_reason_still_shows_the_shapes():
    query, key = torch.zeros(1, 1, 32, 8), torch.zeros(1, 1, 40, 8)

    reason = SAME_QKV.unmet(query, key, key, AttnCall())

    assert reason == "supports equal query, key, and value shapes only, got (1, 1, 32, 8), (1, 1, 40, 8), (1, 1, 40, 8)"
