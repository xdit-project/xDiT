"""Which FLUX.3 attention calls send MXFP6 operands: no GPU, no kernel."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed.sdma import ulysses
from xfuser.model_executor.layers import flux3_mxfp6_wire as wire

F6F6 = AttentionBackendType.AITER_F6F6


@pytest.fixture
def run(monkeypatch):
    """A run whose calls may send operands; a test changes one thing in it."""
    runtime = SimpleNamespace(attention_backend=F6F6, fp8_comms=None)
    state = SimpleNamespace(runtime=runtime, kernels=object(), issued=True, others=[None])
    monkeypatch.setattr(wire, "_available", None)
    monkeypatch.setattr(wire, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(wire, "load_module", lambda name: state.kernels)
    monkeypatch.setattr(wire, "import_failure_reason", lambda name: "not installed")
    monkeypatch.setattr(wire.usp_sdma, "kernel_issued", lambda: state.issued)
    monkeypatch.setattr(wire.usp_sdma, "on_every_rank", lambda reason: [reason, *state.others])
    return state


CHANGES = {
    "none": (lambda run: None, True),
    "the attention's other name": (
        lambda run: setattr(run.runtime, "attention_backend", AttentionBackendType.AITER_MXFP6),
        True,
    ),
    "no kernels": (lambda run: setattr(run, "kernels", None), False),
    "no kernels on another rank": (lambda run: setattr(run, "others", ["not installed"]), False),
    "sends from the host": (lambda run: setattr(run, "issued", False), False),
    "FP8 communication": (lambda run: setattr(run.runtime, "fp8_comms", object()), False),
    "another attention": (lambda run: setattr(run.runtime, "attention_backend", AttentionBackendType.AITER), False),
}


@pytest.mark.parametrize("change", CHANGES)
def test_calls_send_operands_where_every_rank_can_and_the_attention_reads_them(run, change):
    apply, serves = CHANGES[change]
    apply(run)
    wire.resolve()
    assert wire.serves(None) is serves
    assert not wire.serves(AttentionBackendType.AITER), "a stage on another attention"


def test_no_call_sends_operands_before_the_ranks_have_agreed(run):
    assert not wire.serves(None)


def _attention(dtype=torch.float32, eps=(1e-6, 1e-6)):
    norms = [torch.nn.RMSNorm(wire.D, eps=e, dtype=dtype) for e in eps]
    return SimpleNamespace(norm_q=norms[0], norm_k=norms[1])


CALLS = {
    "a whole sequence": ({}, True),
    "tokens a sparse attention would compute exactly": ({"attention_kwargs": {"exact_kv_tokens": torch.ones(3)}}, True),
    "a padded sequence": ({"attention_kwargs": {"valid_kv_len": 1000}}, False),
    "other heads": ({"rope": torch.zeros(256, 32, 2)}, False),
    "a batch": ({"batch": 2}, False),
    "too few rows": ({"rows": 127}, False),
    "norms in bf16": ({"attn": _attention(torch.bfloat16)}, False),
    "norms that differ": ({"attn": _attention(eps=(1e-6, 1e-5))}, False),
}


@pytest.mark.parametrize("call", CALLS)
@torch.no_grad()
def test_a_call_that_the_operands_cannot_hold_sends_its_values(call):
    changed, taken = CALLS[call]
    arguments = {"attn": _attention(), "rope": torch.zeros(256, wire.D // 2, 2), "batch": 1, "rows": 256}
    call = {**arguments, "attention_kwargs": None, **changed}
    assert (wire.operands(**call) is not None) is taken
    with torch.enable_grad():
        assert wire.operands(**call) is None, "the kernel has no gradient"


def test_head_groups_of_a_size_complete_in_one_launch(monkeypatch):
    launches = []
    kernels = SimpleNamespace(convert_tail=lambda region, **kwargs: launches.append((region.tolist(), kwargs)))
    monkeypatch.setattr(wire, "require_aiter", lambda name: kernels)
    wire._Operands().complete(4116, (3, 3, 2), 4, torch.arange(3).split(1))
    shape = {"rows": 4116, "world": 4}
    assert launches == [([0], {**shape, "heads": 3, "groups": 2}), ([2], {**shape, "heads": 2, "groups": 1})]


@torch.no_grad()
def test_one_compiled_graph_serves_every_row_count(monkeypatch):
    """The image's size follows a symbolic row count, so torch.compile need not trace each length again."""
    heads, world, graphs = 3, 2, []
    rope, norm = torch.zeros(1, wire.D // 2, 2), torch.ones(wire.D)
    monkeypatch.setattr(wire.usp_sdma, "_group", lambda name: SimpleNamespace(rank=lambda: 0))
    monkeypatch.setattr(wire.ulysses, "own_region", lambda *args: None)
    monkeypatch.setattr(wire, "require_aiter", lambda name: SimpleNamespace(pack=lambda *args, **kwargs: None))

    def backend(graph, inputs):
        graphs.append(graph)
        return graph

    @torch.compile(backend=backend)
    def pack(qkv):
        rows = [qkv.shape[0]] * 3
        packed = ulysses.PackedWire(wire.WIRE)
        spec = ulysses.encode(world, 1, wire.D, rows, [heads] * 3, [(0, 0)] * 3, 1, packed)
        return torch.ops.xfuser.flux3_qkv_mxfp6_pack(qkv, norm, norm, rope, 1e-6, spec, 0, "group")

    for rows in (192, 256, 1044, 4096, 4116):
        image = pack(torch.zeros(rows, 3 * world * heads * wire.D, dtype=torch.bfloat16))
        assert image.numel() * 2 == world * wire.Layout(rows, heads, world).stage_bytes
    assert len(graphs) <= 2, "the first length, and one graph for the others"
