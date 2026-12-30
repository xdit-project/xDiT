"""Which USP calls the FlyDSL Ulysses all-to-all takes, and how --ulysses_a2a flydsl is validated."""

import sys
from types import SimpleNamespace

import pytest
import torch

from xfuser.core.distributed import flydsl_ulysses
from xfuser.model_executor.layers import usp_sdma


class _AiterOp:
    """The API of AITER's AttentionA2AIntraNodeOp that the transport uses."""

    def __init__(self, *, rank, world_size, shape, group, quant=None, return_packed=False, inbox_memory="uncached"):
        pass

    def submit_role(self, role, input, stream=None):
        pass

    def close(self):
        pass


class _AiterOpBefore7469:
    """AITER's op before ROCm/aiter#7469: no inbox_memory argument and no close()."""

    def __init__(self, *, rank, world_size, shape, group, quant=None, return_packed=False):
        pass

    def submit_role(self, role, input, stream=None):
        pass


def _qkv(heads=8, seq=4, head_dim=128, dtype=torch.bfloat16):
    return [torch.zeros(1, heads, seq, head_dim, dtype=dtype) for _ in range(3)]


def _reason(*tensors, **overrides):
    q, k, v = tensors or _qkv()
    settings = dict(
        world_size=2,
        ring_world_size=1,
        joint_strategy=None,
        extra_inputs=[],
        head_balanced=False,
        kv_head_repeat=1,
    )
    settings.update(overrides)
    return flydsl_ulysses.unsupported_reason(q, k, v, **settings)


def test_a_plain_bf16_call_takes_the_flydsl_path():
    assert _reason() is None
    assert _reason(world_size=4) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"world_size": 8},
        {"ring_world_size": 2},
        {"joint_strategy": "front"},
        {"extra_inputs": [("gate", torch.zeros(1, 8, 4, 128))]},
        {"head_balanced": True},
        {"kv_head_repeat": 2},
    ],
)
def test_calls_with_unsupported_settings_stay_on_rccl(overrides):
    assert _reason(**overrides) is not None


@pytest.mark.parametrize(
    "tensors",
    [
        [torch.zeros(1, 8, 4, 128, dtype=torch.bfloat16)] + [torch.zeros(1, 4, 4, 128, dtype=torch.bfloat16)] * 2,
        _qkv(head_dim=64),
        [torch.zeros(2, 8, 4, 128, dtype=torch.bfloat16)] * 3,
        _qkv(heads=7),
        _qkv(dtype=torch.float16),
    ],
    ids=["gqa", "head-dim", "batch", "heads", "dtype"],
)
def test_calls_with_unsupported_tensors_stay_on_rccl(tensors):
    assert _reason(*tensors) is not None


@pytest.mark.parametrize(
    ("out", "supported"),
    [
        (torch.zeros(1, 4, 8, 128, dtype=torch.bfloat16), True),
        (torch.zeros(1, 4, 7, 128, dtype=torch.bfloat16), False),
        (torch.zeros(1, 4, 8, 128, dtype=torch.float32), False),
        (torch.zeros(1, 4, 8, 64, dtype=torch.bfloat16), False),
    ],
)
def test_output_exchange_eligibility(out, supported):
    assert (flydsl_ulysses.output_unsupported_reason(out, 2) is None) == supported


@pytest.mark.parametrize(
    ("mode", "flydsl", "sdma"), [("default", False, False), ("flydsl", True, False), ("sdma", False, True)]
)
def test_the_runtime_config_selects_one_transport(monkeypatch, mode, flydsl, sdma):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import runtime_state

    config = UlyssesA2AConfig(mode)
    monkeypatch.setattr(runtime_state, "_RUNTIME", SimpleNamespace(runtime_config=SimpleNamespace(ulysses_a2a=config)))
    assert (flydsl_ulysses.selected(), usp_sdma.selected()) == (flydsl, sdma)


def test_nothing_is_selected_without_a_runtime_state(monkeypatch):
    from xfuser.core.distributed import runtime_state

    monkeypatch.setattr(runtime_state, "_RUNTIME", None)
    assert not flydsl_ulysses.selected()


@pytest.mark.parametrize(
    ("mode", "transport", "expected"),
    [
        ("reduce-overhead", "flydsl", "default"),
        ("max-autotune", "flydsl", "max-autotune-no-cudagraphs"),
        ("default", "flydsl", "default"),
        ("reduce-overhead", "default", "reduce-overhead"),
        ("max-autotune", "default", "max-autotune"),
    ],
)
def test_the_transport_compiles_without_cuda_graphs(monkeypatch, mode, transport, expected):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import runtime_state

    config = UlyssesA2AConfig(transport)
    monkeypatch.setattr(runtime_state, "_RUNTIME", SimpleNamespace(runtime_config=SimpleNamespace(ulysses_a2a=config)))
    assert flydsl_ulysses.compile_mode(mode) == expected


def test_runner_option_selects_flydsl():
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    assert parser.parse_args(["--model", "MiniMax-H3", "--ulysses_a2a", "flydsl"]).ulysses_a2a == "flydsl"


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"ulysses_degree": 8}, "requires --ulysses_degree 2 or 4"),
        ({"ulysses_degree": 2, "use_fp8_comms": True}, "mutually exclusive"),
        (
            {"ulysses_degree": 4, "attention_backend": "aiter_mxfp8", "attention_a2a": "mxfp8-e4m3"},
            "mutually exclusive",
        ),
    ],
)
def test_flydsl_option_validation(options, match):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match=match):
        xFuserArgs(model="test", ulysses_a2a="flydsl", **options)


def test_flydsl_option_accepts_degrees_two_and_four():
    from xfuser.config.args import xFuserArgs

    for degree in (2, 4):
        assert xFuserArgs(model="test", ulysses_degree=degree, ulysses_a2a="flydsl").ulysses_a2a == "flydsl"


def test_each_fallback_reason_is_warned_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "_warned", set())
    monkeypatch.setattr(flydsl_ulysses.logger, "warning", warnings.append)
    for reason in ("ring attention", "ring attention", "joint tensors"):
        flydsl_ulysses.warn_fallback(reason)
    assert len(warnings) == 2 and "(ring attention)" in warnings[0]


def test_preflight_rejects_a_build_without_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="needs ROCm"):
        flydsl_ulysses.preflight(None)


def _gathered_preflight(monkeypatch, ranks, group_rank=0, link="pcie", sent=None):
    """Run preflight as rank 0 of a world whose ranks report ``(error, host, ulysses_ranks, shape_limit)``.
    Appends what this rank reports to *sent*."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    module = SimpleNamespace(AttentionA2AIntraNodeOp=_AiterOp)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.attention_a2a_intranode", module)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(flydsl_ulysses, "_link", lambda: link)
    dist = flydsl_ulysses.dist
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: len(ranks))
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(ranks[0][2]))
    monkeypatch.setattr(dist, "get_rank", lambda group: group_rank)

    def gather(out, local):
        assert local[0] is None, local
        if sent is not None:
            sent.append(local)
        out[:] = ranks

    monkeypatch.setattr(dist, "all_gather_object", gather)
    flydsl_ulysses.preflight(object())


def test_preflight_passes_ulysses_groups_on_one_host_each(monkeypatch):
    ranks = [(None, "a", (0, 1), 4), (None, "a", (0, 1), 4), (None, "b", (2, 3), 4), (None, "b", (2, 3), 4)]
    _gathered_preflight(monkeypatch, ranks)


@pytest.mark.parametrize(("group_rank", "warned"), [(0, True), (1, False)])
def test_only_the_first_rank_of_a_group_warns_about_the_link(monkeypatch, group_rank, warned):
    warnings = []
    monkeypatch.setattr(flydsl_ulysses.logger, "warning", warnings.append)
    _gathered_preflight(monkeypatch, [(None, "a", (0, 1), 4), (None, "a", (0, 1), 4)], group_rank, link="xgmi")
    assert bool(warnings) == warned


@pytest.mark.parametrize(
    ("ranks", "match"),
    [
        ([(None, "a", (0, 1), 4), (None, "b", (0, 1), 4)], "span several hosts"),
        ([(None, "a", (0, 1), 4), ("ImportError: no aiter", "a", (0, 1), None)], "rank 1: ImportError"),
    ],
)
def test_preflight_fails_on_every_rank_when_any_rank_cannot_run(monkeypatch, ranks, match):
    with pytest.raises(RuntimeError, match=match):
        _gathered_preflight(monkeypatch, ranks)


def test_preflight_fails_on_every_rank_when_a_group_sets_different_shape_limits(monkeypatch):
    """With limits 1 and 2, the second shape would send rank 0 to RCCL and rank 1 into AITER's
    build, each waiting for the other."""
    monkeypatch.setenv("XDIT_FLYDSL_ULYSSES_MAX_SHAPES", "1")
    sent = []
    ranks = [(None, "a", (0, 1), 1), (None, "a", (0, 1), 2), (None, "a", (2, 3), 2), (None, "a", (2, 3), 2)]
    with pytest.raises(
        RuntimeError, match=r"ranks \[0, 1\] set XDIT_FLYDSL_ULYSSES_MAX_SHAPES differently \(rank 0: 1, rank 1: 2\)$"
    ):
        _gathered_preflight(monkeypatch, ranks, sent=sent)
    assert sent[0][3] == 1


def _fake_aiter(monkeypatch, error=None):
    """Stub AITER's op and the group plumbing around it; returns the shapes each build was asked for."""
    built = []

    class Op:
        def __init__(self, *, shape, **kwargs):
            built.append(shape)
            if error is not None:
                raise error

    module = SimpleNamespace(AttentionA2AIntraNodeOp=Op)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.attention_a2a_intranode", module)
    monkeypatch.setattr(flydsl_ulysses, "_OPS", {})
    monkeypatch.setattr(flydsl_ulysses, "_FAILED", set())
    monkeypatch.setattr(flydsl_ulysses, "_cpu_group", lambda ranks: None)
    monkeypatch.setattr(flydsl_ulysses.dist, "get_process_group_ranks", lambda group: list(group or (0, 1)))
    monkeypatch.setattr(flydsl_ulysses.dist, "get_rank", lambda group: 0)
    return built


def _shape(seq):
    return (1, seq, 8, 128)


def test_the_op_cap_counts_attention_shapes_not_ops(monkeypatch):
    _fake_aiter(monkeypatch)
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", warnings.append)
    cpu = torch.device("cpu")
    for seq in range(4):
        assert flydsl_ulysses._op("qkv", None, _shape(seq), cpu) is not None
        assert flydsl_ulysses._op("out", None, _shape(seq), cpu) is not None
    assert flydsl_ulysses._op("qkv", None, _shape(4), cpu) is None
    assert flydsl_ulysses._op("out", None, _shape(4), cpu) is None
    assert len(warnings) == 2 and "XDIT_FLYDSL_ULYSSES_MAX_SHAPES" in warnings[0]


def test_the_op_cap_is_configurable(monkeypatch):
    _fake_aiter(monkeypatch)
    monkeypatch.setenv("XDIT_FLYDSL_ULYSSES_MAX_SHAPES", "1")
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", lambda reason: None)
    cpu = torch.device("cpu")
    assert flydsl_ulysses._op("qkv", None, _shape(0), cpu) is not None
    assert flydsl_ulysses._op("qkv", None, _shape(1), cpu) is None


def test_each_ulysses_group_has_its_own_op_cap(monkeypatch):
    _fake_aiter(monkeypatch)
    monkeypatch.setenv("XDIT_FLYDSL_ULYSSES_MAX_SHAPES", "1")
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", lambda reason: None)
    cpu = torch.device("cpu")
    assert flydsl_ulysses._op("qkv", (0, 1), _shape(0), cpu) is not None
    assert flydsl_ulysses._op("qkv", (0, 1, 2, 3), _shape(1), cpu) is not None
    assert flydsl_ulysses._op("qkv", (0, 1), _shape(1), cpu) is None


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_bad_op_cap_is_rejected(monkeypatch, value):
    monkeypatch.setenv("XDIT_FLYDSL_ULYSSES_MAX_SHAPES", value)
    with pytest.raises(ValueError, match="positive integer"):
        flydsl_ulysses.max_shapes()


def test_a_shape_aiter_cannot_build_falls_back_once_and_is_not_retried(monkeypatch):
    built = _fake_aiter(monkeypatch, error=ValueError("V4 V output requires seq_local divisible by 32"))
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", warnings.append)
    for _ in range(3):
        assert flydsl_ulysses._op("qkv", None, _shape(7), torch.device("cpu")) is None
    assert built == [_shape(7)]
    assert len(warnings) == 1 and "divisible by 32" in warnings[0]
    assert not flydsl_ulysses._OPS


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("a peer rank failed to export its buffers"),
        torch.OutOfMemoryError("HIP out of memory"),
        TypeError("unexpected keyword argument 'inbox_memory'"),
    ],
    ids=["peer-failed", "out-of-memory", "other"],
)
def test_any_other_failed_build_stops_the_run(monkeypatch, error):
    _fake_aiter(monkeypatch, error=error)
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", warnings.append)
    with pytest.raises(RuntimeError, match="failed to build the qkv op") as raised:
        flydsl_ulysses._op("qkv", None, _shape(7), torch.device("cpu"))
    assert raised.value.__cause__ is error
    assert not warnings and not flydsl_ulysses._OPS and not flydsl_ulysses._FAILED


@pytest.mark.parametrize("kind", ["qkv", "out"])
def test_an_exchange_under_graph_capture_warns_and_uses_rccl(monkeypatch, kind):
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "warn_fallback", warnings.append)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(flydsl_ulysses, "_group", lambda name: None)
    monkeypatch.setattr(flydsl_ulysses, "_op", lambda *args: pytest.fail("built an op under capture"))
    marker = torch.full((2,), 7.0)
    monkeypatch.setattr(flydsl_ulysses, "_qkv_rccl", lambda q, k, v, group: [marker.clone() for _ in range(3)])
    monkeypatch.setattr(flydsl_ulysses, "_out_rccl", lambda o, group: marker.clone())
    x = torch.zeros(1, 4, 8, 128, dtype=torch.bfloat16)
    if kind == "qkv":
        results = flydsl_ulysses._flydsl_ulysses_qkv(x, x, x, "g")
    else:
        results = [flydsl_ulysses._flydsl_ulysses_out(x, "g")]
    assert all(torch.equal(r, marker) for r in results)
    assert warnings == [flydsl_ulysses._CAPTURED]


def _two_ranks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flydsl_ulysses, "_group", lambda name: SimpleNamespace(size=lambda: 2))


@pytest.mark.parametrize("heads", [2, 4], ids=["one-head-per-rank", "two-heads-per-rank"])
def test_the_received_qkv_owns_its_storage(monkeypatch, heads):
    """The op rewrites its receive buffers two calls later. With one head per rank the received
    layout is already contiguous, and the results must still be copies."""
    _two_ranks(monkeypatch)
    seq = 4
    received = [torch.zeros(seq * heads * 128, dtype=torch.bfloat16) for _ in range(3)]
    monkeypatch.setattr(flydsl_ulysses, "_op", lambda *args: object())
    monkeypatch.setattr(flydsl_ulysses, "_submit", lambda op, inputs, device: received)
    x = torch.zeros(1, seq, heads, 128, dtype=torch.bfloat16)
    results = flydsl_ulysses._flydsl_ulysses_qkv(x, x, x, "g")
    buffers = {buf.untyped_storage().data_ptr() for buf in received}
    assert not buffers & {r.untyped_storage().data_ptr() for r in results}


def test_the_qkv_op_falls_back_to_rccl(monkeypatch):
    """Through the custom op, which rejects outputs that share storage."""
    _two_ranks(monkeypatch)
    monkeypatch.setattr(flydsl_ulysses, "_op", lambda *args: None)
    # Keeps every block on this rank, so the head groups come back one after another.
    monkeypatch.setattr(flydsl_ulysses.dist, "all_to_all_single", lambda recv, send, group: recv.copy_(send))
    q, k, v = (torch.randn(1, 4, 4, 128).to(torch.bfloat16) for _ in range(3))
    results = flydsl_ulysses._flydsl_ulysses_qkv(q, k, v, "g")
    for result, x in zip(results, (q, k, v)):
        assert torch.equal(result, torch.cat(x.chunk(2, dim=2), dim=1))


def _single_rank_preflight(monkeypatch, link, op_class=_AiterOp):
    """Run preflight alone with *link* as the link probe and *op_class* as AITER's op; returns the
    warnings it logged."""
    warnings = []
    monkeypatch.setattr(flydsl_ulysses.logger, "warning", warnings.append)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    module = SimpleNamespace(AttentionA2AIntraNodeOp=op_class)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.attention_a2a_intranode", module)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(flydsl_ulysses, "_link", link)
    monkeypatch.setattr(flydsl_ulysses.dist, "is_initialized", lambda: False)
    flydsl_ulysses.preflight(None)
    return warnings


def test_preflight_runs_on_pcie_without_a_warning(monkeypatch):
    assert _single_rank_preflight(monkeypatch, lambda: "pcie") == []


def test_preflight_runs_on_xgmi_with_a_warning(monkeypatch):
    warnings = _single_rank_preflight(monkeypatch, lambda: "xgmi")
    assert len(warnings) == 1 and "xgmi" in warnings[0] and "may be slower" in warnings[0]


def test_preflight_runs_with_a_warning_when_the_link_is_unknown(monkeypatch):
    def unreadable():
        raise ValueError("cannot tell if this host has xGMI or PCIe links. Set AITER_FLY_AR_LINK")

    warnings = _single_rank_preflight(monkeypatch, unreadable)
    assert len(warnings) == 1 and "cannot tell the GPU link type" in warnings[0]


def test_preflight_rejects_an_aiter_without_the_transport_api(monkeypatch):
    with pytest.raises(
        RuntimeError, match=r"needs AITER with ROCm/aiter#7469; .* lacks argument inbox_memory, method close\(\)$"
    ):
        _single_rank_preflight(monkeypatch, lambda: "pcie", op_class=_AiterOpBefore7469)


def test_preflight_rejects_a_bad_op_cap(monkeypatch):
    monkeypatch.setenv("XDIT_FLYDSL_ULYSSES_MAX_SHAPES", "0")
    with pytest.raises(RuntimeError, match="XDIT_FLYDSL_ULYSSES_MAX_SHAPES"):
        _single_rank_preflight(monkeypatch, lambda: "pcie")


@pytest.mark.parametrize(("mode", "plain"), [("default", True), ("flydsl", False)])
def test_packed_ulysses_callers_defer_to_usp_under_flydsl(monkeypatch, mode, plain):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import runtime_state
    from xfuser.model_executor.layers import usp

    runtime = SimpleNamespace(runtime_config=SimpleNamespace(ulysses_a2a=UlyssesA2AConfig(mode)), fp8_comms=None)
    monkeypatch.setattr(runtime_state, "_RUNTIME", runtime)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(usp, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(usp, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(usp, "_compile_capture_bypasses_attention", lambda: False)
    assert usp._plain_ulysses_exchange() is plain
