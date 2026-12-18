"""Which USP calls the SDMA Ulysses all-to-all takes, and how it lays out an exchange."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed.sdma.ulysses import (
    MAX_HEAD_GROUPS,
    Exchange,
    head_split,
    pack_group,
    pieces_from_grouped,
    pieces_from_heads,
    split_heads,
)
from xfuser.model_executor.layers import usp_sdma


@pytest.mark.parametrize(
    ("heads", "groups", "sizes"),
    [
        (5, 1, [5]),
        (5, 2, [3, 2]),
        (5, 5, [1, 1, 1, 1, 1]),
        # More groups than heads: one head per group.
        (3, 8, [1, 1, 1]),
        (7, 3, [3, 2, 2]),
    ],
)
def test_split_heads(heads, groups, sizes):
    assert split_heads(heads, groups) == sizes


def test_split_heads_caps_the_group_count():
    assert len(split_heads(4 * MAX_HEAD_GROUPS, 4 * MAX_HEAD_GROUPS)) == MAX_HEAD_GROUPS


def test_head_groups_keep_grouped_query_heads_whole():
    # 8 query heads over 2 K/V heads: a group holds whole K/V heads with their 4 query heads.
    assert head_split((8, 2, 2, 8), 2) == ((4, 1, 1, 4), (4, 1, 1, 4))
    assert head_split((8, 2, 2), 5) == ((4, 1, 1), (4, 1, 1))


def test_exchange_round_trips_through_integers():
    ex = Exchange.make(8, 2, 64, torch.bfloat16, [72, 64, 64], [6, 6, 6], [(0, 0), (8, 0), (8, 0)], 3)
    assert Exchange.decode(ex.encode(), torch.bfloat16) is ex


def test_inbox_keeps_reserved_rows_beside_every_rank_block():
    ex = Exchange.make(4, 1, 2, torch.bfloat16, [5, 3, 3], [2, 2, 2], [(0, 0), (1, 0), (0, 2)], 2)
    assert [ex.inbox_rows(t) for t in range(3)] == [20, 13, 14]
    # Group 0's Q region, then its K region, ...: each [b, rows, h, d].
    assert ex.inbox_offsets[0][1] == 20 * 1 * 2
    assert ex.inbox_offsets[1][0] == (20 + 13 + 14) * 1 * 2


def test_packed_group_holds_each_peer_s_pieces_in_turn():
    world, b, d = 2, 1, 2
    q = torch.arange(b * 4 * 3 * d, dtype=torch.float32).view(b, 3, 4, d).transpose(1, 2)  # [b, H=4, s=3, d]
    k = 100 + torch.arange(b * 2 * 3 * d, dtype=torch.float32).view(b, 3, 2, d).transpose(1, 2)  # [b, H=2, s=3, d]
    packed = pack_group([pieces_from_heads(q, world, 0, 2), pieces_from_heads(k, world, 0, 1)]).view(world, -1)
    for p in range(world):
        q_part = packed[p, : 3 * 2 * d].view(b, 3, 2, d)
        k_part = packed[p, 3 * 2 * d :].view(b, 3, 1, d)
        assert torch.equal(q_part, q[:, 2 * p : 2 * p + 2].transpose(1, 2))
        assert torch.equal(k_part, k[:, p : p + 1].transpose(1, 2))


def test_a_group_projected_alone_packs_like_the_same_heads_cut_from_all():
    world, b, s, d = 2, 1, 3, 2
    full = torch.randn(b, s, world * 3, d)  # [b, s, H, d], heads ordered by rank, 3 per rank
    group = full.view(b, s, world, 3, d)[:, :, :, 1:3].reshape(b, s, world * 2, d)  # heads 1..2 of every rank
    assert torch.equal(
        pack_group([pieces_from_grouped(group, world)]),
        pack_group([pieces_from_heads(full.transpose(1, 2), world, 1, 2)]),
    )


def _plain_call(**overrides):
    q = torch.zeros(1, 8, 4, 16)
    call = dict(
        query=q,
        key=q,
        value=q,
        backend=AttentionBackendType.SDPA,
        ring_world_size=1,
        joint_strategy=None,
        fp8_comms=None,
        extra_inputs=[],
        has_kv_cache=False,
        head_balanced=False,
        # As Wan's runner publishes them: sparse-backend options a dense backend does not read.
        attention_kwargs={"valid_kv_len": 30, "indices_k": None, "thw": (2, 2, 2), "spargeattn_simthreshold": 0.6},
    )
    call.update(overrides)
    return call


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")


def _reason(**overrides):
    call = _plain_call(**overrides)
    return usp_sdma.unsupported_reason(call.pop("query"), call.pop("key"), call.pop("value"), **call)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"joint_strategy": "front"},
        {"joint_strategy": "rear", "attention_kwargs": {}},
        {"extra_inputs": [("gate", torch.zeros(1, 8, 4, 16))]},
        {"fp8_comms": object()},
        # Grouped-query K/V, and joint Q rows: other heads or rows than Q.
        {"key": torch.zeros(1, 2, 4, 16), "value": torch.zeros(1, 2, 4, 16)},
        {"query": torch.zeros(1, 8, 6, 16)},
    ],
)
def test_ulysses_calls_the_sdma_path_covers(rocm, overrides):
    assert _reason(**overrides) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"ring_world_size": 2},
        {"fp8_comms": object(), "extra_inputs": [("gate", torch.zeros(1, 8, 4, 16))]},
        {"has_kv_cache": True},
        {"head_balanced": True},
        {"value": torch.zeros(1, 8, 4, 32)},
        {"extra_inputs": [("gate", torch.zeros(1, 8, 5, 16))]},
        {"backend": AttentionBackendType.AITER_SPARGE},
        {"attention_kwargs": {"attn_mask": torch.ones(4, 4, dtype=torch.bool)}},
        # A trailing pad sits between the main and the rear joint rows.
        {"joint_strategy": "rear"},
        {"joint_strategy": "front", "is_causal": True},
    ],
)
def test_calls_the_sdma_path_does_not_cover_stay_on_rccl(rocm, overrides):
    assert _reason(**overrides) is not None


def test_cuda_builds_stay_on_rccl(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    assert _reason() is not None


def test_runner_options_select_the_transport():
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "Wan2.2-T2V",
            "--ulysses_a2a",
            "sdma",
            "--ulysses_sdma_head_groups",
            "3",
            "--ulysses_sdma_overlap_qkv",
        ]
    )
    assert (
        args.ulysses_a2a,
        args.ulysses_sdma_head_groups,
        args.ulysses_sdma_overlap_qkv,
        args.ulysses_sdma_kernel_issue,
    ) == ("sdma", 3, True, False)
    assert parser.parse_args(["--model", "Wan2.2-T2V"]).ulysses_a2a == "default"


@pytest.mark.parametrize(("mode", "head_groups"), [("rccl", 1), ("sdma", 0)])
def test_ulysses_a2a_config_rejects_unknown_modes_and_empty_groups(mode, head_groups):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig

    with pytest.raises(ValueError):
        UlyssesA2AConfig(mode, head_groups)


@pytest.mark.parametrize(
    "option",
    [
        {"ulysses_sdma_head_groups": 2},
        {"ulysses_sdma_overlap_qkv": True},
        {"ulysses_sdma_kernel_issue": True},
    ],
)
def test_sdma_tuning_options_need_the_sdma_transport(option):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="need --ulysses_a2a sdma"):
        xFuserArgs(model="test", ulysses_degree=8, **option)


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_attention_a2a_and_the_sdma_transport_exclude_each_other():
    from xfuser.config.args import xFuserArgs

    common = dict(model="test", ulysses_degree=8, attention_backend="aiter_mxfp8", attention_a2a="mxfp8-e4m3")
    with pytest.raises(ValueError, match="mutually exclusive"):
        xFuserArgs(ulysses_a2a="sdma", **common)
    assert xFuserArgs(**common).attention_a2a == "mxfp8-e4m3"


def test_head_groups_default_to_one_with_three_heads_per_rank(monkeypatch):
    _ulysses_a2a(monkeypatch, "sdma", None)
    assert usp_sdma._head_groups(3, 3, 3) == 1
    assert usp_sdma._head_groups(4, 4, 4) == 2
    assert usp_sdma._head_groups(5, 5, 5) == 2
    assert usp_sdma._head_groups(6, 2, 2) == 2
    assert usp_sdma._head_groups(6, 3, 3) == 1
    _ulysses_a2a(monkeypatch, "sdma", 2)
    assert usp_sdma._head_groups(3, 3, 3) == 2


def _ulysses_a2a(monkeypatch, mode, head_groups, overlap_qkv=False, world=8, kernel_issue=False):
    """A runtime state holding only the Ulysses all-to-all options, on `world` Ulysses ranks."""
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import runtime_state

    config = UlyssesA2AConfig(mode, head_groups, overlap_qkv=overlap_qkv, kernel_issue=kernel_issue)
    monkeypatch.setattr(runtime_state, "_RUNTIME", SimpleNamespace(runtime_config=SimpleNamespace(ulysses_a2a=config)))
    monkeypatch.setattr(usp_sdma, "get_ulysses_parallel_world_size", lambda: world)
    monkeypatch.setattr(usp_sdma, "log", lambda message, **kwargs: None)


class _Processor:
    def __init__(self, stage):
        self.stage = stage


class _SdmaProcessor(_Processor):
    sdma_grouped_qkv = True

    def sdma_qk_first(self, attn):
        return attn.qk_first


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(usp_sdma, "_PROCESSORS", {})
    usp_sdma.sdma_processor(_Processor)(_SdmaProcessor)


def _pipe(*modules):
    transformer = torch.nn.Module()
    for index, (processor, qk_first) in enumerate(modules):
        module = torch.nn.Module()
        module.processor, module.qk_first = processor, qk_first
        module.to_v = torch.nn.Linear(4, 6)
        transformer.add_module(f"attn{index}", module)
    return SimpleNamespace(transformer=transformer)


def test_prepare_swaps_registered_processors_in_place(monkeypatch, registered):
    # One processor instance shared by two modules keeps its identity and its state.
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", lambda attn, world: True)
    shared, other = _Processor("joint"), SimpleNamespace()
    pipe = _pipe((shared, False), (shared, False), (other, False))
    usp_sdma.prepare(pipe, ["transformer"], cpu_offload=False)
    assert type(shared) is _SdmaProcessor and shared.stage == "joint"
    assert pipe.transformer.attn0.processor is shared
    assert type(other) is SimpleNamespace


def test_sdma_processors_add_no_state():
    class WithState(_Processor):
        def __init__(self):
            super().__init__("x")

    with pytest.raises(TypeError):
        usp_sdma.sdma_processor(_Processor)(WithState)


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_grouped_qkv_weights_are_not_made_under_cpu_offload(monkeypatch, registered, cpu_offload):
    """Offload hooks set up before the copies would never move them to the device."""
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    calls, logged = [], []
    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", lambda attn, world: calls.append(world) or True)
    monkeypatch.setattr(usp_sdma, "log", lambda message, **kwargs: logged.append(message))
    usp_sdma.prepare(_pipe((_Processor("a"), False)), ["transformer", "vae"], cpu_offload=cpu_offload)
    assert calls == ([] if cpu_offload else [8])
    assert any("for all heads at once under CPU offload" in m for m in logged) == cpu_offload


@pytest.mark.parametrize(
    ("mode", "overlap_qkv", "world"), [("sdma", False, 8), ("default", True, 8), ("sdma", True, 1)]
)
def test_nothing_is_prepared_without_the_overlap(monkeypatch, registered, mode, overlap_qkv, world):
    _ulysses_a2a(monkeypatch, mode, 2, overlap_qkv=overlap_qkv, world=world)
    processor = _Processor("a")
    usp_sdma.prepare(_pipe((processor, True)), ["transformer"], cpu_offload=False)
    assert type(processor) is _Processor


def test_q_k_first_modules_are_reported_with_their_one_head_group(monkeypatch, registered):
    """Their self-attention ignores --ulysses_sdma_head_groups; the runner says so once."""
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", lambda attn, world: False)
    logged = []
    monkeypatch.setattr(usp_sdma, "log", lambda message, **kwargs: logged.append(message))
    pipe = _pipe((_Processor("a"), True), (_Processor("b"), False))
    usp_sdma.prepare(pipe, ["transformer"], cpu_offload=True)
    assert any("1 attention modules send Q/K before projecting V" in m for m in logged), logged
    # Their V projection runs through the op that orders it after the Q/K send.
    v, other = pipe.transformer.attn0.to_v, pipe.transformer.attn1.to_v
    assert not hasattr(other, "_xfuser_sdma_after")
    x = torch.randn(3, 4)
    torch.testing.assert_close(usp_sdma.after(torch.empty(0), v, x), v(x), rtol=0, atol=0)
    # A move may replace the tensor that finds it after `prepare`.
    setattr(v, v._xfuser_sdma_after, torch.nn.Parameter(torch.randn(6, 4)))
    torch.testing.assert_close(usp_sdma.after(torch.empty(0), v, x), v(x), rtol=0, atol=0)


def test_q_k_first_v_projection_is_found_with_a_tensor_subclass_weight(monkeypatch, registered):
    """A quantizer may swap V's weight for a tensor subclass (torchao's Float8Tensor) that unwraps
    itself on its way into an op; the op finds the projection all the same."""
    from torch.testing._internal.two_tensor import TwoTensor

    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", lambda attn, world: False)
    pipe = _pipe((_Processor("a"), True))
    v = pipe.transformer.attn0.to_v
    weight = v.weight.detach()
    v.weight = torch.nn.Parameter(TwoTensor(weight, weight.clone()), requires_grad=False)
    usp_sdma.prepare(pipe, ["transformer"], cpu_offload=False)
    x = torch.randn(3, 4)
    torch.testing.assert_close(usp_sdma.after(torch.empty(0), v, x), v(x), rtol=0, atol=0)


@pytest.mark.parametrize("sharded", [False, True])
def test_mxfp6_q_k_v_are_grouped_only_when_whole_on_this_rank(sharded):
    """Under FSDP the packed weights are DTensors: such a module keeps its one projection."""
    from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear

    attn = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        linear = xFuserMXFP6Linear(4, 3, bias=False)
        linear._install_packed_state(torch.ones(8, dtype=torch.uint8), torch.ones(2, dtype=torch.uint8))
        if sharded:
            linear.weight_packed.placements = ()
        setattr(attn, name, linear)
    assert (usp_sdma._mxfp6_qkv(attn) is None) == sharded


def _fp8_linear(in_features, out_features, weight, scale):
    """An AITER per-token FP8 linear holding `weight` and `scale` as if quantized, without AITER."""
    from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear

    linear = xFuserFP8PerTokenLinear(in_features, out_features, bias=False)
    linear.weight_fp8 = torch.nn.Parameter(weight.to(torch.float8_e4m3fn), requires_grad=False)
    linear.register_buffer("weight_scale", scale.reshape(1, -1).float())
    return linear


def test_fp8_q_k_v_groups_take_their_rows_and_scales_in_the_plain_layout(monkeypatch):
    """A head group's FP8 rows and their per-channel scales are those the BF16 grouping takes
    from the same weights, in its order."""
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    torch.manual_seed(0)
    weights = [torch.randn(32, 32).to(torch.float8_e4m3fn).float() for _ in range(3)]
    scales = [torch.arange(32.0) + 100 * i for i in range(3)]

    def attention(linears):
        attn = torch.nn.Module()
        attn.heads = 16
        attn.to_q, attn.to_k, attn.to_v = linears
        assert usp_sdma._prepare_grouped_qkv(attn, 8)
        return attn

    def plain(columns):
        linears = [torch.nn.Linear(c.shape[1], 32, bias=False) for c in columns]
        for linear, c in zip(linears, columns):
            linear.weight.data.copy_(c)
        return attention(linears)

    fp8 = attention([_fp8_linear(32, 32, w, s) for w, s in zip(weights, scales)])
    rows, scale_rows = plain(weights), plain([s[:, None] for s in scales])
    assert fp8._xfuser_sdma_qkv_format == "fp8"
    for g in range(2):
        weight = getattr(fp8, f"_xfuser_sdma_qkv_w{g}")
        assert weight.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(weight.float(), getattr(rows, f"_xfuser_sdma_qkv_w{g}"), rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(fp8, f"_xfuser_sdma_qkv_s{g}"), getattr(scale_rows, f"_xfuser_sdma_qkv_w{g}").t(), rtol=0, atol=0
        )


class _OutProjProcessor(_SdmaProcessor):
    @staticmethod
    def sdma_out_proj(attn):
        return attn.to_out[0]


# FLUX.3 klein base's attention on 4 Ulysses ranks in 2 head groups: 6 heads of 128 per rank.
_LAYOUT = (4, ((3,), (3,)), 128)


def _out_proj(linear, layout=_LAYOUT):
    """A module `_prepare_grouped_qkv` set up with `layout`, with `linear` as its output projection."""
    attn = torch.nn.Module()
    attn.to_out = torch.nn.ModuleList([linear, torch.nn.Dropout(0.0)])
    attn._xfuser_sdma_qkv_layout = layout
    return attn


def _fp8_out(in_features=3072):
    return _fp8_linear(in_features, 64, torch.zeros(64, in_features), torch.ones(64))


def _sharded(linear):
    linear.weight_fp8.placements = ()
    return linear


def _fnuz(linear):
    linear.weight_fp8 = torch.nn.Parameter(linear.weight_fp8.data.to(torch.float8_e4m3fnuz), requires_grad=False)
    return linear


@pytest.mark.parametrize(
    ("linear", "layout", "set_up"),
    [
        (_fp8_out, _LAYOUT, True),
        (lambda: torch.nn.Linear(3072, 64), _LAYOUT, False),
        # FSDP's DTensor; gfx942's FP8 format; inputs that are not the exchange's heads.
        (lambda: _sharded(_fp8_out()), _LAYOUT, False),
        (lambda: _fnuz(_fp8_out()), _LAYOUT, False),
        (_fp8_out, (2, ((3,), (3,)), 128), False),
        # Rows of 64 elements: AITER quantizes them with its per-group kernel.
        (lambda: _fp8_out(64), (1, ((1,),), 64), False),
    ],
)
def test_output_projections_are_set_up_where_the_kernel_takes_them(monkeypatch, linear, layout, set_up):
    monkeypatch.setattr(usp_sdma.unpack_fp8, "load", lambda: None)
    attn = _out_proj(linear(), layout)
    assert usp_sdma._prepare_out_proj(attn, _OutProjProcessor("a")) == set_up
    assert getattr(attn.to_out[0], usp_sdma._FROM_EXCHANGE, False) == set_up


def test_output_projections_are_not_set_up_without_the_processor_naming_them(monkeypatch):
    monkeypatch.setattr(usp_sdma.unpack_fp8, "load", lambda: None)
    attn = _out_proj(_fp8_out())
    assert not usp_sdma._prepare_out_proj(attn, _SdmaProcessor("a"))
    assert not getattr(attn.to_out[0], usp_sdma._FROM_EXCHANGE, False)


def test_output_projections_keep_the_unpack_where_the_kernel_does_not_build(monkeypatch):
    """Without hipcc, say: every process warns and keeps the unpack."""

    def load():
        raise RuntimeError("unpack_fp8.hip needs hipcc to build")

    warned = []
    monkeypatch.setattr(usp_sdma.unpack_fp8, "load", load)
    monkeypatch.setattr(usp_sdma, "warn_once", lambda logger, message, **kwargs: warned.append((message, kwargs)))
    attn = _out_proj(_fp8_out())
    assert not usp_sdma._prepare_out_proj(attn, _OutProjProcessor("a"))
    assert not getattr(attn.to_out[0], usp_sdma._FROM_EXCHANGE)
    [(message, kwargs)] = warned
    assert "needs hipcc" in message and kwargs == {"primary_only": False}


def test_prepare_reports_the_output_projections_it_sets_up_from_every_process(monkeypatch):
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True, world=4)
    monkeypatch.setattr(usp_sdma, "_PROCESSORS", {})
    usp_sdma.sdma_processor(_Processor)(_OutProjProcessor)
    monkeypatch.setattr(usp_sdma.unpack_fp8, "load", lambda: None)

    def grouped(attn, world):
        attn._xfuser_sdma_qkv_layout = _LAYOUT
        return True

    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", grouped)
    logged = []
    monkeypatch.setattr(usp_sdma, "log", lambda message, **kwargs: logged.append((message, kwargs)))
    transformer = torch.nn.Module()
    for index, linear in enumerate([_fp8_out(), torch.nn.Linear(3072, 64)]):
        attn = _out_proj(linear)
        attn.processor, attn.qk_first = _Processor("a"), False
        transformer.add_module(f"attn{index}", attn)
    usp_sdma.prepare(SimpleNamespace(transformer=transformer), ["transformer"], cpu_offload=False)
    assert (
        "transformer: 1 attention modules quantize their output projection's input where the exchange leaves it.",
        {"log_from_all_processes": True},
    ) in logged


@pytest.mark.parametrize(
    ("set_up", "fp8_comms", "dtype", "from_exchange"),
    [
        (True, False, torch.bfloat16, True),
        (False, False, torch.bfloat16, False),
        # The exchange returns FP8 rows, and the kernel reads bf16.
        (True, True, torch.bfloat16, False),
        (True, False, torch.float16, False),
    ],
)
def test_a_call_hands_its_output_projection_to_the_exchange_only_where_it_reads_bf16_rows(
    monkeypatch, set_up, fp8_comms, dtype, from_exchange
):
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True, world=4)
    monkeypatch.setattr(usp_sdma.dist, "get_world_size", lambda group: 4)
    scales = SimpleNamespace() if fp8_comms else None
    monkeypatch.setattr(usp_sdma, "_overlap_backend", lambda backend, kwargs, attn: ("backend", scales))
    monkeypatch.setattr(usp_sdma.fp8, "hadamard_wire_dtype", lambda backend: torch.float8_e4m3fn)
    # 4 ranks x 6 heads of 2 in 2 head groups; USP's [b, H, s, d] output, or the projection's.
    out = torch.randn(1, 24, 3, 2).to(dtype)
    handed = []

    def staged(groups, spec, *, out_proj, **kwargs):
        handed.append(out_proj)
        return "projected" if out_proj is not None else out

    monkeypatch.setattr(usp_sdma, "staged", staged)
    attn = SimpleNamespace(_xfuser_sdma_qkv_layout=(4, ((3,), (3,)), 2))
    out_proj = torch.nn.Linear(48, 5, dtype=dtype)
    setattr(out_proj, usp_sdma._FROM_EXCHANGE, set_up)
    result = usp_sdma.grouped_qkv_attention(
        attn,
        torch.zeros(1, 3, 16, dtype=dtype),
        None,
        backend=None,
        attention_kwargs={},
        group=None,
        quant_pack=lambda *args: None,
        out_proj=out_proj,
    )
    assert handed == [out_proj if from_exchange else None]
    if from_exchange:
        assert result == "projected"
    else:
        assert torch.equal(result, out_proj(out.transpose(1, 2).flatten(2, 3)))


@pytest.mark.parametrize(
    ("mode", "transport", "world", "expected"),
    [
        ("reduce-overhead", "sdma", 8, "default"),
        ("max-autotune", "sdma", 8, "max-autotune-no-cudagraphs"),
        ("default", "sdma", 8, "default"),
        ("reduce-overhead", "sdma", 1, "reduce-overhead"),
        ("reduce-overhead", "packed", 8, "reduce-overhead"),
        ("reduce-overhead", "default", 8, "reduce-overhead"),
    ],
)
def test_host_issued_copies_compile_without_cuda_graphs(monkeypatch, mode, transport, world, expected):
    _ulysses_a2a(monkeypatch, transport, 2, world=world)
    assert usp_sdma.compile_mode(mode) == expected


@pytest.mark.parametrize("mode", ["reduce-overhead", "max-autotune", "default"])
def test_kernel_issued_copies_keep_cuda_graphs(monkeypatch, mode):
    _ulysses_a2a(monkeypatch, "sdma", 2, kernel_issue=True)
    assert usp_sdma.compile_mode(mode) == mode
    assert usp_sdma._call_ops()[0] is torch.ops.xfuser.sdma_ulysses_begin_kernel_issued


def test_only_the_sdma_transport_issues_by_kernel(monkeypatch):
    # The SDMA layout over the default all-to-all has no copies to issue.
    _ulysses_a2a(monkeypatch, "packed", 2, kernel_issue=True)
    assert not usp_sdma.kernel_issued()
    assert usp_sdma._call_ops()[0] is torch.ops.xfuser.sdma_ulysses_begin


def _component(grouped):
    """A transformer whose one attention module `prepare` did or did not set up to project per head group."""
    component = torch.nn.Module()
    component.add_module("attn", torch.nn.Module())
    if grouped:
        component.attn._xfuser_sdma_qkv_layout = (8, [(1,), (2,)], 128)
    return component


_REPEATABLE = {"deterministic": True, "triton.persistent_reductions": False}


@pytest.mark.parametrize(
    ("mode", "transport", "grouped", "expected_mode"),
    [
        ("reduce-overhead", "sdma", True, None),
        ("max-autotune", "sdma", True, None),
        ("default", "sdma", True, None),
        ("default", "packed", True, None),
        # Without the option, on one rank, with Q/K sent first (Wan) or under CPU offload: no module is set up.
        ("reduce-overhead", "sdma", False, "default"),
        ("default", "packed", False, "default"),
        # Under CUDA graphs the runner reads the mode back, so the mode stays.
        ("reduce-overhead", "packed", True, "reduce-overhead"),
        ("reduce-overhead", "default", True, "reduce-overhead"),
    ],
)
def test_per_group_projections_compile_in_deterministic_mode(monkeypatch, mode, transport, grouped, expected_mode):
    """Per-group projections leave a reduction whose block size Inductor would pick by timing,
    and its form (persistent or looped) by the size compiled first."""
    _ulysses_a2a(monkeypatch, transport, 2, overlap_qkv=True)
    kwargs = usp_sdma.compile_kwargs(mode, _component(grouped))
    assert kwargs["mode"] == expected_mode
    if expected_mode is not None:
        assert kwargs["options"] is None
    else:
        without_graphs = usp_sdma.compile_mode(mode)
        assert kwargs["options"] == {**torch._inductor.list_mode_options(without_graphs), **_REPEATABLE}
    # torch.compile checks the option names and takes a mode or options, not both.
    torch.compile(torch.nn.Identity(), **kwargs)


def test_kernel_issued_per_group_projections_keep_cuda_graphs_in_deterministic_mode(monkeypatch):
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True, kernel_issue=True)
    kwargs = usp_sdma.compile_kwargs("reduce-overhead", _component(True))
    assert kwargs["mode"] is None
    assert kwargs["options"] == {**torch._inductor.list_mode_options("reduce-overhead"), **_REPEATABLE}
    assert kwargs["options"]["triton.cudagraphs"]
    torch.compile(torch.nn.Identity(), **kwargs)
    assert usp_sdma.compile_kwargs("reduce-overhead", _component(False)) == {
        "mode": "reduce-overhead",
        "options": None,
    }


def test_prepare_marks_the_modules_whose_compilation_turns_deterministic(monkeypatch, registered):
    """The mark `compile_kwargs` reads is the one `prepare` leaves, and only where it copies weights."""
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)

    def transformer(cpu_offload):
        pipe = _pipe((_Processor("a"), False))
        attn = pipe.transformer.attn0
        attn.heads = 16
        attn.to_q, attn.to_k, attn.to_v = (torch.nn.Linear(32, 32) for _ in range(3))
        usp_sdma.prepare(pipe, ["transformer"], cpu_offload=cpu_offload)
        return pipe.transformer

    assert usp_sdma.compile_kwargs("reduce-overhead", transformer(cpu_offload=False))["mode"] is None
    assert usp_sdma.compile_kwargs("reduce-overhead", transformer(cpu_offload=True)) == {
        "mode": "default",
        "options": None,
    }


@pytest.mark.parametrize("fused", [False, True])
def test_transposed_linears_project_one_head_group_at_a_time_in_their_layout(monkeypatch, fused):
    """Weights stored transposed for the GEMM (gfx942) take the per-group path, and stay [in, out]."""
    from xfuser.model_executor.layers.transposed_linear import transpose_plain_linears

    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)

    def attention(transposed):
        torch.manual_seed(0)
        attn = torch.nn.Module()
        attn.heads = 16
        if fused:
            attn.fused_projections, attn.to_qkv = True, torch.nn.Linear(32, 96)
        else:
            attn.to_q, attn.to_k, attn.to_v = (torch.nn.Linear(32, 32) for _ in range(3))
        if transposed:
            assert transpose_plain_linears(attn)
        assert usp_sdma._prepare_grouped_qkv(attn, 8)
        return attn

    plain, transposed = attention(False), attention(True)
    assert not plain._xfuser_sdma_qkv_transposed and transposed._xfuser_sdma_qkv_transposed
    for g in range(2):
        weight = getattr(transposed, f"_xfuser_sdma_qkv_w{g}")
        assert weight.is_contiguous() and weight.shape[0] == 32
        torch.testing.assert_close(weight.t(), getattr(plain, f"_xfuser_sdma_qkv_w{g}"), rtol=0, atol=0)
        torch.testing.assert_close(
            getattr(transposed, f"_xfuser_sdma_qkv_b{g}"), getattr(plain, f"_xfuser_sdma_qkv_b{g}"), rtol=0, atol=0
        )


def test_a_torch_without_deterministic_mode_compiles_as_before(monkeypatch):
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    monkeypatch.setattr(torch._inductor, "config", SimpleNamespace())
    assert usp_sdma.compile_kwargs("reduce-overhead", _component(True)) == {"mode": "default", "options": None}


def test_qk_first_attention_declines_attention2d(monkeypatch):
    monkeypatch.setattr(usp_sdma, "is_attention2d_enabled", lambda: True)
    monkeypatch.setattr(usp_sdma, "selected", lambda: True)

    def unexpected(*args, **kwargs):
        pytest.fail("The SDMA path must not construct an exchange or project Q/K/V with Attention2D")

    monkeypatch.setattr(usp_sdma.dist, "get_world_size", unexpected)
    assert (
        usp_sdma.qk_first_attention(
            torch.nn.Module(),
            torch.zeros(1, 4, 16, dtype=torch.bfloat16),
            unexpected,
            unexpected,
            heads=2,
            head_dim=8,
            backend=AttentionBackendType.SDPA,
            attention_kwargs={},
            group=None,
        )
        is None
    )
