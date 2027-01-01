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
    ) == ("sdma", 3, True, "auto")
    assert parser.parse_args(["--model", "Wan2.2-T2V"]).ulysses_a2a == "default"


@pytest.mark.parametrize("add_args", ["add_runner_args", "add_cli_args"])
@pytest.mark.parametrize(
    ("argv", "setting"),
    [
        ([], "auto"),
        # The flag alone keeps the meaning it had as a switch.
        (["--ulysses_sdma_kernel_issue"], "on"),
        (["--ulysses_sdma_kernel_issue", "--ulysses_sdma_overlap_qkv"], "on"),
        (["--ulysses_sdma_kernel_issue", "auto"], "auto"),
        (["--ulysses_sdma_kernel_issue", "on"], "on"),
        (["--ulysses_sdma_kernel_issue", "off"], "off"),
        (["--ulysses_sdma_kernel_issue=off"], "off"),
    ],
)
def test_kernel_issue_option_takes_auto_on_or_off(add_args, argv, setting):
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    parser = getattr(xFuserArgs, add_args)(FlexibleArgumentParser())
    args = parser.parse_args(["--model", "Wan2.2-T2V", "--ulysses_a2a", "sdma", *argv])
    assert args.ulysses_sdma_kernel_issue == setting


@pytest.mark.parametrize(
    ("given", "setting"),
    [
        ({}, "auto"),
        ({"kernel_issue": "auto"}, "auto"),
        ({"kernel_issue": "on"}, "on"),
        ({"kernel_issue": "off"}, "off"),
        # The option's type before auto: callers that pass a bool keep its meaning.
        ({"kernel_issue": True}, "on"),
        ({"kernel_issue": False}, "off"),
    ],
)
def test_kernel_issue_setting_reaches_the_runtime_config(monkeypatch, given, setting):
    import xfuser.envs as envs
    from xfuser.config.args import xFuserArgs
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig

    monkeypatch.setattr(envs, "_is_npu", lambda: False)
    args = xFuserArgs(
        model="test", ulysses_degree=8, ulysses_a2a="sdma", **{f"ulysses_sdma_{k}": v for k, v in given.items()}
    )
    assert args.ulysses_sdma_kernel_issue == setting
    assert args._build_runtime_config().ulysses_a2a.kernel_issue == setting
    assert UlyssesA2AConfig("sdma", **given).kernel_issue == setting


@pytest.fixture
def vae_decode(monkeypatch):
    """The sharded VAE's decode module, with `auto` halos picking `sdma_kernel` (gfx942, gfx950). Without Triton
    (the CPU CI) it is imported beside an empty stand-in for its kernels, which nothing here launches, and dropped
    after the test with the halo module it imports."""
    import importlib
    import importlib.util
    import sys
    import types

    import xfuser.model_executor.layers.vae_sharded as package

    stand_in = importlib.util.find_spec("triton") is None
    if stand_in:
        kernels = f"{package.__name__}.kernels"
        monkeypatch.setitem(sys.modules, kernels, types.ModuleType(kernels))
    try:
        decode = importlib.import_module(f"{package.__name__}.decode")
        monkeypatch.setattr(decode, "auto_halo", lambda: "sdma_kernel")
        yield decode
    finally:
        if stand_in:
            for name in ("halo", "decode"):
                sys.modules.pop(f"{package.__name__}.{name}", None)
                vars(package).pop(name, None)


class _Group:
    """A process group of these global ranks."""

    def __init__(self, *ranks):
        self.ranks = ranks


def _ranks(monkeypatch, rank, world):
    """torch.distributed as rank `rank` of the process group `world` (a _Group), the default group."""
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_rank", lambda group=None: (group or world).ranks.index(rank))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: len((group or world).ranks))
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(group.ranks))
    monkeypatch.setattr(dist, "new_group", lambda ranks: _Group(*ranks))


@pytest.mark.parametrize(
    ("mode", "degree", "setting", "halo", "kernel"),
    [
        # Over SDMA at Ulysses degree 2 the halo issues its sends as Ulysses does, whatever it asks for.
        ("sdma", 2, "off", "auto", False),
        ("sdma", 2, "off", "sdma", False),
        ("sdma", 2, "off", "sdma_kernel", False),
        ("sdma", 2, "on", "auto", True),
        ("sdma", 2, "on", "sdma", True),
        ("sdma", 2, "on", "sdma_kernel", True),
        # auto as resolved for the process (usp_sdma.kernel_issued), not the setting
        ("sdma", 2, True, "sdma", True),
        ("sdma", 2, False, "sdma_kernel", False),
        # No 2-rank Ulysses group sends over SDMA: the halo keeps what it asks for.
        ("default", 2, "off", "sdma_kernel", True),
        ("packed", 2, "off", "sdma_kernel", True),
        ("sdma", 4, "off", "sdma_kernel", True),
        ("sdma", 1, "on", "sdma", False),
        # Installed outside a runner: no runtime state, and no sequence-parallel group to ask.
        (None, None, None, "sdma_kernel", True),
    ],
)
def test_at_ulysses_degree_2_over_sdma_the_vae_halo_issues_its_sends_as_ulysses_does(
    monkeypatch, vae_decode, mode, degree, setting, halo, kernel
):
    """The transport keeps one peer group per set of ranks, which issues its sends one way. The sharded VAE's
    SDMA halo has one per pair of neighbouring ranks, which a 2-rank Ulysses group can match."""
    from xfuser.core.distributed import parallel_state, runtime_state

    if mode is None:
        # get_ulysses_parallel_world_size raises without a sequence-parallel group
        monkeypatch.setattr(runtime_state, "_RUNTIME", None)
        monkeypatch.setattr(parallel_state, "_SP", None)
    else:
        resolved = isinstance(setting, bool)
        _ulysses_a2a(monkeypatch, mode, 2, world=degree, kernel_issue="auto" if resolved else setting)
        monkeypatch.setattr(usp_sdma, "_kernel_issue_available", setting if resolved else None)
        monkeypatch.setattr(parallel_state, "_SP", SimpleNamespace(ulysses_world_size=degree))
    world = _Group(0, 1)
    _ranks(monkeypatch, 0, world)
    monkeypatch.setattr(
        vae_decode, "HaloSdma", lambda group, rank, size, kernel_issue: SimpleNamespace(kernel=kernel_issue)
    )
    warnings = []
    monkeypatch.setattr(vae_decode.logger, "warning", warnings.append)
    ctx = vae_decode._Ctx(world, halo)
    assert ctx.halo.kernel is kernel
    assert ctx.halo_kind == ("sdma_kernel" if kernel else "sdma")
    # A halo named on the command line and issued the other way says so.
    overridden = halo != "auto" and (halo == "sdma_kernel") is not kernel
    assert [f"--parallel_vae_halo {halo}" in message for message in warnings] == [True] * overridden


@pytest.mark.parametrize(("setting", "halo"), [("off", "auto"), ("on", "sdma")])
def test_the_vae_halo_and_ulysses_issue_the_sends_of_a_pair_of_ranks_one_way(monkeypatch, vae_decode, setting, halo):
    """Ulysses at degree 2 beside the halo of the sharded VAE, on rank 1 of 4 (as with CFG parallel): the halo's
    peer groups (ranks 0 and 1, 1 and 2) issue their sends as Ulysses does, so its call on ranks 0 and 1 gets the
    same group. A halo asking the other way would make transport.group_for raise on that call."""
    from xfuser.core.distributed import parallel_state
    from xfuser.core.distributed.sdma import transport

    world = _Group(0, 1, 2, 3)
    _ranks(monkeypatch, 1, world)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(transport, "_groups", {})
    monkeypatch.setattr(transport, "_by_process_group", {})
    monkeypatch.setattr(
        transport, "PeerGroup", lambda group, kernel_issue: SimpleNamespace(host_issued=not kernel_issue)
    )
    _ulysses_a2a(monkeypatch, "sdma", 2, world=2, kernel_issue=setting)
    monkeypatch.setattr(parallel_state, "_SP", SimpleNamespace(ulysses_world_size=2))
    vae_decode._Ctx(world, halo)
    # As ulysses.begin opens a call on this rank's Ulysses group.
    transport.group_for(_Group(0, 1), usp_sdma.kernel_issued())
    assert sorted(transport._groups) == [(0, 1), (1, 2)]
    assert {g.host_issued for g in transport._groups.values()} == {setting == "off"}


def test_kernel_issue_setting_refuses_other_values(monkeypatch):
    import xfuser.envs as envs
    from xfuser.config.args import xFuserArgs
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig

    monkeypatch.setattr(envs, "_is_npu", lambda: False)
    with pytest.raises(ValueError, match="kernel_issue"):
        UlyssesA2AConfig("sdma", kernel_issue="yes")
    with pytest.raises(ValueError, match="kernel_issue"):
        xFuserArgs(model="test", ulysses_degree=8, ulysses_a2a="sdma", ulysses_sdma_kernel_issue="yes")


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
        {"ulysses_sdma_kernel_issue": "on"},
        {"ulysses_sdma_kernel_issue": True},
    ],
)
def test_sdma_tuning_options_need_the_sdma_transport(option):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="need --ulysses_a2a sdma"):
        xFuserArgs(model="test", ulysses_degree=8, **option)


@pytest.mark.parametrize("setting", ["auto", "off"])
def test_kernel_issue_auto_and_off_need_no_sdma_transport(setting):
    """auto is the default, so it must not refuse the default all-to-all; nor does off."""
    from xfuser.config.args import xFuserArgs

    assert xFuserArgs(model="test", ulysses_degree=8, ulysses_sdma_kernel_issue=setting).ulysses_a2a == "default"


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


def _ulysses_a2a(monkeypatch, mode, head_groups, overlap_qkv=False, world=8, kernel_issue="off"):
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


def test_a_module_that_runs_on_two_groups_projects_head_groups_for_either(monkeypatch, registered):
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True, world=4)
    torch.manual_seed(0)
    pipe = _pipe((_Processor("a"), False))
    attn, x = pipe.transformer.attn0, torch.randn(3, 32)
    attn.heads, attn.shared_ulysses_degree = 16, 8
    attn.to_q, attn.to_k, attn.to_v = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))

    usp_sdma.prepare(pipe, ["transformer"], cpu_offload=False)

    for world in (4, 8):
        held, alone = usp_sdma._held_for(attn, world), torch.nn.Module()
        assert usp_sdma._prepare_grouped_qkv(attn, world, alone)
        assert (
            held._xfuser_sdma_qkv_layout == alone._xfuser_sdma_qkv_layout and alone._xfuser_sdma_qkv_layout[0] == world
        )
        for g in range(len(alone._xfuser_sdma_qkv_layout[1])):
            assert torch.equal(usp_sdma._group_projection(held, x, g), usp_sdma._group_projection(alone, x, g))
    assert usp_sdma._held_for(attn, 2) is None
    assert not any("sdma" in name for name in attn.state_dict())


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


class _Block(torch.nn.Module):
    def __init__(self, processor):
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.processor, self.attn.qk_first = processor, False


@pytest.mark.parametrize(("overlap_qkv", "world"), [(True, 8), (False, 8), (True, 1)])
def test_prepare_sets_up_the_blocks_a_model_registers(monkeypatch, registered, overlap_qkv, world):
    """Each block of a registered class, after its attention: the setup sees the SDMA processor."""
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=overlap_qkv, world=world)
    monkeypatch.setattr(usp_sdma, "_BLOCKS", {})
    monkeypatch.setattr(usp_sdma, "_prepare_grouped_qkv", lambda attn, world: True)
    logged, seen = [], []
    monkeypatch.setattr(usp_sdma, "log", lambda message, **kwargs: logged.append(message))
    usp_sdma.sdma_block(_Block)(lambda block: seen.append(type(block.attn.processor)) or len(seen) == 1)
    transformer = torch.nn.Module()
    transformer.blocks = torch.nn.ModuleList([_Block(_Processor("a")), _Block(_Processor("b"))])
    # Another class, even a subclass, is not the registered one.
    transformer.other = type("Other", (_Block,), {})(_Processor("c"))
    usp_sdma.prepare(SimpleNamespace(transformer=transformer), ["transformer"], cpu_offload=False)
    if overlap_qkv and world > 1:
        assert seen == [_SdmaProcessor, _SdmaProcessor]
        # The second setup declined its block.
        assert any("transformer: 1 blocks issue the work beside their attention" in m for m in logged), logged
    else:
        assert seen == []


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


class _CountedLinear(torch.nn.Linear):
    """Counts the reads of its SDMA anchor."""

    reads = 0

    def __getattr__(self, name):
        if name == "_xfuser_sdma_anchor":
            _CountedLinear.reads += 1
        return super().__getattr__(name)


def test_a_projection_is_found_without_reading_every_registered_anchor(monkeypatch):
    """The ops look a projection up on every call: once a lookup has mapped the anchors'
    addresses, a lookup reads the anchor it finds alone, not every registered one."""
    monkeypatch.setattr(usp_sdma, "_ORDERED", [])
    modules = [_CountedLinear(4, 4) for _ in range(50)]
    for module in modules:
        usp_sdma.order(module)
    x = torch.randn(3, 4)
    anchor = usp_sdma._anchor(modules[-1])
    usp_sdma._project(x, anchor)
    monkeypatch.setattr(_CountedLinear, "reads", 0)
    for _ in range(3):
        torch.testing.assert_close(usp_sdma._project(x, anchor), modules[-1](x), rtol=0, atol=0)
    assert _CountedLinear.reads == 3


def test_a_projection_is_found_after_its_anchor_moves(monkeypatch):
    """A loader or a move may replace an anchor after a lookup mapped its address: the old address
    then finds no projection, and the new one finds the module's."""
    monkeypatch.setattr(usp_sdma, "_ORDERED", [])
    first, second = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    for module in (first, second):
        usp_sdma.order(module)
    x = torch.randn(3, 4)
    old = usp_sdma._anchor(first)
    usp_sdma._project(x, old)
    first._xfuser_sdma_anchor = torch.empty(1)
    with pytest.raises(LookupError):
        usp_sdma._project(x, old)
    torch.testing.assert_close(usp_sdma._project(x, usp_sdma._anchor(first)), first(x), rtol=0, atol=0)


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


def test_fp8_projections_take_an_input_already_quantized(monkeypatch):
    """Each head group's projection, and one ordered after a send, gives from an input's codes and row scales what it
    gives from the input, without quantizing it again."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from xfuser.model_executor.layers import fp8_per_token_linear

    quantized = []

    def quantize(x, quant_dtype):
        quantized.append(x)
        scale = x.float().abs().amax(dim=-1, keepdim=True) / 448.0
        return (x.float() / scale).to(quant_dtype), scale

    def hipb_mm(x_fp8, weight_t, *, solution_index, out_dtype, scaleA, scaleB):
        return ((x_fp8.float() * scaleA) @ (weight_t.float() * scaleB)).to(out_dtype)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_hipblaslt", lambda: SimpleNamespace(hipb_mm=hipb_mm))
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True)
    torch.manual_seed(0)
    attn = torch.nn.Module()
    attn.heads = 16
    for name in ("to_q", "to_k", "to_v"):
        setattr(attn, name, _fp8_linear(32, 32, torch.randn(32, 32), torch.rand(32)))
    assert usp_sdma._prepare_grouped_qkv(attn, 8)
    gate_up = _fp8_linear(32, 48, torch.randn(48, 32), torch.rand(48))
    usp_sdma.order(gate_up)

    x = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    codes, scales = quantize(x[0], torch.float8_e4m3fn)
    token = torch.empty(0)
    calls = [lambda x, s: usp_sdma.after(token, gate_up, x, s)]
    for g in range(2):
        anchor, out_features = getattr(attn, f"_xfuser_sdma_qkv_w{g}"), 3 * 8 * 2
        calls.append(lambda x, s, g=g: usp_sdma._group_projection(attn, x, g, s))
        calls.append(lambda x, s, a=anchor: torch.ops.xfuser.sdma_ulysses_after(token, x, a, out_features, s))
    for call in calls:
        expected = call(x, None)
        quantized.clear()
        actual = call(codes[None], scales)
        assert quantized == []
        assert actual.dtype == torch.bfloat16 and torch.equal(actual, expected)
        with FakeTensorMode(allow_non_fake_inputs=True):
            traced = call(codes[None], scales)
        assert (traced.dtype, traced.shape) == (actual.dtype, actual.shape)
    with FakeTensorMode(allow_non_fake_inputs=True):
        traced = torch.ops.xfuser.fp8_per_token_gemm(codes, gate_up.weight_fp8, gate_up.weight_scale, scales)
    assert (traced.dtype, traced.shape) == (torch.bfloat16, (5, 48))

    # The grouped attention hands them to each group's projection, and returns bf16 as from the input: FP8
    # communication dequantizes the output to the dtype it names.
    seen = []

    def staged(stages, spec, *, dtype, **kwargs):
        seen.append(dtype)
        return [produce(None if g == 0 else token) for g, _, produce in stages]

    monkeypatch.setattr(usp_sdma, "staged", staged)
    monkeypatch.setattr(usp_sdma, "_overlap_backend", lambda backend, attention_kwargs, attn: ("SDPA", None))
    monkeypatch.setattr(usp_sdma.dist, "get_world_size", lambda group: 8)
    given = dict(backend=None, attention_kwargs=None, group=None, pack=lambda qkv, world, head_dim: qkv)
    expected = usp_sdma.grouped_qkv_attention(attn, x, None, **given)
    quantized.clear()
    actual = usp_sdma.grouped_qkv_attention(attn, codes[None], None, x_scale=scales, **given)
    assert quantized == [] and seen == [torch.bfloat16] * 2
    assert len(actual) == 2 and all(torch.equal(a, e) for a, e in zip(actual, expected))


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
    _ulysses_a2a(monkeypatch, "sdma", 2, kernel_issue="on")
    assert usp_sdma.compile_mode(mode) == mode
    assert usp_sdma._call_ops()[0] is torch.ops.xfuser.sdma_ulysses_begin_kernel_issued


def test_only_the_sdma_transport_issues_by_kernel(monkeypatch):
    # The SDMA layout over the default all-to-all has no copies to issue.
    _ulysses_a2a(monkeypatch, "packed", 2, kernel_issue="on")
    assert not usp_sdma.kernel_issued()
    assert usp_sdma._call_ops()[0] is torch.ops.xfuser.sdma_ulysses_begin


@pytest.fixture
def issue_probe(monkeypatch):
    """--ulysses_sdma_kernel_issue unresolved in this process, on one rank, with what usp_sdma warns
    recorded. `install(arch, library)` stubs the transport's view of the process: `arch` the GPU's
    architecture (None: no ROCm GPU); `library` True or False, the transport library built with or
    without the KFD thunk, or the exception loading it raises. Returns the record, with the number
    of times the transport was asked (`probes`)."""
    from xfuser.core.distributed.sdma import transport

    seen = SimpleNamespace(probes=0, warnings=[])
    monkeypatch.setattr(usp_sdma, "_kernel_issue_available", None)
    monkeypatch.setattr(usp_sdma.logger, "warning", seen.warnings.append)
    monkeypatch.setattr(usp_sdma.dist, "is_initialized", lambda: False)
    probe = transport.kernel_issue_unavailable

    def counted():
        seen.probes += 1
        return probe()

    def install(arch, library):
        def load():
            if isinstance(library, Exception):
                raise library
            return SimpleNamespace(sx_kernel_issue=lambda: int(library))

        monkeypatch.setattr(transport, "kernel_issue_unavailable", counted)
        monkeypatch.setattr(transport, "available", lambda: arch is not None)
        monkeypatch.setattr(transport, "_arch", lambda: arch)
        monkeypatch.setattr(transport, "load", load)
        monkeypatch.setattr(transport, "_lib_path", "/sdma/libxdit_sdma.so")
        return seen

    return install


def _kernel_issue_warnings(seen):
    # compile_mode warns too, once per process, about the mode it picks.
    return [message for message in seen.warnings if "--ulysses_sdma_kernel_issue" in message]


_THUNK = ("/sdma/libxdit_sdma.so was built without the KFD thunk", "libhsakmt.a", "build.py")


@pytest.mark.parametrize(
    ("setting", "arch", "library", "kernel", "warned"),
    [
        ("auto", "gfx950", True, True, ()),
        ("auto", "gfx950", False, False, _THUNK),
        ("auto", "gfx90a", True, False, ("gfx90a", "XDIT_SDMA_ALLOW_UNTESTED")),
        ("auto", "gfx90a", False, False, ("gfx90a",)),
        ("auto", None, True, False, ("ROCm",)),
        # A call that creates the transport later loads it again, and raises that error then. Any
        # error: every rank must reach the gather of the reasons.
        ("auto", "gfx950", RuntimeError("hipcc is missing"), False, ("could not be loaded", "hipcc is missing")),
        ("auto", "gfx950", AttributeError("undefined symbol: sx_kernel_issue"), False, ("undefined symbol",)),
        # on and off ask nothing. With on the transport raises its error, when a call creates it,
        # where a kernel cannot issue the sends (an architecture outside its list, no thunk).
        ("on", "gfx950", True, True, ()),
        ("on", "gfx950", False, True, ()),
        ("on", "gfx90a", True, True, ()),
        ("off", "gfx950", True, False, ()),
        ("off", "gfx90a", False, False, ()),
    ],
)
def test_kernel_issue_follows_the_gpu_and_the_library(monkeypatch, issue_probe, setting, arch, library, kernel, warned):
    _ulysses_a2a(monkeypatch, "sdma", 2, kernel_issue=setting)
    seen = issue_probe(arch, library)
    # Once per process: a runtime state created again resolves nothing new.
    for _ in range(2):
        usp_sdma.resolve_kernel_issue(usp_sdma._config(), 8)
    assert seen.probes == (setting == "auto")
    assert usp_sdma.kernel_issued() is kernel
    assert usp_sdma.compile_mode("reduce-overhead") == ("reduce-overhead" if kernel else "default")
    ops = torch.ops.xfuser
    assert usp_sdma._call_ops()[0] is (ops.sdma_ulysses_begin_kernel_issued if kernel else ops.sdma_ulysses_begin)
    messages = _kernel_issue_warnings(seen)
    if warned:
        [message] = messages
        assert all(part in message for part in ("from the host", *warned)), message
    else:
        assert messages == []


@pytest.mark.parametrize(
    ("mode", "ulysses_degree", "resolved"),
    [("sdma", 8, True), ("sdma", 1, False), ("packed", 8, False), ("default", 8, False)],
)
def test_auto_is_resolved_where_sdma_sends_run_and_host_issued_until_then(
    monkeypatch, issue_probe, mode, ulysses_degree, resolved
):
    """One Ulysses rank makes no SDMA call, so it does not load (or build) the library to ask."""
    _ulysses_a2a(monkeypatch, mode, 2, kernel_issue="auto")
    seen = issue_probe("gfx950", True)
    assert not usp_sdma.kernel_issued()
    usp_sdma.resolve_kernel_issue(usp_sdma._config(), ulysses_degree)
    assert seen.probes == int(resolved)
    assert usp_sdma.kernel_issued() is resolved


@pytest.mark.parametrize(
    ("library", "others", "kernel", "named"),
    [
        (True, [None, None, None], True, None),
        (True, [None, "an old library", None], False, "rank 2: an old library"),
        (True, ["an old library"] * 3, False, "ranks 1, 2, 3: an old library"),
        # This rank's own reason goes into the gather too.
        (False, [None, None, None], False, "rank 0: /sdma/libxdit_sdma.so was built without the KFD thunk"),
    ],
)
def test_every_rank_issues_its_sends_the_same_way(monkeypatch, issue_probe, library, others, kernel, named):
    """Under auto, one rank whose sends a kernel cannot issue sends every rank's from the host."""
    _ulysses_a2a(monkeypatch, "sdma", 2, kernel_issue="auto")
    seen = issue_probe("gfx950", library)
    monkeypatch.setattr(usp_sdma.dist, "is_initialized", lambda: True)
    world = SimpleNamespace(world_size=1 + len(others), cpu_group=object())
    monkeypatch.setattr(usp_sdma, "get_world_group", lambda: world)
    groups = []

    def all_gather_object(out, mine, group=None):
        groups.append(group)
        out[:] = [mine, *others]

    monkeypatch.setattr(usp_sdma.dist, "all_gather_object", all_gather_object)
    usp_sdma.resolve_kernel_issue(usp_sdma._config(), 8)
    # On gloo: on the default group the gather would set up a device communicator and its memory.
    assert groups == [world.cpu_group]
    assert usp_sdma.kernel_issued() is kernel
    messages = _kernel_issue_warnings(seen)
    if named is None:
        assert messages == []
    else:
        [message] = messages
        assert named in message, message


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
    _ulysses_a2a(monkeypatch, "sdma", 2, overlap_qkv=True, kernel_issue="on")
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
