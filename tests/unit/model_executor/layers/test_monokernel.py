"""--pre_attention_monokernel: its resolution against --attention_a2a and --attention_a2a_hadamard, the INT8
conversion's Q/K/V fusion, and the monokernel op's host-side inputs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import monokernel


def test_monokernel_implies_attention_a2a_auto_unless_a_profile_is_given():
    from xfuser.config.args import xFuserArgs

    common = dict(model="test", ulysses_degree=8, attention_backend="aiter_fp8", gemm_quantization="fp6")
    assert xFuserArgs(pre_attention_monokernel=True, **common).attention_a2a == "auto"
    assert xFuserArgs(pre_attention_monokernel=True, attention_a2a="e4m3-e4m3", **common).attention_a2a == "e4m3-e4m3"
    assert xFuserArgs(**common).attention_a2a == "none"


def test_monokernel_has_the_attention_a2a_requirements():
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="--attention_a2a requires --ulysses_degree"):
        xFuserArgs(model="test", attention_backend="aiter_fp8", pre_attention_monokernel=True)


_INT8_MONOKERNEL = dict(
    model="test",
    ulysses_degree=8,
    attention_backend="aiter_i8fp8",
    gemm_quantization="int8",
    pre_attention_monokernel=True,
)


@pytest.mark.parametrize(("hadamard", "placement"), [("auto", "none"), ("preprocess", "preprocess")])
def test_monokernel_takes_the_recipes_hadamard_or_preprocess(hadamard, placement):
    from xfuser.config.args import xFuserArgs

    runtime = xFuserArgs(attention_a2a_hadamard=hadamard, **_INT8_MONOKERNEL)._build_runtime_config()

    assert runtime.attention_a2a.resolve_for_backend("aiter_i8fp8").hadamard_placement == placement


@pytest.mark.parametrize("hadamard", ["transport", "epilogue", "none"])
def test_monokernel_refuses_the_other_hadamard_placements(hadamard):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(
        ValueError, match=f"--pre_attention_monokernel takes --attention_a2a_hadamard auto .* got {hadamard}"
    ):
        xFuserArgs(attention_a2a_hadamard=hadamard, **_INT8_MONOKERNEL)


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (dict(enable_sequential_cpu_offload=True), "outside the layers' offload hooks"),
        (dict(enable_model_cpu_offload=True), "--enable_model_cpu_offload: it keeps each layer's packed column"),
        (dict(enable_group_cpu_offload=True), "--enable_group_cpu_offload: it keeps each layer's packed column"),
        (dict(fully_shard_degree=2), "--fully_shard_degree > 1: it keeps each layer's packed column"),
    ],
)
def test_monokernel_refuses_the_modes_that_move_its_parameters(option, message):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match=message):
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            attention_backend="aiter_fp8",
            gemm_quantization="fp6",
            pre_attention_monokernel=True,
            **option,
        )


@pytest.mark.parametrize("gemm", [None, "fp8", "fp4", "low=fp4,high=fp6"])
def test_monokernel_refuses_gemms_without_its_host(gemm):
    """Tiered GEMMs too: their FP4 adapter does not fuse Q/K/V, so no self-attention would run it."""
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError) as error:
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            attention_backend="aiter_fp8",
            gemm_quantization=gemm,
            pre_attention_monokernel=True,
        )

    assert str(error.value).startswith(
        "--pre_attention_monokernel runs on AITER's INT8 or MXFP6 GEMM in every self-attention: use "
        "--gemm_quantization int8 or fp6, got "
    )
    assert str(error.value).endswith(
        "Attention A2A runs other GEMMs: drop --pre_attention_monokernel and keep --attention_a2a auto"
    )


@pytest.mark.parametrize(
    ("backends", "message"),
    [
        (dict(attention_backend="aiter_fp8_sol"), "aiter_fp8_sol: Sol-Attn routes on Attention A2A's input hop"),
        (dict(attention_backend="aiter_i8fp8_sol"), "aiter_i8fp8_sol: Sol-Attn routes on Attention A2A's input hop"),
        (
            dict(attention_backend="aiter_mxfp4_sparge", attention_a2a_output="mori"),
            "aiter_mxfp4_sparge: it has no Attention A2A input recipe for the monokernel to write. "
            "Attention A2A serves only its output",
        ),
        (dict(attention_backend="aiter_mxfp4_sparge"), "aiter_mxfp4_sparge: it has no Attention A2A input recipe"),
        (dict(attention_backend="aiter_mxfp6_sol"), "aiter_mxfp6_sol: Sol-Attn routes on Attention A2A's input hop"),
        (
            dict(
                use_hybrid_attn_schedule=True,
                hybrid_attn_high_precision_backend="aiter_i8fp8",
                hybrid_attn_low_precision_backend="aiter_fp8_sol",
            ),
            "aiter_fp8_sol: Sol-Attn routes",
        ),
    ],
)
def test_monokernel_refuses_backends_it_does_not_run(backends, message):
    """On every scheduled step, with or without the output hop."""
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="--pre_attention_monokernel does not run attention backend " + message):
        xFuserArgs(model="test", ulysses_degree=8, gemm_quantization="fp6", pre_attention_monokernel=True, **backends)


@pytest.fixture
def refusal(monkeypatch):
    """``monokernel_refusal`` on 8 ranks, against an AITER check that refuses with ``refusal.reason``."""
    from xfuser.core import distributed

    asked = []

    def unsupported(**kwargs):
        asked.append(kwargs)
        return state.reason

    state = SimpleNamespace(reason=None, asked=asked)
    module = SimpleNamespace(pre_attention_monokernel_unsupported=unsupported, PrepSpec=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.pre_attention_monokernel", module)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: 8)
    monkeypatch.setattr(monokernel, "_direct_valid_kv_len", lambda valid_kv_len, rows, world: valid_kv_len)
    monokernel._aiter_refusal.cache_clear()
    yield state
    monokernel._aiter_refusal.cache_clear()


def _require(rows=9472, sol_recipe=None):
    monokernel.require_monokernel(
        rows, 5120, 40, "rms_across_heads", "interleaved", True, True, 1e-6, 75600, "mxfp6-mxfp6", "a6w6", sol_recipe
    )


def test_monokernel_asks_aiter_once_per_configuration(refusal):
    _require()
    _require()

    (asked,) = refusal.asked
    assert asked == dict(
        world_size=8,
        rows=9472,
        K=5120,
        heads=40,
        profile="mxfp6-mxfp6",
        gemm="a6w6",
        prep=dict(norm="rms_across_heads", rope="interleaved", bias=True, hadamard=True, eps=1e-6),
        valid_kv_len=75600,
    )


def test_monokernel_raises_aiters_reason(refusal):
    refusal.reason = "tiled mxfp6 K needs rows per rank divisible by 128"

    with pytest.raises(RuntimeError) as error:
        _require(rows=4728)

    assert str(error.value) == (
        "--pre_attention_monokernel cannot run this self-attention: AITER refuses 4728 rows per rank on profile "
        "mxfp6-mxfp6 with the a6w6 host: tiled mxfp6 K needs rows per rank divisible by 128. "
        "Attention A2A runs it: drop --pre_attention_monokernel and keep --attention_a2a auto"
    )


def test_monokernel_raises_on_sol_attention_without_asking_aiter(refusal):
    with pytest.raises(RuntimeError, match=r"Sol-Attn \(fp8\) routes on Attention A2A's input hop"):
        _require(sol_recipe="fp8")

    assert refusal.asked == []


@pytest.mark.parametrize("dynamic", [None, True])
def test_monokernel_check_is_a_constant_of_the_compiled_graph(refusal, dynamic):
    """Dynamo asks once per row count while tracing, with no graph break, also where it traces the
    rows symbolically; the check's imports and environment reads stay out of the graph. A refused
    shape raises AITER's reason from the compiled call."""
    from torch._dynamo.utils import counters

    def unsupported(**kwargs):
        refusal.asked.append(kwargs)
        return None if kwargs["rows"] % 128 == 0 else "rows per rank not divisible by 128"

    sys.modules["aiter.ops.flydsl.pre_attention_monokernel"].pre_attention_monokernel_unsupported = unsupported

    def attend(hidden_states):
        monokernel.require_monokernel(
            hidden_states.numel() // 64,
            64,
            4,
            "rms_across_heads",
            "interleaved",
            True,
            True,
            1e-6,
            None,
            "mxfp6-mxfp6",
            "a6w6",
            None,
        )
        return hidden_states + 1

    torch._dynamo.reset()
    counters.clear()
    try:
        compiled = torch.compile(attend, backend="eager", dynamic=dynamic, fullgraph=True)
        for rows in (128, 256, 128):
            assert torch.equal(compiled(torch.zeros(rows, 64)), torch.ones(rows, 64))
        assert counters["stats"]["unique_graphs"] == 2
        with pytest.raises(RuntimeError, match="AITER refuses 100 rows per rank"):
            torch.compile(attend, backend="eager", dynamic=dynamic)(torch.zeros(100, 64))
    finally:
        torch._dynamo.reset()
    assert [asked["rows"] for asked in refusal.asked] == [128, 256, 100]


def test_shutdown_closes_every_session_and_drops_the_columns(monkeypatch):
    closed = []

    class Session:
        def __init__(self, name, error=None):
            self.name, self.error = name, error

        def close(self):
            closed.append(self.name)
            if self.error is not None:
                raise self.error

    sessions = {"a": Session("a", ValueError("window")), "b": Session("b")}
    monkeypatch.setattr(monokernel, "_SESSIONS", sessions)
    monkeypatch.setattr(monokernel, "_POST_SESSIONS", {"post": Session("post")})
    monkeypatch.setattr(monokernel, "_COLUMNS", {"key": torch.zeros(1)})

    with pytest.raises(RuntimeError, match="failed to close a monokernel session") as error:
        monokernel.shutdown_monokernel()

    assert closed == ["a", "b", "post"] and isinstance(error.value.__cause__, ValueError)
    assert monokernel._SESSIONS == {} and monokernel._POST_SESSIONS == {}
    assert monokernel._COLUMNS == {}
    monokernel.shutdown_monokernel()
    assert closed == ["a", "b", "post"]


_FP6_MONOKERNEL = dict(
    model="test",
    ulysses_degree=8,
    attention_backend="aiter_fp8",
    gemm_quantization="fp6",
    pre_attention_monokernel=True,
)


def test_post_attention_monokernel_and_the_text_kv_cache_reach_the_runtime_config():
    from xfuser.config.args import xFuserArgs

    runtime = xFuserArgs(post_attention_monokernel=True, text_kv_cache=True, **_FP6_MONOKERNEL)._build_runtime_config()

    assert runtime.post_attention_monokernel and runtime.text_kv_cache


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(pre_attention_monokernel=False), "--post_attention_monokernel requires --pre_attention_monokernel"),
        (dict(attention_a2a_output="mori"), "does not take --attention_a2a_output"),
        (dict(enable_sequential_cpu_offload=True), "does not support --enable_sequential_cpu_offload"),
    ],
)
def test_post_attention_monokernel_requirements(change, message):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match=message):
        xFuserArgs(post_attention_monokernel=True, **{**_FP6_MONOKERNEL, **change})


def test_post_attention_monokernel_refuses_a_gemm_format_without_a_host(monkeypatch):
    """Its own check, whatever --pre_attention_monokernel takes: another format would pick the A6W6 host."""
    from xfuser.config.args import xFuserArgs

    monkeypatch.setattr(xFuserArgs, "_validate_pre_attention_monokernel", lambda self: None)
    options = {**_FP6_MONOKERNEL, "gemm_quantization": "fp4"}
    with pytest.raises(ValueError, match="--post_attention_monokernel requires --gemm_quantization fp6 or int8"):
        xFuserArgs(post_attention_monokernel=True, **options)


@pytest.mark.parametrize(("gemm_quantization", "gemm"), [("fp6", "a6w6"), ("int8", "int8")])
def test_the_gemm_format_picks_the_post_attention_host(gemm_quantization, gemm):
    from xfuser.config.args import xFuserArgs

    options = {**_FP6_MONOKERNEL, "gemm_quantization": gemm_quantization}
    runtime = xFuserArgs(post_attention_monokernel=True, **options)._build_runtime_config()

    assert runtime.post_attention_monokernel and runtime.post_attention_gemm == gemm


def test_text_kv_cache_requires_the_post_attention_monokernel():
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="--text_kv_cache requires --post_attention_monokernel"):
        xFuserArgs(text_kv_cache=True, **_FP6_MONOKERNEL)


def test_post_attention_monokernel_fails_fast_without_aiters_monokernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.post_attention_monokernel", None)

    with pytest.raises(RuntimeError, match="needs AITER's post-attention monokernel"):
        monokernel.require_post_attention_monokernel()


def _post_attention_aiter(monkeypatch, gemm="a6w6", gemms=None, **missing):
    """AITER's post-attention stack on the ``gemm`` host as stubs, without the functions named in ``missing``; its
    session lists ``gemms`` where given."""
    for name, functions in monokernel._POST_ATTENTION_AITER[gemm]:
        stubs = {function: lambda **_: None for function in functions if function not in missing}
        if gemms is not None:
            stubs["GEMMS"] = gemms
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**stubs))


def test_post_attention_monokernel_checks_everything_it_calls_in_aiter(monkeypatch):
    _post_attention_aiter(monkeypatch)
    monokernel.require_post_attention_monokernel()

    _post_attention_aiter(monkeypatch, norm_quant=True)
    with pytest.raises(RuntimeError, match="aiter.ops.flydsl.a6w6_host_ops lacks norm_quant"):
        monokernel.require_post_attention_monokernel()

    _post_attention_aiter(monkeypatch, host_weight_order=True)
    with pytest.raises(RuntimeError, match="aiter.ops.flydsl.pre_attention_monokernel lacks host_weight_order"):
        monokernel.require_post_attention_monokernel()


def test_post_attention_monokernel_on_int8_needs_an_aiter_that_runs_it(monkeypatch):
    """An AITER from before the INT8 host has no int8_host_ops, and one whose session lists no GEMMS runs MXFP6 only."""
    _post_attention_aiter(monkeypatch, "int8", gemms=("a6w6", "int8"))
    monokernel.require_post_attention_monokernel("int8")

    _post_attention_aiter(monkeypatch, "int8")
    with pytest.raises(RuntimeError, match="post_attention_monokernel runs a6w6, not int8"):
        monokernel.require_post_attention_monokernel("int8")

    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.int8_host_ops", None)
    with pytest.raises(RuntimeError, match="needs AITER's post-attention monokernel and INT8 host ops"):
        monokernel.require_post_attention_monokernel("int8")


def test_every_rank_raises_where_one_rank_lacks_the_post_attention_stack(monkeypatch):
    """This rank has the stack and its peer does not: both raise, rather than this one waiting for the peer."""
    import torch.distributed as dist

    _post_attention_aiter(monkeypatch)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    def all_gather_object(out, error, group=None):
        out[:] = [error, "aiter.ops.flydsl.a6w6_host_ops lacks norm_quant"]

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)

    with pytest.raises(RuntimeError, match="rank 1: aiter.ops.flydsl.a6w6_host_ops lacks norm_quant"):
        monokernel.require_post_attention_monokernel()


def test_post_attention_session_is_refused_before_it_is_built(monkeypatch):
    from xfuser.core import distributed

    asked = []

    def unsupported(**shape):
        asked.append(shape)
        return "rows per rank must be a positive multiple of 256, got 9344"

    def build(**_):
        raise AssertionError("a refused session is not built")

    aiter = SimpleNamespace(PostAttentionMonokernel=build, post_attention_monokernel_unsupported=unsupported)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.post_attention_monokernel", aiter)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda: object())
    monkeypatch.setattr(distributed, "get_ulysses_parallel_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: 8)
    monkeypatch.setattr(monokernel, "_POST_SESSIONS", {})

    with pytest.raises(RuntimeError, match="refuses 9344 rows per rank.*multiple of 256, got 9344"):
        monokernel._post_session(9344, 5, 5120, "a6w6")
    with pytest.raises(RuntimeError, match="on the int8 host"):
        monokernel._post_session(9344, 5, 5120, "int8")

    # The A6W6 session of an AITER from before the INT8 host takes no gemm.
    shape = dict(world_size=8, rows=9344, heads_local=5, out_features=5120)
    assert asked == [shape, {**shape, "gemm": "int8"}]
    assert monokernel._POST_SESSIONS == {}


class _StubInt8Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, host_layout=False):
        super().__init__()
        self.out_features = out_features
        self.host_layout = host_layout

    def load_and_quantize_weights(self, weight, bias=None, *, device=None):
        self.quantized = weight


def test_int8_conversion_fuses_wan_self_attention_qkv(monkeypatch):
    """Cross-attention keeps its projections."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import aiter_int8_linear

    shapes = SimpleNamespace(supports_4wave_int8_shape=lambda m, n, k: True)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave", shapes)
    monkeypatch.setattr(aiter_int8_linear, "xFuserAiterInt8Linear", _StubInt8Linear)
    block = torch.nn.Module()
    block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)

    runner_utils.quantize_linear_layers_to_aiter_int8(block, fuse_qkv=True)

    assert not hasattr(block.attn1, "to_q")
    assert isinstance(block.attn1.to_qkv, _StubInt8Linear) and block.attn1.to_qkv.out_features == 384
    assert isinstance(block.attn2.to_q, _StubInt8Linear)
    assert not hasattr(block.attn2, "to_qkv")


@pytest.mark.parametrize("post_attention", [False, True])
def test_int8_conversion_prepares_the_post_attention_projections_for_the_host(monkeypatch, post_attention):
    """--post_attention_monokernel runs the output projections, the cross-attention's Q and the FFN on the INT8
    host; the cross-attention's K and V keep the plain GEMM."""
    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.core.utils import runner_utils
    from xfuser.model_executor.layers import aiter_int8_linear

    shapes = SimpleNamespace(supports_4wave_int8_shape=lambda m, n, k: True)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave", shapes)
    monkeypatch.setattr(aiter_int8_linear, "xFuserAiterInt8Linear", _StubInt8Linear)
    block = torch.nn.Module()
    block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)
    block.ffn = FeedForward(128, inner_dim=256, activation_fn="gelu-approximate")

    runner_utils.quantize_linear_layers_to_aiter_int8(block, fuse_qkv=True, post_attention=post_attention)

    host = [block.attn1.to_out[0], block.attn2.to_q, block.attn2.to_out[0], block.ffn.net[0].proj, block.ffn.net[2]]
    assert [layer.host_layout for layer in host] == [post_attention] * 5
    assert not any(layer.host_layout for layer in (block.attn1.to_qkv, block.attn2.to_k, block.attn2.to_v))


def test_monokernel_fails_fast_without_aiters_monokernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.pre_attention_monokernel", None)
    monokernel.monokernel_profiles.cache_clear()
    try:
        assert monokernel.monokernel_profiles() == ()
        with pytest.raises(RuntimeError, match="needs AITER's pre-attention monokernel"):
            monokernel.require_pre_attention_monokernel()
    finally:
        monokernel.monokernel_profiles.cache_clear()


def test_session_runs_on_xdits_ulysses_group(monkeypatch):
    """xDiT makes the Ulysses group; yunchang's PROCESS_GROUP is only set where its attention layer
    is built, which the monokernel path is not."""
    from xfuser.core import distributed

    group, made = object(), {}

    class Session:
        def __init__(self, **kwargs):
            made.update(kwargs)

    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.pre_attention_monokernel", SimpleNamespace(PreAttentionMonokernel=Session)
    )
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda: group)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_rank", lambda: 3)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: 8)
    monkeypatch.setattr(monokernel, "_SESSIONS", {})

    session = monokernel._session(256, 5120, 40, "prep", "e4m3-e4m3", 75600, "a6w6")

    assert made["group"] is group and made["rank"] == 3 and made["world_size"] == 8
    assert monokernel._session(256, 5120, 40, "prep", "e4m3-e4m3", 75600, "a6w6") is session
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda: object())
    assert monokernel._session(256, 5120, 40, "prep", "e4m3-e4m3", 75600, "a6w6") is not session


def test_post_attention_session_runs_on_xdits_ulysses_group(monkeypatch):
    """AITER's session gets xDiT's Ulysses group and this rank's place in it, once per shape, and each call gets
    the attention output, the projection's packed weight, its bias in FP32, and the residual and gate."""
    from xfuser.core import distributed
    from xfuser.core.distributed import attention_a2a

    group, made, calls = object(), [], []
    rows, heads, world, n = 256, 16, 8, 8
    attention = torch.rand(1, world * rows, heads // world, monokernel.HEAD_DIM).to(torch.bfloat16)

    class Session:
        def __init__(self, **kwargs):
            made.append(kwargs)

        def __call__(self, *args):
            calls.append(args)
            return torch.zeros(rows, n, dtype=torch.bfloat16)

    aiter = SimpleNamespace(PostAttentionMonokernel=Session, post_attention_monokernel_unsupported=lambda **_: None)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.post_attention_monokernel", aiter)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda: group)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_rank", lambda: 3)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: world)
    monkeypatch.setattr(monokernel, "_POST_SESSIONS", {})
    monkeypatch.setattr(monokernel, "_attention_inputs", lambda *args: (None, None, None, (None,) * 3, world))
    monkeypatch.setattr(attention_a2a, "launch_attention_a2a_packed", lambda *args: attention)
    t = torch.zeros(4)
    out_weight, out_scale, out_bias = torch.zeros(2), torch.zeros(3), torch.rand(n)
    residual, gate = torch.rand(1, rows, n).to(torch.bfloat16), torch.rand(1, 1, n).to(torch.bfloat16)

    def project(**epilogue):
        return torch.ops.xfuser.monokernel_attention_projected(
            torch.zeros(rows, 8),
            t,
            t,
            t,
            [t],
            None,
            heads,
            "rms_across_heads",
            "interleaved",
            False,
            1e-6,
            None,
            "e4m3-e4m3",
            "a6w6",
            out_weight,
            out_scale,
            out_bias,
            **epilogue,
        )

    assert project().shape == (1, rows, n)
    project(out_residual=residual, out_gate=gate)

    (kwargs,) = made
    assert kwargs == dict(rank=3, world_size=world, rows=rows, heads_local=heads // world, out_features=n, group=group)
    (got, weight, weight_scale, bias, no_residual, no_gate), (_, _, _, bias2, got_residual, got_gate) = calls
    assert torch.equal(got, attention) and weight is out_weight and weight_scale is out_scale
    assert bias is out_bias and bias2 is out_bias
    assert no_residual is None and no_gate is None
    assert torch.equal(got_residual, residual.reshape(rows, n)) and got_gate.dtype == torch.float32
    assert torch.equal(got_gate, gate.float().reshape(-1))


def test_post_attention_session_takes_int8s_scales_and_bias_as_one_operand(monkeypatch):
    """On the INT8 host the session is built for it, apart from a MXFP6 one of the same shape, and a call gets
    the projection's columns and no bias."""
    from xfuser.core import distributed
    from xfuser.core.distributed import attention_a2a

    made, calls = [], []
    rows, heads, world, n = 256, 16, 8, 8

    class Session:
        def __init__(self, **kwargs):
            made.append(kwargs.get("gemm", "a6w6"))

        def __call__(self, *args):
            calls.append(args)
            return torch.zeros(rows, n, dtype=torch.bfloat16)

    aiter = SimpleNamespace(PostAttentionMonokernel=Session, post_attention_monokernel_unsupported=lambda **_: None)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.post_attention_monokernel", aiter)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda group=object(): group)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_rank", lambda: 3)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: world)
    monkeypatch.setattr(monokernel, "_POST_SESSIONS", {})
    monkeypatch.setattr(monokernel, "_attention_inputs", lambda *args: (None, None, None, (None,) * 3, world))
    attention = torch.zeros(1, world * rows, heads // world, monokernel.HEAD_DIM, dtype=torch.bfloat16)
    monkeypatch.setattr(attention_a2a, "launch_attention_a2a_packed", lambda *args: attention)
    linear = SimpleNamespace(weight_int8=torch.zeros(n, 4, dtype=torch.int8), columns_host=torch.rand(2 * n))
    t = torch.zeros(4)
    fixed = (torch.zeros(rows, 8), t, t, t, [t], None, heads, "rms_across_heads", "interleaved", False, 1e-6)

    operands = monokernel.output_projection_operands(linear, "int8")
    out = torch.ops.xfuser.monokernel_attention_projected(*fixed, None, "e4m3-e4m3", "int8", *operands, out_gemm="int8")
    monokernel._post_session(rows, heads // world, n, "a6w6")

    assert out.shape == (1, rows, n) and made == ["int8", "a6w6"]
    ((_, weight, columns, bias, residual, gate),) = calls
    assert weight is linear.weight_int8 and columns is linear.columns_host
    assert bias is None and residual is None and gate is None


def test_rope_tables_keep_one_value_per_rotation_pair():
    cos = torch.arange(16, dtype=torch.float32).reshape(1, 2, 1, 8)
    sin = -cos

    tables = monokernel.rope_tables(cos, sin, head_dim=8)

    assert tables.shape == (2, 8)
    assert torch.equal(tables[:, :4], cos.reshape(2, 8)[:, 0::2])
    assert torch.equal(tables[:, 4:], sin.reshape(2, 8)[:, 1::2])


@pytest.mark.parametrize("gemm", ["int8", "a6w6"])
def test_columns_give_the_spec_scales_biases_and_each_roles_vectors(monkeypatch, gemm):
    """INT8 scales its columns in the epilogue; the A6W6 host's MFMA applies the block scales,
    so its operand holds none. Q's and K's vectors split by the spec's column names, and the
    packed operand is kept."""
    monkeypatch.setattr(monokernel, "_COLUMNS", {})
    calls = []

    class Spec:
        columns = ("weight", "shift")

        def pack_columns(self, scales, bias, roles, heads, n=None):
            calls.append((scales, bias, roles, heads, n))
            return torch.zeros(1)

    heads = 2
    width = 3 * heads * monokernel.HEAD_DIM
    weight_scale, bias = torch.rand(width), torch.rand(width)
    vectors = [torch.rand(heads * monokernel.HEAD_DIM) for _ in range(4)]  # Q's, then K's
    spec = Spec()

    packed = monokernel._columns(spec, weight_scale, bias, vectors, heads, gemm)

    assert monokernel._columns(spec, weight_scale, bias, vectors, heads, gemm) is packed
    ((scales, passed_bias, roles, passed_heads, n),) = calls
    if gemm == "a6w6":
        assert scales is None and n == width
    else:
        assert scales is weight_scale
    assert passed_bias is bias and passed_heads == heads
    assert [{name: id(t) for name, t in role.items()} for role in roles] == [
        {"weight": id(vectors[0]), "shift": id(vectors[1])},
        {"weight": id(vectors[2]), "shift": id(vectors[3])},
    ]
