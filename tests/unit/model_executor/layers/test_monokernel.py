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


@pytest.mark.parametrize("gemm", ["int8", "fp6", "fp4", "low=fp4,high=fp6"])
def test_monokernel_runs_on_each_host_gemm(gemm):
    """The FP4/FP6 pair too: each of its tiers has a host."""
    from xfuser.config.args import xFuserArgs

    args = xFuserArgs(
        model="test",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization=gemm,
        pre_attention_monokernel=True,
    )

    assert args.pre_attention_monokernel and args.attention_a2a == "auto"


@pytest.mark.parametrize("gemm", [None, "fp8", "a6w4", "low=fp4,high=fp8", "low=fp4,high=a6w4"])
def test_monokernel_refuses_gemms_without_its_host(gemm):
    """Pairs too, where one tier's GEMM has no host."""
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
        "--pre_attention_monokernel runs on AITER's INT8, MXFP6 or MXFP4 GEMMs in every self-attention: "
        "use --gemm_quantization int8, fp6, fp4 or low=fp4,high=fp6, got "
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
            dict(attention_backend="aiter_mxfp6_sol", attention_a2a_output="mori"),
            "aiter_mxfp6_sol: it has no Attention A2A input recipe for the monokernel to write. "
            "Attention A2A serves only its output",
        ),
        (dict(attention_backend="aiter_mxfp6_sol"), "aiter_mxfp6_sol: it has no Attention A2A input recipe"),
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
    monkeypatch.setattr(monokernel, "_BIASES", {"key": torch.zeros(1)})

    with pytest.raises(RuntimeError, match="failed to close a monokernel session") as error:
        monokernel.shutdown_monokernel()

    assert closed == ["a", "b", "post"] and isinstance(error.value.__cause__, ValueError)
    assert monokernel._SESSIONS == {} and monokernel._POST_SESSIONS == {}
    assert monokernel._COLUMNS == {} and monokernel._BIASES == {}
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
        (dict(gemm_quantization="int8"), "--post_attention_monokernel requires --gemm_quantization fp6"),
        (dict(attention_a2a_output="mori"), "does not take --attention_a2a_output"),
        (dict(enable_sequential_cpu_offload=True), "does not support --enable_sequential_cpu_offload"),
    ],
)
def test_post_attention_monokernel_requirements(change, message):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match=message):
        xFuserArgs(post_attention_monokernel=True, **{**_FP6_MONOKERNEL, **change})


@pytest.mark.parametrize("gemm_quantization", ["fp4", "low=fp4,high=fp6"])
def test_post_attention_monokernel_takes_mxfp4_gemms(gemm_quantization):
    """Their MXFP4 projections run on the A4W4 host, the MXFP6 ones on the A6W6 host."""
    from xfuser.config.args import xFuserArgs

    config = {**_FP6_MONOKERNEL, "gemm_quantization": gemm_quantization}
    runtime = xFuserArgs(post_attention_monokernel=True, **config)._build_runtime_config()

    assert runtime.post_attention_monokernel


def test_post_attention_monokernel_requires_aiters_stack_on_each_host_gemm(monkeypatch):
    flydsl = "aiter.ops.flydsl"
    monkeypatch.setitem(sys.modules, f"{flydsl}.post_attention_monokernel", SimpleNamespace(GEMMS=("a6w6",)))
    monkeypatch.setitem(sys.modules, f"{flydsl}.a6w6_host_ops", SimpleNamespace())
    monkeypatch.setitem(sys.modules, f"{flydsl}.a4w4_host_ops", SimpleNamespace())
    monokernel.require_post_attention_monokernel(("a6w6",))

    with pytest.raises(RuntimeError, match="on a4w4; the installed AITER's runs a6w6"):
        monokernel.require_post_attention_monokernel(("a4w4", "a6w6"))

    monkeypatch.setitem(sys.modules, f"{flydsl}.a4w4_host_ops", None)
    with pytest.raises(RuntimeError, match=r"post-attention monokernel \(.*aiter\.ops\.flydsl\.a4w4_host_ops\)"):
        monokernel.require_post_attention_monokernel(("a4w4",))


def test_post_attention_monokernel_runs_mxfp6_on_an_aiter_without_the_a4w4_host(monkeypatch):
    """AITER's session before the A4W4 host has no GEMMS: MXFP6 runs on it, MXFP4 is refused with the reason."""
    flydsl = "aiter.ops.flydsl"
    monkeypatch.setitem(sys.modules, f"{flydsl}.post_attention_monokernel", SimpleNamespace())
    monkeypatch.setitem(sys.modules, f"{flydsl}.a6w6_host_ops", SimpleNamespace())
    monkeypatch.setitem(sys.modules, f"{flydsl}.a4w4_host_ops", SimpleNamespace())
    monokernel.require_post_attention_monokernel()

    with pytest.raises(RuntimeError, match="on a4w4; the installed AITER's runs a6w6$"):
        monokernel.require_post_attention_monokernel(("a4w4", "a6w6"))


def test_text_kv_cache_requires_the_post_attention_monokernel():
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="--text_kv_cache requires --post_attention_monokernel"):
        xFuserArgs(text_kv_cache=True, **_FP6_MONOKERNEL)


def test_post_attention_monokernel_fails_fast_without_aiters_monokernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.post_attention_monokernel", None)

    with pytest.raises(RuntimeError, match="needs AITER's post-attention monokernel"):
        monokernel.require_post_attention_monokernel()


class _StubInt8Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self.out_features = out_features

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


@pytest.mark.parametrize("out_gemm", ["a6w6", "a4w4"])
def test_post_attention_session_runs_on_xdits_ulysses_group(monkeypatch, out_gemm):
    """AITER's session gets xDiT's Ulysses group and this rank's place in it, once per shape and host GEMM, and
    each call gets the attention output, the projection's packed weight, its bias in FP32, and the residual and
    gate."""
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

    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.post_attention_monokernel", SimpleNamespace(PostAttentionMonokernel=Session)
    )
    monkeypatch.setattr(distributed, "get_ulysses_parallel_group", lambda: group)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_rank", lambda: 3)
    monkeypatch.setattr(distributed, "get_ulysses_parallel_world_size", lambda: world)
    monkeypatch.setattr(monokernel, "_POST_SESSIONS", {})
    monkeypatch.setattr(monokernel, "_BIASES", {})
    monkeypatch.setattr(monokernel, "_attention_inputs", lambda *args: (None, None, None, (None,) * 3, world))
    monkeypatch.setattr(attention_a2a, "launch_attention_a2a_packed", lambda *args: attention)
    t = torch.zeros(4)
    out_weight, out_scale, out_bias = torch.zeros(2), torch.zeros(3), torch.rand(n).to(torch.bfloat16)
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
            out_gemm=out_gemm,
        )

    assert project().shape == (1, rows, n)
    project(out_residual=residual, out_gate=gate)

    (kwargs,) = made
    # The A6W6 session gets no gemm, which an AITER that predates the A4W4 host does not take.
    assert kwargs == dict(
        rank=3,
        world_size=world,
        rows=rows,
        heads_local=heads // world,
        out_features=n,
        group=group,
        **({} if out_gemm == "a6w6" else {"gemm": out_gemm}),
    )
    (got, weight, weight_scale, bias, no_residual, no_gate), (_, _, _, bias2, got_residual, got_gate) = calls
    assert torch.equal(got, attention) and weight is out_weight and weight_scale is out_scale
    assert bias.dtype == torch.float32 and torch.equal(bias, out_bias.float()) and bias2 is bias
    assert no_residual is None and no_gate is None
    assert torch.equal(got_residual, residual.reshape(rows, n)) and got_gate.dtype == torch.float32
    assert torch.equal(got_gate, gate.float().reshape(-1))


def test_rope_tables_keep_one_value_per_rotation_pair():
    cos = torch.arange(16, dtype=torch.float32).reshape(1, 2, 1, 8)
    sin = -cos

    tables = monokernel.rope_tables(cos, sin, head_dim=8)

    assert tables.shape == (2, 8)
    assert torch.equal(tables[:, :4], cos.reshape(2, 8)[:, 0::2])
    assert torch.equal(tables[:, 4:], sin.reshape(2, 8)[:, 1::2])


@pytest.mark.parametrize("gemm", ["int8", "a6w6", "a4w4"])
def test_columns_give_the_spec_scales_biases_and_each_roles_vectors(monkeypatch, gemm):
    """INT8 scales its columns in the epilogue; the MX hosts' MFMA applies the block scales,
    so their operand holds none. Q's and K's vectors split by the spec's column names, and the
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
    if gemm != "int8":
        assert scales is None and n == width
    else:
        assert scales is weight_scale
    assert passed_bias is bias and passed_heads == heads
    assert [{name: id(t) for name, t in role.items()} for role in roles] == [
        {"weight": id(vectors[0]), "shift": id(vectors[1])},
        {"weight": id(vectors[2]), "shift": id(vectors[3])},
    ]


def test_a4w4_activations_quantize_as_the_mxfp4_linear_does(monkeypatch):
    """Per-1x32 with shuffled scales, as the A4W4 host and ``xFuserMXFP4Linear``'s GEMM take them."""
    asked = []

    def get_hip_quant(quant_type):
        asked.append(quant_type)
        return lambda x, shuffle: (x, shuffle)

    quant_type = SimpleNamespace(per_1x32=object())
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(QuantType=quant_type, get_hip_quant=get_hip_quant))
    x = torch.zeros(2, 64)

    quantized, shuffled = monokernel._quantize(x, "a4w4")

    assert quantized is x and shuffled and asked == [quant_type.per_1x32]
