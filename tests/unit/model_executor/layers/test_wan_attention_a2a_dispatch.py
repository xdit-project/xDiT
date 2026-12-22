import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from xfuser.model_executor.models.transformers import transformer_wan


def test_wan_self_attention_dispatches_to_dedicated_a2a_path():
    processor = transformer_wan.xFuserWanAttnProcessor()
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a", return_value=expected) as a2a,
        mock.patch.object(processor, "_call_standard") as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    a2a.assert_called_once()
    standard.assert_not_called()


def test_wan_cross_attention_stays_on_standard_path():
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a") as a2a,
        mock.patch.object(processor, "_call_standard", return_value=expected) as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    standard.assert_called_once()
    a2a.assert_not_called()


def _patch_standard_path(stack, processor, *, output_hop):
    qkv = tuple(torch.empty(1, 4, 2, 128) for _ in range(3))
    runtime_state = SimpleNamespace(runtime_config=SimpleNamespace(pre_attention_monokernel=False))
    for patch in (
        mock.patch.object(transformer_wan, "get_runtime_state", return_value=runtime_state),
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=0),
        mock.patch.object(transformer_wan, "use_fused_a2a_output", return_value=output_hop),
        mock.patch.object(transformer_wan, "has_flydsl", lambda: False),
        mock.patch.object(processor, "_get_qkv_projections", return_value=qkv),
        mock.patch.object(processor, "_qk_norm_rope_reference", return_value=qkv),
    ):
        stack.enter_context(patch)
    return qkv


def test_wan_self_attention_takes_the_output_hop_alone_without_the_input_hop():
    processor = transformer_wan.xFuserWanAttnProcessor()
    attn = SimpleNamespace(add_k_proj=None)
    expected = object()

    with contextlib.ExitStack() as stack:
        qkv = _patch_standard_path(stack, processor, output_hop=True)
        output_hop = stack.enter_context(
            mock.patch.object(processor, "_attend_through_output_hop", return_value=expected)
        )
        regular_attention = stack.enter_context(mock.patch.object(processor, "attention_function"))
        result = processor(attn, torch.empty(1, 4, 256))

    assert result is expected
    output_hop.assert_called_once_with(attn, *qkv)
    regular_attention.assert_not_called()


def test_wan_cross_attention_keeps_the_regular_output_exchange_under_the_output_hop():
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    attn = SimpleNamespace(add_k_proj=None)
    expected = object()

    with contextlib.ExitStack() as stack:
        _patch_standard_path(stack, processor, output_hop=True)
        stack.enter_context(
            mock.patch.object(
                transformer_wan,
                "get_runtime_state",
                return_value=SimpleNamespace(get_cross_attention_backend=lambda: None),
            )
        )
        output_hop = stack.enter_context(mock.patch.object(processor, "_attend_through_output_hop"))
        stack.enter_context(mock.patch.object(processor, "attention_function", return_value=torch.empty(1, 2, 4, 128)))
        stack.enter_context(mock.patch.object(processor, "_finish_attention", return_value=expected))
        result = processor(attn, torch.empty(1, 4, 256), torch.empty(1, 8, 256))

    assert result is expected
    output_hop.assert_not_called()


def test_wan_output_hop_projects_the_exchanged_attention_output():
    processor = transformer_wan.xFuserWanAttnProcessor(attention_kwargs={"valid_kv_len": 7})
    projected = torch.randn(1, 4, 256)
    attn = SimpleNamespace(to_out=[object(), mock.Mock(side_effect=lambda hidden: hidden * 2)])
    query, key, value = (torch.randn(1, 4, 2, 128) for _ in range(3))

    with mock.patch.object(transformer_wan, "usp_attention_a2a_projected", return_value=projected) as projected_hop:
        result = processor._attend_through_output_hop(attn, query, key, value)

    assert torch.equal(result, projected * 2)
    args, kwargs = projected_hop.call_args
    assert all(torch.equal(actual, expected.transpose(1, 2)) for actual, expected in zip(args, (query, key, value)))
    assert kwargs == {
        "projection": attn.to_out[0],
        "attn_layer": attn,
        "attention_kwargs": {"valid_kv_len": 7},
        "head_balance_layer": attn,
    }


def test_wan_output_hop_requires_usp():
    processor = transformer_wan.xFuserWanAttnProcessor(use_ulysses_parallel_attention=False)
    tensor = torch.empty(1, 4, 2, 128)

    with pytest.raises(RuntimeError, match="the Attention A2A output hop requires USP"):
        processor._attend_through_output_hop(SimpleNamespace(), tensor, tensor, tensor)


def test_wan_a2a_does_not_fall_back_without_flydsl_preprocessing():
    processor = transformer_wan.xFuserWanAttnProcessor()
    attn = SimpleNamespace(add_k_proj=None)

    with (
        mock.patch.object(transformer_wan, "has_flydsl", lambda: False),
        pytest.raises(RuntimeError, match="requires the Wan FlyDSL preprocessing path"),
    ):
        processor._call_attention_a2a(
            attn,
            torch.empty(1),
            None,
            (torch.empty(1), torch.empty(1)),
        )


class _Projection:
    """A fused Q/K/V projection of 2 heads of 128."""

    in_features, out_features = 16, 768

    def __init__(self):
        self.bias = torch.zeros(self.out_features)


class _Int8Projection(_Projection):
    """On AITER's INT8 GEMM."""

    def __init__(self):
        super().__init__()
        self.weight_int8 = torch.zeros(1, dtype=torch.int8)
        self.weight_scale = torch.ones(self.out_features)


class _HostProjection(_Projection):
    """Packed for the A6W6 monokernel host."""

    def __init__(self):
        super().__init__()
        self.weight_packed_host = torch.zeros(1, dtype=torch.uint8)
        self.weight_scale_host = torch.zeros(1, dtype=torch.uint8)


class _A4W4Projection(_Projection):
    """Quantized for the A4W4 monokernel host."""

    def __init__(self):
        super().__init__()
        self.weight_shuffle_host = torch.zeros(1, dtype=torch.uint8)
        self.weight_scale_host = torch.zeros(1, dtype=torch.uint8)


class _HybridProjection:
    """The hybrid GEMM schedule's two linears of one fused projection."""

    def __init__(self, high_precision_linear, low_precision_linear, high=True):
        self.high_precision_linear, self.low_precision_linear, self.high = (
            high_precision_linear,
            low_precision_linear,
            high,
        )

    def active_linear(self):
        return self.high_precision_linear if self.high else self.low_precision_linear


def _monokernel_layer(
    monkeypatch,
    projection,
    pre_attention,
    output_hop=False,
    profile="e4m3-e4m3",
    placement="preprocess",
    post_attention=False,
    attention_backend="aiter_fp8",
    refusal=None,
):
    """A fused Wan self-attention under Attention A2A, with --pre_attention_monokernel set or not.
    The eligibility check raises ``refusal``; ``layer.refusals`` records what it was asked."""
    monkeypatch.setattr(transformer_wan, "use_fused_a2a_output", lambda: output_hop)
    monkeypatch.setattr(transformer_wan, "xFuserAiterInt8Linear", _Int8Projection)
    monkeypatch.setattr(transformer_wan, "xFuserMXFP6Linear", _HostProjection)
    monkeypatch.setattr(transformer_wan, "xFuserMXFP4Linear", _A4W4Projection)
    monkeypatch.setattr(transformer_wan, "xFuserHybridMXFP4Linear", _HybridProjection)
    monkeypatch.setattr(transformer_wan, "has_flydsl", lambda: True)
    monkeypatch.setattr(transformer_wan, "get_ulysses_parallel_world_size", lambda: 8)
    monkeypatch.setattr(transformer_wan, "get_ring_parallel_world_size", lambda: 1)
    runtime_config = SimpleNamespace(
        use_sparseattn_head_balance=False,
        pre_attention_monokernel=pre_attention,
        post_attention_monokernel=post_attention,
    )
    runtime_state = SimpleNamespace(runtime_config=runtime_config, attention_backend=attention_backend)
    monkeypatch.setattr(transformer_wan, "get_runtime_state", lambda: runtime_state)
    refusals = []

    def require_monokernel(*args):
        refusals.append(args)
        if refusal is not None:
            raise RuntimeError(refusal)

    monkeypatch.setattr(transformer_wan, "require_monokernel", require_monokernel)
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_hadamard_placement", lambda: placement)
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_profile", lambda: profile)
    monkeypatch.setattr(transformer_wan, "monokernel_profiles", lambda: (profile,))
    monkeypatch.setattr(transformer_wan, "use_fused_a2a_interleave", lambda: False)
    norm = SimpleNamespace(eps=1e-6, weight=torch.ones(256))
    return SimpleNamespace(
        add_k_proj=None,
        fused_projections=True,
        heads=2,
        to_qkv=projection,
        norm_q=norm,
        norm_k=norm,
        refusals=refusals,
    )


_ROTARY = (torch.ones(1, 4, 1, 128), torch.zeros(1, 4, 1, 128))


@pytest.mark.parametrize(
    ("projection", "gemm", "weights"),
    [
        (_Int8Projection, "int8", ("weight_int8", "weight_scale")),
        (_HostProjection, "a6w6", ("weight_packed_host", "weight_scale_host")),
        (_A4W4Projection, "a4w4", ("weight_shuffle_host", "weight_scale_host")),
    ],
)
def test_wan_self_attention_runs_the_monokernel_with_wans_prep(monkeypatch, projection, gemm, weights):
    qkv = projection()
    attn = _monokernel_layer(monkeypatch, qkv, pre_attention=True)
    processor = transformer_wan.xFuserWanAttnProcessor()
    calls = []

    def monokernel_attention(*args):
        calls.append(args)
        return torch.zeros(1, 32, 1, 128)

    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", monokernel_attention)
    monkeypatch.setattr(transformer_wan, "_ft_c_output_all_to_all", lambda output: output)
    monkeypatch.setattr(processor, "_finish_attention", lambda attn, output, dtype, *_: output)

    processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    (args,) = calls
    assert args[0].shape == (4, 16)
    assert all(arg is getattr(qkv, name) for arg, name in zip(args[1:3], weights))
    assert args[4][0] is attn.norm_q.weight and args[4][1] is attn.norm_k.weight
    assert args[5].shape == (4, 128)
    assert args[6:11] == (2, "rms_across_heads", "interleaved", True, 1e-6)
    assert args[12:] == ("e4m3-e4m3", gemm, None, None)
    ((rows, in_features, heads, norm, rope, has_bias, hadamard, eps, valid_kv_len, profile, asked, sol),) = (
        attn.refusals
    )
    assert (rows, in_features, heads, norm, rope, has_bias, hadamard, eps) == (
        4,
        16,
        2,
        "rms_across_heads",
        "interleaved",
        True,
        True,
        1e-6,
    )
    assert (valid_kv_len, profile, asked, sol) == (None, "e4m3-e4m3", gemm, None)


@pytest.mark.parametrize("high", [True, False])
def test_wan_self_attention_runs_the_monokernel_on_the_hybrid_schedules_active_linear(monkeypatch, high):
    """The FP4/FP6 pair's steps alternate between its MXFP6 and MXFP4 linears."""
    qkv = _HybridProjection(_HostProjection(), _A4W4Projection(), high=high)
    attn = _monokernel_layer(monkeypatch, qkv, pre_attention=True)
    processor = transformer_wan.xFuserWanAttnProcessor()
    calls = []
    monkeypatch.setattr(
        torch.ops.xfuser, "monokernel_attention", lambda *args: calls.append(args) or torch.zeros(1, 32, 1, 128)
    )
    monkeypatch.setattr(transformer_wan, "_ft_c_output_all_to_all", lambda output: output)
    monkeypatch.setattr(processor, "_finish_attention", lambda attn, output, dtype, *_: output)

    processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    (args,) = calls
    linear = qkv.active_linear()
    assert args[1] is (linear.weight_packed_host if high else linear.weight_shuffle_host)
    assert args[2] is linear.weight_scale_host and args[3] is linear.bias
    assert args[13] == ("a6w6" if high else "a4w4")
    (refusal,) = attn.refusals
    assert refusal[-2] == args[13]


@pytest.mark.parametrize(
    ("attention_backend", "refusal", "sol"),
    [
        ("aiter_fp8", "tiled mxfp6 K needs rows per rank divisible by 128", None),
        ("aiter_fp8_sol", "Sol-Attn", "fp8"),
    ],
)
def test_wan_self_attention_raises_where_the_monokernel_refuses(monkeypatch, attention_backend, refusal, sol):
    """AITER's refusals and Sol-Attn steps, whose sparse MHA the monokernel's dense MHA does not run,
    stop the run instead of taking the Attention A2A path."""
    attn = _monokernel_layer(
        monkeypatch, _HostProjection(), pre_attention=True, attention_backend=attention_backend, refusal=refusal
    )
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", mock.Mock(side_effect=AssertionError))
    monkeypatch.setattr(processor, "_get_qkv_projections", mock.Mock(side_effect=AssertionError))

    with pytest.raises(RuntimeError, match=refusal):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    ((*_, recipe),) = attn.refusals
    assert recipe == sol


def test_wan_post_attention_stack_raises_where_the_monokernel_refuses(monkeypatch):
    """The fused block hands self-attention a prequantized MXFP6 input, which only the monokernel takes."""
    attn = _monokernel_layer(
        monkeypatch, _HostProjection(), pre_attention=True, post_attention=True, refusal="rows per rank"
    )
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention_projected", mock.Mock(side_effect=AssertionError))

    with pytest.raises(RuntimeError, match="rows per rank"):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY, prequantized=(None, None))


def _run_post_attention_monokernel(monkeypatch, qkv, out):
    """The fused block's self-attention with --post_attention_monokernel: the monokernel_attention_projected
    call's arguments."""
    attn = _monokernel_layer(monkeypatch, qkv, pre_attention=True, post_attention=True)
    attn.to_out = [out, lambda hidden: hidden]
    processor = transformer_wan.xFuserWanAttnProcessor()
    calls = []
    monkeypatch.setattr(
        torch.ops.xfuser, "monokernel_attention_projected", lambda *args: calls.append(args) or torch.zeros(1, 4, 768)
    )
    packed, residual, gate = (torch.zeros(1), torch.zeros(1)), torch.zeros(1, 4, 768), torch.ones(768)

    processor._call_attention_a2a(
        attn, torch.zeros(1, 4, 16), None, _ROTARY, prequantized=packed, residual_gate=(residual, gate)
    )

    (args,) = calls
    assert args[17:21] == (*packed, residual, gate)
    return args


@pytest.mark.parametrize(
    ("projection", "gemm", "weight"),
    [(_HostProjection, "a6w6", "weight_packed_host"), (_A4W4Projection, "a4w4", "weight_shuffle_host")],
)
def test_wan_post_attention_monokernel_runs_on_the_output_projections_host(monkeypatch, projection, gemm, weight):
    """The packed input goes to the pre-attention monokernel, the output projection's weight in its
    host's layout to the post-attention monokernel."""
    out = projection()
    args = _run_post_attention_monokernel(monkeypatch, projection(), out)

    assert args[13] == gemm and args[21] == gemm
    assert args[14] is getattr(out, weight) and args[15] is out.weight_scale_host and args[16] is out.bias


@pytest.mark.parametrize("high", [True, False])
def test_wan_post_attention_monokernel_follows_the_hybrid_schedule(monkeypatch, high):
    """Each step's monokernels run on its active linears' hosts."""
    qkv = _HybridProjection(_HostProjection(), _A4W4Projection(), high=high)
    out = _HybridProjection(_HostProjection(), _A4W4Projection(), high=high)
    args = _run_post_attention_monokernel(monkeypatch, qkv, out)

    linear = out.active_linear()
    assert args[13] == args[21] == ("a6w6" if high else "a4w4")
    assert args[14] is (linear.weight_packed_host if high else linear.weight_shuffle_host)
    assert args[15] is linear.weight_scale_host and args[16] is linear.bias


@pytest.mark.parametrize(
    ("projection", "gemm", "quantize", "weight"),
    [
        (_HostProjection, "a6w6", "mxfp6_quantize", "weight_packed_host"),
        (_A4W4Projection, "a4w4", "mxfp4_quantize", "weight_shuffle_host"),
    ],
)
def test_wan_attention_output_takes_its_residual_in_the_host_projections_epilogue(
    monkeypatch, projection, gemm, quantize, weight
):
    """The fused block's cross-attention: its output quantized for the output projection's host, which
    adds the residual in its epilogue."""
    from xfuser.model_executor.layers import fused_ffn  # noqa: F401 - registers the host linears

    out = projection()
    calls = []
    monkeypatch.setattr(torch.ops.xfuser, quantize, lambda x: calls.append(x.shape) or ("codes", "scales"))
    monkeypatch.setattr(
        torch.ops.xfuser, f"{gemm}_host_linear", lambda *args: calls.append(args) or torch.zeros(4, 768)
    )
    residual = torch.zeros(1, 4, 768)
    attn = SimpleNamespace(to_out=[out, lambda hidden: hidden])

    got = transformer_wan.xFuserWanAttnProcessor._finish_attention(
        attn, torch.zeros(1, 4, 2, 128), torch.bfloat16, None, (residual, None)
    )

    assert got.shape == (1, 4, 768)
    shape, args = calls
    assert shape == (4, 256) and args[:4] == ("codes", "scales", 4, 16)
    assert args[4] is getattr(out, weight) and args[5] is out.weight_scale_host and args[6] is out.bias
    assert torch.equal(args[7], residual.reshape(4, 768)) and args[8] is None


def test_wan_self_attention_raises_without_a_monokernel_host_gemm(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _Projection(), pre_attention=True)
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(processor, "_get_qkv_projections", mock.Mock(side_effect=AssertionError))

    with pytest.raises(RuntimeError) as error:
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    assert str(error.value) == (
        "--pre_attention_monokernel needs a fused AITER INT8, MXFP6 or MXFP4 Q/K/V projection in every "
        "self-attention, and this self-attention has a fused _Projection: use --gemm_quantization int8, fp6, "
        "fp4 or low=fp4,high=fp6. Attention A2A runs other GEMMs: drop --pre_attention_monokernel and keep "
        "--attention_a2a auto"
    )
    assert attn.refusals == []


def test_wan_self_attention_raises_on_a_profile_the_monokernel_does_not_write(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _HostProjection(), pre_attention=True)
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_hadamard_placement", lambda: "transport")
    processor = transformer_wan.xFuserWanAttnProcessor()

    with pytest.raises(
        RuntimeError, match="cannot run Attention A2A profile e4m3-e4m3 with its Q/K Hadamard in transport"
    ):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)


def test_wan_self_attention_raises_on_a_step_without_the_input_hop(monkeypatch):
    _monokernel_layer(monkeypatch, _HostProjection(), pre_attention=True, attention_backend="aiter_mxfp6_sol")
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_mode", lambda: 0)
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(processor, "_call_standard", mock.Mock(side_effect=AssertionError))

    with pytest.raises(RuntimeError, match="which attention backend aiter_mxfp6_sol does not take"):
        processor(SimpleNamespace(), torch.zeros(1, 4, 16), rotary_emb=_ROTARY)


def test_wan22_t2v_refuses_a_self_attention_without_a_monokernel_host_gemm(monkeypatch):
    from diffusers.models.transformers.transformer_wan import WanAttention

    class HostLinear(torch.nn.Module):
        weight_packed_host = None

    monkeypatch.setattr(transformer_wan, "xFuserMXFP6Linear", HostLinear)
    transformer = torch.nn.Module()
    transformer.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in transformer.blocks:
        block.attn1 = WanAttention(dim=128, heads=1, dim_head=128)
        block.attn2 = WanAttention(dim=128, heads=1, dim_head=128, cross_attention_dim_head=128)
        block.attn1.fuse_projections()
        block.attn1.to_qkv = HostLinear()
    transformer_wan.require_monokernel_qkv(transformer, "transformer")

    transformer.blocks[1].attn1.to_qkv = torch.nn.Linear(128, 384)
    with pytest.raises(ValueError, match="and transformer.blocks.1.attn1 has a fused Linear: use --gemm_quantization"):
        transformer_wan.require_monokernel_qkv(transformer, "transformer")


def test_wan22_t2v_refuses_a_hybrid_projection_with_a_linear_without_a_monokernel_host_gemm(monkeypatch):
    """The hybrid GEMM schedule runs each of its linears on some step."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    class A6W6Linear(torch.nn.Module):
        weight_packed_host = None

    class A4W4Linear(torch.nn.Module):
        weight_shuffle_host = None

    class Hybrid(torch.nn.Module):
        def __init__(self, high_precision_linear, low_precision_linear):
            super().__init__()
            self.high_precision_linear, self.low_precision_linear = high_precision_linear, low_precision_linear

    monkeypatch.setattr(transformer_wan, "xFuserMXFP6Linear", A6W6Linear)
    monkeypatch.setattr(transformer_wan, "xFuserMXFP4Linear", A4W4Linear)
    monkeypatch.setattr(transformer_wan, "xFuserHybridMXFP4Linear", Hybrid)
    transformer = torch.nn.Module()
    transformer.blocks = torch.nn.ModuleList([torch.nn.Module()])
    attn = transformer.blocks[0].attn1 = WanAttention(dim=128, heads=1, dim_head=128)
    attn.fuse_projections()
    attn.to_qkv = Hybrid(A6W6Linear(), A4W4Linear())
    transformer_wan.require_monokernel_qkv(transformer, "transformer")

    for linears in ((A6W6Linear(), torch.nn.Linear(128, 384)), (torch.nn.Linear(128, 384), A4W4Linear())):
        attn.to_qkv = Hybrid(*linears)
        with pytest.raises(
            ValueError, match="and transformer.blocks.0.attn1 has a fused Hybrid: use --gemm_quantization"
        ):
            transformer_wan.require_monokernel_qkv(transformer, "transformer")


@pytest.mark.parametrize("op", ["monokernel_attention", "monokernel_attention_projected"])
@pytest.mark.parametrize(("placement", "hadamard"), [("preprocess", True), ("none", False)])
def test_wan_monokernel_rotates_int8_q_and_k_with_the_preprocess_placement(monkeypatch, op, placement, hadamard):
    projected = op == "monokernel_attention_projected"
    attn = _monokernel_layer(
        monkeypatch,
        _HostProjection(),
        pre_attention=True,
        profile="int8-e4m3",
        placement=placement,
        post_attention=projected,
    )
    attn.to_out = [_HostProjection(), lambda hidden: hidden]
    processor = transformer_wan.xFuserWanAttnProcessor()
    calls = []

    def monokernel_op(*args):
        calls.append(args)
        return torch.zeros(1, 4, 256) if projected else torch.zeros(1, 32, 1, 128)

    monkeypatch.setattr(torch.ops.xfuser, op, monokernel_op)
    monkeypatch.setattr(transformer_wan, "_ft_c_output_all_to_all", lambda output: output)
    monkeypatch.setattr(processor, "_finish_attention", lambda attn, output, dtype, *_: output)

    processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    (args,) = calls
    assert args[9] is hadamard and args[12:14] == ("int8-e4m3", "a6w6")


def test_wan_monokernel_sends_its_attention_output_through_the_output_hop(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _HostProjection(), pre_attention=True, output_hop=True)
    out_projection, dropout = object(), mock.Mock(side_effect=lambda hidden: hidden + 1)
    attn.to_out = [out_projection, dropout]
    processor = transformer_wan.xFuserWanAttnProcessor()
    attention_output = torch.zeros(1, 32, 1, 128)
    hops = []

    def output_hop_projected(output, *, projection, codec, logical_shape):
        hops.append((output, projection, codec, logical_shape))
        return torch.zeros(logical_shape)

    monkeypatch.setattr(transformer_wan, "output_hop_codec", lambda projection: "mxfp6")
    monkeypatch.setattr(transformer_wan, "output_hop_projected", output_hop_projected)
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", lambda *args: attention_output)
    monkeypatch.setattr(transformer_wan, "_ft_c_output_all_to_all", mock.Mock(side_effect=AssertionError))

    result = processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    ((output, projection, codec, logical_shape),) = hops
    assert output is attention_output and projection is out_projection and codec == "mxfp6"
    assert logical_shape == (1, 4, 256)
    assert torch.equal(result, torch.ones(1, 4, 256))


def test_wan_monokernel_checks_the_output_projection_before_its_launch(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _HostProjection(), pre_attention=True, output_hop=True)
    attn.to_out = [torch.nn.Linear(256, 16), torch.nn.Identity()]
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", mock.Mock(side_effect=AssertionError))

    with pytest.raises(RuntimeError, match="requires a quantized output projection; Linear consumes"):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)


def test_wan_self_attention_keeps_the_a2a_path_without_monokernel(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _HostProjection(), pre_attention=False)
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", mock.Mock(side_effect=AssertionError))
    monkeypatch.setattr(processor, "_get_qkv_projections", mock.Mock(side_effect=RuntimeError("A2A path")))

    with pytest.raises(RuntimeError, match="A2A path"):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)
