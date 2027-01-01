import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

from xfuser.model_executor.models.transformers import transformer_wan
from xfuser.model_executor.models.transformers.transformer_wan import (
    xFuserWanTransformer3DWrapper,
)

_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=12,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=8,
    ffn_dim=32,
    num_layers=2,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
    rope_max_seq_len=32,
)


def _dense_attention(query, key, value, **_):
    return F.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def single_rank():
    """One sequence-parallel rank, with attention run as plain SDPA on CPU."""
    module = transformer_wan.__name__
    runtime_state = SimpleNamespace(
        runtime_config=SimpleNamespace(pre_attention_monokernel=False),
        increment_step_counter=lambda: None,
        get_cross_attention_backend=lambda: None,
    )
    with (
        mock.patch(f"{module}.get_sequence_parallel_rank", return_value=0),
        mock.patch(f"{module}.get_sequence_parallel_world_size", return_value=1),
        mock.patch(f"{module}.get_runtime_state", return_value=runtime_state),
        mock.patch(f"{module}.get_sp_group", return_value=SimpleNamespace(all_gather=lambda x, dim: x)),
    ):
        yield


def _models():
    torch.manual_seed(0)
    stock = WanTransformer3DModel(**_CONFIG).eval()
    wrapper = xFuserWanTransformer3DWrapper(**_CONFIG).eval()
    wrapper.load_state_dict(stock.state_dict())
    for block in wrapper.blocks:
        block.attn1.processor.attention_function = _dense_attention
        block.attn2.processor.attention_function = _dense_attention
    return stock, wrapper


def _inputs():
    generator = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(1, 4, 3, 4, 6, generator=generator)
    encoder_hidden_states = torch.randn(1, 7, 16, generator=generator)
    return hidden_states, torch.tensor([500]), encoder_hidden_states


def test_blocks_receive_a_contiguous_residual_stream(single_rank):
    _, wrapper = _models()
    layouts = []
    wrapper.blocks[0].register_forward_pre_hook(lambda module, args: layouts.append(args[0].is_contiguous()))

    with torch.no_grad():
        wrapper(*_inputs())

    # A strided residual stream gives the same values but sends every residual add and
    # dtype cast in every block through slow uncoalesced elementwise kernels.
    assert layouts == [True]


def _run_self_attention(output_hop):
    _, wrapper = _models()
    attn = wrapper.blocks[0].attn1
    calls = {}

    def fake_usp(query, key, value, **kwargs):
        calls["usp"] = kwargs
        return torch.zeros_like(query)

    def fake_projected(query, key, value, *, projection, **kwargs):
        calls["projected"] = projection
        b, h, s, d = query.shape
        return torch.ones(b, s, h * d)

    def split_heads(query, key, norm_q, norm_k, cos, sin, heads, **_):
        return query.unflatten(2, (heads, -1)), key.unflatten(2, (heads, -1))

    runtime_state = SimpleNamespace(runtime_config=SimpleNamespace(use_sparseattn_head_balance=False))
    attn.processor.attention_function = fake_usp
    with (
        mock.patch.object(transformer_wan, "USP", fake_usp),
        mock.patch.object(transformer_wan, "usp_attention_a2a_projected", fake_projected),
        mock.patch.object(transformer_wan, "has_flydsl", lambda: True),
        mock.patch.object(transformer_wan, "fused_qk_norm_rope", side_effect=split_heads),
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(transformer_wan, "get_fused_a2a_hadamard_placement", return_value="none"),
        mock.patch.object(transformer_wan, "use_fused_a2a_interleave", return_value=False),
        mock.patch.object(transformer_wan, "use_fused_a2a_output", return_value=output_hop),
        mock.patch.object(transformer_wan, "get_ulysses_parallel_world_size", return_value=2),
        mock.patch.object(transformer_wan, "get_ring_parallel_world_size", return_value=1),
        mock.patch.object(transformer_wan, "get_runtime_state", return_value=runtime_state),
        torch.no_grad(),
    ):
        output = attn.processor(attn, torch.randn(1, 6, 24), rotary_emb=(torch.empty(1), torch.empty(1)))
    return attn, calls, output


def test_self_attention_projects_the_attention_output_through_the_output_hop(single_rank):
    attn, calls, output = _run_self_attention(True)

    assert calls == {"projected": attn.to_out[0]}
    torch.testing.assert_close(output, torch.ones(1, 6, 24))


def test_self_attention_keeps_the_bf16_projection_without_the_output_hop(single_rank):
    attn, calls, output = _run_self_attention(False)

    assert "projected" not in calls and calls["usp"]["attention_a2a_enabled"]
    torch.testing.assert_close(output, attn.to_out[0](torch.zeros(1, 6, 24)))


def test_forward_matches_diffusers_on_one_rank(single_rank):
    stock, wrapper = _models()

    with torch.no_grad():
        expected = stock(*_inputs(), return_dict=False)[0]
        actual = wrapper(*_inputs(), return_dict=False)[0]

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("text_kv_cache", [False, True])
def test_post_attention_monokernel_runs_the_fused_block_and_ffn(monkeypatch, text_kv_cache):
    from xfuser.model_executor.layers import cross_kv_cache, fused_ffn

    monkeypatch.setattr(cross_kv_cache, "_MODULES", [])
    _, wrapper = _models()

    wrapper.use_post_attention_monokernel(text_kv_cache=text_kv_cache)

    for block in wrapper.blocks:
        assert block.forward.__func__ is transformer_wan.fused_block_forward
        assert block.ffn.forward.__func__ is fused_ffn.fused_ffn_forward
        assert cross_kv_cache.is_registered(block.attn2) == block.attn2.processor.text_kv_cache == text_kv_cache
        assert not block.attn1.processor.text_kv_cache
    assert wrapper._text_kv_cache == text_kv_cache
    # The ops the fused block calls are registered.
    assert hasattr(torch.ops.xfuser, "adaln_modulation") and hasattr(torch.ops.xfuser, "norm_quant")


class _ExactA6W6:
    """AITER's A6W6 ops in PyTorch, for the CPU. An operand is packed as its BF16 bytes, so nothing is quantized.
    The host GEMM takes a weight's rows in an order of its own, reversed here, so that a weight packed for the
    plain GEMM gives other values. ``residuals`` counts the outputs that took their residual in the epilogue."""

    def __init__(self):
        self.residuals = 0

    @staticmethod
    def host_weight_order(rows):
        return torch.arange(rows - 1, -1, -1)

    @staticmethod
    def quant_mxfp6_gemm(x):
        return x.contiguous().view(torch.uint8).flatten().clone(), torch.zeros(1, dtype=torch.uint8)

    @staticmethod
    def _unpack(packed, width):
        return packed.view(torch.bfloat16).view(-1, width).float()

    def gemm_a6w6(self, a, b, a_scale, b_scale, rows, out_features, in_features, *, dtype):
        return (self._unpack(a, in_features) @ self._unpack(b, in_features).T).to(dtype)

    def _host_gemm(self, a, weight, bias, in_features):
        return self._unpack(a, in_features) @ self._unpack(weight, in_features).flip(0).T + bias

    def a6w6_host_linear(self, a, a_scale, weight, weight_scale, bias, *, rows, in_features, residual=None, gate=None):
        out = self._host_gemm(a, weight, bias, in_features).bfloat16()
        if residual is None:
            return out
        self.residuals += 1
        return (residual.float() + (1.0 if gate is None else gate) * out.float()).bfloat16()

    def a6w6_host_linear_to_a(self, a, a_scale, weight, weight_scale, bias, *, rows, in_features, gelu=False):
        out = self._host_gemm(a, weight, bias, in_features)
        return self.quant_mxfp6_gemm((F.gelu(out, approximate="tanh") if gelu else out).bfloat16())

    def norm_quant(self, x, mul, add, *, eps, add_one=False):
        width = x.shape[-1]
        normed = F.layer_norm(x.float().reshape(-1, width), (width,), eps=eps)
        return self.quant_mxfp6_gemm((normed * (1 + mul if add_one else mul) + add).bfloat16())

    def monokernel_attention_projected(
        self,
        x_2d,
        weight,
        weight_scale,
        bias,
        columns,
        tables,
        heads,
        norm,
        rope,
        hadamard,
        eps,
        valid_kv_len,
        profile,
        gemm,
        out_weight,
        out_weight_scale,
        out_bias,
        x_packed,
        x_packed_scale,
        out_residual,
        out_gate,
    ):
        """xFuser's op over both monokernels, on one rank. The Hadamard on Q and K cancels in their product."""
        rows, width = x_2d.shape
        query, key, value = self._host_gemm(x_packed, weight, bias, width).chunk(3, dim=-1)
        cos, sin = tables[:, None].chunk(2, dim=-1)

        def prepare(role, norm_weight):
            normed = F.rms_norm(role, (width,), norm_weight.float(), eps)
            first, second = normed.view(rows, heads, -1, 2).unbind(-1)
            return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)

        query, key = prepare(query, columns[0]), prepare(key, columns[1])
        value = value.view(rows, heads, -1)
        attention = F.scaled_dot_product_attention(
            query.transpose(0, 1), key[:valid_kv_len].transpose(0, 1), value[:valid_kv_len].transpose(0, 1)
        )
        packed, scale = self.quant_mxfp6_gemm(attention.transpose(0, 1).flatten(1).bfloat16())
        out = self.a6w6_host_linear(
            packed,
            scale,
            out_weight,
            out_weight_scale,
            out_bias,
            rows=rows,
            in_features=width,
            residual=out_residual.reshape(rows, -1),
            gate=out_gate,
        )
        return out[None]


@pytest.fixture
def exact_a6w6(single_rank, monkeypatch):
    """One rank with both monokernels on, whose accelerator ops run in PyTorch (``_ExactA6W6``)."""
    a6w6 = _ExactA6W6()
    for module in ("gemm_op_a6w6", "flydsl.a6w6_host_ops", "flydsl.pre_attention_monokernel"):
        monkeypatch.setitem(sys.modules, f"aiter.ops.{module}", a6w6)
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention_projected", a6w6.monokernel_attention_projected)
    runtime_state = transformer_wan.get_runtime_state()
    runtime_state.attention_backend = "aiter_fp8"
    runtime_state.runtime_config = SimpleNamespace(
        pre_attention_monokernel=True, post_attention_monokernel=True, use_sparseattn_head_balance=False
    )
    returns = dict(
        has_flydsl=True,
        get_fused_a2a_mode=1,
        get_fused_a2a_profile="e4m3-e4m3",
        get_fused_a2a_hadamard_placement="preprocess",
        use_fused_a2a_interleave=False,
        use_fused_a2a_output=False,
        get_ulysses_parallel_world_size=2,
        get_ring_parallel_world_size=1,
        monokernel_profiles=("e4m3-e4m3",),
        require_monokernel=None,
    )
    for name, value in returns.items():
        monkeypatch.setattr(transformer_wan, name, lambda *_, value=value: value)
    return a6w6


def test_the_fused_blocks_match_diffusers_on_wan21_i2v(exact_a6w6):
    """Wan2.1 I2V's cross-attention adds a second attention, over the image tokens, before the output projection
    that the fused block runs on the A6W6 host together with the residual."""
    from xfuser.core.utils.runner_utils import quantize_linear_layers_to_fp6

    config = dict(_CONFIG, attention_head_dim=64, ffn_dim=256, image_dim=24, added_kv_proj_dim=128)
    torch.manual_seed(0)
    stock = WanTransformer3DModel(**config).to(torch.bfloat16).eval()
    wrapper = xFuserWanTransformer3DWrapper(**config).to(torch.bfloat16).eval()
    wrapper.load_state_dict(stock.state_dict())
    quantize_linear_layers_to_fp6(wrapper.blocks, "blocks", fuse_qkv=True, post_attention=True)
    wrapper.use_post_attention_monokernel()
    wrapper.keep_fp32_norm_weights()
    for block in wrapper.blocks:
        block.attn2.processor.attention_function = _dense_attention
    hidden_states, timestep, _ = _inputs()
    generator = torch.Generator().manual_seed(2)
    text = torch.randn(1, 512, 16, generator=generator).bfloat16()
    images = [torch.randn(1, 5, 24, generator=generator).bfloat16() for _ in range(2)]

    def outputs(model):
        with torch.no_grad():
            return [
                model(hidden_states.bfloat16(), timestep, text, image, return_dict=False)[0].float() for image in images
            ]

    def distance(actual, expected):
        return float((actual - expected).norm() / expected.norm())

    expected, actual = outputs(stock), outputs(wrapper)

    # The fused block rounds to BF16 at other points than Diffusers; another image moves the output much further.
    assert max(distance(got, want) for got, want in zip(actual, expected)) < 0.015
    assert distance(actual[1], expected[0]) > 0.1
    # In every block, the self-attention's, the cross-attention's and the FFN's.
    assert exact_a6w6.residuals == 3 * len(wrapper.blocks) * len(images)


def test_the_fused_block_gets_its_norm_weights_in_fp32():
    _, wrapper = _models()
    wrapper.to(torch.bfloat16)

    wrapper.keep_fp32_norm_weights()

    for block in wrapper.blocks:
        for name in ("weight", "bias"):
            kept = getattr(block.norm2, f"{name}_fp32")
            assert kept.dtype == torch.float32 and torch.equal(kept, getattr(block.norm2, name).float())
    assert not any(key.endswith("_fp32") for key in wrapper.state_dict())


@pytest.mark.parametrize(("post_attention", "rows_per_rank"), [(False, 73 * 128), (True, 37 * 256)])
def test_the_post_attention_monokernel_gets_whole_256_row_blocks_per_rank(monkeypatch, post_attention, rows_per_rank):
    """Wan2.2 at 720x1264 with 81 frames on 8 ranks: 74655 tokens, an odd 73 tiles of 128 rows per rank."""
    monkeypatch.setattr(transformer_wan, "fused_a2a_pad_multiple", lambda world_size: world_size)
    tokens, world = 21 * 45 * 79, 8

    multiple = transformer_wan.sp_pad_multiple(world, True, True, post_attention)

    assert -(-tokens // multiple) * multiple // world == rows_per_rank


def test_sdma_processor_passes_the_fused_blocks_inputs_on():
    """The fused block's packed input and residual reach the base path under the SDMA processor."""
    from xfuser.model_executor.layers import usp_sdma

    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    processor.__class__ = usp_sdma._PROCESSORS[transformer_wan.xFuserWanAttnProcessor]
    seen = []

    def base(self, attn, hidden_states, encoder_hidden_states, rotary_emb, prequantized=None, residual_gate=None):
        seen.append((prequantized, residual_gate))
        return "out"

    with mock.patch.object(transformer_wan.xFuserWanAttnProcessor, "_call_standard", base):
        assert processor._call_standard("attn", "x", "text", None, "packed", "residual") == "out"

    assert seen == [("packed", "residual")]


class _QuantizedLinear(torch.nn.Module):
    """Stands in for a quantized GEMM module that replaces nn.Linear: packed weights, no `weight`."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        packed = torch.zeros(out_features, in_features // 2, dtype=torch.uint8)
        self.weight_packed = torch.nn.Parameter(packed, requires_grad=False)


@pytest.mark.parametrize(
    ("change", "counted"),
    [
        (None, True),
        ("cross-attention", False),
        ("quantized", True),
        ("opaque", False),
        ("fp32", False),
        ("gfx942", False),
    ],
)
def test_sdma_q_k_first_is_counted_only_where_it_can_run(monkeypatch, change, counted):
    """The runner's count of Q/K-first modules matches the projections the path accepts."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.model_executor.layers import usp_sdma

    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=change == "cross-attention")
    attn = WanAttention(64, heads=4, dim_head=16, processor=processor).to(torch.bfloat16)
    if change == "quantized":
        attn.to_q = _QuantizedLinear(64, 64)
    if change == "opaque":
        attn.to_q = torch.nn.Identity()
    if change == "fp32":
        attn.float()
    monkeypatch.setattr(
        transformer_wan, "device_arch", lambda: "gfx942:sramecc+:xnack-" if change == "gfx942" else "gfx950"
    )
    # The runner's preparation turns the processor into its registered SDMA subclass.
    sdma = usp_sdma._PROCESSORS[transformer_wan.xFuserWanAttnProcessor]
    processor.__class__ = sdma
    assert processor.sdma_qk_first(attn) == counted


class _AnyCudaDevice:
    """Stands in for the modules' device on a CPU-only run: a CUDA device equal to any other."""

    type = "cuda"

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False


@pytest.mark.parametrize(
    ("projection", "eligible"),
    [("linear", True), ("torchao", True), ("quantized", True), ("sharded", False), ("unregistered", False)],
)
def test_sdma_q_k_first_call_takes_whole_bf16_projections(projection, eligible):
    """Quantized GEMMs (a module in nn.Linear's place, or torchao's weights in place) project Q/K/V
    on the path as nn.Linear does; sharded (FSDP) weights leave the call to the standard path."""
    from diffusers.models.transformers.transformer_wan import WanAttention

    from xfuser.model_executor.layers import plain_linear, usp_sdma

    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=False)
    attn = WanAttention(64, heads=4, dim_head=16, processor=processor).to(torch.bfloat16)
    processor.__class__ = usp_sdma._PROCESSORS[transformer_wan.xFuserWanAttnProcessor]
    if projection == "quantized":
        attn.to_q, attn.to_k, attn.to_v = (_QuantizedLinear(64, 64) for _ in range(3))
    if projection == "sharded":
        attn.to_k.weight.placements = ()
    if projection != "unregistered":
        attn.to_v._xfuser_sdma_after = "weight"
    hidden_states = SimpleNamespace(device=_AnyCudaDevice(), dtype=torch.bfloat16, shape=(1, 6, 64))
    rotary_emb = (torch.empty(1), torch.empty(1))
    with (
        mock.patch.object(plain_linear, "_weight_is_torchao_quantized", return_value=projection == "torchao"),
        torch.no_grad(),
    ):
        assert processor._qk_first_eligible(attn, hidden_states, None, rotary_emb) == eligible
