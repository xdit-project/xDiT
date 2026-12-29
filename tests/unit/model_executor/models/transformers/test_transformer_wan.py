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


def test_the_fused_blocks_cross_attention_keeps_wan21_i2vs_image_context(single_rank, monkeypatch):
    """The fused block hands cross-attention a packed Q input and takes the residual back with the output;
    Wan2.1 I2V's image context still adds its attention before the output projection."""
    torch.manual_seed(0)
    wrapper = xFuserWanTransformer3DWrapper(**_CONFIG, image_dim=24, added_kv_proj_dim=24).eval()
    attn = wrapper.blocks[0].attn2
    attn.processor.attention_function = _dense_attention
    residual, normed = torch.randn(1, 6, 24), torch.randn(1, 6, 24)
    image, text = torch.randn(1, 5, 24), torch.randn(1, 512, 24)
    context = torch.cat([image, text], dim=1)
    monkeypatch.setattr(
        attn.processor, "_project_query", lambda attn, hidden_states, prequantized=None: attn.to_q(normed)
    )

    with torch.no_grad():
        expected = residual + attn.processor(attn, normed, context)
        without_image = residual + attn.processor(attn, normed, torch.cat([torch.zeros_like(image), text], dim=1))
        actual = attn.processor(
            attn, residual, context, None, None, prequantized=("packed", "scale"), residual_gate=(residual, None)
        )

    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, without_image)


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
