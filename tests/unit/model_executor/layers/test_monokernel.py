"""--pre_attention_monokernel: its resolution against --attention_a2a, the INT8 conversion's Q/K/V fusion, and
the monokernel op's host-side inputs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import monokernel


def test_monokernel_implies_attention_a2a_auto_unless_a_profile_is_given():
    from xfuser.config.args import xFuserArgs

    common = dict(model="test", ulysses_degree=8, attention_backend="aiter_fp8")
    assert xFuserArgs(pre_attention_monokernel=True, **common).attention_a2a == "auto"
    assert xFuserArgs(pre_attention_monokernel=True, attention_a2a="e4m3-e4m3", **common).attention_a2a == "e4m3-e4m3"
    assert xFuserArgs(**common).attention_a2a == "none"


def test_monokernel_has_the_attention_a2a_requirements():
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match="--attention_a2a requires --ulysses_degree"):
        xFuserArgs(model="test", attention_backend="aiter_fp8", pre_attention_monokernel=True)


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

    monokernel._session(256, 5120, 40, "prep", "e4m3-e4m3", 75600, "a6w6")

    assert made["group"] is group and made["rank"] == 3 and made["world_size"] == 8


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
