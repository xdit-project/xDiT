import pytest

from xfuser.config.args import xFuserArgs
from xfuser.envs import _npu_is_effective
from xfuser.config.attention_a2a import ATTENTION_A2A_PROFILES, AttentionA2AConfig, attention_a2a_profiles_for_arch
from xfuser.core.attention import registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import (
    DENSE_BACKENDS,
    Fmt,
)
from xfuser.core.attention.spec import AttentionBackendType


def _npu_host() -> bool:
    """Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU."""
    try:
        return _npu_is_effective()
    except Exception:
        return False


@pytest.mark.parametrize(
    (
        "profile",
        "backend",
        "codecs",
        "consumer_codecs",
        "hadamard",
        "multiple",
        "direct_kv_output",
    ),
    (
        (
            "e4m3-e4m3",
            "aiter_fp8",
            ("e4m3", "e4m3", "e4m3"),
            ("e4m3", "e4m3", "e4m3"),
            "preprocess",
            32,
            False,
        ),
        (
            "int8-e4m3",
            "aiter_i8fp8",
            ("int8", "int8", "e4m3"),
            ("int8", "int8", "e4m3"),
            "none",
            32,
            False,
        ),
        (
            "mxfp8-e4m3",
            "aiter_mxfp8",
            ("mxfp8", "mxfp8", "e4m3"),
            ("e4m3", "e4m3", "e4m3"),
            "preprocess",
            32,
            False,
        ),
        (
            "e4m3-mxfp6",
            "aiter_f8f6",
            ("e4m3", "e4m3", "mxfp6_p"),
            ("e4m3", "e4m3", "mxfp6"),
            "preprocess",
            32,
            False,
        ),
        (
            "mxfp6-e4m3",
            "aiter_mxfp6",
            ("mxfp6", "mxfp6", "e4m3_pc"),
            ("mxfp6", "mxfp6", "e4m3"),
            "preprocess",
            32,
            False,
        ),
        (
            "mxfp6-mxfp6",
            "aiter_f6f6",
            ("mxfp6", "mxfp6", "mxfp6_p"),
            ("mxfp6", "mxfp6", "mxfp6"),
            "preprocess",
            32,
            True,
        ),
        (
            "mxfp4-mxfp4",
            "aiter_mxfp4",
            ("mxfp4", "mxfp4", "mxfp4"),
            ("mxfp4", "mxfp4", "mxfp4"),
            "preprocess",
            32,
            True,
        ),
        (
            "mxfp6-mxfp4",
            "aiter_f6f4",
            ("mxfp6", "mxfp6", "mxfp4"),
            ("mxfp6", "mxfp6", "mxfp4"),
            "preprocess",
            32,
            True,
        ),
    ),
)
def test_profile_contract(
    profile,
    backend,
    codecs,
    consumer_codecs,
    hadamard,
    multiple,
    direct_kv_output,
):
    config = AttentionA2AConfig(profile=profile)

    assert config.attention_backend == backend
    assert config.codecs == codecs
    assert config.consumer_codecs == consumer_codecs
    assert config.hadamard_placement == hadamard
    assert config.local_sequence_multiple == multiple
    assert config.supports_direct_kv_output is direct_kv_output


def test_gfx942_serves_only_the_non_mx_profiles():
    assert attention_a2a_profiles_for_arch("gfx942") == ("e4m3-e4m3", "int8-e4m3")
    assert attention_a2a_profiles_for_arch("gfx950") == ATTENTION_A2A_PROFILES[2:]
    assert attention_a2a_profiles_for_arch("gfx90a") == ()
    assert AttentionA2AConfig(profile="int8-e4m3").archs == ("gfx942", "gfx950")
    assert AttentionA2AConfig(profile="mxfp6-e4m3").archs == ("gfx950",)


def test_auto_infers_dense_mha_v4_profiles():
    policy = AttentionA2AConfig(profile="auto")

    assert policy.resolve_for_backend("aiter_mxfp6").profile == "mxfp6-e4m3"
    assert policy.resolve_for_backend("aiter_f6f6").profile == "mxfp6-mxfp6"
    assert policy.resolve_for_backend("aiter_f6f4").profile == "mxfp6-mxfp4"
    assert policy.resolve_for_backend("aiter_mxfp4").profile == "mxfp4-mxfp4"
    assert policy.resolve_for_backend("aiter_f4f4").profile == "mxfp4-mxfp4"


def test_profiles_use_validated_wan_launch_geometry():
    for profile in ("mxfp6-e4m3", "mxfp6-mxfp6", "mxfp6-mxfp4"):
        assert AttentionA2AConfig(profile=profile).block_num == 256
    for profile in ("e4m3-e4m3", "int8-e4m3", "mxfp8-e4m3", "e4m3-mxfp6", "mxfp4-mxfp4"):
        assert AttentionA2AConfig(profile=profile).block_num == 512


def test_output_hop_requires_an_enabled_profile():
    assert AttentionA2AConfig(profile="auto", output=" MORI ").output == "mori"

    with pytest.raises(ValueError, match="requires an enabled --attention_a2a profile"):
        AttentionA2AConfig(output="mori")
    with pytest.raises(ValueError, match="unsupported Attention A2A output hop"):
        AttentionA2AConfig(profile="auto", output="rccl")


def test_auto_resolution_keeps_the_output_hop():
    resolved = AttentionA2AConfig(profile="auto", output="mori").resolve_for_backend("aiter_mxfp6")

    assert (resolved.profile, resolved.output) == ("mxfp6-e4m3", "mori")
    assert resolved.output_enabled


def _output_hop_args(gemm_quantization, **kwargs):
    return xFuserArgs(
        model="test",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        attention_a2a="auto",
        attention_a2a_output="mori",
        gemm_quantization=gemm_quantization,
        **kwargs,
    )


@pytest.mark.parametrize(
    "gemm_quantization",
    ("fp8", "fp4", "fp6", "a6w4", "low=fp4,high=fp8", "low=fp4,high=fp6", "low=fp4,high=a6w4"),
)
@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
def test_output_hop_accepts_gemm_profiles_with_quantized_projections(gemm_quantization):
    if _npu_is_effective() and "a6w4" in gemm_quantization:
        # A6W4 is not enabled on NPU (AITER mixed-MXFP ASM is ROCm gfx950-only),
        # so the NPU value domain rejects it and the output-hop acceptance does not
        # apply on NPU. CUDA/ROCm/CPU value domains unchanged.
        pytest.skip("A6W4 rejected on NPU; output-hop acceptance is a CUDA/ROCm path")
    assert _output_hop_args(gemm_quantization).attention_a2a_output == "mori"


@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
@pytest.mark.parametrize("gemm_quantization", (None, "none", "int8"))
def test_output_hop_rejects_gemm_profiles_without_quantized_projections(gemm_quantization):
    with pytest.raises(ValueError, match="--attention_a2a_output mori requires --gemm_quantization"):
        _output_hop_args(gemm_quantization)


@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
def test_output_hop_rejects_sequential_cpu_offload():
    with pytest.raises(ValueError, match="does not support --enable_sequential_cpu_offload"):
        _output_hop_args("fp4", enable_sequential_cpu_offload=True)


@pytest.mark.parametrize(
    ("profile", "scale_modes", "v_pack"),
    (
        ("e4m3-e4m3", ("f32_per_tensor",) * 3, "default"),
        ("int8-e4m3", ("f32_per_tensor",) * 3, "default"),
        (
            "mxfp8-e4m3",
            ("e8m0_per_1x32", "e8m0_per_1x32", "f32_per_tensor"),
            "default",
        ),
        (
            "e4m3-mxfp6",
            ("f32_per_tensor", "f32_per_tensor", "e8m0_per_1x32"),
            "fp6_p",
        ),
        (
            "mxfp6-e4m3",
            ("e8m0_per_1x32", "e8m0_per_1x32", "f32_per_channel"),
            "default",
        ),
        ("mxfp6-mxfp6", ("e8m0_per_1x32",) * 3, "fp6_p"),
        ("mxfp6-mxfp4", ("e8m0_per_1x32",) * 3, "fp6_p"),
        ("mxfp4-mxfp4", ("e8m0_per_1x32",) * 3, "fp6_p"),
    ),
)
def test_profile_scale_and_pack_contract(profile, scale_modes, v_pack):
    config = AttentionA2AConfig(profile=profile)

    assert config.scale_modes == scale_modes
    assert config.v_pack == v_pack


@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
def test_explicit_profile_requires_matching_backend():
    with pytest.raises(ValueError, match="requires an explicit"):
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            attention_a2a="mxfp8-e4m3",
        )

    args = xFuserArgs(
        model="test",
        ulysses_degree=8,
        attention_backend="aiter_mxfp8",
        attention_a2a="mxfp8-e4m3",
    )
    assert args.attention_a2a == "mxfp8-e4m3"

    with pytest.raises(ValueError, match="requires backend"):
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            attention_backend="aiter_fp8",
            attention_a2a="mxfp8-e4m3",
        )


@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
def test_hybrid_schedule_requires_auto_profile():
    args = xFuserArgs(
        model="test",
        ulysses_degree=8,
        use_hybrid_attn_schedule=True,
        hybrid_attn_low_precision_backend="aiter_f4f4",
        hybrid_attn_high_precision_backend="aiter_fp8",
        attention_a2a="auto",
    )
    assert args.attention_a2a == "auto"

    with pytest.raises(ValueError, match="hybrid attention requires"):
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            use_hybrid_attn_schedule=True,
            hybrid_attn_low_precision_backend="aiter_f4f4",
            hybrid_attn_high_precision_backend="aiter_fp8",
            attention_a2a="mxfp4-mxfp4",
        )


@pytest.mark.skipif(_npu_host(), reason="Attention A2A is a CUDA/ROCm-only transport and is rejected on NPU")
def test_attention_a2a_rejects_incompatible_parallel_modes():
    with pytest.raises(ValueError, match="ring parallelism"):
        xFuserArgs(
            model="test",
            ulysses_degree=4,
            ring_degree=2,
            attention_backend="aiter_fp8",
            attention_a2a="auto",
        )
    with pytest.raises(ValueError, match="batch size 1"):
        xFuserArgs(
            model="test",
            ulysses_degree=8,
            batch_size=2,
            attention_backend="aiter_fp8",
            attention_a2a="auto",
        )


def test_f6f6_is_a_dense_gfx950_mha_v4_backend():
    backend = AttentionBackendType.AITER_F6F6
    spec = registry.get(backend)

    assert backend in DENSE_BACKENDS
    assert spec.impl.target == "kernel:mha_v4_dense"
    assert (spec.impl.bound["fmt"].qk, spec.impl.bound["fmt"].v) == (
        Fmt.MXFP6,
        Fmt.MXFP6,
    )
    assert spec.impl.bound["fmt"].dense_on.names == ("gfx950",)
