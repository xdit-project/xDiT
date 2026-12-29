import pytest

from xfuser.config.args import xFuserArgs
from xfuser.config.attention_a2a import (
    ATTENTION_A2A_PROFILES,
    AttentionA2AConfig,
    attention_a2a_profiles_for_arch,
    sol_input_is_packed_mx,
    sol_input_recipe,
    sol_input_scales_span_kv_pad,
)
from xfuser.core.attention import registry
from xfuser.core.attention.backends.aiter_mha_v4.spec import (
    DENSE_BACKENDS,
    Fmt,
)
from xfuser.core.attention.spec import AttentionBackendType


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
            "aiter_f6f8",
            ("mxfp6", "mxfp6", "e4m3_pc"),
            ("mxfp6", "mxfp6", "e4m3"),
            "preprocess",
            32,
            False,
        ),
        (
            "mxfp6-mxfp6",
            "aiter_mxfp6",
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

    assert policy.resolve_for_backend("aiter_f6f8").profile == "mxfp6-e4m3"
    assert policy.resolve_for_backend("aiter_mxfp6").profile == "mxfp6-mxfp6"
    assert policy.resolve_for_backend("aiter_f6f6").profile == "mxfp6-mxfp6"
    assert policy.resolve_for_backend("aiter_f6f4").profile == "mxfp6-mxfp4"
    assert policy.resolve_for_backend("aiter_mxfp4").profile == "mxfp4-mxfp4"
    assert policy.resolve_for_backend("aiter_f4f4").profile == "mxfp4-mxfp4"


def test_profiles_use_validated_wan_launch_geometry():
    for profile in ("mxfp6-e4m3", "mxfp6-mxfp6", "mxfp6-mxfp4"):
        assert AttentionA2AConfig(profile=profile).block_num == 256
    for profile in ("e4m3-e4m3", "int8-e4m3", "mxfp8-e4m3", "e4m3-mxfp6", "mxfp4-mxfp4"):
        assert AttentionA2AConfig(profile=profile).block_num == 512


def test_output_hop_runs_without_the_input_hop():
    assert AttentionA2AConfig(profile="auto", output=" MORI ").output == "mori"
    output_only = AttentionA2AConfig(output="mori")

    assert (output_only.enabled, output_only.output_enabled, output_only.any_enabled) == (False, True, True)
    assert not AttentionA2AConfig().any_enabled
    with pytest.raises(ValueError, match="unsupported Attention A2A output hop"):
        AttentionA2AConfig(profile="auto", output="rccl")
    with pytest.raises(ValueError, match="--attention_a2a_hadamard requires an enabled --attention_a2a profile"):
        AttentionA2AConfig(hadamard="preprocess", output="mori")


def test_auto_resolution_keeps_the_output_hop():
    resolved = AttentionA2AConfig(profile="auto", output="mori").resolve_for_backend("aiter_f6f8")

    assert (resolved.profile, resolved.output) == ("mxfp6-e4m3", "mori")
    assert resolved.output_enabled


@pytest.mark.parametrize("backend", ["aiter_mxfp4_sparge", "aiter_bf16"])
def test_auto_keeps_only_the_output_hop_for_a_backend_without_an_input_recipe(backend):
    policy = AttentionA2AConfig(profile="auto", hadamard="preprocess", output="mori")

    resolved = policy.resolve_for_backend(backend)

    assert (resolved.profile, resolved.hadamard, resolved.output) == ("none", "auto", "mori")


def test_auto_without_the_output_hop_refuses_a_backend_without_an_input_recipe():
    with pytest.raises(ValueError, match="'aiter_bf16' has no packed Attention A2A recipe$"):
        AttentionA2AConfig(profile="auto").resolve_for_backend("aiter_bf16")
    with pytest.raises(ValueError, match="supports dense MHA-v4 only"):
        AttentionA2AConfig(profile="auto").resolve_for_backend("aiter_mxfp4_sparge")


# Every Sol-Attn row, with the profile of the dense row of its formats and that profile's rotation.
_SOL_PROFILES = [
    ("aiter_i8fp8_sol", "int8-e4m3", "none"),
    ("aiter_fp8_sol", "e4m3-e4m3", "preprocess"),
    ("aiter_mxfp8_sol", "mxfp8-e4m3", "preprocess"),
    ("aiter_f8f6_sol", "e4m3-mxfp6", "preprocess"),
    ("aiter_f6f8_sol", "mxfp6-e4m3", "preprocess"),
    ("aiter_mxfp6_sol", "mxfp6-mxfp6", "preprocess"),
    ("aiter_f6f6_sol", "mxfp6-mxfp6", "preprocess"),
    ("aiter_f6f4_sol", "mxfp6-mxfp4", "preprocess"),
    ("aiter_mxfp4_sol", "mxfp4-mxfp4", "preprocess"),
]


@pytest.mark.parametrize(("backend", "profile", "hadamard"), _SOL_PROFILES)
def test_auto_gives_sols_rows_the_dense_rows_profiles(backend, profile, hadamard):
    resolved = AttentionA2AConfig(profile="auto", output="mori").resolve_for_backend(backend)

    assert (resolved.profile, resolved.hadamard_placement, resolved.output) == (profile, hadamard, "mori")


@pytest.mark.parametrize(
    ("profile", "backends"),
    [
        ("int8-e4m3", ("aiter_i8fp8", "aiter_i8fp8_sol")),
        ("e4m3-e4m3", ("aiter_fp8", "aiter_fp8_sol")),
        ("mxfp8-e4m3", ("aiter_mxfp8", "aiter_mxfp8_sol")),
        ("e4m3-mxfp6", ("aiter_f8f6", "aiter_f8f6_sol")),
        ("mxfp6-e4m3", ("aiter_f6f8", "aiter_f6f8_sol")),
        ("mxfp6-mxfp6", ("aiter_mxfp6", "aiter_f6f6", "aiter_mxfp6_sol", "aiter_f6f6_sol")),
        ("mxfp6-mxfp4", ("aiter_f6f4", "aiter_f6f4_sol")),
        ("mxfp4-mxfp4", ("aiter_mxfp4", "aiter_f4f4", "aiter_mxfp4_sol")),
    ],
)
def test_an_explicit_profile_accepts_every_backend_it_serves(profile, backends):
    policy = AttentionA2AConfig(profile=profile)

    for backend in backends:
        assert policy.resolve_for_backend(backend) is policy
    with pytest.raises(ValueError, match=f"requires backend {' or '.join(sorted(backends))}, got aiter_bf16"):
        policy.resolve_for_backend("aiter_bf16")


@pytest.mark.parametrize(("backend", "profile", "hadamard"), _SOL_PROFILES)
def test_sol_input_recipe_names_the_row_that_consumes_the_input_hop(backend, profile, hadamard):
    # aiter_f6f6_sol is another name for aiter_mxfp6_sol.
    row = backend.removeprefix("aiter_").removesuffix("_sol")
    assert sol_input_recipe(backend) == {"f6f6": "mxfp6"}.get(row, row)


def test_sol_input_recipe_ignores_the_dense_backends():
    assert sol_input_recipe(AttentionBackendType.AITER_FP8_SOL) == "fp8"
    assert sol_input_recipe(AttentionBackendType.AITER_I8FP8) is None
    assert sol_input_recipe("aiter_mxfp4") is None


@pytest.mark.parametrize(
    ("backend", "spans"),
    [
        ("aiter_i8fp8_sol", True),
        ("aiter_fp8_sol", True),
        # A per-tensor V.
        ("aiter_mxfp8_sol", True),
        # A per-tensor K.
        ("aiter_f8f6_sol", True),
        # A per-channel V.
        ("aiter_f6f8_sol", True),
        # E8M0 scales throughout, and K/V trimmed at valid_kv_len by the hop itself.
        ("aiter_mxfp6_sol", False),
        ("aiter_f6f6_sol", False),
        ("aiter_f6f4_sol", False),
        ("aiter_mxfp4_sol", False),
        ("aiter_i8fp8", False),
    ],
)
def test_the_sol_rows_with_a_k_or_v_scale_along_the_sequence_take_it_over_the_pad(backend, spans):
    assert sol_input_scales_span_kv_pad(backend) is spans


@pytest.mark.parametrize("backend", [backend for backend, _, _ in _SOL_PROFILES])
def test_the_packed_mx_sol_rows_are_those_aiter_routes_on_the_codes(backend):
    from xfuser.core.attention.sparsity.sol import SOL_ATTN_PREQUANTIZED_MX_RECIPES

    assert sol_input_is_packed_mx(backend) is (sol_input_recipe(backend) in SOL_ATTN_PREQUANTIZED_MX_RECIPES)
    assert not sol_input_is_packed_mx(backend.removesuffix("_sol"))


def test_an_output_only_policy_serves_every_backend():
    policy = AttentionA2AConfig(output="mori")

    assert policy.resolve_for_backend("aiter_mxfp4_sol") is policy
    assert policy.resolve_for_backend("aiter_mxfp6") is policy


def _output_hop_args(gemm_quantization, attention_backend="aiter_fp8", **kwargs):
    return xFuserArgs(
        model="test",
        ulysses_degree=8,
        attention_backend=attention_backend,
        attention_a2a="auto",
        attention_a2a_output="mori",
        gemm_quantization=gemm_quantization,
        **kwargs,
    )


@pytest.mark.parametrize(
    "gemm_quantization",
    ("fp8", "fp4", "fp6", "a6w4", "low=fp4,high=fp8", "low=fp4,high=fp6", "low=fp4,high=a6w4"),
)
@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_output_hop_accepts_gemm_profiles_with_quantized_projections(gemm_quantization):
    assert _output_hop_args(gemm_quantization).attention_a2a_output == "mori"


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.parametrize("gemm_quantization", (None, "none", "int8"))
def test_output_hop_rejects_gemm_profiles_without_quantized_projections(gemm_quantization):
    with pytest.raises(ValueError, match="--attention_a2a_output mori requires --gemm_quantization"):
        _output_hop_args(gemm_quantization)


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_output_hop_rejects_sequential_cpu_offload():
    with pytest.raises(ValueError, match="does not support --enable_sequential_cpu_offload"):
        _output_hop_args("fp4", enable_sequential_cpu_offload=True)


def _sol_hybrid_args(attention_a2a="auto", attention_a2a_output="mori", **kwargs):
    defaults = {
        "model": "test",
        "ulysses_degree": 8,
        "use_hybrid_attn_schedule": True,
        "hybrid_attn_low_precision_backend": "aiter_mxfp4_sol",
        "hybrid_attn_high_precision_backend": "aiter_i8fp8_sol",
        "gemm_quantization": "low=fp4,high=fp6",
    }
    return xFuserArgs(**{**defaults, **kwargs}, attention_a2a=attention_a2a, attention_a2a_output=attention_a2a_output)


@pytest.mark.parametrize("attention_a2a", ["auto", "none"])
def test_a_sol_hybrid_schedule_takes_the_output_hop(attention_a2a):
    """Under auto every step also takes the input hop, except the MX steps where AITER cannot
    serve their input (the runtime decides that)."""
    args = _sol_hybrid_args(attention_a2a=attention_a2a)

    assert (args.attention_a2a, args.attention_a2a_output) == (attention_a2a, "mori")


@pytest.mark.parametrize("low", [backend for backend, _, _ in _SOL_PROFILES if backend != "aiter_i8fp8_sol"])
def test_a_sol_hybrid_schedule_without_the_output_hop_takes_the_input_hop_alone(low):
    args = _sol_hybrid_args(attention_a2a_output="none", hybrid_attn_low_precision_backend=low)

    assert (args.attention_a2a, args.attention_a2a_output) == ("auto", "none")


_PACKED_MX_SOL_ROWS = [backend for backend, _, _ in _SOL_PROFILES if sol_input_is_packed_mx(backend)]


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.parametrize("backend", _PACKED_MX_SOL_ROWS)
def test_a_tilt_is_refused_at_startup_on_a_packed_mx_sol_row_over_the_input_hop(backend):
    match = f"--solattn_tilt_rank 1 does not run on attention backend {backend} over Attention A2A's input hop"
    with pytest.raises(ValueError, match=match):
        _output_hop_args("fp4", attention_backend=backend, solattn_tilt_rank=1)
    with pytest.raises(ValueError, match=match):
        _sol_hybrid_args(hybrid_attn_low_precision_backend=backend, solattn_tilt_rank=1)
    with pytest.raises(ValueError, match=match):
        _sol_hybrid_args(hybrid_attn_schedule=f"aiter_i8fp8_sol,{backend}", solattn_tilt_rank=1)


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_a_tilt_is_accepted_where_the_sol_row_can_serve_it():
    """On the rows with addressable codes over the input hop, and on an MX row that keeps its BF16 input."""
    assert _sol_hybrid_args(hybrid_attn_low_precision_backend="aiter_mxfp8_sol", solattn_tilt_rank=1)
    assert _sol_hybrid_args(attention_a2a="none", solattn_tilt_rank=1)
    assert _sol_hybrid_args(attention_a2a="none", attention_a2a_output="none", solattn_tilt_rank=1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_fp8_comms": True}, "--attention_a2a_output mori and --use_fp8_comms are mutually exclusive"),
        ({"ulysses_a2a": "sdma"}, "--attention_a2a_output mori and --ulysses_a2a sdma are mutually exclusive"),
        ({"batch_size": 2}, "--attention_a2a_output mori currently requires batch size 1"),
        ({"use_sparseattn_head_balance": True}, "does not support sparse-attention head balancing"),
    ],
)
def test_the_output_hop_alone_keeps_the_transport_requirements(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _sol_hybrid_args(attention_a2a="none", **kwargs)


def test_the_output_hop_alone_does_not_support_ring_parallelism():
    with pytest.raises(ValueError, match="--attention_a2a_output mori does not support ring parallelism"):
        xFuserArgs(
            model="test",
            ulysses_degree=4,
            ring_degree=2,
            attention_backend="aiter_mxfp4_sol",
            attention_a2a_output="mori",
            gemm_quantization="fp4",
        )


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


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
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


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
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


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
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


@pytest.mark.parametrize(
    ("backend", "v_format"),
    [
        (AttentionBackendType.AITER_F6F8, Fmt.NATIVE_FP8),
        (AttentionBackendType.AITER_MXFP6, Fmt.MXFP6),
        (AttentionBackendType.AITER_F6F6, Fmt.MXFP6),
    ],
)
def test_mxfp6_backend_names_say_what_v_is(backend, v_format):
    spec = registry.get(backend)

    assert backend in DENSE_BACKENDS
    assert spec.impl.target == "kernel:mha_v4_dense"
    assert (spec.impl.bound["fmt"].qk, spec.impl.bound["fmt"].v) == (Fmt.MXFP6, v_format)
    assert spec.impl.bound["fmt"].dense_on.names == ("gfx950",)
