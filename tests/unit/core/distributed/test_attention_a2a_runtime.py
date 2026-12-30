import builtins
import contextlib
import sys
from collections import namedtuple
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from xfuser.config.attention_a2a import AttentionA2AConfig
from xfuser.core.distributed import attention_a2a as fused_a2a_integration
from xfuser.config.attention_a2a_codecs import e4m3_external_scale_from_amax


@pytest.fixture(autouse=True)
def _reset_attention_a2a_state():
    fused_a2a_integration._INPUT_PENDING.clear()
    fused_a2a_integration._INPUT_COLLECTIVE_WAITS.clear()
    yield
    fused_a2a_integration._INPUT_PENDING.clear()
    fused_a2a_integration._INPUT_COLLECTIVE_WAITS.clear()
    fused_a2a_integration._ATTENTION_A2A_POLICY = AttentionA2AConfig()
    fused_a2a_integration._ATTENTION_A2A_TIER2_ENABLED = False
    fused_a2a_integration._ATTENTION_A2A_TIER1_ENABLED = False
    fused_a2a_integration._activate_attention_a2a_config(AttentionA2AConfig())


def test_tier2_probe_is_not_version_gated():
    with (
        mock.patch.object(torch, "__version__", "9.9.0"),
        mock.patch.object(torch.version, "git_version", "unvalidated"),
    ):
        supported, reason = fused_a2a_integration._tier2_support_status()

    assert supported
    assert reason is None


def test_lowering_cache_tag_follows_the_lowering_source_and_keeps_user_tags():
    prefix = fused_a2a_integration._LOWERING_CACHE_TAG_PREFIX
    with torch.compiler.config.patch(cache_key_tag=f"user,{prefix}0123456789abcdef"):
        fused_a2a_integration._tag_compile_caches_with_lowering("def lowering(): pass")
        first = torch.compiler.config.cache_key_tag
        fused_a2a_integration._tag_compile_caches_with_lowering("def lowering(): pass")
        repeated = torch.compiler.config.cache_key_tag
        fused_a2a_integration._tag_compile_caches_with_lowering("def lowering(): return None")
        changed = torch.compiler.config.cache_key_tag

    user, tag = first.split(",")
    assert user == "user"
    assert tag.startswith(prefix) and tag != f"{prefix}0123456789abcdef"
    assert repeated == first
    assert changed.split(",")[0] == "user" and changed != first


def test_tier2_probe_rejects_incompatible_signature():
    from torch._inductor import ir

    with mock.patch.object(
        ir._WaitKernel,
        "create_wait",
        lambda kernel: None,
    ):
        supported, reason = fused_a2a_integration._tier2_support_status()

    assert not supported
    assert "_WaitKernel.create_wait" in reason
    assert "incompatible signature" in reason


def test_configure_uses_tier1_when_tier2_is_unavailable():
    config = AttentionA2AConfig(profile="e4m3-e4m3")
    with (
        mock.patch.object(
            fused_a2a_integration,
            "_tier2_support_status",
            return_value=(False, "Tier-2 test failure"),
        ),
        mock.patch.object(
            fused_a2a_integration,
            "_tier1_support_status",
            return_value=(True, None),
        ),
        mock.patch.object(fused_a2a_integration, "preflight_attention_a2a") as preflight,
        mock.patch.object(fused_a2a_integration, "_register_input_collective") as register,
    ):
        fused_a2a_integration.configure_attention_a2a(config, "aiter_fp8")

    preflight.assert_called_once_with(config)
    register.assert_not_called()
    assert fused_a2a_integration.get_fused_a2a_mode() == 1
    assert fused_a2a_integration.get_attention_a2a_execution_path() == "tier1"


def test_configure_fails_when_both_compiler_tiers_are_unavailable():
    config = AttentionA2AConfig(profile="e4m3-e4m3")
    with (
        mock.patch.object(
            fused_a2a_integration,
            "_tier2_support_status",
            return_value=(False, "Tier-2 test failure"),
        ),
        mock.patch.object(
            fused_a2a_integration,
            "_tier1_support_status",
            return_value=(False, "Tier-1 test failure"),
        ),
        mock.patch.object(fused_a2a_integration, "preflight_attention_a2a") as preflight,
        pytest.raises(RuntimeError, match="--attention_a2a none"),
    ):
        fused_a2a_integration.configure_attention_a2a(config, "aiter_fp8")

    preflight.assert_not_called()


def test_disabled_feature_does_not_preflight_optional_dependencies():
    with mock.patch.object(fused_a2a_integration, "preflight_attention_a2a") as preflight:
        fused_a2a_integration.configure_attention_a2a(AttentionA2AConfig())

    preflight.assert_not_called()
    assert fused_a2a_integration.get_attention_a2a_execution_path() == "disabled"


def test_missing_mori_fails_preflight_before_allocation():
    real_import = builtins.__import__

    def import_without_mori(name, *args, **kwargs):
        if name == "mori.shmem":
            raise ModuleNotFoundError("No module named 'mori'")
        return real_import(name, *args, **kwargs)

    with (
        mock.patch.object(builtins, "__import__", import_without_mori),
        pytest.raises(RuntimeError, match="No module named 'mori'"),
    ):
        fused_a2a_integration.preflight_attention_a2a(AttentionA2AConfig(profile="e4m3-e4m3"))


def test_collects_public_per_role_results_without_copies():
    results = tuple(
        SimpleNamespace(
            payload=torch.empty(index + 1),
            scale=torch.empty(index + 2),
        )
        for index in range(3)
    )

    payloads, scales = fused_a2a_integration._collect_packed_role_results(results)

    assert all(payload is result.payload for payload, result in zip(payloads, results, strict=True))
    assert all(scale is result.scale for scale, result in zip(scales, results, strict=True))


@pytest.mark.parametrize(
    ("profile", "expected"),
    (
        ("e4m3-e4m3", None),
        ("e4m3-mxfp6", None),
        ("mxfp6-e4m3", None),
        ("mxfp6-mxfp6", 95),
        ("mxfp6-mxfp4", 95),
        ("mxfp4-mxfp4", 95),
    ),
)
def test_selects_direct_valid_kv_only_for_token_local_profiles(
    profile,
    expected,
):
    config = AttentionA2AConfig(profile=profile)

    assert (
        fused_a2a_integration._select_direct_valid_kv_len(
            config,
            95,
            64,
            2,
        )
        == expected
    )


def test_direct_valid_kv_falls_back_when_padding_spans_multiple_ranks():
    config = AttentionA2AConfig(profile="mxfp6-mxfp4")

    assert (
        fused_a2a_integration._select_direct_valid_kv_len(
            config,
            400,
            64,
            8,
        )
        is None
    )
    assert (
        fused_a2a_integration._select_direct_valid_kv_len(
            config,
            449,
            64,
            8,
        )
        == 449
    )


def test_tier2_waits_on_every_output():
    pending = tuple(torch.empty(index + 1) for index in range(6))
    wait = mock.Mock(side_effect=lambda tensor: tensor)

    outputs = fused_a2a_integration._wait_tier2_outputs(pending, wait)

    assert all(output is tensor for output, tensor in zip(outputs, pending, strict=True))
    assert [call.args[0] for call in wait.call_args_list] == list(pending)


def _install_pending_waits():
    results = tuple(SimpleNamespace(payload=torch.empty(index + 1), scale=torch.empty(index + 2)) for index in range(3))
    handle = ("test", 0, 0)
    events = [object() for _ in results]
    trio = {"events": list(events), "waited": -1, "stream": None}
    fused_a2a_integration._INPUT_PENDING[handle] = {"results": results, "trio_waits": trio}
    tensors = []
    for role, result in enumerate(results):
        for tensor in (result.payload, result.scale):
            fused_a2a_integration._INPUT_COLLECTIVE_WAITS[tensor.data_ptr()] = (trio, handle, role)
            tensors.append(tensor)
    return handle, trio, events, tensors


def test_tier2_waits_once_per_trio_on_the_latest_event():
    handle, _, events, tensors = _install_pending_waits()
    stream = mock.Mock()

    with mock.patch.object(torch.cuda, "current_stream", return_value=stream):
        for index in (2, 4, 3, 5, 0, 1):
            assert fused_a2a_integration._consume_input_collective_wait(tensors[index]) is tensors[index]

    stream.wait_event.assert_called_once_with(events[-1])
    assert handle not in fused_a2a_integration._INPUT_PENDING
    assert fused_a2a_integration._INPUT_COLLECTIVE_WAITS == {}


def test_tier2_wait_before_later_submits_waits_again_for_them():
    _, trio, events, tensors = _install_pending_waits()
    del trio["events"][1:]
    stream = mock.Mock()

    with mock.patch.object(torch.cuda, "current_stream", return_value=stream):
        fused_a2a_integration._consume_input_collective_wait(tensors[0])
        trio["events"].extend(events[1:])
        for tensor in tensors[1:]:
            fused_a2a_integration._consume_input_collective_wait(tensor)

    assert [call.args[0] for call in stream.wait_event.call_args_list] == [events[0], events[-1]]


_OUTPUT_MODULE = "aiter.ops.flydsl.attention_output_a2a_intranode"


class _FakeOutputOp:
    instances = []

    def __init__(self, *, rank, world_size, shape, group, codec):
        self.rank, self.world_size, self.shape, self.codec = rank, world_size, shape, codec
        self.destination_scales = []
        self.payload = torch.arange(6, dtype=torch.uint8)
        self.scale = torch.ones(2, dtype=torch.uint8)
        _FakeOutputOp.instances.append(self)

    def __call__(self, output, destination_scales=None):
        self.destination_scales.append(destination_scales)
        scale = self.scale if destination_scales is None else destination_scales[self.rank : self.rank + 1].view(1, 1)
        return SimpleNamespace(payload=self.payload, scale=scale)


@pytest.fixture
def fake_output_transport(monkeypatch):
    _FakeOutputOp.instances.clear()
    group = SimpleNamespace(group_name="ulysses")
    monkeypatch.setitem(sys.modules, _OUTPUT_MODULE, SimpleNamespace(AttentionOutputA2AIntraNodeOp=_FakeOutputOp))
    monkeypatch.setattr(fused_a2a_integration, "_group_ranks", lambda group: (0, 1))
    monkeypatch.setattr(fused_a2a_integration, "_init_mori", lambda group, ranks: None)
    monkeypatch.setattr(fused_a2a_integration.dist.distributed_c10d, "_resolve_process_group", lambda name: group)
    monkeypatch.setattr(fused_a2a_integration.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(fused_a2a_integration.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    yield group
    fused_a2a_integration._OUTPUT_OP_CACHE.clear()


def test_output_hop_caches_one_op_and_returns_its_buffers(fake_output_transport):
    output = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    payload, scale = fused_a2a_integration.fused_a2a_output(output, fake_output_transport, 1, "mxfp4")
    fused_a2a_integration.fused_a2a_output(output, fake_output_transport, 1, "mxfp4")

    (op,) = _FakeOutputOp.instances
    assert (op.rank, op.world_size, op.shape, op.codec) == (1, 2, (1, 8, 2, 128), "mxfp4")
    assert op.destination_scales == [None, None]
    assert payload.data_ptr() == op.payload.data_ptr()
    assert scale.data_ptr() == op.scale.data_ptr()


@pytest.mark.parametrize(
    ("arch", "float8_dtype"),
    [("gfx950:sramecc+:xnack-", torch.float8_e4m3fn), ("gfx942:sramecc+:xnack-", torch.float8_e4m3fnuz)],
)
def test_e4m3_external_scale_quantizes_each_destination_with_its_own_amax(
    fake_output_transport, monkeypatch, arch, float8_dtype
):
    monkeypatch.setattr(fused_a2a_integration, "device_arch", lambda: arch)
    output = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    output[:, :4] = 0.5
    output[:, 4:, 1, 7] = -3.140625

    _, scale = fused_a2a_integration.fused_a2a_output(output, fake_output_transport, 1, "e4m3_external_scale")

    (op,) = _FakeOutputOp.instances
    expected = e4m3_external_scale_from_amax(torch.tensor([0.5, 3.140625], dtype=torch.bfloat16), float8_dtype)
    assert torch.equal(op.destination_scales[0], expected)
    assert torch.equal(scale, expected[1:].view(1, 1))
    assert scale.storage_offset() == 0


def test_output_hop_rejects_codecs_without_an_xdit_consumer(fake_output_transport):
    output = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="unsupported Attention A2A output codec 'e4m3'"):
        fused_a2a_integration.fused_a2a_output(output, fake_output_transport, 0, "e4m3")
    assert _FakeOutputOp.instances == []


@pytest.mark.parametrize(
    ("codec", "payload_shape", "scale_shape", "scale_dtype"),
    [
        ("e4m3_external_scale", (1, 1184, 40, 128), (1, 1), torch.float32),
        ("mxfp4", (1184, 2560), (1280, 160), torch.uint8),
    ],
)
def test_output_fake_matches_the_projection_layouts(codec, payload_shape, scale_shape, scale_dtype):
    output = torch.empty(1, 9472, 5, 128, dtype=torch.bfloat16, device="meta")

    payload, scale = fused_a2a_integration._fused_a2a_output_fake(output, codec, 0, 8, "ulysses")

    assert (tuple(payload.shape), payload.dtype) == (payload_shape, torch.uint8)
    assert (tuple(scale.shape), scale.dtype) == (scale_shape, scale_dtype)


def test_output_preflight_requires_every_consumer_codec(monkeypatch):
    module = SimpleNamespace(
        ATTENTION_OUTPUT_A2A_CODECS=("e4m3", "mxfp4"),
        PackedAttentionOutputResult=namedtuple("PackedAttentionOutputResult", ("payload", "scale")),
    )
    monkeypatch.setitem(sys.modules, _OUTPUT_MODULE, module)

    with pytest.raises(
        RuntimeError, match=r"does not serve attention-output A2A codec\(s\) e4m3_external_scale, mxfp6 on gfx950"
    ):
        fused_a2a_integration._check_attention_output_a2a_contract("gfx950")

    module.ATTENTION_OUTPUT_A2A_CODECS = ("e4m3", "e4m3_external_scale", "mxfp4", "mxfp6")
    fused_a2a_integration._check_attention_output_a2a_contract("gfx950")


_INPUT_MODULE = "aiter.ops.flydsl.attention_a2a_intranode"


class _FakeInputOp:
    def __init__(self, *, rank, world_size, shape, quant=None, valid_kv_len=None, group):
        self.message = "expected codec 'e4m3', 'e4m3_pc', 'int8', 'mxfp4', 'mxfp6', 'mxfp6_p', or 'mxfp8'"


class _FakeInputOpWithoutPackedV:
    def __init__(self, *, rank, world_size, shape, quant=None, valid_kv_len=None, group):
        self.message = "expected codec 'e4m3', 'int8', 'mxfp4', 'mxfp6', or 'mxfp8'"


@pytest.fixture
def fake_preflight(monkeypatch):
    """Run the preflight against fake MoRI and AITER modules on a given architecture."""
    shmem = SimpleNamespace(
        shmem_get_unique_id=None,
        shmem_init_attr=None,
        MORI_SHMEM_INIT_WITH_UNIQUEID=None,
        mori_shmem_create_tensor=None,
        shmem_finalize=None,
    )
    monkeypatch.setitem(sys.modules, "mori", SimpleNamespace(shmem=shmem))
    monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
    monkeypatch.setattr(fused_a2a_integration, "_prepare_attention_a2a_packed_launcher", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def run(config, arch, input_op=_FakeInputOp):
        role_result = namedtuple("PackedRoleResult", ("payload", "scale"))
        module = SimpleNamespace(AttentionA2AIntraNodeOp=input_op, PackedRoleResult=role_result)
        monkeypatch.setitem(sys.modules, _INPUT_MODULE, module)
        properties = SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-")
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
        fused_a2a_integration.preflight_attention_a2a(config)

    return run


@pytest.mark.parametrize("profile", ["auto", "e4m3-e4m3", "int8-e4m3"])
def test_gfx942_preflight_accepts_auto_and_the_non_mx_profiles(fake_preflight, profile):
    """gfx942 has no MX attention backend, so auto there never needs the packed-V codecs."""
    fake_preflight(AttentionA2AConfig(profile=profile), "gfx942", input_op=_FakeInputOpWithoutPackedV)


def test_gfx942_preflight_names_the_mx_profile_it_refuses(fake_preflight):
    with pytest.raises(RuntimeError, match="profile mxfp6-e4m3 requires gfx950; gfx942 serves e4m3-e4m3, int8-e4m3"):
        fake_preflight(AttentionA2AConfig(profile="mxfp6-e4m3"), "gfx942")


def test_gfx950_auto_preflight_requires_the_packed_v_codecs(fake_preflight):
    with pytest.raises(RuntimeError, match=r"lacks Attention A2A codec\(s\) e4m3_pc, mxfp6_p"):
        fake_preflight(AttentionA2AConfig(profile="auto"), "gfx950", input_op=_FakeInputOpWithoutPackedV)

    fake_preflight(AttentionA2AConfig(profile="auto"), "gfx950")


def test_preflight_refuses_other_architectures(fake_preflight):
    with pytest.raises(RuntimeError, match="requires gfx942 or gfx950, found gfx90a"):
        fake_preflight(AttentionA2AConfig(profile="e4m3-e4m3"), "gfx90a")


def test_gfx942_output_hop_needs_an_aiter_that_serves_external_scale_there(fake_preflight, monkeypatch):
    module = SimpleNamespace(
        ATTENTION_OUTPUT_A2A_CODECS=("e4m3", "e4m3_external_scale", "mxfp4", "mxfp6"),
        PackedAttentionOutputResult=namedtuple("PackedAttentionOutputResult", ("payload", "scale")),
    )
    monkeypatch.setitem(sys.modules, _OUTPUT_MODULE, module)
    config = AttentionA2AConfig(profile="e4m3-e4m3", output="mori")

    with pytest.raises(
        RuntimeError, match=r"does not serve attention-output A2A codec\(s\) e4m3_external_scale on gfx942"
    ):
        fake_preflight(config, "gfx942")

    module.ATTENTION_OUTPUT_A2A_ARCH_CODECS = {
        "gfx942": ("e4m3", "e4m3_external_scale"),
        "gfx950": module.ATTENTION_OUTPUT_A2A_CODECS,
    }
    fake_preflight(config, "gfx942")


def test_output_only_preflight_checks_the_output_hop_but_not_the_input_transport(fake_preflight, monkeypatch):
    """Without the input hop, AITER's input transport is never constructed, so its contract does not matter."""
    output_module = SimpleNamespace(
        ATTENTION_OUTPUT_A2A_CODECS=("e4m3", "e4m3_external_scale", "mxfp4", "mxfp6"),
        PackedAttentionOutputResult=namedtuple("PackedAttentionOutputResult", ("payload", "scale")),
    )
    monkeypatch.setitem(sys.modules, _OUTPUT_MODULE, output_module)
    monkeypatch.setattr(
        fused_a2a_integration,
        "_prepare_attention_a2a_packed_launcher",
        mock.Mock(side_effect=AssertionError("the input launcher must not be prepared")),
    )

    fake_preflight(AttentionA2AConfig(output="mori"), "gfx950", input_op=_FakeInputOpWithoutPackedV)

    output_module.ATTENTION_OUTPUT_A2A_CODECS = ("e4m3",)
    with pytest.raises(RuntimeError, match=r"does not serve attention-output A2A codec\(s\)"):
        fake_preflight(AttentionA2AConfig(output="mori"), "gfx950")
    with pytest.raises(
        RuntimeError, match=r"does not serve attention-output A2A codec\(s\) e4m3_external_scale on gfx942"
    ):
        fake_preflight(AttentionA2AConfig(output="mori"), "gfx942")
    output_module.ATTENTION_OUTPUT_A2A_ARCH_CODECS = {"gfx942": ("e4m3", "e4m3_external_scale")}
    fake_preflight(AttentionA2AConfig(output="mori"), "gfx942")
    with pytest.raises(RuntimeError, match="the Attention A2A output hop requires gfx942 or gfx950, found gfx90a"):
        fake_preflight(AttentionA2AConfig(output="mori"), "gfx90a")


def _configure_on_tier1(config, backend, **kwargs):
    with (
        mock.patch.object(fused_a2a_integration, "_tier2_support_status", return_value=(False, "unavailable")),
        mock.patch.object(fused_a2a_integration, "_tier1_support_status", return_value=(True, None)),
        mock.patch.object(fused_a2a_integration, "preflight_attention_a2a") as preflight,
    ):
        fused_a2a_integration.configure_attention_a2a(config, backend, **kwargs)
    return preflight


@pytest.mark.parametrize("backend", ["aiter_mxfp4_sol", None])
def test_an_output_only_policy_runs_the_output_hop_without_the_input_hop(backend):
    config = AttentionA2AConfig(output="mori")

    preflight = _configure_on_tier1(config, backend)

    preflight.assert_called_once_with(config)
    assert fused_a2a_integration.get_fused_a2a_mode() == 0
    assert fused_a2a_integration.use_fused_a2a_output()


def test_auto_alternates_between_both_hops_and_the_output_hop_alone():
    _configure_on_tier1(AttentionA2AConfig(profile="auto", output="mori"), "aiter_f6f8")
    assert (fused_a2a_integration.get_fused_a2a_mode(), fused_a2a_integration.use_fused_a2a_output()) == (1, True)

    fused_a2a_integration.activate_attention_a2a_backend("aiter_mxfp4_sparge")
    assert fused_a2a_integration.get_fused_a2a_profile() == "none"
    assert (fused_a2a_integration.get_fused_a2a_mode(), fused_a2a_integration.use_fused_a2a_output()) == (0, True)

    fused_a2a_integration.activate_attention_a2a_backend("aiter_f6f8")
    assert fused_a2a_integration.get_fused_a2a_profile() == "mxfp6-e4m3"
    assert (fused_a2a_integration.get_fused_a2a_mode(), fused_a2a_integration.use_fused_a2a_output()) == (1, True)


def _sol_prequantized(reason):
    """Make this AITER serve Sol-Attn rows over pre-quantized operands (reason None) or not."""
    return mock.patch("xfuser.core.attention.sparsity.sol.sol_attn_prequantized_unavailable", return_value=reason)


# The Sol-Attn rows with an MXFP4 or MXFP6 operand, which need AITER to route and pool on their
# codes, and their profiles.
_SOL_MX_ROWS = pytest.mark.parametrize(
    ("backend", "profile"),
    [
        ("aiter_f8f6_sol", "e4m3-mxfp6"),
        ("aiter_f6f8_sol", "mxfp6-e4m3"),
        ("aiter_mxfp6_sol", "mxfp6-mxfp6"),
        ("aiter_f6f6_sol", "mxfp6-mxfp6"),
        ("aiter_f6f4_sol", "mxfp6-mxfp4"),
        ("aiter_mxfp4_sol", "mxfp4-mxfp4"),
    ],
)


@_SOL_MX_ROWS
def test_auto_gives_an_mx_sol_row_both_hops_where_aiter_serves_it(backend, profile):
    with _sol_prequantized(None):
        _configure_on_tier1(AttentionA2AConfig(profile="auto", output="mori"), backend)

    assert fused_a2a_integration.get_fused_a2a_profile() == profile
    assert (fused_a2a_integration.get_fused_a2a_mode(), fused_a2a_integration.use_fused_a2a_output()) == (1, True)


@_SOL_MX_ROWS
def test_auto_keeps_an_mx_sol_rows_steps_on_the_output_hop_with_an_aiter_that_cannot_serve_them(backend, profile):
    with _sol_prequantized("needs an AITER whose mha_v4_sol_prequantized serves it"):
        _configure_on_tier1(AttentionA2AConfig(profile="auto", output="mori"), "aiter_mxfp6")
        fused_a2a_integration.activate_attention_a2a_backend(backend)

    assert fused_a2a_integration.get_fused_a2a_profile() == "none"
    assert (fused_a2a_integration.get_fused_a2a_mode(), fused_a2a_integration.use_fused_a2a_output()) == (0, True)


@_SOL_MX_ROWS
def test_an_explicit_profile_refuses_the_mx_sol_row_aiter_cannot_serve(backend, profile):
    with (
        _sol_prequantized("needs an AITER whose mha_v4_sol_prequantized serves it"),
        pytest.raises(ValueError, match=f"input hop for {backend}: needs an AITER whose mha_v4_sol_prequantized"),
    ):
        _configure_on_tier1(AttentionA2AConfig(profile=profile, output="mori"), backend)


@_SOL_MX_ROWS
def test_auto_without_the_output_hop_refuses_the_mx_sol_row_aiter_cannot_serve(backend, profile):
    """A single backend is the one the run uses, so Attention A2A is refused rather than dropped."""
    with (
        _sol_prequantized("needs an AITER whose mha_v4_sol_prequantized serves it"),
        pytest.raises(ValueError, match=f"input hop for {backend}: needs an AITER whose mha_v4_sol_prequantized"),
    ):
        _configure_on_tier1(AttentionA2AConfig(profile="auto", output="none"), backend)


def test_a_hybrid_schedule_starts_from_a_backend_the_input_hop_does_not_serve():
    """The initialization backend is not part of the schedule: the first step's backend is."""
    policy = AttentionA2AConfig(profile="auto", output="none")
    with _sol_prequantized("needs an AITER whose mha_v4_sol_prequantized serves it"):
        for placeholder in ("aiter_mxfp4_sol", "sdpa"):
            _configure_on_tier1(policy, placeholder, hybrid_schedule=True)
            assert fused_a2a_integration.get_fused_a2a_mode() == 0

    fused_a2a_integration.activate_attention_a2a_backend("aiter_i8fp8")
    assert fused_a2a_integration.get_fused_a2a_profile() == "int8-e4m3"
    with pytest.raises(ValueError, match="'sdpa' has no packed Attention A2A recipe"):
        _configure_on_tier1(policy, "sdpa")


@pytest.mark.parametrize("output", ["none", "mori"])
def test_a_schedule_with_a_row_aiter_cannot_serve_is_refused_when_set_without_the_output_hop(output):
    """Not at the row's first step, midway through the run."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed.attention_schedule import AttentionSchedule
    from xfuser.core.distributed.runtime_state import DiTRuntimeState

    state = object.__new__(DiTRuntimeState)
    state.runtime_config = SimpleNamespace(attention_a2a=AttentionA2AConfig(profile="auto", output=output))
    schedule = AttentionSchedule([AttentionBackendType.AITER_I8FP8, AttentionBackendType.AITER_MXFP4_SOL])
    refusal = (
        pytest.raises(ValueError, match="input hop for aiter_mxfp4_sol: needs an AITER")
        if output == "none"
        else contextlib.nullcontext()
    )
    with (
        _sol_prequantized("needs an AITER whose mha_v4_sol_prequantized serves it"),
        mock.patch.object(DiTRuntimeState, "_check_if_backend_compatible_with_current_configuration"),
        refusal,
    ):
        state.set_attention_schedule(schedule, total_steps=2)


def test_output_hop_follows_the_active_recipe():
    with (
        mock.patch.object(fused_a2a_integration, "_tier2_support_status", return_value=(False, "unavailable")),
        mock.patch.object(fused_a2a_integration, "_tier1_support_status", return_value=(True, None)),
        mock.patch.object(fused_a2a_integration, "preflight_attention_a2a"),
    ):
        fused_a2a_integration.configure_attention_a2a(AttentionA2AConfig(profile="auto", output="mori"), "aiter_f6f8")

    assert fused_a2a_integration.get_fused_a2a_profile() == "mxfp6-e4m3"
    assert fused_a2a_integration.use_fused_a2a_output()

    fused_a2a_integration._activate_attention_a2a_config(AttentionA2AConfig())
    assert not fused_a2a_integration.use_fused_a2a_output()


@pytest.mark.parametrize("pending", [1, 0], ids=["error_pending", "clean"])
def test_shutdown_clears_the_hip_error_moris_finalize_leaves(monkeypatch, pending):
    """A stale error in HIP's last-error slot fails whatever kernel PyTorch launches next, which
    since the L2 eviction in destroy_distributed_environment is its torch.zeros."""
    finalized = []
    shmem = SimpleNamespace(shmem_finalize=lambda: finalized.append(True))
    monkeypatch.setitem(sys.modules, "mori", SimpleNamespace(shmem=shmem))
    monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
    slot = [pending]

    def hip_get_last_error():
        error, slot[0] = slot[0], 0
        return error

    hip = SimpleNamespace(hipGetLastError=hip_get_last_error, hipGetErrorName=lambda error: b"hipErrorInvalidValue")
    monkeypatch.setattr(fused_a2a_integration.ctypes, "CDLL", lambda name: hip)
    warning = mock.Mock()
    monkeypatch.setattr(fused_a2a_integration.logger, "warning", warning)
    monkeypatch.setattr(fused_a2a_integration, "_MORI_GROUP_KEY", ("group", (0, 1)))

    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        fused_a2a_integration.shutdown_attention_a2a()

    assert finalized == [True]
    assert slot == [0]
    if pending:
        assert "hipErrorInvalidValue" in warning.call_args.args
    else:
        warning.assert_not_called()


def test_output_ops_freeze_the_policy_until_shutdown():
    fused_a2a_integration._OUTPUT_OP_CACHE["op"] = object()

    with pytest.raises(RuntimeError, match="cannot change after its runtime state is created"):
        fused_a2a_integration.configure_attention_a2a(AttentionA2AConfig(profile="e4m3-e4m3", output="mori"))
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        fused_a2a_integration.shutdown_attention_a2a()

    assert fused_a2a_integration._OUTPUT_OP_CACHE == {}


def test_input_side_stream_disabled_returns_none(monkeypatch):
    monkeypatch.setattr(fused_a2a_integration, "_FUSED_A2A_SIDESTREAM", False)
    monkeypatch.setattr(fused_a2a_integration, "_INPUT_SIDE_STREAMS", {})
    assert fused_a2a_integration._input_side_stream(SimpleNamespace(type="cuda")) is None


@pytest.mark.parametrize("group_rank", [0, 1])
def test_mori_takes_its_unique_id_from_the_ulysses_groups_first_rank(monkeypatch, group_rank):
    """With CFG parallelism the second half's Ulysses group does not hold global rank 0."""
    shmem = SimpleNamespace(
        MORI_SHMEM_INIT_WITH_UNIQUEID=7,
        shmem_get_unique_id=mock.Mock(return_value=b"id"),
        shmem_init_attr=mock.Mock(),
    )
    monkeypatch.setitem(sys.modules, "mori", SimpleNamespace(shmem=shmem))
    monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
    broadcasts = []

    def broadcast_object_list(objects, src, group):
        broadcasts.append(src)
        objects[0] = b"id"

    dist = fused_a2a_integration.dist
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: "mori group")
    monkeypatch.setattr(torch._C._distributed_c10d, "_register_process_group", lambda name, group: None)
    monkeypatch.setattr(dist, "get_rank", lambda group: group_rank)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: 4 + rank)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(fused_a2a_integration, "_MORI_GROUP_KEY", None)
    monkeypatch.setattr(fused_a2a_integration, "_MORI_CPU_GROUP", None)

    fused_a2a_integration._init_mori(object(), (4, 5, 6, 7))

    assert broadcasts == [4]
    assert shmem.shmem_get_unique_id.called == (group_rank == 0)
    shmem.shmem_init_attr.assert_called_once_with(7, group_rank, 4, b"id")
