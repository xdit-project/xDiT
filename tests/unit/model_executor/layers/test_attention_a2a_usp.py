import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from xfuser.core.attention.backends.aiter_mha_v4 import attention_a2a as aiter_attention_a2a
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.model_executor.layers import usp

_ULYSSES_GROUP = SimpleNamespace(group_name="test")


def _runtime_state():
    return SimpleNamespace(
        attention_backend=AttentionBackendType.AITER_FP8,
        fp8_comms=None,
        runtime_config=SimpleNamespace(
            use_sparseattn_head_balance=False,
        ),
    )


def test_trims_plain_packed_attention_padding():
    key = torch.empty(1, 16, 2, 128, dtype=torch.uint8)
    value = torch.empty_like(key)
    scales = (
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
    )

    key, value, scales = aiter_attention_a2a.trim_aiter_mha_v4_a2a_padding(
        key,
        value,
        scales,
        13,
        ("e4m3", "e4m3", "e4m3"),
        "e4m3-e4m3",
    )

    assert key.shape[1] == value.shape[1] == 13
    assert all(scale.numel() == 1 for scale in scales)


def test_tiled_padding_is_compacted_by_the_aiter_backend_adapter():
    key = torch.empty(1, 256, 2, 64, dtype=torch.uint8)
    value = torch.empty_like(key)
    scales = (torch.empty(1), torch.empty(1), torch.empty(1))
    compact = tuple(torch.empty(1) for _ in range(4))

    with mock.patch.object(
        aiter_attention_a2a,
        "_compact_aiter_mha_v4_kv",
        return_value=compact,
    ) as compact_kv:
        result = aiter_attention_a2a.trim_aiter_mha_v4_a2a_padding(
            key,
            value,
            scales,
            127,
            ("mxfp4", "mxfp4", "mxfp4"),
            "mxfp4-mxfp4",
        )

    compact_kv.assert_called_once_with(
        key,
        value,
        scales[1],
        scales[2],
        127,
        "mxfp4-mxfp4",
    )
    assert result[0] is compact[0]
    assert result[1] is compact[1]
    assert result[2][0] is scales[0]
    assert all(actual is expected for actual, expected in zip(result[2][1:], compact[2:], strict=True))


def _patch_packed_usp(stack, *, output_hop):
    packed_query = torch.empty(1, 16, 2, 128, dtype=torch.uint8)
    packed = (packed_query, torch.empty_like(packed_query), torch.empty_like(packed_query))
    for name, value in {
        "get_sequence_parallel_world_size": 2,
        "get_ulysses_parallel_world_size": 2,
        "get_ulysses_parallel_rank": 0,
        "get_ring_parallel_world_size": 1,
        "get_runtime_state": _runtime_state(),
        "_ulysses_extra_inputs": [],
        "_has_kv_cache": False,
        "get_fused_a2a_mode": 1,
        "use_fused_a2a_packed": True,
        "use_fused_a2a_output": output_hop,
        "get_fused_a2a_profile": "e4m3-e4m3",
    }.items():
        stack.enter_context(mock.patch.object(usp, name, return_value=value))
    stack.enter_context(mock.patch.object(usp, "get_ulysses_parallel_group", return_value=_ULYSSES_GROUP))
    return stack.enter_context(
        mock.patch.object(usp, "fused_a2a_input", return_value=(packed, (torch.empty(1),) * 3)),
    )


class _Projection:
    prequantized_input_codec = "mxfp4"

    def __init__(self):
        self.calls = []

    def forward_prequantized(self, payload, scale, logical_shape):
        self.calls.append((payload, scale, logical_shape))
        return torch.ones(logical_shape)


def _call_projected(projection):
    query = torch.randn(1, 4, 8, 128)
    return usp.usp_attention_a2a_projected(
        query,
        torch.randn_like(query),
        torch.randn_like(query),
        projection=projection,
        attn_layer=object(),
    )


def test_projected_output_hop_projects_the_mori_output_instead_of_rccl():
    output = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16)
    payload, scale = torch.empty(4, dtype=torch.uint8), torch.empty(1, 1)
    projection = _Projection()

    with contextlib.ExitStack() as stack:
        _patch_packed_usp(stack, output_hop=True)
        stack.enter_context(mock.patch.object(usp, "launch_attention_a2a_packed", return_value=output))
        output_hop = stack.enter_context(mock.patch.object(usp, "fused_a2a_output", return_value=(payload, scale)))
        rccl_output = stack.enter_context(mock.patch.object(usp, "_ft_c_output_all_to_all"))
        result = _call_projected(projection)
        output_hop.assert_called_once_with(output, _ULYSSES_GROUP, 0, "mxfp4")

    rccl_output.assert_not_called()
    assert projection.calls == [(payload, scale, (1, 8, 4 * 128))]
    assert torch.equal(result, torch.ones(1, 8, 4 * 128))


def test_projected_output_hop_rejects_a_bf16_projection_before_transport():
    with contextlib.ExitStack() as stack:
        input_a2a = _patch_packed_usp(stack, output_hop=True)
        with pytest.raises(RuntimeError, match="requires a quantized output projection; Linear consumes"):
            _call_projected(nn.Linear(8, 8))

    input_a2a.assert_not_called()


def test_projected_output_hop_requires_the_output_hop():
    with contextlib.ExitStack() as stack:
        input_a2a = _patch_packed_usp(stack, output_hop=False)
        with pytest.raises(ValueError, match="requires the Attention A2A output hop"):
            _call_projected(_Projection())

    input_a2a.assert_not_called()


def test_projected_output_hop_without_the_input_hop_replaces_usps_output_exchange():
    head_sharded = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16).transpose(1, 2)
    payload, scale = torch.empty(4, dtype=torch.uint8), torch.empty(1, 1)
    projection = _Projection()
    query = torch.randn(1, 4, 8, 128)

    with (
        mock.patch.object(usp, "get_fused_a2a_mode", return_value=0),
        mock.patch.object(usp, "use_fused_a2a_output", return_value=True),
        mock.patch.object(usp, "get_ulysses_parallel_group", return_value=_ULYSSES_GROUP),
        mock.patch.object(usp, "get_ulysses_parallel_rank", return_value=0),
        mock.patch.object(usp, "USP", return_value=head_sharded) as regular_input,
        mock.patch.object(usp, "fused_a2a_input") as input_a2a,
        mock.patch.object(usp, "fused_a2a_output", return_value=(payload, scale)) as output_hop,
    ):
        result = usp.usp_attention_a2a_projected(
            query,
            torch.randn_like(query),
            torch.randn_like(query),
            projection=projection,
            attn_layer="attn",
            attention_kwargs={"valid_kv_len": 7},
            backend=AttentionBackendType.AITER_MXFP4_SOL,
            head_balance_layer="attn",
        )

    input_a2a.assert_not_called()
    assert regular_input.call_args.kwargs == {
        "backend": AttentionBackendType.AITER_MXFP4_SOL,
        "attn_layer": "attn",
        "attention_kwargs": {"valid_kv_len": 7},
        "head_balance_layer": "attn",
        "exchange_output": False,
    }
    hop_input = output_hop.call_args.args[0]
    assert hop_input.is_contiguous()
    assert hop_input.data_ptr() == head_sharded.data_ptr()
    assert output_hop.call_args.args[1:] == (_ULYSSES_GROUP, 0, "mxfp4")
    assert projection.calls == [(payload, scale, (1, 8, 4 * 128))]
    assert torch.equal(result, torch.ones(1, 8, 4 * 128))


def test_projected_output_hop_without_the_input_hop_refuses_interleaved_input():
    query = torch.randn(1, 4, 8, 128)

    with (
        mock.patch.object(usp, "get_fused_a2a_mode", return_value=0),
        mock.patch.object(usp, "use_fused_a2a_output", return_value=True),
        mock.patch.object(usp, "USP") as regular_input,
        pytest.raises(ValueError, match="interleaved input requires eligible Attention A2A transport"),
    ):
        usp.usp_attention_a2a_projected(query, query, query, projection=_Projection(), pending=object())

    regular_input.assert_not_called()


def _patch_plain_ulysses(stack, *, ulysses=2, ring=1, attention2d=False):
    def input_exchange(tensor):
        b, h, s, d = tensor.shape
        return tensor.reshape(b, h // ulysses, s * ulysses, d)

    for name, value in {
        "get_sequence_parallel_world_size": ulysses * ring,
        "get_ulysses_parallel_world_size": ulysses,
        "get_ring_parallel_world_size": ring,
        "is_attention2d_enabled": attention2d,
        "get_runtime_state": _runtime_state(),
        "_ulysses_extra_inputs": [],
        "_has_kv_cache": False,
        "get_fused_a2a_mode": 0,
        "fp8_attention_kwargs": {},
    }.items():
        stack.enter_context(mock.patch.object(usp, name, return_value=value))
    stack.enter_context(
        mock.patch.object(
            usp,
            "apply_head_balance",
            side_effect=lambda q, k, v, layer, **kwargs: (q, k, v, False, kwargs["attention_kwargs"]),
        )
    )
    stack.enter_context(mock.patch.object(usp, "_ft_c_input_all_to_all", side_effect=input_exchange))
    return stack.enter_context(mock.patch.object(usp, "_ft_c_output_all_to_all"))


def test_usp_returns_the_head_sharded_output_instead_of_exchanging_it():
    query = torch.randn(1, 4, 8, 128)
    head_sharded = torch.randn(1, 2, 16, 128)

    with contextlib.ExitStack() as stack:
        output_exchange = _patch_plain_ulysses(stack)
        attention = stack.enter_context(
            mock.patch.object(usp, "_get_attention_function", return_value=mock.Mock(return_value=(head_sharded, None)))
        )
        result = usp.USP(
            query,
            torch.randn_like(query),
            torch.randn_like(query),
            backend=AttentionBackendType.AITER_MXFP4_SOL,
            attn_layer=object(),
            attention_kwargs={},
            exchange_output=False,
        )

    assert result is head_sharded
    attention.assert_called_once_with(backend=AttentionBackendType.AITER_MXFP4_SOL)
    assert attention.return_value.call_args.args[0].shape == (1, 2, 16, 128)
    output_exchange.assert_not_called()


@pytest.mark.parametrize(
    ("setup", "call", "error", "message"),
    [
        ({"ring": 2}, {}, NotImplementedError, "only under Ulysses-only parallelism"),
        ({"ulysses": 1}, {}, NotImplementedError, "only under Ulysses-only parallelism"),
        ({"attention2d": True}, {}, NotImplementedError, "only under Ulysses-only parallelism"),
        ({}, {"joint_strategy": "rear"}, NotImplementedError, "for joint attention"),
    ],
)
def test_usp_has_no_head_sharded_output_outside_plain_ulysses(setup, call, error, message):
    query = torch.randn(1, 4, 8, 128)
    if "joint_strategy" in call:
        call = {**call, "joint_query": query, "joint_key": query, "joint_value": query}

    with contextlib.ExitStack() as stack:
        _patch_plain_ulysses(stack, **setup)
        attention = stack.enter_context(mock.patch.object(usp, "_get_attention_function"))
        with pytest.raises(error, match=message):
            usp.USP(query, query, query, attention_kwargs={}, exchange_output=False, **call)

    attention.assert_not_called()


def test_usp_leaves_the_input_hops_output_to_usp_attention_a2a_projected():
    query = torch.randn(1, 4, 8, 128)

    with contextlib.ExitStack() as stack:
        _patch_plain_ulysses(stack)
        stack.enter_context(mock.patch.object(usp, "get_fused_a2a_mode", return_value=1))
        input_a2a = stack.enter_context(mock.patch.object(usp, "fused_a2a_input"))
        with pytest.raises(ValueError, match="has its own output path: usp_attention_a2a_projected"):
            usp.USP(query, query, query, attention_a2a_enabled=True, exchange_output=False)

    input_a2a.assert_not_called()


def test_routes_packed_a2a_input_and_rccl_output():
    query = torch.randn(1, 4, 8, 128)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    packed_query = torch.empty(1, 16, 2, 128, dtype=torch.uint8)
    packed_key = torch.empty_like(packed_query)
    packed_value = torch.empty_like(packed_query)
    packed_scales = (
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
    )
    attention_output = torch.randn(1, 2, 16, 128)
    final_output = torch.randn_like(attention_output)

    with (
        mock.patch.object(usp, "get_ulysses_parallel_world_size", return_value=2),
        mock.patch.object(usp, "get_ulysses_parallel_rank", return_value=0),
        mock.patch.object(usp, "get_ring_parallel_world_size", return_value=1),
        mock.patch.object(usp, "get_ulysses_parallel_group", return_value=_ULYSSES_GROUP),
        mock.patch.object(usp, "get_runtime_state", return_value=_runtime_state()),
        mock.patch.object(usp, "_ulysses_extra_inputs", return_value=[]),
        mock.patch.object(usp, "_has_kv_cache", return_value=False),
        mock.patch.object(usp, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(usp, "use_fused_a2a_packed", return_value=True),
        mock.patch.object(usp, "get_fused_a2a_profile", return_value="e4m3-e4m3"),
        mock.patch.object(
            usp,
            "fused_a2a_input",
            return_value=(
                (packed_query, packed_key, packed_value),
                packed_scales,
            ),
        ) as input_a2a,
        mock.patch.object(
            usp,
            "launch_attention_a2a_packed",
            return_value=attention_output.transpose(1, 2),
        ) as packed_attention,
        mock.patch.object(
            usp,
            "_ft_c_output_all_to_all",
            return_value=final_output,
        ) as output_a2a,
    ):
        result = usp.USP(
            query,
            key,
            value,
            backend=AttentionBackendType.AITER_FP8,
            attn_layer=object(),
            attention_kwargs={"valid_kv_len": 13},
            attention_a2a_enabled=True,
        )

    assert result is final_output
    input_a2a.assert_called_once()
    assert input_a2a.call_args.kwargs["valid_kv_len"] == 13
    packed_attention.assert_called_once()
    assert output_a2a.call_count == 1
    assert torch.equal(output_a2a.call_args.args[0], attention_output)
    assert not hasattr(torch.ops.xfuser, "attention_a2a_packed_attention")
    packed_args = packed_attention.call_args.args
    assert packed_args[0] is packed_query
    assert packed_args[1].shape[1] == 13
    assert packed_args[2].shape[1] == 13


def test_a_sol_backend_runs_its_own_row_over_the_packed_input():
    query = torch.randn(1, 4, 8, 128)
    packed = tuple(torch.empty(1, 16, 2, 128, dtype=torch.uint8) for _ in range(3))
    packed_scales = tuple(torch.empty(1) for _ in range(3))
    attention_output = torch.randn(1, 16, 2, 128)
    step = torch.tensor(3)
    runtime = _runtime_state()
    runtime.attention_backend = AttentionBackendType.AITER_I8FP8_SOL
    attention_kwargs = {"valid_kv_len": 13, "solattn_beta": 0.25}

    with contextlib.ExitStack() as stack:
        for name, value in {
            "get_ulysses_parallel_world_size": 2,
            "get_ulysses_parallel_rank": 0,
            "get_ring_parallel_world_size": 1,
            "get_ulysses_parallel_group": _ULYSSES_GROUP,
            "get_runtime_state": runtime,
            "_ulysses_extra_inputs": [],
            "_has_kv_cache": False,
            "use_fused_a2a_packed": True,
            "get_fused_a2a_profile": "int8-e4m3",
            "get_fused_a2a_codecs": ("int8", "int8", "e4m3"),
            "fused_a2a_input": (packed, packed_scales),
            "_current_step": step,
        }.items():
            stack.enter_context(mock.patch.object(usp, name, return_value=value))
        sol_attention = stack.enter_context(
            mock.patch.object(usp, "launch_attention_a2a_sol", return_value=attention_output)
        )
        dense_attention = stack.enter_context(mock.patch.object(usp, "launch_attention_a2a_packed"))
        result = usp._attention_a2a_mha(
            query,
            query,
            query,
            dropout_p=0.0,
            is_causal=False,
            joint_strategy=None,
            attn_layer=object(),
            attention_kwargs=attention_kwargs,
            kv_head_repeat=1,
            pending=None,
        )

    assert result is attention_output
    dense_attention.assert_not_called()
    args, kwargs = sol_attention.call_args
    assert args[0] is packed[0]
    assert args[1].shape[1] == args[2].shape[1] == 13
    assert all(actual is expected for actual, expected in zip(args[3:6], packed_scales, strict=True))
    call = args[6]
    assert (call.step, call.attention_kwargs, call.ulysses_world_size, call.ring_world_size) == (
        step,
        attention_kwargs,
        2,
        1,
    )
    assert kwargs == {"recipe": "i8fp8"}


@pytest.mark.parametrize(
    "backend",
    [
        AttentionBackendType.AITER_I8FP8_SOL,
        # A per-tensor V scale.
        AttentionBackendType.AITER_MXFP8_SOL,
        # A per-tensor K scale.
        AttentionBackendType.AITER_F8F6_SOL,
        # A per-channel V scale.
        AttentionBackendType.AITER_MXFP6_SOL,
    ],
)
@pytest.mark.parametrize(("rank", "zeroed"), [(1, slice(5, 8)), (0, slice(0, 0))])
def test_a_sol_backend_zeroes_the_kv_pad_rows_its_rank_holds_before_the_input_hop(backend, rank, zeroed):
    """Sol-Attn quantizes K/V over the valid tokens; the hop's per-tensor and per-channel scales
    span every row."""
    runtime = _runtime_state()
    runtime.attention_backend = backend
    key = torch.ones(1, 8, 2, 128)

    with (
        mock.patch.object(usp, "get_runtime_state", return_value=runtime),
        mock.patch.object(usp, "get_ulysses_parallel_rank", return_value=rank),
    ):
        result = usp._zero_trailing_kv_pad_for_sol(key, 13, sequence_dim=1)

    assert result is key
    expected = torch.ones_like(key)
    expected[:, zeroed] = 0
    assert torch.equal(key, expected)


@pytest.mark.parametrize(
    ("backend", "valid_kv_len"),
    [
        (AttentionBackendType.AITER_I8FP8, 13),
        # E8M0 scales throughout, and K/V trimmed at valid_kv_len by the hop itself.
        (AttentionBackendType.AITER_MXFP4_SOL, 13),
        (AttentionBackendType.AITER_F6F6_SOL, 13),
        (AttentionBackendType.AITER_F6F4_SOL, 13),
        (AttentionBackendType.AITER_I8FP8_SOL, None),
    ],
)
def test_the_kv_pad_rows_stay_as_they_are_unless_a_sol_rows_scales_span_them(backend, valid_kv_len):
    runtime = _runtime_state()
    runtime.attention_backend = backend
    key = torch.ones(1, 8, 2, 128)

    with (
        mock.patch.object(usp, "get_runtime_state", return_value=runtime),
        mock.patch.object(usp, "get_ulysses_parallel_rank", return_value=1),
    ):
        usp._zero_trailing_kv_pad_for_sol(key, valid_kv_len, sequence_dim=1)

    assert torch.equal(key, torch.ones_like(key))


def test_rejects_arbitrary_varlen_packing_before_transport():
    query = torch.randn(1, 4, 8, 128)
    runtime = _runtime_state()
    kwargs = {
        "indices_k": torch.arange(8),
        "cu_seqlens_k": torch.tensor([0, 8]),
        "max_seqlen_k": 8,
    }

    with (
        mock.patch.object(usp, "get_ulysses_parallel_world_size", return_value=2),
        mock.patch.object(usp, "get_ring_parallel_world_size", return_value=1),
        mock.patch.object(usp, "get_runtime_state", return_value=runtime),
        mock.patch.object(usp, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(usp, "use_fused_a2a_packed", return_value=True),
        mock.patch.object(usp, "get_fused_a2a_profile", return_value="e4m3-e4m3"),
        mock.patch.object(usp, "_ulysses_extra_inputs", return_value=[]),
        mock.patch.object(usp, "_has_kv_cache", return_value=False),
        mock.patch.object(usp, "fused_a2a_input") as input_a2a,
        torch.no_grad(),
    ):
        try:
            usp.USP(
                query,
                query,
                query,
                backend=AttentionBackendType.AITER_FP8,
                attn_layer=object(),
                attention_kwargs=kwargs,
                attention_a2a_enabled=True,
            )
        except NotImplementedError as exc:
            assert "arbitrary varlen key packing" in str(exc)
        else:
            raise AssertionError("expected arbitrary varlen packing rejection")

    input_a2a.assert_not_called()
