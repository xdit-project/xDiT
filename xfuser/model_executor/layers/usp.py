# This file implements USP.
import functools
from typing import Optional, Tuple

import torch
import torch.distributed._functional_collectives as ft_c

from torch.distributed.tensor.experimental._attention import _templated_ring_attention

from xfuser.core.distributed import (
    model_parallel_is_initialized,
    get_sequence_parallel_world_size,
    get_ulysses_parallel_world_size,
    get_ring_parallel_world_size,
    get_ring_parallel_rank,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_group,
    get_ring_parallel_group,
    get_attention2d_row_group,
    get_attention2d_col_group,
    is_attention2d_enabled,
    get_runtime_state,
    runtime_state_is_initialized,
)

from xfuser.compat import version_at_least
from xfuser.core.attention.backends.aiter_mha_v4.attention_a2a import (
    trim_aiter_mha_v4_a2a_padding,
)
from xfuser.core.cache_manager.cache_manager import get_cache_manager
from xfuser.model_executor.layers.attention_mask import (
    AttentionMaskWithMeta,
    MaskMetaCache,
    make_attn_mask_with_meta,
    real_keys_lead,
)
from xfuser.logger import init_logger
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import AttentionBackendType, VarlenPacking
from xfuser.core.attention.spec import AttnCall
from xfuser.core.attention.spec import Sparsity
from xfuser.core.distributed.fp8_comms import (
    fp8_attention_kwargs,
    fp8_comms_input_all_to_all,
    fp8_comms_output_all_to_all,
    fp8_observe_output,
)
from xfuser.core.attention.sparsity.head_balance import (
    apply_head_balance,
    revert_head_balance,
)
from xfuser.core.distributed.attention_a2a import (
    fused_a2a_input,
    fused_a2a_input_role,
    fused_a2a_output,
    get_fused_a2a_codecs,
    get_fused_a2a_mode,
    get_fused_a2a_profile,
    launch_attention_a2a_packed,
    launch_attention_a2a_sol,
    use_fused_a2a_interleave,
    use_fused_a2a_output,
    use_fused_a2a_packed,
)
from xfuser.config.attention_a2a import sol_input_recipe, sol_input_scales_span_kv_pad
from xfuser.core.distributed import flydsl_ulysses
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.layers.ulysses_layout import from_send_layout
from xfuser.model_executor.layers.quantized_attention_output import (
    QuantizedAttentionOutput,
    attention_output_codec,
    project_attention_output,
)

# Backends whose kernel cost can be load-balanced across Ulysses ranks, i.e. the
# ones that write a per-head cost into the head-balance "cost sink". The Sparge
# backends get there by reducing the block mask they build; the AITER Sol
# backends reduce the one their own routing returned. Backends absent here
# publish no cost, so head balancing is a clean no-op for them.
_HEAD_BALANCE_BACKENDS = attention_registry.types_where(head_balanced=True)

_FP8_NCCL_NEEDS_VIEW = not version_at_least(torch.__version__, "2.11.0")
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2, torch.float8_e5m2fnuz)
_warned_fp8_comms_missing_attn = False
logger = init_logger(__name__)


def _compile_capture_bypasses_attention() -> bool:
    return runtime_state_is_initialized() and getattr(
        get_runtime_state(),
        "_xdit_compile_capture_bypass_attention",
        False,
    )


def _warn_fp8_comms_missing_attn():
    global _warned_fp8_comms_missing_attn
    if _warned_fp8_comms_missing_attn:
        return
    runtime_state = get_runtime_state()
    if runtime_state.fp8_comms is None or get_ulysses_parallel_world_size() <= 1:
        return
    _warned_fp8_comms_missing_attn = True
    logger.warning(
        "use_fp8_comms is enabled but USP was called without attn_layer "
        "(or a module with fp8 scale buffers). FP8 all-to-all will not run on this path."
    )


# A backend that needs per-head tensors of its own alongside query/key/value
# lists their ``attention_kwargs`` keys under this one, and USP carries them
# through the same Ulysses exchange without knowing what they mean.
ULYSSES_EXTRA_INPUTS_KEY = "ulysses_extra_inputs"


def ring_attn(
    attention_function, query, key, value, dropout_p=0.0, is_causal=False, joint_attn_kwargs=None, attention_kwargs=None
):
    kwargs = {
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "joint_attn_kwargs": joint_attn_kwargs,
        "attention_kwargs": attention_kwargs,
    }
    if version_at_least(torch.__version__, "2.6.0"):
        from torch.distributed.tensor.experimental._attention import _cp_options

        _cp_options.enable_load_balance = False
        out, *_ = _templated_ring_attention(
            get_ring_parallel_group(),
            1,
            attention_function,
            query,
            key,
            value,
            **kwargs,
        )
    else:
        out, *_ = _templated_ring_attention(
            get_ring_parallel_group(),
            attention_function,
            query,
            key,
            value,
            **kwargs,
        )
    return out


def _maybe_wait(tensor: torch.Tensor) -> torch.Tensor:
    """
    When tracing the code, the result tensor is not an AsyncCollectiveTensor,
    so we cannot call ``wait()``.
    """
    if isinstance(tensor, ft_c.AsyncCollectiveTensor):
        return tensor.wait()
    return tensor


def _sdpa_all_to_all_single(x):
    x_shape = x.shape
    x_dtype = x.dtype
    x = x.flatten()
    # NCCL does not support FP8 collectives before PyTorch 2.11, view as uint8 (same width) for the transfer.
    if _FP8_NCCL_NEEDS_VIEW and x_dtype in _FP8_DTYPES:
        x = x.view(torch.uint8)
    x = ft_c.all_to_all_single(x, output_split_sizes=None, input_split_sizes=None, group=get_ulysses_parallel_group())
    x = _maybe_wait(x)
    x = x.view(x_dtype).reshape(x_shape)
    return x


def _ft_c_input_all_to_all(x):
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, "x must have 4 dimensions, got {}".format(x.ndim)
    b, h, s, d = x.shape
    assert h % world_size == 0, "h must be divisible by world_size, got {} and {}".format(h, world_size)

    x = x.permute(1, 0, 2, 3).contiguous()
    x = _sdpa_all_to_all_single(x)
    x = x.reshape(world_size, h // world_size, b, -1, d).permute(2, 1, 0, 3, 4).reshape(b, h // world_size, -1, d)
    return x


def _combined_qkv_all_to_all(q, k, v, *extra):
    """Concatenate query, key, value tensors and perform a single all-to-all communication.

    Extra tensors shaped like q ride the same exchange and are returned after v.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return (q, k, v, *extra)

    assert q.ndim == 4, f"q must have 4 dimensions, got {q.ndim}"
    b, h, s, d = q.shape
    assert h % world_size == 0, f"h must be divisible by world_size, got {h} and {world_size}"

    n = 3 + len(extra)
    # [n, b, h, s, d]
    qkv = torch.stack([q, k, v, *extra], dim=0)
    # [n, b, P, h/P, s, d]
    qkv = qkv.view(n, b, world_size, h // world_size, s, d)
    # [P, n, b, h/P, s, d]
    qkv = qkv.permute(2, 0, 1, 3, 4, 5).contiguous()

    qkv = _sdpa_all_to_all_single(qkv)

    # [n, b, h/P, P*s, d]  — reshape directly avoids the intermediate
    # contiguous copy that the separate permute+view required.
    qkv = qkv.permute(1, 2, 3, 0, 4, 5).reshape(n, b, h // world_size, -1, d)

    return torch.unbind(qkv, dim=0)


def _combined_gqa_qkv_all_to_all(q, k, v, *extra):
    """Exchange GQA Q/K/V in one collective without expanding KV heads.

    Every destination receives its contiguous query-head shard and the
    corresponding compact KV-head shard from every source rank. Query-shaped
    extra tensors can share the same collective.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return (q, k, v, *extra)

    tensors = (q, k, v, *extra)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError("GQA all-to-all inputs must all have four dimensions.")
    if k.shape != v.shape:
        raise ValueError(
            f"GQA key and value tensors must have identical shapes, got {tuple(k.shape)} and {tuple(v.shape)}."
        )

    batch_size, _, _, head_dim = q.shape
    if any(tensor.shape[0] != batch_size or tensor.shape[-1] != head_dim for tensor in tensors):
        raise ValueError("GQA all-to-all inputs must share batch and head dimensions.")
    if any(tensor.shape[1] % world_size != 0 for tensor in tensors):
        raise ValueError("Every GQA head count must be divisible by the Ulysses world size.")
    if any(tensor.shape != q.shape for tensor in extra):
        raise ValueError("Extra GQA all-to-all inputs must match the query shape.")

    packed_chunks = []
    metadata = []
    for tensor in tensors:
        _, heads, sequence_length, tensor_head_dim = tensor.shape
        local_heads = heads // world_size
        # Match _ft_c_input_all_to_all's destination-major layout, then pack
        # unequal Q and KV payloads into one equally split collective.
        packed_chunks.append(tensor.permute(1, 0, 2, 3).contiguous().reshape(world_size, -1))
        metadata.append((local_heads, sequence_length, tensor_head_dim))

    chunk_sizes = [chunk.shape[1] for chunk in packed_chunks]
    exchanged = _sdpa_all_to_all_single(torch.cat(packed_chunks, dim=1))

    outputs = []
    for chunk, (local_heads, sequence_length, tensor_head_dim) in zip(exchanged.split(chunk_sizes, dim=1), metadata):
        outputs.append(
            chunk.view(
                world_size,
                local_heads,
                batch_size,
                sequence_length,
                tensor_head_dim,
            )
            .permute(2, 1, 0, 3, 4)
            .reshape(batch_size, local_heads, -1, tensor_head_dim)
        )
    return tuple(outputs)


def _repeat_kv_heads(key, value, repeats):
    if repeats == 1:
        return key, value
    return (
        key.repeat_interleave(repeats, dim=1),
        value.repeat_interleave(repeats, dim=1),
    )


def _validate_gqa_params(
    query,
    key,
    value,
    kv_head_repeat,
    joint_strategy,
):
    if isinstance(kv_head_repeat, bool) or not isinstance(kv_head_repeat, int):
        raise TypeError("kv_head_repeat must be an integer.")
    if kv_head_repeat < 1:
        raise ValueError("kv_head_repeat must be at least 1.")
    if kv_head_repeat == 1:
        return

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("GQA query, key, and value must have four dimensions.")
    if key.shape[1] != value.shape[1]:
        raise ValueError("GQA key and value must have the same head count.")
    if query.shape[1] != key.shape[1] * kv_head_repeat:
        raise ValueError(
            f"Query heads ({query.shape[1]}) must equal KV heads "
            f"({key.shape[1]}) times kv_head_repeat ({kv_head_repeat})."
        )

    ulysses_world_size = get_ulysses_parallel_world_size()
    if ulysses_world_size > 1 and key.shape[1] % ulysses_world_size != 0:
        raise ValueError(
            f"KV heads ({key.shape[1]}) must be divisible by the Ulysses world size ({ulysses_world_size})."
        )
    if joint_strategy is not None:
        raise NotImplementedError("GQA KV repetition does not support joint tensors.")


def _ft_c_output_all_to_all(x):
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, "x must have 4 dimensions, got {}".format(x.ndim)
    b, h, s, d = x.shape
    assert s % world_size == 0, "s must be divisible by world_size, got {} and {}".format(s, world_size)

    x = x.permute(2, 0, 1, 3).contiguous()
    x = _sdpa_all_to_all_single(x)
    x = x.reshape(world_size, s // world_size, b, -1, d).permute(2, 0, 3, 1, 4).reshape(b, -1, s // world_size, d)
    return x


def _packed_input_all_to_all(tensors):
    """One Ulysses input exchange for several [b, h, s_i, d_i] tensors (s_i may differ)."""
    world_size = get_ulysses_parallel_world_size()
    chunks = [t.permute(1, 0, 2, 3).contiguous().reshape(world_size, -1) for t in tensors]
    sizes = [c.shape[1] for c in chunks]
    exchanged = _sdpa_all_to_all_single(torch.cat(chunks, dim=1))
    outputs = []
    for chunk, t in zip(exchanged.split(sizes, dim=1), tensors):
        b, h, s, d = t.shape
        outputs.append(
            chunk.reshape(world_size, h // world_size, b, s, d)
            .permute(2, 1, 0, 3, 4)
            .reshape(b, h // world_size, -1, d)
        )
    return outputs


def _packed_output_all_to_all(tensors):
    """One Ulysses output exchange for several [b, h/P, S_i, d] tensors (S_i may differ)."""
    world_size = get_ulysses_parallel_world_size()
    chunks = [t.permute(2, 0, 1, 3).contiguous().reshape(world_size, -1) for t in tensors]
    sizes = [c.shape[1] for c in chunks]
    exchanged = _sdpa_all_to_all_single(torch.cat(chunks, dim=1))
    outputs = []
    for chunk, t in zip(exchanged.split(sizes, dim=1), tensors):
        b, hl, s, d = t.shape
        outputs.append(
            chunk.reshape(world_size, s // world_size, b, hl, d)
            .permute(2, 0, 3, 1, 4)
            .reshape(b, -1, s // world_size, d)
        )
    return outputs


def _plain_ulysses_exchange() -> bool:
    """True when Ulysses attention is a bare all-to-all around the backend, so a
    caller may run the exchange itself. Anything else goes through USP."""
    return (
        get_ulysses_parallel_world_size() > 1
        and get_ring_parallel_world_size() == 1
        and not is_attention2d_enabled()
        and not _compile_capture_bypasses_attention()
        and get_runtime_state().fp8_comms is None
        and not usp_sdma.selected()
        and not flydsl_ulysses.selected()
    )


def plain_ulysses_exchange(attn_layer=None) -> bool:
    """Whether ``USP_bshd`` runs the exchange itself for ``attn_layer``, rather than hand it to USP.

    For callers whose USP path does more than ``USP_bshd``'s fallback passes on: FP8 comms and
    PipeFusion's KV cache are resolved from the attention module, which ``USP_bshd`` does not take.
    """
    return _plain_ulysses_exchange() and not _has_kv_cache(attn_layer)


def USP_pair(qkv_a, qkv_b, kwargs_a=None, kwargs_b=None):
    """Ulysses-only attention for two independent sequences with one input and one
    output all-to-all shared by both."""
    if not _plain_ulysses_exchange():
        return (
            USP(*qkv_a, dropout_p=0.0, is_causal=False, attention_kwargs=kwargs_a, combine_qkv_a2a=True),
            USP(*qkv_b, dropout_p=0.0, is_causal=False, attention_kwargs=kwargs_b, combine_qkv_a2a=True),
        )
    backend = get_runtime_state().attention_backend
    attention_function = _get_attention_function(backend=None)
    q_a, k_a, v_a, q_b, k_b, v_b = _packed_input_all_to_all((*qkv_a, *qkv_b))
    outs = []
    for q, k, v, kw in ((q_a, k_a, v_a, kwargs_a), (q_b, k_b, v_b, kwargs_b)):
        k, v, kw = _trim_trailing_kv_padding(k, v, kw, backend)
        out, _ = attention_function(
            q, k, v, dropout_p=0.0, is_causal=False, joint_attn_kwargs=None, attention_kwargs=kw
        )
        outs.append(out)
    return tuple(_packed_output_all_to_all(outs))


def _swap_leading_dims(x):
    """``[M, N, H, D]`` -> ``[N, M, H, D]``, contiguous when ``x`` is; a view when M or N is 1.

    A strided copy costs per element, so it moves the rows as int64: on B200 a bf16 copy takes a
    third to two thirds of the time.
    """
    if 1 in x.shape[:2]:
        return x.transpose(0, 1)
    rows = x.flatten(2).view(torch.int64).transpose(0, 1).contiguous()
    return rows.view(x.dtype).unflatten(2, x.shape[2:])


def USP_bshd(query, key, value, attention_kwargs=None, batch: int = 1, heads: Optional[int] = None):
    """Ulysses attention on token-major send buffers; returns ``[B, S/P, H*D]``.

    ``query``/``key``/``value`` are ``[P, S/P, B * H'/P, D]`` (``ulysses_layout.to_send_layout``):
    chunk ``p`` holds this rank's tokens for the heads rank ``p`` owns, e.g. as written by
    ``flydsl_fused_qk_norm_rope(..., send_world=P)``. The input all-to-all then lands as one BSHD
    ``[1, S, B * H'/P, D]`` tensor the backend reads in place, and the backend's BSHD output is
    already the output all-to-all's send buffer, so the head-major transposes and copies USP pays
    on both sides go away. ``batch`` is the number of batch entries folded into the head axis and
    ``heads`` the head count before padding. An ``attn_mask`` or real keys differ per batch entry,
    so with either the backend gets the entries as ``[B, S, H'/P, D]``: the exchange stays the same,
    but reading its buffers costs a copy, unless the backend ``reads_strided_rows``. Falls back to
    USP whenever the exchange is not a plain all-to-all.
    """
    world, local_len, local_heads, head_dim = query.shape
    if not _plain_ulysses_exchange() or world != get_ulysses_parallel_world_size():

        def head_major(x):
            return from_send_layout(x, batch).unflatten(-1, (-1, head_dim)).transpose(1, 2)

        out = USP(
            head_major(query),
            head_major(key),
            head_major(value),
            dropout_p=0.0,
            is_causal=False,
            attention_kwargs=attention_kwargs,
            combine_qkv_a2a=True,
        )
        return out.transpose(1, 2)[:, :, :heads].flatten(2)

    kwargs = attention_kwargs or {}
    per_entry_keys = any(kwargs.get(name) is not None for name in ("attn_mask", "indices_k", "row_keys"))
    rows = batch if per_entry_keys else 1
    backend = get_runtime_state().attention_backend
    strided = kwargs.get("seqlens_k") is not None and attention_registry.get(backend).reads_strided_rows

    def exchange_in(x):
        x = _sdpa_all_to_all_single(x).view(world * local_len, rows, local_heads // rows, head_dim)
        return (x.transpose(0, 1) if strided else _swap_leading_dims(x)).transpose(1, 2)

    query, key, value = exchange_in(query), exchange_in(key), exchange_in(value)
    key, value, attention_kwargs = _trim_trailing_kv_padding(key, value, attention_kwargs, backend)
    out, _ = _get_attention_function()(
        query, key, value, dropout_p=0.0, is_causal=False, joint_attn_kwargs=None, attention_kwargs=attention_kwargs
    )
    out = _swap_leading_dims(out.transpose(1, 2)).contiguous().view(world, local_len, local_heads, head_dim)
    return from_send_layout(_sdpa_all_to_all_single(out), batch, heads)


def _preprocess_joint_tensors(joint_key, joint_value):
    """
    Preprocess the joint key and value tensors for Ulysses parallelism.
    """
    ulysses_world_size = get_ulysses_parallel_world_size()
    ulysses_rank = get_ulysses_parallel_rank()
    attn_heads_per_ulysses_rank = joint_key.shape[1] // ulysses_world_size
    joint_key = joint_key.transpose(1, 2)
    joint_value = joint_value.transpose(1, 2)
    joint_key = joint_key[
        ...,
        attn_heads_per_ulysses_rank * ulysses_rank : attn_heads_per_ulysses_rank * (ulysses_rank + 1),
        :,
    ].transpose(1, 2)
    joint_value = joint_value[
        ...,
        attn_heads_per_ulysses_rank * ulysses_rank : attn_heads_per_ulysses_rank * (ulysses_rank + 1),
        :,
    ].transpose(1, 2)
    return joint_key, joint_value


def _concat_joint_tensor(tensor, joint_tensor, joint_strategy, dim):
    """
    Concatenate the joint tensor to the main tensor based on the joint strategy.
    """
    if joint_strategy == "rear":
        tensor = torch.cat([tensor, joint_tensor], dim=dim)
    elif joint_strategy == "front":
        tensor = torch.cat([joint_tensor, tensor], dim=dim)
    else:
        raise ValueError(f"Invalid joint_strategy: {joint_strategy}")
    return tensor


def _update_and_get_kv_cache(key, value, attn_layer):
    """
    Update and get the key and value cache for pipeline parallelism.
    """
    key, value = get_cache_manager().update_and_get_kv_cache(
        new_kv=[key.transpose(1, 2), value.transpose(1, 2)],
        layer=attn_layer,
        slice_dim=1,
        layer_type="attn",
    )
    key = key.transpose(1, 2).contiguous()
    value = value.transpose(1, 2).contiguous()
    return key, value


def _has_kv_cache(attn_layer) -> bool:
    """Return whether PipeFusion registered a KV cache for this attention layer."""
    return attn_layer is not None and get_cache_manager().has_cache_entry(attn_layer)


def masked_attention_backend(query, key, value, attention_kwargs, backend=None):
    """Keep the selected backend when it honors the mask; otherwise select SDPA.

    Call before communication or quantization. Shape constraints remain in dispatch.
    """
    kwargs = attention_kwargs or {}
    if kwargs.get("attn_mask") is None or kwargs.get("indices_k") is not None:
        return backend
    selected = backend if backend is not None else get_runtime_state().attention_backend
    spec = attention_registry.get(selected)
    while spec is not None:
        if spec.applies_attn_mask:
            return selected
        spec = spec._fallback
    if (
        any(tensor.dtype in _FP8_DTYPES for tensor in (query, key, value))
        or kwargs.get("pre_quantized", False)
        or any(kwargs.get(name) is not None for name in ("q_descale", "k_descale", "v_descale"))
    ):
        raise NotImplementedError("Masked SDPA fallback does not support prequantized inputs")
    return AttentionBackendType.SDPA


def _serves_packed_keys(backend, key, attention_kwargs) -> bool:
    """Whether the selected backend will honour the packing itself."""
    spec = attention_registry.find(backend)
    if spec is None:
        return False
    probe = AttnCall(
        varlen=VarlenPacking.from_kwargs(attention_kwargs),
        attention_kwargs=attention_kwargs,
    )
    return spec.rejects(key, key, key, probe) is None


def _trim_trailing_kv_padding(key, value, attention_kwargs, backend=None):
    """Slice a uniform padded K/V suffix while retaining every query row.

    Returns the kwargs the backend should see: once the pad has been sliced
    the packing has been honoured, so it is cleared -- left in place, it would
    describe keys that are no longer there. Keys are set to None rather than
    removed, because torch.compile guards on this dict's key set.
    """
    kwargs = attention_kwargs or {}
    valid_kv_len = kwargs.get("valid_kv_len")
    if valid_kv_len is None:
        return key, value, attention_kwargs
    if kwargs.get("indices_k") is not None and _serves_packed_keys(backend, key, kwargs):
        # A backend that accepts packed keys handles the pad itself, and
        # slicing first would leave its indices pointing past the end of K.
        return key, value, attention_kwargs
    if not 0 < valid_kv_len <= key.shape[2]:
        raise ValueError(f"valid_kv_len must be in [1, {key.shape[2]}], got {valid_kv_len}.")

    consumed = kwargs
    if kwargs.get("indices_k") is not None:
        consumed = dict(kwargs)
        consumed["indices_k"] = None
        consumed["cu_seqlens_k"] = None
        consumed["max_seqlen_k"] = None
    return key[:, :, :valid_kv_len], value[:, :, :valid_kv_len], consumed


# Spatial sparse setup strips the rows past the published `thw` layout itself
# before reordering Q and K/V. SSTA also drops `encoder_sp_padding` from text.
# Trimming K/V first breaks the equal Q/K/V lengths required by these paths.
_SPARSITY_STRIPPING_SP_PAD = (Sparsity.SSTA, Sparsity.SPARGE, Sparsity.VSA)


def _backend_strips_sp_pad(backend, attention_kwargs) -> bool:
    spec = attention_registry.find(backend)
    return spec is not None and spec.sparsity in _SPARSITY_STRIPPING_SP_PAD and attention_kwargs.get("thw") is not None


def _ring_trim_trailing_kv_padding(attention_function, valid_kv_len, shard_len):
    """Drop the trailing pad from whichever K/V shard each ring step attends to.

    No single slice before the ring is right, because the shards rotate. With
    the Ulysses-low layout of split_sequence_parallel_ranks, the ring shards
    are contiguous in global order, so only the last ring rank's shard ends
    in pad, and torch's ring hands step ``i`` the shard of ring rank
    ``(rank - i) % size``. The slice is
    taken inside the step, so the shard sent on keeps the equal shape the ring
    exchange needs. Steps are counted in place, as concat_joint_tensors_decorator
    does, which is how the count stays traceable by torch.compile.
    """
    ring_rank = get_ring_parallel_rank()
    ring_size = get_ring_parallel_world_size()
    if valid_kv_len <= (ring_size - 1) * shard_len:
        # A shard holding nothing but pad would need an empty attention call.
        raise NotImplementedError(
            f"The SP pad spans more than one ring shard (valid_kv_len={valid_kv_len}, "
            f"shard length {shard_len}, ring degree {ring_size})."
        )
    state = [0]  # {"step": 0}

    @functools.wraps(attention_function)
    def wrapper(query, key, value, *args, **kwargs):
        source = (ring_rank - state[0]) % ring_size
        state[0] += 1
        valid = valid_kv_len - source * shard_len
        if valid < shard_len:
            key, value = key[:, :, :valid], value[:, :, :valid]
        return attention_function(query, key, value, *args, **kwargs)

    return wrapper


def key_padding_mask(cache: MaskMetaCache, key, build_mask, *extra):
    """The key-padding mask for USP calls whose keys ``build_mask(key, *extra)`` partly masks.

    ``build_mask`` returns a ``[batch, keys]`` bool mask, True for the keys to
    attend to, over every key the backend sees and in that order: each rank's
    keys in rank order after the Ulysses all-to-all, the sequence-parallel pad
    included (False), with joint keys where USP joins them. The call carries it
    through ``key_padding_attention_kwargs``, which drops ``valid_kv_len`` so
    that USP trims nothing.

    The selected backend keeps the masked keys out, never another one:

    - one whose every kernel applies ``attn_mask`` (SDPA, SDPA_MATH,
      SDPA_EFFICIENT, cuDNN) gets the mask alone, as ``[batch, 1, 1, keys]``;
    - one that attends over the packed keys of all rows in one call
      (FlashAttention 2 to 4, AITER) gets an AttentionMaskWithMeta;
    - any other dense backend gets a tuple of each row's real keys, a count
      when they lead the row and else their indices, and is called once per row.

    The last two cost a host sync, so ``cache`` builds them once per ``key``
    and ``extra``, outside compiled graphs. FP8 communication, ring attention
    and sparse backends (Sol-Attn included) raise, before the first attention
    call: such a run would attend to the masked keys.
    """
    spec = _key_padding_backend()
    if spec.applies_attn_mask:
        return build_mask(key, *extra)[:, None, None, :]
    return cache.get(key, _real_keys, spec.type, build_mask, *extra)


def _real_keys(key, backend, build_mask, *extra):
    """The keys ``build_mask`` leaves, packed for one call or per row (see ``key_padding_mask``)."""
    mask = build_mask(key, *extra)
    spec = attention_registry.get(backend)
    leading = real_keys_lead(mask)
    lengths = mask.sum(-1).tolist()
    if not spec.accepts.attends_packed_rows(min(lengths)):
        return tuple(lengths) if leading else tuple(row.nonzero().flatten() for row in mask)
    padding = make_attn_mask_with_meta(mask)
    if leading and spec.reads_strided_rows:
        padding.seqlens_k = mask.sum(-1, dtype=torch.int32)
    return padding


def key_padding_attention_kwargs(attention_kwargs, key_padding):
    """A USP call's ``attention_kwargs`` with ``key_padding`` from ``key_padding_mask``, or unchanged without one.

    The mask covers the sequence-parallel pad, so the call declares no
    ``valid_kv_len``: USP would trim the keys the mask and its packed indices
    describe. Returns a new dict; a wrapper's shared one outlives the call.
    """
    if key_padding is None:
        return attention_kwargs
    if isinstance(key_padding, AttentionMaskWithMeta):
        # Without the mask, which a packing backend ignores and the SDMA all-to-all does not carry.
        keys = {
            "indices_k": key_padding.indices_k,
            "cu_seqlens_k": key_padding.cu_seqlens_k,
            "max_seqlen_k": key_padding.max_seqlen_k,
            "seqlens_k": key_padding.seqlens_k,
        }
    elif isinstance(key_padding, tuple):
        keys = {"row_keys": key_padding}
    else:
        keys = {"attn_mask": key_padding}
    return {**(attention_kwargs or {}), **keys, "valid_kv_len": None}


def _attend_row_by_row(attend, query, key, value, row_keys):
    """``attend`` on each batch entry alone, over its ``row_keys``: a count of leading keys, or their indices."""
    outputs = []
    for row, keys in enumerate(row_keys):
        q, k, v = (x[row : row + 1] for x in (query, key, value))
        if isinstance(keys, torch.Tensor):
            # Gathered as BSHD, the layout most kernels read, so that they need no second copy.
            k, v = (x.transpose(1, 2).index_select(1, keys).transpose(1, 2) for x in (k, v))
        else:
            k, v = k[:, :, :keys], v[:, :, :keys]
        outputs.append(attend(q, k, v)[0].transpose(1, 2))
    return torch.cat(outputs).transpose(1, 2), None


def _key_padding_backend():
    """The selected backend's spec when this run can keep a key-padding mask's keys out, else raise."""
    runtime_state = get_runtime_state()
    if runtime_state.fp8_comms is not None:
        # FP8 communication hands pre-quantized Q/K/V to AITER_FP8 or AITER_FLYDSL_FP8, and neither
        # pre-quantized kernel takes an attn_mask or packed keys. Delete this guard once one does, or
        # once their calls are tested one row at a time.
        raise ValueError(
            "--use_fp8_comms cannot be combined with batched prompts of different lengths: the attention "
            "kernels that take pre-quantized inputs cannot keep the padded prompt tokens out. Use equal-length "
            "prompts, one prompt per call, or drop --use_fp8_comms. Guidance that batches a prompt with its "
            "negative prompt counts as such a batch; --use_cfg_parallel runs them apart."
        )
    ring_degree = get_ring_parallel_world_size()
    if ring_degree > 1:
        # Each ring step attends to one shard of the keys, but the mask and its packed indices cover all of
        # them. Delete this guard once the step slices both to its shard, as _ring_trim_trailing_kv_padding
        # slices the pad. Z-Image batches a prompt with its negative prompt by default and so reaches this
        # whenever the two differ in length; --use_cfg_parallel avoids it.
        raise NotImplementedError(
            "Batched prompts of different lengths cannot run with ring attention: the attention mask covers all "
            f"keys, but each ring step sees one shard of them (ring degree {ring_degree}). Use equal-length "
            "prompts, one prompt per call (--use_cfg_parallel runs a prompt and its negative prompt apart), or "
            "a ring degree of 1."
        )
    selected = runtime_state.attention_backend
    spec = attention_registry.find(selected)
    if spec is None:
        raise NotImplementedError(f"Attention backend {selected} not registered.")
    if spec.sparsity is not None or spec.fallback is AttentionBackendType.SDPA:
        # A sparse backend approximates the attention over a spatial layout that a per-prompt key mask
        # does not describe, and Sol-Attn would hand a row with fewer keys than queries to SDPA. Delete
        # this guard once such a backend takes a key mask.
        raise NotImplementedError(
            f"{selected.name} cannot be combined with batched prompts of different lengths: it cannot keep the "
            "padded prompt tokens out itself. Use another dense --attention_backend, equal-length prompts, or one "
            "prompt per call (--use_cfg_parallel runs a prompt and its negative prompt apart)."
        )
    return spec


def _get_attention_function(backend=None, *, needs_lse=False):
    """
    Get the attention function based on the runtime state or from a given explicit backend.
    """
    if backend is not None:
        attention_backend = backend
    else:
        attention_backend = get_runtime_state().attention_backend

    spec = attention_registry.find(attention_backend)
    if spec is None:
        raise NotImplementedError(f"Attention backend {attention_backend} not registered.")
    return concat_joint_tensors_decorator(_spec_adapter(spec, needs_lse=needs_lse))


def _parallel_degrees() -> Tuple[int, int]:
    """(ulysses, ring) sequence-parallel degrees, or the single-rank default.

    `attention()` is the entry point for calls that need no sequence
    parallelism, and it is reached before -- or entirely without -- an
    initialised process group. Asking for the degrees there must not be what
    fails.
    """
    if not model_parallel_is_initialized():
        return 1, 1
    return get_ulysses_parallel_world_size(), get_ring_parallel_world_size()


def _current_step() -> Optional[torch.Tensor]:
    """The runtime's step, or None when there is no runtime -- the same fallback as above."""
    if not runtime_state_is_initialized():
        return None
    return get_runtime_state().current_step()


def _spec_adapter(spec, *, needs_lse=False):
    """Present a Spec with the calling convention ring_attn and the direct
    call sites already use.

    This is also where the two things kernels used to fetch for themselves get
    supplied: the varlen packing, previously rebuilt inside every kernel from
    attention_kwargs, and the sequence-parallel degrees, previously read from
    globals. Both now arrive on the call, which is what makes a backend
    testable without an initialised process group.
    """

    def call(query, key, value, dropout_p=0.0, is_causal=False, attention_kwargs=None):
        kwargs = attention_kwargs if attention_kwargs is not None else {}
        row_keys = kwargs.get("row_keys")
        if row_keys is not None:
            attend = functools.partial(
                call, dropout_p=dropout_p, is_causal=is_causal, attention_kwargs={**kwargs, "row_keys": None}
            )
            return _attend_row_by_row(attend, query, key, value, row_keys)
        ulysses_world_size, ring_world_size = _parallel_degrees()
        return spec.run(
            query,
            key,
            value,
            AttnCall(
                dropout_p=dropout_p,
                is_causal=is_causal,
                varlen=VarlenPacking.from_kwargs(kwargs),
                ulysses_world_size=ulysses_world_size,
                ring_world_size=ring_world_size,
                step=_current_step(),
                attention_kwargs=kwargs,
                needs_lse=needs_lse,
            ),
        )

    return call


def concat_joint_tensors_decorator(func):
    """
    Decorator to handle joint tensor concatenation
    This is needed for ring attention with 'rear' joint_strategy, as it
    needs to concat the joint tensors before calling the attention function
    but only on the last step.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        query, key, value = args[0:3]
        is_causal = kwargs.get("is_causal")
        dropout_p = kwargs.get("dropout_p")
        joint_attn_kwargs = kwargs.get("joint_attn_kwargs", None)
        attention_kwargs = kwargs.get("attention_kwargs", None)

        if joint_attn_kwargs is not None:
            joint_strategy = joint_attn_kwargs.get("joint_strategy", None)
            joint_key = joint_attn_kwargs.get("joint_key", None)
            joint_value = joint_attn_kwargs.get("joint_value", None)
            step = joint_attn_kwargs.get("step", 0)
            total_steps = joint_attn_kwargs.get("total_steps", 1)
            if (joint_strategy == "front" and step == 0) or (joint_strategy == "rear" and step == total_steps - 1):
                key = _concat_joint_tensor(key, joint_key, joint_strategy, dim=2)
                value = _concat_joint_tensor(value, joint_value, joint_strategy, dim=2)
            joint_attn_kwargs["step"] = step + 1  # In place increment step

        return func(query, key, value, dropout_p=dropout_p, is_causal=is_causal, attention_kwargs=attention_kwargs)

    return wrapper


def _ulysses_extra_inputs(attention_kwargs, query):
    """Return the (name, tensor) pairs the backend asked to join the Ulysses exchange."""
    if not attention_kwargs:
        return []

    extras = []
    for name in attention_kwargs.get(ULYSSES_EXTRA_INPUTS_KEY) or ():
        tensor = attention_kwargs.get(name)
        if tensor is None:
            continue
        if tensor.shape != query.shape:
            raise ValueError(
                f"attention_kwargs['{name}'] must match the query shape to be "
                f"exchanged with it, got {tuple(tensor.shape)} vs {tuple(query.shape)}."
            )
        extras.append((name, tensor))
    return extras


def usp_fused_a2a_input_role(
    input,
    role,
    pending=None,
    valid_kv_len=None,
):
    """Submit one sequence-major Wan role to the active Ulysses A2A input hop."""
    return fused_a2a_input_role(
        input,
        role,
        get_ulysses_parallel_group(),
        get_ulysses_parallel_rank(),
        pending,
        valid_kv_len,
    )


def usp_fused_a2a_input_q(input, valid_kv_len=None):
    return usp_fused_a2a_input_role(
        input,
        0,
        valid_kv_len=valid_kv_len,
    )


def usp_fused_a2a_input_k(input, pending, valid_kv_len=None):
    return usp_fused_a2a_input_role(
        _zero_trailing_kv_pad_for_sol(input, valid_kv_len, sequence_dim=1),
        1,
        pending,
        valid_kv_len,
    )


def usp_fused_a2a_input_v(input, pending, valid_kv_len=None):
    return usp_fused_a2a_input_role(
        _zero_trailing_kv_pad_for_sol(input, valid_kv_len, sequence_dim=1),
        2,
        pending,
        valid_kv_len,
    )


def _zero_trailing_kv_pad_for_sol(tensor, valid_kv_len, *, sequence_dim):
    """Zero, in place, the rows of this rank's K or V slice at or past ``valid_kv_len`` when a
    Sol-Attn row with a per-tensor or per-channel K or V scale consumes the input hop.

    Sol-Attn quantizes K/V over the valid tokens only, but the hop takes those scales over the
    whole exchanged sequence, where a pad row that is not zero could set a larger scale. The
    pad rows are dropped after the exchange, so zeroing them changes nothing else.
    """
    if valid_kv_len is None or not sol_input_scales_span_kv_pad(get_runtime_state().attention_backend):
        return tensor
    local = tensor.shape[sequence_dim]
    start = max(valid_kv_len - get_ulysses_parallel_rank() * local, 0)
    if start < local:
        tensor.narrow(sequence_dim, start, local - start).zero_()
    return tensor


def _require_head_sharded_output_call(joint_strategy, use_attention_a2a) -> None:
    """Refuse a USP call that has no head-sharded output to return before its output all-to-all."""
    if get_ulysses_parallel_world_size() <= 1 or get_ring_parallel_world_size() != 1 or is_attention2d_enabled():
        raise NotImplementedError("USP returns a head-sharded output only under Ulysses-only parallelism")
    if joint_strategy is not None:
        raise NotImplementedError("USP returns no head-sharded output for joint attention")
    if use_attention_a2a:
        raise ValueError("the Attention A2A input hop has its own output path: usp_attention_a2a_projected")
    if usp_sdma.selected():
        raise NotImplementedError("USP returns no head-sharded output on the SDMA all-to-all")


def _attention_a2a_mha(
    query,
    key,
    value,
    *,
    dropout_p,
    is_causal,
    joint_strategy,
    attn_layer,
    attention_kwargs,
    kv_head_repeat,
    pending,
):
    """Run the deliberately narrow AITER/MORI Ulysses input path and packed MHA v4, on the
    active backend's dense or Sol-Attn row.

    Returns the BSHD attention output of this rank's heads over the full sequence.
    """
    runtime_state = get_runtime_state()
    ulysses_world_size = get_ulysses_parallel_world_size()
    ring_world_size = get_ring_parallel_world_size()

    if ulysses_world_size <= 1:
        raise NotImplementedError("Attention A2A requires Ulysses parallelism")
    if ring_world_size != 1:
        raise NotImplementedError("Attention A2A does not support ring parallelism")
    if joint_strategy is not None:
        raise NotImplementedError("Attention A2A does not support joint attention")
    if kv_head_repeat != 1:
        raise NotImplementedError("Attention A2A does not support grouped-query KV repetition")
    if runtime_state.runtime_config.use_sparseattn_head_balance:
        raise NotImplementedError("Attention A2A does not support sparse head balancing")
    if query.shape != key.shape or query.shape != value.shape:
        raise NotImplementedError("Attention A2A requires equal self-attention Q/K/V shapes")
    if not use_fused_a2a_packed():
        raise RuntimeError("Attention A2A requires packed per-role transport results")

    profile = get_fused_a2a_profile()
    if profile in ("none", "auto"):
        raise RuntimeError("Attention A2A runtime did not activate a concrete profile")
    if pending is not None and not use_fused_a2a_interleave():
        raise ValueError("interleaved input requires eligible Attention A2A transport")

    unsupported = []
    if _ulysses_extra_inputs(attention_kwargs, query):
        unsupported.append("extra Ulysses inputs")
    if _has_kv_cache(attn_layer):
        unsupported.append("KV caching")
    if dropout_p not in (None, 0.0):
        unsupported.append("dropout")
    if is_causal:
        unsupported.append("causal masking")
    if (attention_kwargs or {}).get("indices_k") is not None:
        unsupported.append("arbitrary varlen key packing")
    if unsupported:
        raise NotImplementedError("packed Attention A2A does not support " + ", ".join(unsupported))

    valid_kv_len = (attention_kwargs or {}).get("valid_kv_len")
    if pending is None:
        key = _zero_trailing_kv_pad_for_sol(key, valid_kv_len, sequence_dim=2)
        value = _zero_trailing_kv_pad_for_sol(value, valid_kv_len, sequence_dim=2)
    (query, key, value), packed_scales = fused_a2a_input(
        query,
        key,
        value,
        get_ulysses_parallel_group(),
        get_ulysses_parallel_rank(),
        softmax_scale=query.shape[-1] ** -0.5,
        pending=pending,
        valid_kv_len=valid_kv_len,
    )
    key, value, packed_scales = trim_aiter_mha_v4_a2a_padding(
        key,
        value,
        packed_scales,
        valid_kv_len,
        get_fused_a2a_codecs(),
        profile,
    )
    sol_recipe = sol_input_recipe(runtime_state.attention_backend)
    if sol_recipe is not None:
        call = AttnCall(
            ulysses_world_size=ulysses_world_size,
            ring_world_size=ring_world_size,
            step=_current_step(),
            attention_kwargs=attention_kwargs if attention_kwargs is not None else {},
        )
        return launch_attention_a2a_sol(query, key, value, *packed_scales, call, recipe=sol_recipe)
    return launch_attention_a2a_packed(
        query,
        key,
        value,
        *packed_scales,
        profile,
        query.shape[-1] ** -0.5,
    )


def usp_attention_a2a_projected(
    query,
    key,
    value,
    *,
    projection,
    attn_layer=None,
    attention_kwargs=None,
    pending=None,
    backend=None,
    head_balance_layer=None,
):
    """Attention A2A with the output hop: return ``projection`` applied to the attention output.

    Takes the same BHSD inputs as ``USP`` and returns the projection's BF16 output for
    this rank's sequence shard, ``[B, S, output features]``. The attention output is
    quantized for the projection's GEMM and exchanged through MoRI instead of the
    regular output all-to-all.

    With the input hop active, Q/K/V arrive through it and attention runs on the active
    backend's packed MHA v4 row, dense or Sol-Attn. Otherwise they take USP's regular input
    all-to-all, and attention runs on ``backend`` (the active one if None), which can be any
    backend.

    The quantized activation aliases transport buffers that later attention calls
    rewrite, so it is projected before this function returns.
    """
    b, h, s, d = query.shape
    logical_shape = (b, s, h * d)
    if _compile_capture_bypasses_attention():
        return projection(query.new_zeros(logical_shape))
    if not use_fused_a2a_output():
        raise ValueError("usp_attention_a2a_projected requires the Attention A2A output hop")
    codec = output_hop_codec(projection)

    if get_fused_a2a_mode() > 0:
        output = _attention_a2a_mha(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
            joint_strategy=None,
            attn_layer=attn_layer,
            attention_kwargs=attention_kwargs,
            kv_head_repeat=1,
            pending=pending,
        )
    else:
        if pending is not None:
            raise ValueError("interleaved input requires eligible Attention A2A transport")
        # Backends that compute in BSHD, such as Sol-Attn, return a BHSD view of it, so this copies nothing.
        output = (
            USP(
                query,
                key,
                value,
                backend=backend,
                attn_layer=attn_layer,
                attention_kwargs=attention_kwargs,
                head_balance_layer=head_balance_layer,
                exchange_output=False,
            )
            .transpose(1, 2)
            .contiguous()
        )
    return output_hop_projected(output, projection=projection, codec=codec, logical_shape=logical_shape)


def output_hop_codec(projection) -> str:
    """The activation format the output hop sends to ``projection``; checked before any transport."""
    codec = attention_output_codec(projection)
    if codec is None:
        raise RuntimeError(
            "--attention_a2a_output mori requires a quantized output projection; "
            f"{type(projection).__name__} consumes a BF16 activation"
        )
    return codec


def output_hop_projected(output, *, projection, codec, logical_shape):
    """Send this rank's BSHD attention output over the full sequence through the output hop.

    Returns ``projection`` applied to this rank's sequence shard, ``logical_shape``. The
    quantized activation aliases transport buffers that later attention calls rewrite, so
    it is projected before this function returns.
    """
    payload, scale = fused_a2a_output(output, get_ulysses_parallel_group(), get_ulysses_parallel_rank(), codec)
    return project_attention_output(projection, QuantizedAttentionOutput(payload, scale, codec), logical_shape)


def _attention2d_usp(
    query,
    key,
    value,
    *,
    dropout_p,
    is_causal,
    joint_query,
    joint_key,
    joint_value,
    joint_strategy,
    attn_layer,
    backend,
    attention_kwargs,
    kv_head_repeat,
    attention_a2a_enabled,
    attention_a2a_pending,
):
    from xfuser.model_executor.layers.attention2d import attention2d_attn

    runtime = get_runtime_state()
    inputs = (query, key, value, joint_query, joint_key, joint_value)
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs if t is not None):
        raise NotImplementedError("Attention2D currently supports inference only")
    if dropout_p or is_causal:
        raise NotImplementedError("Attention2D requires noncausal attention with dropout_p=0")
    if runtime.fp8_comms is not None or usp_sdma.selected() or flydsl_ulysses.selected():
        raise NotImplementedError("Attention2D requires standard unquantized NCCL communication")
    if attention_a2a_enabled or attention_a2a_pending is not None or _has_kv_cache(attn_layer):
        raise NotImplementedError("Attention2D requires direct attention without A2A transport or a pipeline KV cache")
    selected = backend if backend is not None else runtime.attention_backend
    spec = attention_registry.get(selected)
    while spec is not None:
        if spec.sparsity is not None or spec.ring.unmet() is not None:
            raise NotImplementedError(f"{spec.type.value} cannot supply dense mergeable Attention2D results")
        spec = spec._fallback
    kwargs = attention_kwargs or {}
    unsupported = ("attn_mask", "indices_q", "indices_k", "cu_seqlens_q", "cu_seqlens_k", "row_keys")
    for name in (*unsupported, ULYSSES_EXTRA_INPUTS_KEY):
        if kwargs.get(name) is not None:
            raise NotImplementedError(f"Attention2D does not support attention_kwargs[{name!r}]")
    joint = None
    if joint_strategy:
        if joint_query is not None:
            query = _concat_joint_tensor(query, joint_query, joint_strategy, dim=2)
        joint_key, joint_value = _preprocess_joint_tensors(joint_key, joint_value)
        joint = dict(joint_key=joint_key, joint_value=joint_value, joint_strategy=joint_strategy)
    query, key, value = (_ft_c_input_all_to_all(x) for x in (query, key, value))
    if kv_head_repeat > 1:
        key, value = _repeat_kv_heads(key, value, kv_head_repeat)
    output = attention2d_attn(
        _get_attention_function(backend, needs_lse=True),
        query,
        key,
        value,
        row_group=get_attention2d_row_group(),
        col_group=get_attention2d_col_group(),
        attention_kwargs=attention_kwargs,
        joint_attn_kwargs=joint,
    )
    return _ft_c_output_all_to_all(output)


def USP(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    joint_query: torch.Tensor | None = None,
    joint_key: torch.Tensor | None = None,
    joint_value: torch.Tensor | None = None,
    joint_strategy: str | None = None,
    attn_layer=None,
    combine_qkv_a2a: bool | None = None,
    backend=None,
    attention_kwargs: dict | None = None,
    head_balance_layer=None,
    kv_head_repeat: int = 1,
    attention_a2a_enabled: bool = False,
    attention_a2a_pending=None,
    exchange_output: bool = True,
):
    """
    Unified Sequence Parallelism (USP) attention call, supporting combinations of Ulysses and
    Ring attention. Also supports joint tensors and key-value caching for pipeline parallelism.
    Explicit backend can be provided to specify the attention backend to use.

    ``exchange_output=False`` returns the attention output before the output all-to-all:
    this rank's heads over the whole sequence, ``[B, H / ulysses, S * ulysses, D]``, for the
    Attention A2A output hop to exchange instead. Ulysses-only, without joint tensors,
    FP8 communication, sparse head balancing, SDMA or the packed input hop.

    ``attention_kwargs["valid_kv_len"]`` declares the global number of valid
    main K/V tokens before uniform SP suffix padding, across both Ulysses and
    ring ranks. Joint tokens are excluded from this count and remain intact.

    ``attn_layer`` (optional): the attention module. Used to resolve Ulysses FP8
    communication state and to update the PipeFusion KV cache for modules that
    registered one. Callers only pass the module; USP no-ops when FP8 comms is
    off, the module has no scales, or ``joint_strategy`` is set, and it skips
    the KV cache outside PipeFusion, where no entry exists.

    ``head_balance_layer`` (optional): a stable per-layer handle (e.g. the
    attention module). When provided and --use_sparseattn_head_balance is set, the
    Ulysses head dimension is permuted so each rank gets a cost-balanced subset
    of heads (block-sparse load balancing); the permutation is inverted on the
    output. No-op for non-sparse backends (no cost is published) and for ring/
    joint paths. Also used as the FP8-comms module when ``attn_layer`` is None
    (KV cache already updated by the caller).

    ``kv_head_repeat`` keeps grouped-query attention K/V heads compact during
    the Ulysses input all-to-all, then repeats each local KV head immediately
    before attention. With ``combine_qkv_a2a=True``, unequal Q and KV payloads
    are packed into one collective.
    """
    if combine_qkv_a2a is None:
        combine_qkv_a2a = False
    _validate_gqa_params(query, key, value, kv_head_repeat, joint_strategy)
    use_attention_a2a = attention_a2a_enabled and get_fused_a2a_mode() > 0
    if not exchange_output:
        _require_head_sharded_output_call(joint_strategy, use_attention_a2a)

    if _compile_capture_bypasses_attention():
        # Capture needs the public attention output contract, not attention
        # values. Bypass before communication or backend-specific quantization
        # so every activation dtype is preserved without guessing how a
        # low-precision backend represents Q/K/V internally.
        if not exchange_output:
            world = get_ulysses_parallel_world_size()
            b, h, s, d = query.shape
            return query.new_zeros(b, h // world, s * world, d)
        if joint_strategy:
            query = _concat_joint_tensor(query, joint_query, joint_strategy, dim=2)
        return torch.zeros_like(query)

    if is_attention2d_enabled():
        return _attention2d_usp(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=is_causal,
            joint_query=joint_query,
            joint_key=joint_key,
            joint_value=joint_value,
            joint_strategy=joint_strategy,
            attn_layer=attn_layer,
            backend=backend,
            attention_kwargs=attention_kwargs,
            kv_head_repeat=kv_head_repeat,
            attention_a2a_enabled=attention_a2a_enabled,
            attention_a2a_pending=attention_a2a_pending,
        )

    if attention_a2a_pending is not None and not use_attention_a2a:
        raise ValueError("interleaved input requires eligible Attention A2A transport")
    if use_attention_a2a:
        output = _attention_a2a_mha(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=is_causal,
            joint_strategy=joint_strategy,
            attn_layer=attn_layer,
            attention_kwargs=attention_kwargs,
            kv_head_repeat=kv_head_repeat,
            pending=attention_a2a_pending,
        )
        return _ft_c_output_all_to_all(output.transpose(1, 2))

    runtime_state = get_runtime_state()
    ulysses_world_size = get_ulysses_parallel_world_size()
    ring_world_size = get_ring_parallel_world_size()
    hb_backend = backend if backend is not None else runtime_state.attention_backend
    # Runtime setup validates its selection; per-call overrides need the same
    # ring contract here, before communication or quantization.
    if ring_world_size > 1 and hb_backend != runtime_state.attention_backend:
        spec = attention_registry.get(hb_backend)
        while spec is not None:
            no_ring = spec.ring.unmet()
            if no_ring is not None:
                raise NotImplementedError(f"{spec.type.value} cannot be used with ring parallelism: {no_ring}")
            spec = spec._fallback
    attention_function = _get_attention_function(backend=backend)

    fp8_module = attn_layer if attn_layer is not None else head_balance_layer
    fp8_comms = None
    if not joint_strategy:
        if fp8_module is None:
            _warn_fp8_comms_missing_attn()
        else:
            fp8_backend = backend if backend is not None else runtime_state.attention_backend
            fp8_comms = fp8_attention_kwargs(
                runtime_state.fp8_comms,
                fp8_module,
                query,
                key,
                value,
                False,
                fp8_backend,
            ).get("fp8_comms")

    if kv_head_repeat > 1 and fp8_comms is not None:
        raise NotImplementedError("GQA KV repetition does not support FP8 communication.")
    if not exchange_output and fp8_comms is not None:
        raise NotImplementedError("USP returns no head-sharded output with FP8 communication")

    hb_uly = ulysses_world_size
    query, key, value, hb_applied, attention_kwargs = apply_head_balance(
        query,
        key,
        value,
        head_balance_layer,
        enabled=(runtime_state.runtime_config.use_sparseattn_head_balance and kv_head_repeat == 1),
        ulysses_world_size=hb_uly,
        ring_world_size=ring_world_size,
        backend_publishes_head_cost=hb_backend in _HEAD_BALANCE_BACKENDS,
        joint_strategy=joint_strategy,
        attention_kwargs=attention_kwargs,
    )
    if not exchange_output and hb_applied:
        raise NotImplementedError("USP returns no head-sharded output with sparse head balancing")

    if fp8_comms is not None and joint_strategy:
        # query is fp8-quantized before the all-to-all but joint_key/value stay bf16.
        raise NotImplementedError("fp8 comms does not support joint attention.")

    joint_attn_kwargs = None
    if joint_strategy:
        if joint_query is not None:
            query = _concat_joint_tensor(query, joint_query, joint_strategy, dim=2)
        joint_key, joint_value = _preprocess_joint_tensors(joint_key, joint_value)
        joint_attn_kwargs = {
            "joint_value": joint_value,
            "joint_key": joint_key,
            "joint_strategy": joint_strategy,
            "step": 0,
            "total_steps": get_ring_parallel_world_size(),
        }

    extra_inputs = _ulysses_extra_inputs(attention_kwargs, query)

    if usp_sdma.selected():
        out = usp_sdma.run(
            query,
            key,
            value,
            group=get_ulysses_parallel_group(),
            backend=hb_backend,
            dropout_p=dropout_p,
            is_causal=is_causal,
            attention_kwargs=attention_kwargs,
            extra_inputs=extra_inputs,
            joint_key=joint_key,
            joint_value=joint_value,
            joint_strategy=joint_strategy,
            kv_head_repeat=kv_head_repeat,
            ring_world_size=ring_world_size,
            fp8_comms=fp8_comms,
            has_kv_cache=_has_kv_cache(attn_layer),
            head_balanced=hb_applied,
        )
        if out is not None:
            if fp8_module is not None and not joint_strategy:
                fp8_observe_output(runtime_state.fp8_comms, fp8_module, out, False)
            return out

    qkv_amaxes = None
    use_flydsl = False
    if ulysses_world_size > 1 and fp8_comms is None and flydsl_ulysses.selected():
        reason = flydsl_ulysses.unsupported_reason(
            query,
            key,
            value,
            world_size=ulysses_world_size,
            ring_world_size=ring_world_size,
            joint_strategy=joint_strategy,
            extra_inputs=extra_inputs,
            head_balanced=hb_applied,
            kv_head_repeat=kv_head_repeat,
        )
        if reason is not None:
            flydsl_ulysses.warn_fallback(reason)
        use_flydsl = reason is None
    if ulysses_world_size > 1:
        if use_flydsl:
            query, key, value = flydsl_ulysses.exchange(query, key, value, get_ulysses_parallel_group())
        elif fp8_comms is not None:
            if extra_inputs:
                raise NotImplementedError(
                    f"fp8 comms does not support extra Ulysses inputs: {', '.join(name for name, _ in extra_inputs)}."
                )
            fp8_comms_backend = backend if backend is not None else get_runtime_state().attention_backend
            query, key, value, attn_kwargs_update, qkv_amaxes = fp8_comms_input_all_to_all(
                query,
                key,
                value,
                fp8_comms.q_scale,
                fp8_comms.k_scale,
                fp8_comms.v_scale,
                fp8_comms_backend,
            )
            attention_kwargs = (attention_kwargs or {}) | attn_kwargs_update
        elif combine_qkv_a2a and kv_head_repeat > 1:
            exchanged = _combined_gqa_qkv_all_to_all(query, key, value, *(tensor for _, tensor in extra_inputs))
            query, key, value = exchanged[:3]
            for (name, _), tensor in zip(extra_inputs, exchanged[3:]):
                attention_kwargs[name] = tensor
        elif combine_qkv_a2a and query.shape == key.shape == value.shape:
            exchanged = _combined_qkv_all_to_all(query, key, value, *(tensor for _, tensor in extra_inputs))
            query, key, value = exchanged[:3]
            for (name, _), tensor in zip(extra_inputs, exchanged[3:]):
                attention_kwargs[name] = tensor
        else:
            query = _ft_c_input_all_to_all(query)
            key = _ft_c_input_all_to_all(key)
            value = _ft_c_input_all_to_all(value)
            for name, tensor in extra_inputs:
                attention_kwargs[name] = _ft_c_input_all_to_all(tensor)

    if _has_kv_cache(attn_layer):
        key, value = _update_and_get_kv_cache(key, value, attn_layer)

    # Uniform trailing padding needs no mask or varlen packing. Keeping all Q
    # rows but slicing K/V is equivalent to masking those keys and lets dense
    # backends retain their optimized cross-attention path.
    valid_kv_len = (attention_kwargs or {}).get("valid_kv_len")
    if valid_kv_len is None:
        pass
    elif joint_strategy and (
        is_causal
        or attention_kwargs.get("indices_k") is not None
        or _backend_strips_sp_pad(hb_backend, attention_kwargs)
    ):
        # In these three cases the pad stays in K for the backend to handle
        # (below), which cannot tell it from joint tokens joined afterwards.
        raise NotImplementedError(
            "valid_kv_len cannot be combined with joint tensors for causal "
            "attention, packed keys, or a backend that strips the pad against "
            "a spatial layout (Sparge, VSA, SSTA)."
        )
    elif is_causal:
        # Causality already hides trailing pad from every real query.
        pass
    elif _backend_strips_sp_pad(hb_backend, attention_kwargs):
        pass
    elif get_ring_parallel_world_size() > 1 and attention_kwargs.get("indices_k") is None:
        attention_function = _ring_trim_trailing_kv_padding(
            attention_function,
            valid_kv_len,
            key.shape[2],
        )
    else:
        key, value, attention_kwargs = _trim_trailing_kv_padding(
            key,
            value,
            attention_kwargs,
            hb_backend,
        )

    if joint_strategy and valid_kv_len is not None:
        # The published length counts main K/V only. Once consumed, a backend
        # must not apply it again to K/V with joint tokens appended.
        attention_kwargs = {**attention_kwargs, "valid_kv_len": None}

    if kv_head_repeat > 1:
        key, value = _repeat_kv_heads(key, value, kv_head_repeat)

    if get_sequence_parallel_world_size() == 1:  # No SP
        out, _ = attention_function(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=is_causal,
            joint_attn_kwargs=joint_attn_kwargs,
            attention_kwargs=attention_kwargs,
        )

    elif ulysses_world_size == 1:  # Ring only
        out = ring_attn(
            attention_function,
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=is_causal,
            joint_attn_kwargs=joint_attn_kwargs,
            attention_kwargs=attention_kwargs,
        )

    else:
        if ring_world_size == 1:  # Ulysses only
            out, _ = attention_function(
                query,
                key,
                value,
                dropout_p=dropout_p,
                is_causal=is_causal,
                joint_attn_kwargs=joint_attn_kwargs,
                attention_kwargs=attention_kwargs,
            )
        else:  # USP
            out = ring_attn(
                attention_function,
                query,
                key,
                value,
                dropout_p=dropout_p,
                is_causal=is_causal,
                joint_attn_kwargs=joint_attn_kwargs,
                attention_kwargs=attention_kwargs,
            )
        if not exchange_output:
            return out
        if use_flydsl:
            reason = flydsl_ulysses.output_unsupported_reason(out, ulysses_world_size)
            if reason is None:
                out = flydsl_ulysses.output_exchange(out, get_ulysses_parallel_group())
            else:
                flydsl_ulysses.warn_fallback(reason)
                out = _ft_c_output_all_to_all(out)
        elif fp8_comms is not None:
            out = fp8_comms_output_all_to_all(out, fp8_comms.o_scale, qkv_amaxes)
        else:
            out = _ft_c_output_all_to_all(out)
        if hb_applied:
            # Restore global head order on the output, gather this step's per-head
            # costs across the Ulysses group, and plan next step's permutation.
            out = revert_head_balance(out, attention_kwargs, head_balance_layer, hb_uly)

    if fp8_module is not None and not joint_strategy:
        fp8_observe_output(get_runtime_state().fp8_comms, fp8_module, out, False)

    return out


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    backend=None,
    attention_kwargs=None,
    head_balance_layer=None,
    attn_layer=None,
):
    """
    Runs attention call without any parallelism.
    This can be used when the logic necessitates no Ulysses or Ring parallelism in any case.
    Explicit backend can be provided to specify the attention backend to use.

    ``attn_layer`` and ``head_balance_layer`` are accepted for call-site signature
    parity with ``USP`` but ignored here: with no Ulysses parallelism there is
    no head sharding or FP8 all-to-all.
    """
    if _compile_capture_bypasses_attention():
        return torch.zeros_like(query)

    attention_function = _get_attention_function(backend=backend)
    # Same rule as USP: a backend that cannot serve packed keys gets the pad
    # sliced instead, which is the same computation.
    resolved = backend if backend is not None else get_runtime_state().attention_backend
    key, value, attention_kwargs = _trim_trailing_kv_padding(key, value, attention_kwargs, resolved)
    out, _ = attention_function(
        query,
        key,
        value,
        dropout_p=dropout_p,
        is_causal=is_causal,
        attention_kwargs=attention_kwargs,
    )
    return out
