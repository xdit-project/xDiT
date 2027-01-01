"""MHA v4 launchers. Imported when one of the family is selected, so AITER is
present and its enums can be translated once here rather than per call."""

from dataclasses import dataclass
from typing import Optional

import torch

from aiter import dtypes
from aiter.ops.mha_v4 import (
    AttentionFormat,
    AttentionPack,
    AttentionScaleMode,
    mha_v4,
    mha_v4_packed,
    native_fp8_format,
)

from xfuser.config.attention_a2a import AttentionA2AConfig
from xfuser.core.attention.numerics.layout import (
    from_bshd,
    make_contiguous,
    to_bshd,
)
from xfuser.core.attention.requirements import PARAM, device_arch
from xfuser.core.attention.sparsity.sparge import (
    SpargeConfig,
    build_block_mask,
    cost_sink_from,
    restore_sparge_output,
)
from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY, AttnCall
from xfuser.core.distributed.runtime_state import get_runtime_state, runtime_state_is_initialized

from .spec import FORMATS, SERVED_HEAD_DIMS, Fmt, MhaV4Format, Scale
from .window import mha_v4_window

FORMAT = {f: getattr(AttentionFormat, f.name) for f in Fmt if f is not Fmt.NATIVE_FP8}
FORMAT[Fmt.NATIVE_FP8] = native_fp8_format()
SCALE = {s: getattr(AttentionScaleMode, s.name) for s in Scale}
_PACKED_FORMAT = {
    "bf16": Fmt.BF16,
    "int8": Fmt.INT8,
    "e4m3": Fmt.NATIVE_FP8,
    "mxfp8": Fmt.NATIVE_FP8,
    "mxfp4": Fmt.MXFP4,
    "mxfp6": Fmt.MXFP6,
}
_PACKED_SCALE = {
    "f32_per_tensor": Scale.F32_PER_TENSOR,
    "f32_per_channel": Scale.F32_PER_CHANNEL,
    "e8m0_per_1x32": Scale.E8M0_PER_1X32,
}

# Whether this AITER takes the mask's tile explicitly rather than assuming the
# recipe's default.
HAS_BLOCK_TILE = PARAM("aiter.ops.mha_v4:mha_v4", "block_tile").satisfied()


@dataclass(frozen=True)
class SparseGeometry:
    """Sparse attention configuration.

    ``block_tile`` is the (q_tile, kv_tile) sparse mask block size.
    ``ragged_kv`` says the row masks the keys past a short last block itself,
    so the tail needs no zero pad.
    """

    block_tile: tuple[int, int]
    ragged_kv: bool = False


def _legacy_kv_tile() -> int:
    # Not hoisted: optional, with an arch-derived fallback below.
    try:
        from aiter.ops.mha_v4 import mha_v4_kv_tile

        return int(mha_v4_kv_tile())
    # Newer AITER raises ValueError when its gfx950 rows disagree and no recipe is named;
    # 128 is the tile of every non-BF16 recipe there.
    except (ImportError, ValueError):
        return 64 if "gfx942" in device_arch() else 128


def _operands(fmt: MhaV4Format) -> tuple[int, ...]:
    """The values that pick ``fmt``'s row in AITER's kernel manifest."""
    # Not hoisted: older AITER builds have none of these.
    from aiter.ops.mha_v4 import mha_v4_operands, scale_modes_for_formats

    qk, v = FORMAT[fmt.qk], FORMAT[fmt.v]
    if fmt.qk_scale is None:
        scales = scale_modes_for_formats(qk, qk, v)
    else:
        scales = (SCALE[fmt.qk_scale], SCALE[fmt.qk_scale], SCALE[fmt.v_scale])
    # AITER repacks an MX V for the FP6 P operand on every row that has one,
    # dense and sparse alike, so the row is only found under that pack.
    pack = AttentionPack.V_FOR_FP6_P if fmt.v in (Fmt.MXFP6, Fmt.MXFP4) else AttentionPack.DEFAULT
    return mha_v4_operands(qk, qk, v, *scales, pack)


def _sparse_geometries(fmt: MhaV4Format) -> dict[Optional[tuple[int, int]], SparseGeometry]:
    """Every tile this GPU serves ``fmt``'s sparse row at, keyed by tile, plus
    its default under None. Empty when the format has no sparse row here."""
    if not HAS_BLOCK_TILE:
        # Older AITER answers one KV tile for every row at a fixed 256 query rows.
        return {None: SparseGeometry((256, _legacy_kv_tile()))}

    # Not hoisted: older AITER builds have none of these.
    from aiter.ops.mha_v4 import (
        MHA_V4_SPARSE_MODE,
        mha_v4_block_tile,
        mha_v4_block_tiles,
        mha_v4_ragged_kv,
    )

    operands = _operands(fmt)
    default = mha_v4_block_tile(operands, MHA_V4_SPARSE_MODE)
    if not default[1]:
        return {}
    geometries = {
        tile: SparseGeometry(tile, mha_v4_ragged_kv(operands, MHA_V4_SPARSE_MODE, tile))
        for tile in mha_v4_block_tiles(operands, MHA_V4_SPARSE_MODE)
    }
    geometries[None] = geometries[default]
    return geometries


# Read once per format, here, because the kernel module is imported at backend
# selection: a manifest query per call would sit inside the traced region. A
# format this GPU has no sparse row for has no entries; its spec is unselectable
# there, so the lookup never happens.
SPARSE_GEOMETRY = {fmt.name: _sparse_geometries(fmt) for fmt in FORMATS if fmt.sparge_on is not None}


def _no_kernel(backend: str, kind: str) -> str:
    return f"{backend}: the installed AITER has no MHA v4 {kind} kernel for this format on {device_arch()}"


def _missing_dense_kernel(fmt: MhaV4Format) -> Optional[str]:
    """Why the installed AITER cannot launch ``fmt``'s dense row here, or None.

    The spec admits a device by architecture, but a given AITER need not ship
    every row for it: gfx942 BF16 and BF16/FP8 came after AITER v0.1.30
    (ROCm/aiter#7394), and without them a launch raises "no MHA v4 kernel".
    """
    try:
        # AITER answers dense rows only through this private helper.
        from aiter.ops.mha_v4 import _mha_v4_dense_kv_tile

        if _mha_v4_dense_kv_tile(_operands(fmt), 128):
            return None
    except (ImportError, AttributeError):
        return None  # This AITER cannot tell; the launch decides.
    except ValueError as error:  # No MHA v4 manifest at all for this GPU.
        return f"AITER_{fmt.name}: {error}"
    return _no_kernel(f"AITER_{fmt.name}", "dense")


# Read once, here, at backend selection, for the reason SPARSE_GEOMETRY is.
# Keyed by backend name; a backend absent from it has its kernel. The spec's
# requires reads it, so a backend without its kernel is unavailable.
MISSING_KERNEL = {
    f"AITER_{fmt.name}": reason for fmt in FORMATS if fmt.dense and (reason := _missing_dense_kernel(fmt)) is not None
} | {
    f"AITER_{fmt.name}_SPARGE": _no_kernel(f"AITER_{fmt.name}_SPARGE", "sparse")
    for fmt in FORMATS
    if fmt.sparge_on is not None and not SPARSE_GEOMETRY[fmt.name]
}


def _served_head_dims(fmt: MhaV4Format) -> tuple[int, ...]:
    """The head dims the installed AITER has ``fmt``'s dense row for on this GPU.

    Never raises: this runs when the module is imported, and every MHA v4 backend, at
    head dim 128 too, imports it. Anything this AITER cannot answer leaves 128 alone,
    as _missing_dense_kernel does.
    """
    try:
        from aiter.ops.mha_v4 import _mha_v4_dense_kv_tile

        operands = _operands(fmt)
        served = [head_dim for head_dim in (128, 256) if _mha_v4_dense_kv_tile(operands, head_dim)]
    except (ImportError, AttributeError, ValueError):
        return (128,)
    return tuple(served) or (128,)


# Read once, here, at backend selection, for the reason SPARSE_GEOMETRY is; the spec's per-call
# head-dim check reads the table.
SERVED_HEAD_DIMS.update({f"AITER_{fmt.name}": _served_head_dims(fmt) for fmt in FORMATS if fmt.dense})


def check_sparse_block_size(runtime_config, *, fmt: MhaV4Format) -> None:
    """Refuse a --sparseattn_block_size that ``fmt``'s sparse row is not built at."""
    block_size = runtime_config.sparseattn_block_size
    if block_size is None:
        return
    served = sorted(tile for tile in SPARSE_GEOMETRY[fmt.name] if tile is not None)
    if HAS_BLOCK_TILE and tuple(block_size) in served:
        return
    q_tile, kv_tile = block_size
    if not served or not HAS_BLOCK_TILE:
        offered = "this AITER cannot select a tile"
    else:
        offered = "it serves " + ", ".join(f"{q}x{kv}" for q, kv in served)
    raise ValueError(
        f"--sparseattn_block_size {q_tile}x{kv_tile} has no AITER_{fmt.name}_SPARGE kernel on "
        f"{device_arch()}: {offered}."
    )


def _sparse_geometry(fmt: MhaV4Format) -> SparseGeometry:
    block_size = None
    if runtime_state_is_initialized():
        block_size = get_runtime_state().runtime_config.sparseattn_block_size
    return SPARSE_GEOMETRY[fmt.name][None if block_size is None else tuple(block_size)]


# Whether this AITER can be told how many keys each batch really has. Read once,
# here, because the kernel module is imported at backend selection -- evaluating
# it per call would put a signature probe inside the traced region.
HAS_SEQLENS_K = PARAM("aiter.ops.mha_v4:mha_v4", "seqlens_k").satisfied()
HAS_KV_SPLITS = PARAM("aiter.ops.mha_v4:mha_v4", "kv_splits").satisfied()
HAS_PACKED_KV_SPLITS = PARAM("aiter.ops.mha_v4:mha_v4_packed", "kv_splits").satisfied()


def kv_splits_kwargs(packed=False):
    """``kv_splits`` for a dense mha_v4 (or mha_v4_packed) call, from --mha_v4_kv_splits.

    Omitted on an AITER that predates split-KV, where "auto" means unsplit anyway.
    """
    splits = 1
    if runtime_state_is_initialized():
        splits = get_runtime_state().runtime_config.mha_v4_kv_splits
    if HAS_PACKED_KV_SPLITS if packed else HAS_KV_SPLITS:
        return {"kv_splits": splits}
    if splits not in ("auto", 1):
        entry = "mha_v4_packed" if packed else "mha_v4"
        raise NotImplementedError(
            f"--mha_v4_kv_splits {splits} needs an AITER whose {entry} takes kv_splits; please update AITER"
        )
    return {}


def _launch(
    q, k, v, fmt: MhaV4Format, block_mask=None, block_tile=None, seqlens_k=None, return_lse=False, split_kv=False
):
    """One MHA v4 launch. Tensors are BSHD. Returns (output, lse-or-None)."""
    kwargs = kv_splits_kwargs() if split_kv else {}
    if fmt.qk_scale is not None:
        kwargs |= {
            "q_scale_mode": SCALE[fmt.qk_scale],
            "k_scale_mode": SCALE[fmt.qk_scale],
            "v_scale_mode": SCALE[fmt.v_scale],
        }
    if block_tile is not None and HAS_BLOCK_TILE:
        kwargs["block_tile"] = block_tile
    if seqlens_k is not None:
        kwargs["seqlens_k"] = seqlens_k
    if return_lse:
        kwargs["return_lse"] = True
    qk = FORMAT[fmt.qk]
    result = mha_v4(q, k, v, qk, qk, FORMAT[fmt.v], block_mask=block_mask, **kwargs)
    return result if return_lse else (result, None)


def mha_v4_attention_a2a_packed(
    q,
    k,
    v,
    q_scale,
    k_scale,
    v_scale,
    profile: str,
    softmax_scale: float,
):
    """Launch MHA v4 over Attention A2A's pre-quantized public buffers.

    This deliberately remains a normal Python function. Inductor traces through
    the static recipe selection and tensor views down to AITER's kernel custom
    op, matching the pre-quantized path on main.
    """
    config = AttentionA2AConfig(profile=profile)
    qk_codec, _, v_codec = config.consumer_codecs
    qk_format = FORMAT[_PACKED_FORMAT[qk_codec]]
    v_format = FORMAT[_PACKED_FORMAT[v_codec]]

    if qk_codec == "int8":
        q = q.view(torch.int8)
        k = k.view(torch.int8)
    elif qk_codec in ("e4m3", "mxfp8"):
        q = q.view(dtypes.fp8)
        k = k.view(dtypes.fp8)
    if v_codec in ("e4m3", "mxfp8"):
        v = v.view(dtypes.fp8)

    q_scale_mode, k_scale_mode, v_scale_mode = tuple(SCALE[_PACKED_SCALE[mode]] for mode in config.scale_modes)
    v_pack = AttentionPack.V_FOR_FP6_P if config.v_pack == "fp6_p" else AttentionPack.DEFAULT
    return mha_v4_packed(
        q,
        k,
        v,
        q_scale,
        k_scale,
        v_scale,
        qk_format,
        qk_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack=v_pack,
        softmax_scale=softmax_scale,
    )


def _shorten_keys(key, value, call: AttnCall, fmt: MhaV4Format):
    """Fold a key pack into a dense call. Returns (key, value, seqlens_k), BSHD.

    MHA v4 has no key-padding mask and does not need one. One sequence's valid
    keys are simply a shorter K/V, so attending over them is exact rather than
    approximate. Several are regrouped into a padded batch whose true lengths
    travel in seqlens_k, which the kernels read per batch, so the padding is
    never visited.

    ``valid_kv_len`` is one length for the whole call, so it can only describe a
    single sequence. A batch of several is gathered even when it declares one,
    because slicing would cut every row to the longest row's length and leave
    the shorter ones attending over their own pad. Nothing rejects that: the
    declaration passes both checks, since the longest segment genuinely is the
    valid count for one of the rows.

    Q is left alone either way: it is never packed, and a key-side length would
    be wrong for cross attention, where the two sequences differ.
    """
    valid = call.attention_kwargs.get("valid_kv_len")
    if valid is not None and key.shape[0] == 1:
        # A declared trailing pad on one sequence, which accepts has already
        # checked describes the pack truthfully. One copy, where gathering
        # costs two.
        return key[:, :valid].contiguous(), value[:, :valid].contiguous(), None

    # Gathered over K's own shape rather than through layout.pack_kv, which
    # flattens K against the *query* length. Equal for self attention, but this
    # path is reached by cross attention too, where the two differ.
    batch, seq_len, heads, head_dim = key.shape
    flat = (batch * seq_len, heads, head_dim)
    indices = call.varlen.indices_k

    if batch == 1:
        return (
            torch.index_select(key.reshape(flat), 0, indices).reshape(1, -1, heads, head_dim),
            torch.index_select(value.reshape(flat), 0, indices).reshape(1, -1, heads, head_dim),
            None,
        )

    if not HAS_SEQLENS_K:
        raise NotImplementedError(
            "this AITER build cannot express per-batch key lengths for MHA v4, "
            "so varlen packed keys with batch size > 1 are unsupported"
        )
    if fmt.qk is not Fmt.BF16:
        # AITER rejects the other objects rather than attend over the padding.
        # Name the ones that work instead of relaying a message about formats
        # the caller never chose.
        raise NotImplementedError(
            f"MHA v4 carries per-batch key lengths only on its BF16 Q/K rows, "
            f"so {fmt.name} Q/K cannot serve a batch of several padded "
            "sequences. Use AITER_BF16 or AITER_BF16FP8 for this model, or a "
            "configuration whose per-call batch is one."
        )

    cu_k = call.varlen.cu_seqlens_k.to(device=key.device, dtype=torch.int64)
    lengths = cu_k[1:] - cu_k[:-1]
    max_k = int(call.varlen.max_seqlen_k)
    shape = (batch, max_k, heads, head_dim)
    if torch.compiler.is_compiling():
        # Inductor fuses this scatter around the all-to-all; the gather below
        # measured 0.5% slower there. searchsorted rather than repeat_interleave,
        # whose value-dependent output shape would break the graph.
        k_packed = torch.index_select(key.reshape(flat), 0, indices)
        v_packed = torch.index_select(value.reshape(flat), 0, indices)
        packed = torch.arange(k_packed.shape[0], device=key.device)
        row = torch.searchsorted(cu_k[1:], packed, right=True)
        slot = packed - cu_k[row]
        key, value = k_packed.new_zeros(shape), v_packed.new_zeros(shape)
        key[row, slot] = k_packed
        value[row, slot] = v_packed
        return key, value, lengths.to(torch.int32)

    # Eagerly (inside the SDMA all-to-all's opaque op) each op is a kernel, so
    # gather into [batch, max_k, ...] at once: row j of sequence b is packed row
    # cu_k[b] + j, and rows past a length repeat a valid one. The kernel never
    # visits rows past a length, which keeps either way exact.
    slot = torch.arange(max_k, device=key.device)
    packed_row = cu_k[:-1, None] + torch.minimum(slot, (lengths - 1).clamp(min=0)[:, None])
    rows = indices[packed_row.clamp(max=max(indices.shape[0] - 1, 0)).flatten()]
    key = torch.index_select(key.reshape(flat), 0, rows).view(shape)
    value = torch.index_select(value.reshape(flat), 0, rows).view(shape)
    return key, value, lengths.to(torch.int32)


def mha_v4_dense(query, key, value, call: AttnCall, *, fmt: MhaV4Format):
    window = call.attention_kwargs.get(ATTENTION_WINDOW_KEY)
    if window is not None:
        q, k, v = to_bshd(query, key, value, contiguous=True)
        return from_bshd(mha_v4_window(q, k, v, [], window.half, window.text, fmt.name)), None

    # K/V stay views until they are shortened, so the pad is dropped in the
    # same copy that makes them contiguous rather than in one after it. Both
    # routes out of _shorten_keys are contiguous already: a slice and a gather
    # each materialise, and the scatter writes into a fresh buffer.
    q = to_bshd(query, contiguous=True)
    k, v = to_bshd(key, value)
    seqlens_k = None
    if call.varlen is not None:
        k, v, seqlens_k = _shorten_keys(k, v, call, fmt)
    else:
        k, v = make_contiguous(k, v)

    # Ring and Attention2D merges request softmax statistics through the call.
    # Ordinary attention can skip the LSE write.
    output, softmax_lse = _launch(
        q,
        k,
        v,
        fmt,
        seqlens_k=seqlens_k,
        return_lse=call.ring_world_size > 1 or call.needs_lse,
        split_kv=True,
    )
    # The kernel writes LSE as [batch, heads, Sq], already the layout the ring
    # merge expects, so only O is permuted back.
    return from_bshd(output), softmax_lse


def mha_v4_sparge(query, key, value, call: AttnCall, *, fmt: MhaV4Format):
    geometry = _sparse_geometry(fmt)
    q_tile, kv_tile = geometry.block_tile
    q, k, v, state, block_mask = build_block_mask(
        query,
        key,
        value,
        is_causal=call.is_causal,
        config=SpargeConfig.from_kwargs(call.attention_kwargs),
        block_m=q_tile,
        block_n=kv_tile,
        ulysses_world_size=call.ulysses_world_size,
        cost_sink=cost_sink_from(call.attention_kwargs),
        pad_block_divisible=not geometry.ragged_kv,
    )
    q, k, v = to_bshd(q, k, v, contiguous=True)
    output, _ = _launch(q, k, v, fmt, block_mask=block_mask, block_tile=geometry.block_tile)
    return restore_sparge_output(from_bshd(output), state), None
