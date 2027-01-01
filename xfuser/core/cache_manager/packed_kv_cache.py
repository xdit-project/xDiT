"""Fixed-capacity linear appendable KV cache for autoregressive diffusion and world models.

Designed for AITER ``mha_v4`` (BF16, MXFP8, and MXFP6 packed tiles with device-resident
``seqlens_k`` and optional native dense ``kv_splits``) with an exact PyTorch GQA fallback
for CPU and non-CDNA4 devices.

Key properties:
- **Fixed capacity, CUDA-graph safe:** ``seqlens`` lives in a device ``int32`` tensor and
  ``place(tokens)`` updates fixed-address index buffers, keeping compiled shapes and
  captured graphs constant as blocks or views are appended.
- **Linear layout with optional native ``kv_splits``:** single linear KV buffer without
  slice-sharded duplication.
- **128-key partial-tile safety:** keys/values that do not land on a 128-token boundary
  are buffered in a small tail and repacked together with the next write.
- **Prefix reset & sliding-window eviction:** ``snapshot_prefix()`` / ``reset()`` restores
  a conditioning prefix bit-for-bit across all formats, and ``evict(tokens, sink_tokens)``
  supports sliding-window eviction with pinned sinks on BF16 and MXFP8 caches.
- **Appendable first-view K-smoothing:** optional subtraction of the first appended block's
  per-channel K mean before quantization, invariant in softmax and compatible with streaming
  appends.
"""

from __future__ import annotations

import inspect
from typing import Literal, Optional, Tuple, Union

import torch

TILE = 128
BLOCK = 32

CacheFormat = Literal["bf16", "mxfp8", "mxfp6"]


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage, 0, (storage.nbytes(),))


def _quant_v_fp8(v: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-tensor FP8 E4M3 quantization with a fixed device scale tensor."""
    return (v.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def _aiter_mha_v4():
    """Return ``(mha_v4, mha_v4_quant)`` when available on ROCm, else ``(None, None)``."""
    try:
        from aiter.ops import mha_v4, mha_v4_quant

        return mha_v4, mha_v4_quant
    except Exception:
        return None, None


def _fwd_launch_supports_kv_splits(mha_v4) -> bool:
    """True if AITER's ``_mha_v4_fwd_launch`` accepts ``kv_splits`` (ROCm/aiter#10483+)."""
    fn = getattr(mha_v4, "_mha_v4_fwd_launch", None)
    if fn is None:
        return False
    try:
        return "kv_splits" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _can_use_packed_aiter(fmt: CacheFormat, device: torch.device, head_dim: int) -> bool:
    if fmt == "bf16" or device.type != "cuda" or head_dim != 128:
        return False
    mha_v4, quant = _aiter_mha_v4()
    if mha_v4 is None or quant is None:
        return False
    if not (hasattr(mha_v4, "_mha_v4_fwd_launch") and hasattr(quant, "quantize_mxfp6_k")):
        return False
    # Verify the active GPU actually has an MHA v4 dense row for this format (e.g. CDNA4 / gfx950).
    try:
        F, S = mha_v4.AttentionFormat, mha_v4.AttentionScaleMode
        if fmt == "mxfp8":
            operands = mha_v4.mha_v4_operands(
                F.FP8_E4M3, F.FP8_E4M3, F.FP8_E4M3, S.E8M0_PER_1X32, S.E8M0_PER_1X32, S.F32_PER_TENSOR, 0
            )
        else:
            operands = mha_v4.mha_v4_operands(
                F.MXFP6,
                F.MXFP6,
                F.MXFP6,
                S.E8M0_PER_1X32,
                S.E8M0_PER_1X32,
                S.E8M0_PER_1X32,
                mha_v4.AttentionPack.V_FOR_FP6_P,
            )
        return bool(mha_v4._mha_v4_dense_kv_tile(operands, head_dim))
    except Exception:
        return False


def _can_use_bf16_aiter(device: torch.device, head_dim: int) -> bool:
    if device.type != "cuda" or head_dim not in (128, 256):
        return False
    mha_v4, _ = _aiter_mha_v4()
    if mha_v4 is None or not hasattr(mha_v4, "mha_v4"):
        return False
    try:
        F, S = mha_v4.AttentionFormat, mha_v4.AttentionScaleMode
        operands = mha_v4.mha_v4_operands(F.BF16, F.BF16, F.BF16, S.NONE, S.NONE, S.NONE, 0)
        return bool(mha_v4._mha_v4_dense_kv_tile(operands, head_dim))
    except Exception:
        return False


def _aiter_supports_native_dense_kv_splits(mha_v4, fmt: CacheFormat, head_dim: int) -> bool:
    """True if AITER has a native in-kernel dense kv_splits row (kv_range=1) supporting seqlens_k."""
    if not _fwd_launch_supports_kv_splits(mha_v4):
        return False
    slice_info = getattr(mha_v4, "_mha_v4_dense_slice_info", None)
    if slice_info is None:
        return False
    try:
        F, S = mha_v4.AttentionFormat, mha_v4.AttentionScaleMode
        if fmt == "mxfp8":
            operands = mha_v4.mha_v4_operands(
                F.FP8_E4M3, F.FP8_E4M3, F.FP8_E4M3, S.E8M0_PER_1X32, S.E8M0_PER_1X32, S.F32_PER_TENSOR, 0
            )
        elif fmt == "mxfp6":
            operands = mha_v4.mha_v4_operands(
                F.MXFP6,
                F.MXFP6,
                F.MXFP6,
                S.E8M0_PER_1X32,
                S.E8M0_PER_1X32,
                S.E8M0_PER_1X32,
                mha_v4.AttentionPack.V_FOR_FP6_P,
            )
        else:
            operands = mha_v4.mha_v4_operands(F.BF16, F.BF16, F.BF16, S.NONE, S.NONE, S.NONE, 0)
        kv_tile, native = slice_info(operands, head_dim)
        return bool(kv_tile and native)
    except Exception:
        return False


def _pytorch_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact GQA scaled dot-product attention without mutating or expanding cached KV."""
    bsz, sq, hq, dh = q.shape
    _, sk, hk, _ = k.shape
    if hq % hk != 0:
        raise ValueError(f"Query heads ({hq}) must be divisible by KV heads ({hk})")
    rep = hq // hk
    qf = q.float().transpose(1, 2)  # [B, Hq, Sq, D]
    kf = k.float().transpose(1, 2)  # [B, Hk, Sk, D]
    vf = v.float().transpose(1, 2)  # [B, Hk, Sk, D]
    if rep > 1:
        qf = qf.view(bsz, hk, rep, sq, dh)
        scores = torch.matmul(qf, kf.unsqueeze(2).transpose(-1, -2)) * scale
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf.unsqueeze(2)).reshape(bsz, hq, sq, dh)
    else:
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        out = torch.matmul(torch.softmax(scores, dim=-1), vf)
    return out.transpose(1, 2).to(dtype=q.dtype)


class PackedKVCache:
    """Appendable linear KV cache for ``num_layers`` cached global attention layers.

    Usage per denoising view::

        for step in steps:
            # attends against committed history + current noisy view's K/V (uncommitted)
            out = cache.attend(layer_idx, q, k, v, scale)
        # clean pass writes clean K/V and commits them permanently
        cache.put(layer_idx, k_clean, v_clean)
        cache.commit(view_tokens)
    """

    def __init__(
        self,
        num_layers: int,
        kv_heads: int,
        head_dim: int,
        capacity: int,
        fmt: CacheFormat = "bf16",
        *,
        kv_splits: Union[int, Literal["auto"]] = "auto",
        k_smooth_first_view: bool = False,
        v_headroom: float = 2.0,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if num_layers <= 0 or kv_heads <= 0 or head_dim <= 0 or capacity <= 0:
            raise ValueError("num_layers, kv_heads, head_dim, and capacity must be positive")
        if fmt not in ("bf16", "mxfp8", "mxfp6"):
            raise ValueError(f"Unsupported cache format: {fmt!r}")
        if kv_splits != "auto" and (not isinstance(kv_splits, int) or kv_splits < 1):
            raise ValueError(f"kv_splits must be 'auto' or a positive int, got {kv_splits!r}")

        self.num_layers = num_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.requested_capacity = capacity
        self.fmt: CacheFormat = fmt
        self.kv_splits = kv_splits
        self.k_smooth_first_view = k_smooth_first_view
        self.v_headroom = v_headroom
        self.device = torch.device(device)
        self.dtype = dtype

        self.packed = _can_use_packed_aiter(fmt, self.device, head_dim)
        self._bf16_aiter = (not self.packed) and fmt == "bf16" and _can_use_bf16_aiter(self.device, head_dim)
        self.capacity = ((capacity + TILE - 1) // TILE) * TILE
        if self.packed and fmt == "mxfp6":
            # A CUDA-graph-captured append writes a fixed tile count, which can land one tile
            # past the last partially aligned position.
            self.capacity += TILE
        self._has_native_kv_splits = False
        self.length = 0
        self._pending_len = 0
        self._prefix_len = 0
        self.seqlens = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._k_means: list[Optional[torch.Tensor]] = [None] * num_layers
        # Fixed-address CUDA-graph index buffers keyed by append token length ``s``
        self._place_state: Optional[Tuple[int, int]] = None
        self._place_index: dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._place_splits: int = 1
        self._last_written_k: list[Optional[torch.Tensor]] = [None] * num_layers
        self._last_written_v: list[Optional[torch.Tensor]] = [None] * num_layers
        self._raw_first_view_k: list[Optional[torch.Tensor]] = [None] * num_layers
        self._raw_first_view_v: list[Optional[torch.Tensor]] = [None] * num_layers

        if self.packed:
            self._init_packed()
        else:
            self._init_dense()

        self._prefix_snapshot = None

    def _init_dense(self) -> None:
        shape = (1, self.capacity, self.kv_heads, self.head_dim)
        self.k = [torch.zeros(shape, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
        self.v = [torch.zeros(shape, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
        if self._bf16_aiter:
            self._mha_v4, _ = _aiter_mha_v4()
            self._has_native_kv_splits = _aiter_supports_native_dense_kv_splits(self._mha_v4, "bf16", self.head_dim)

    def _init_packed(self) -> None:
        mha_v4, quant = _aiter_mha_v4()
        assert mha_v4 is not None and quant is not None
        self._mha_v4 = mha_v4
        self._quant = quant
        self._has_native_kv_splits = _aiter_supports_native_dense_kv_splits(mha_v4, self.fmt, self.head_dim)
        self._fwd_launch_takes_kv_splits = _fwd_launch_supports_kv_splits(mha_v4)
        cap = self.capacity
        hk = self.kv_heads
        dh = self.head_dim
        self._k_tail = [
            torch.zeros(1, TILE, hk, dh, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)
        ]
        self._v_tail = [
            torch.zeros(1, TILE, hk, dh, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)
        ]
        self._pending_tail_k: list[Optional[torch.Tensor]] = [None] * self.num_layers
        self._pending_tail_v: list[Optional[torch.Tensor]] = [None] * self.num_layers

        if self.fmt == "mxfp8":
            self.k = [
                torch.zeros(1, cap, hk, dh, dtype=torch.float8_e4m3fn, device=self.device)
                for _ in range(self.num_layers)
            ]
            self.ks = [
                torch.zeros(1, cap, hk, dh // BLOCK, dtype=torch.uint8, device=self.device)
                for _ in range(self.num_layers)
            ]
            self.v = [
                torch.zeros(1, cap, hk, dh, dtype=torch.float8_e4m3fn, device=self.device)
                for _ in range(self.num_layers)
            ]
            self.vs = [None] * self.num_layers
            # Fixed-address device scale buffers per layer so CUDA graphs captured before
            # a slot's first real write keep reading the calibrated scale once populated.
            self.v_scale = [torch.ones(1, dtype=torch.float32, device=self.device) for _ in range(self.num_layers)]
            self._v_scale_calibrated = [False] * self.num_layers
        else:
            from aiter.ops.triton.quant.mxfp6_fmha_pack import FP6_K_TILE_BYTES

            self._fp6_k_tile_bytes = FP6_K_TILE_BYTES
            empty = torch.zeros(1, cap, hk, dh, dtype=torch.bfloat16, device=self.device)
            self.k, self.ks, self.v, self.vs = [], [], [], []
            for _ in range(self.num_layers):
                kr, ks = quant.quantize_mxfp6_k(empty)
                vr, vs = quant.quantize_v_mxfp6_fp6_p(empty)
                self.k.append(kr)
                self.ks.append(ks)
                self.v.append(vr)
                self.vs.append(vs)
            self.v_scale = [None] * self.num_layers

    def _effective_k(self, layer_idx: int, k: torch.Tensor) -> torch.Tensor:
        if not self.k_smooth_first_view:
            return k
        mu = self._k_means[layer_idx]
        if mu is None:
            return k
        return (k.float() - mu).to(dtype=k.dtype)

    def _resolve_splits(self, sq: int, sk: int, hq: int) -> int:
        if not self._has_native_kv_splits:
            return 1
        if isinstance(self.kv_splits, int):
            return min(self.kv_splits, max(1, (sk + TILE - 1) // TILE))
        # Auto rule matching ROCm/aiter#10483 (hd128 MX dense slices on gfx950).
        # Under fixed-capacity CUDA graphs, pick splits from capacity when capturing or
        # when sk grows across views so eager and graph use identical split counts.
        if not self.packed or sk < 2 * TILE:
            return 1
        tiles = (sk + TILE - 1) // TILE
        # Target ~16-32 tiles per split when Sq is small (Ulysses shard)
        if sq <= 256 and tiles >= 16:
            return min(10, max(1, tiles // 4))
        if sq <= 1024 and tiles >= 32:
            return min(8, max(1, tiles // 8))
        return 1

    def place(self, tokens: int, *, sq: Optional[int] = None, hq: Optional[int] = None) -> None:
        """Prepare fixed-address device buffers for appending ``tokens`` at ``self.length``.

        Call before replaying a CUDA graph so the captured append/attention reads the updated
        write indices and ``seqlens`` without host-side tensor allocation or recapture.
        """
        end = self.length + tokens
        if end > self.capacity:
            raise ValueError(f"Cache overflow: length {self.length} + {tokens} exceeds capacity {self.capacity}")
        if self._place_state == (self.length, tokens):
            return
        self.seqlens.fill_(end)
        self._place_splits = self._resolve_splits(sq or tokens, end, hq or self.kv_heads)
        if self.packed and self.fmt == "mxfp8":
            row_idx = torch.arange(self.length, end, dtype=torch.long)
            if tokens not in self._place_index:
                empty = torch.empty(0, dtype=torch.long, device=self.device)
                self._place_index[tokens] = (empty, empty, row_idx.to(self.device))
            else:
                _, _, dst_rows = self._place_index[tokens]
                dst_rows.copy_(row_idx)
        elif not self.packed and self.device.type == "cuda":
            row_idx = torch.arange(self.length, end, dtype=torch.long)
            if tokens not in self._place_index:
                empty = torch.empty(0, dtype=torch.long, device=self.device)
                self._place_index[tokens] = (empty, empty, row_idx.to(self.device))
            else:
                _, _, dst_rows = self._place_index[tokens]
                dst_rows.copy_(row_idx)
        elif self.packed and self.fmt == "mxfp6":
            r = self.length % TILE
            t0 = self.length // TILE
            # Fixed tile count across ANY alignment r in [0, TILE - 1] for a given append length ``tokens``.
            # Worst-case alignment has r = TILE - 1, needing ceil((TILE - 1 + tokens) / TILE) tiles
            # so a single captured graph stays valid even after a non-tile-aligned prefix.
            n_tiles = (TILE - 1 + tokens + TILE - 1) // TILE
            if t0 + n_tiles > self.capacity // TILE:
                raise ValueError(f"Packed MXFP6 tile overflow: start tile {t0} + {n_tiles} > {self.capacity // TILE}")
            rows = torch.arange(n_tiles * TILE)
            take = torch.where(rows < r, rows, TILE + (rows - r).clamp(0, tokens - 1))
            cap_tiles = self.capacity // TILE
            heads = torch.arange(self.kv_heads) * cap_tiles
            tile_idx = (heads[:, None] + t0 + torch.arange(n_tiles)).flatten()
            row_idx = t0 * TILE + rows
            if tokens not in self._place_index:
                self._place_index[tokens] = (
                    take.to(self.device),
                    tile_idx.to(self.device),
                    row_idx.to(self.device),
                )
            else:
                dst_take, dst_tiles, dst_rows = self._place_index[tokens]
                dst_take.copy_(take)
                dst_tiles.copy_(tile_idx)
                dst_rows.copy_(row_idx)
            # Pre-allocate fixed-address per-layer pending tail buffers outside capture so
            # a captured graph can copy into them safely even without an explicit warmup call.
            pad_shape = (1, n_tiles * TILE, self.kv_heads, self.head_dim)
            for i in range(self.num_layers):
                if self._pending_tail_k[i] is None or self._pending_tail_k[i].shape != pad_shape:
                    self._pending_tail_k[i] = torch.empty(pad_shape, dtype=self.dtype, device=self.device)
                    self._pending_tail_v[i] = torch.empty(pad_shape, dtype=self.dtype, device=self.device)
        self._place_state = (self.length, tokens)

    def _is_capturing(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def _active_kv_splits(self, sq: int, hq: int) -> int:
        if self._is_capturing():
            return self._place_splits
        sk = int(self.seqlens.item())
        return self._resolve_splits(sq, sk, hq)

    def put(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Write ``k, v`` (shape ``[1, S, Hk, D]``) starting at ``self.length`` without advancing it."""
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for num_layers={self.num_layers}")
        if k.ndim != 4 or k.shape != v.shape or k.shape[0] != 1:
            raise ValueError(
                f"Expected k, v of shape [1, S, {self.kv_heads}, {self.head_dim}], got {k.shape} and {v.shape}"
            )
        if k.shape[2] != self.kv_heads or k.shape[3] != self.head_dim:
            raise ValueError(f"KV head/dim mismatch: expected ({self.kv_heads}, {self.head_dim}), got {k.shape[2:]}")
        s = k.shape[1]
        end = self.length + s
        if end > self.capacity:
            raise ValueError(f"Cache overflow: length {self.length} + {s} exceeds capacity {self.capacity}")

        k_in = self._effective_k(layer_idx, k)
        self._pending_len = s
        self._last_written_k[layer_idx] = k
        self._last_written_v[layer_idx] = v
        if self.k_smooth_first_view and self._k_means[layer_idx] is None and self.length == self._prefix_len:
            self._raw_first_view_k[layer_idx] = k
            self._raw_first_view_v[layer_idx] = v
        if not self._is_capturing():
            self.place(s)
        elif self._place_state != (self.length, s):
            raise RuntimeError("Call cache.place(tokens) before entering CUDA graph capture")

        if not self.packed:
            if s in self._place_index and self.device.type == "cuda":
                _, _, row_idx = self._place_index[s]
                self.k[layer_idx].index_copy_(1, row_idx, k_in)
                self.v[layer_idx].index_copy_(1, row_idx, v)
            else:
                self.k[layer_idx][:, self.length : end].copy_(k_in)
                self.v[layer_idx][:, self.length : end].copy_(v)
            return self.k[layer_idx][:, :end], self.v[layer_idx][:, :end]

        self._put_packed(layer_idx, k_in, v)
        return None, None

    def _copy_tiles(
        self, dst: torch.Tensor, src: torch.Tensor, item_bytes: int, index: torch.Tensor, total_items: int
    ) -> None:
        new = src.reshape(-1)[: len(index) * item_bytes].view(-1, item_bytes)
        dst.reshape(-1)[: total_items * item_bytes].view(-1, item_bytes).view(torch.int32).index_copy_(
            0, index, new.view(torch.int32)
        )

    def _put_packed(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        s = k.shape[1]
        start = self.length
        end = start + s

        if self.fmt == "mxfp8":
            if not self._v_scale_calibrated[layer_idx] and not self._is_capturing():
                vmax = v.abs().amax().clamp(min=1e-6)
                self.v_scale[layer_idx].copy_((vmax * self.v_headroom / 448.0).to(torch.float32).view(1))
                self._v_scale_calibrated[layer_idx] = True
            kq, ks = self._quant.quantize_mxfp8_k(k.contiguous())
            vq = _quant_v_fp8(v.contiguous(), self.v_scale[layer_idx])
            if s in self._place_index:
                _, _, row_idx = self._place_index[s]
                # PyTorch CUDA lacks index_copy_ for float8_e4m3fn; view as uint8 (1 byte/elem).
                self.k[layer_idx].view(torch.uint8).index_copy_(1, row_idx, kq.view(torch.uint8))
                self.ks[layer_idx].index_copy_(1, row_idx, ks)
                self.v[layer_idx].view(torch.uint8).index_copy_(1, row_idx, vq.view(torch.uint8))
            else:
                self.k[layer_idx][:, start:end].copy_(kq)
                self.ks[layer_idx][:, start:end].copy_(ks)
                self.v[layer_idx][:, start:end].copy_(vq)
            return

        if s in self._place_index:
            take, tile_idx, row_idx = self._place_index[s]
            k_cat = torch.cat((self._k_tail[layer_idx][0], k[0]), dim=0)
            v_cat = torch.cat((self._v_tail[layer_idx][0], v[0]), dim=0)
            k_pad = k_cat.index_select(0, take).unsqueeze(0)
            v_pad = v_cat.index_select(0, take).unsqueeze(0)
            pending_k = self._pending_tail_k[layer_idx]
            pending_v = self._pending_tail_v[layer_idx]
            if pending_k is None or pending_k.shape != k_pad.shape:
                if self._is_capturing():
                    raise RuntimeError(
                        "Warm up PackedKVCache once with place(tokens) before entering CUDA graph capture"
                    )
                self._pending_tail_k[layer_idx] = k_pad.clone()
                self._pending_tail_v[layer_idx] = v_pad.clone()
            else:
                pending_k.copy_(k_pad)
                pending_v.copy_(v_pad)
            k_pad = self._pending_tail_k[layer_idx]
            v_pad = self._pending_tail_v[layer_idx]
            assert k_pad is not None and v_pad is not None
        else:
            base = (start // TILE) * TILE
            tail = start - base
            if tail > 0:
                k_full = torch.cat((self._k_tail[layer_idx][:, :tail], k), dim=1)
                v_full = torch.cat((self._v_tail[layer_idx][:, :tail], v), dim=1)
            else:
                k_full, v_full = k, v
            total = k_full.shape[1]
            t0 = base // TILE
            n_tiles = (total + TILE - 1) // TILE
            pad = n_tiles * TILE - total
            if pad > 0:
                k_pad = torch.cat((k_full, k_full[:, -1:].expand(1, pad, self.kv_heads, self.head_dim)), dim=1)
                v_pad = torch.cat((v_full, v_full[:, -1:].expand(1, pad, self.kv_heads, self.head_dim)), dim=1)
            else:
                k_pad, v_pad = k_full, v_full
            self._pending_tail_k[layer_idx] = k_pad
            self._pending_tail_v[layer_idx] = v_pad
            cap_tiles = self.capacity // TILE
            heads = torch.arange(self.kv_heads, device=self.device) * cap_tiles
            tile_idx = (heads[:, None] + t0 + torch.arange(n_tiles, device=self.device)).flatten()
            row_idx = base + torch.arange(n_tiles * TILE, device=self.device)

        total_tiles = self.kv_heads * (self.capacity // TILE)
        kr, ks = self._quant.quantize_mxfp6_k(k_pad.contiguous())
        vr, vs = self._quant.quantize_v_mxfp6_fp6_p(v_pad.contiguous())
        # Keep the uncommitted append inside _pending_tail_k/_v only; leave _k_tail untouched
        # until commit() so rollback() or repeated speculative denoising steps see the true tail.
        self._copy_tiles(self.k[layer_idx], kr, self._fp6_k_tile_bytes, tile_idx, total_tiles)
        self._copy_tiles(self.ks[layer_idx], ks, self.kv_heads * self.head_dim // BLOCK, row_idx, self.capacity)
        self._copy_tiles(
            _storage_bytes(self.v[layer_idx]),
            _storage_bytes(vr),
            self._quant.MHA_V4_MXFP6_V_TILE_BYTES,
            tile_idx,
            total_tiles,
        )
        self._copy_tiles(self.vs[layer_idx], vs, self._quant.MHA_V4_MXFP6_V_SCALE_TILE_BYTES, tile_idx, total_tiles)

    def attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Write ``k, v`` at ``self.length`` (uncommitted) and attend ``q`` over ``[0, length + S)``."""
        k_view, v_view = self.put(layer_idx, k, v)
        if not self.packed:
            if self._bf16_aiter and q.dtype == torch.bfloat16 and q.is_cuda and self._aiter_accepts_gqa(q.shape[2]):
                return self._attend_bf16_aiter(layer_idx, q, scale, out=out)
            assert k_view is not None and v_view is not None
            res = _pytorch_gqa_attention(q, k_view, v_view, scale)
            if out is not None:
                out.copy_(res)
                return out
            return res

        return self._attend_packed(layer_idx, q, scale, out=out)

    def attend_cached(
        self,
        layer_idx: int,
        q: torch.Tensor,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attend ``q`` over the cache's current active span ``[0, seqlens)`` without writing new K/V."""
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for num_layers={self.num_layers}")
        if not self.packed:
            if self._bf16_aiter and q.dtype == torch.bfloat16 and q.is_cuda and self._aiter_accepts_gqa(q.shape[2]):
                return self._attend_bf16_aiter(layer_idx, q, scale, out=out)
            end = int(self.seqlens.item())
            res = _pytorch_gqa_attention(q, self.k[layer_idx][:, :end], self.v[layer_idx][:, :end], scale)
            if out is not None:
                out.copy_(res)
                return out
            return res

        return self._attend_packed(layer_idx, q, scale, out=out)

    def _attend_bf16_aiter(
        self,
        layer_idx: int,
        q: torch.Tensor,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        M = self._mha_v4
        F = M.AttentionFormat
        if not self._has_native_kv_splits:
            splits: Union[int, str] = 1
        elif isinstance(self.kv_splits, int):
            splits = self.kv_splits
        elif self._is_capturing():
            splits = self._place_splits
        else:
            splits = "auto"
        return M.mha_v4(
            q.contiguous(),
            self.k[layer_idx],
            self.v[layer_idx],
            F.BF16,
            F.BF16,
            F.BF16,
            softmax_scale=scale,
            seqlens_k=self.seqlens,
            kv_splits=splits,
            out=out,
        )

    def _attend_packed(
        self,
        layer_idx: int,
        q: torch.Tensor,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        M, Q = self._mha_v4, self._quant
        F, S = M.AttentionFormat, M.AttentionScaleMode
        _, sq, hq, dh = q.shape
        if not self._aiter_accepts_gqa(hq):
            raise ValueError(
                f"Installed AITER mha_v4 does not support query_heads={hq} with kv_heads={self.kv_heads} "
                f"for packed {self.fmt} attention"
            )
        parts = self._active_kv_splits(sq, hq)

        q_mult = Q.mha_v4_q_multiplier(scale)
        qq, qs = (Q.quantize_mxfp8_q if self.fmt == "mxfp8" else Q.quantize_mxfp6_q)(q.contiguous(), q_mult)
        merged = torch.empty_like(q) if out is None else out
        lse = torch.empty(parts, hq, sq, dtype=torch.float32, device=q.device) if parts > 1 else None
        pout = merged if parts == 1 else torch.empty(parts, sq, hq, dh, dtype=torch.bfloat16, device=q.device)

        extra_args = (0, parts) if self._fwd_launch_takes_kv_splits else ()
        if self.fmt == "mxfp8":
            M._mha_v4_fwd_launch(
                qq,
                self.k[layer_idx],
                self.v[layer_idx],
                qs,
                self.ks[layer_idx],
                self.v_scale[layer_idx],
                pout,
                int(F.FP8_E4M3),
                int(F.FP8_E4M3),
                int(F.FP8_E4M3),
                0,
                int(S.E8M0_PER_1X32),
                int(S.E8M0_PER_1X32),
                int(S.F32_PER_TENSOR),
                scale,
                self.seqlens,
                lse,
                *extra_args,
            )
        else:
            k_view, ks_view = M.mxfp6_k_view(self.k[layer_idx], self.ks[layer_idx], 1, self.capacity, self.kv_heads)
            M._mha_v4_fwd_launch(
                qq,
                k_view,
                self.v[layer_idx],
                qs,
                ks_view,
                self.vs[layer_idx],
                pout,
                int(F.MXFP6),
                int(F.MXFP6),
                int(F.MXFP6),
                int(M.AttentionPack.V_FOR_FP6_P),
                int(S.E8M0_PER_1X32),
                int(S.E8M0_PER_1X32),
                int(S.E8M0_PER_1X32),
                scale,
                self.seqlens,
                lse,
                *extra_args,
            )
        if parts > 1:
            M.lse_merge(pout, lse, merged)
        return merged

    def _aiter_accepts_gqa(self, query_heads: int) -> bool:
        """True if the installed AITER mha_v4 accepts ``query_heads`` with ``self.kv_heads``."""
        validate = getattr(self._mha_v4, "_validate_gqa_heads", None)
        if validate is None:
            return query_heads % self.kv_heads == 0
        try:
            validate(query_heads, self.kv_heads, "MHA v4")
            return True
        except ValueError:
            return False

    def commit(self, tokens: int, *, first_view_k: Optional[list[torch.Tensor]] = None) -> None:
        """Permanently advance ``self.length`` by ``tokens`` after the clean cache-write pass."""
        if tokens < 0 or self.length + tokens > self.capacity:
            raise ValueError(f"Invalid commit of {tokens} tokens at length {self.length} / {self.capacity}")

        if self.k_smooth_first_view and self.length == self._prefix_len and tokens > 0:
            if not self.packed:
                for i in range(self.num_layers):
                    if self._k_means[i] is None:
                        sl = self.k[i][:, self.length : self.length + tokens]
                        mu = sl.float().mean(dim=1, keepdim=True)
                        self._k_means[i] = mu
                        self.k[i][:, self.length : self.length + tokens].copy_((sl.float() - mu).to(dtype=self.dtype))
            else:
                k_sources = first_view_k if first_view_k is not None else self._raw_first_view_k
                for i in range(self.num_layers):
                    k_raw = k_sources[i] if i < len(k_sources) else None
                    if self._k_means[i] is None and k_raw is not None:
                        mu = k_raw.float().mean(dim=1, keepdim=True)
                        self._k_means[i] = mu
                        v_raw = self._raw_first_view_v[i]
                        if v_raw is not None:
                            self.place(tokens)
                            self._put_packed(i, (k_raw.float() - mu).to(dtype=k_raw.dtype), v_raw)
            self._raw_first_view_k = [None] * self.num_layers
            self._raw_first_view_v = [None] * self.num_layers

        if self.packed and self.fmt == "mxfp6":
            r = self.length % TILE
            end_in_buf = r + tokens
            new_tail = (self.length + tokens) % TILE
            if new_tail > 0:
                for i in range(self.num_layers):
                    tk = self._pending_tail_k[i]
                    tv = self._pending_tail_v[i]
                    if tk is not None and tv is not None:
                        self._k_tail[i][:, :new_tail].copy_(tk[:, end_in_buf - new_tail : end_in_buf])
                        self._v_tail[i][:, :new_tail].copy_(tv[:, end_in_buf - new_tail : end_in_buf])
                        if not self._is_capturing() and tokens not in self._place_index:
                            self._pending_tail_k[i] = None
                            self._pending_tail_v[i] = None

        self.length += tokens
        self._pending_len = 0
        self._place_state = None
        self.seqlens.fill_(self.length)

    def put_and_record_tail(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Clean-pass write for ``layer_idx`` (tail updates are finalized in ``commit()``)."""
        self.put(layer_idx, k, v)

    def rollback(self) -> None:
        """Discard any uncommitted speculative ``put()`` and restore ``seqlens`` to ``self.length``."""
        self._pending_len = 0
        self._place_state = None
        self.seqlens.fill_(self.length)

    def snapshot_prefix(self) -> None:
        """Freeze the current committed prefix so ``reset()`` restores it bit-exact."""
        self._prefix_len = self.length
        if not self.packed or self.fmt == "mxfp8":
            # MXFP8 is row-addressed with no cross-row packing, so reset only rewinds length/seqlens.
            self._prefix_snapshot = None
            return
        tail = self._prefix_len % TILE
        if tail == 0:
            self._prefix_snapshot = None
            return
        k_tails = [t[:, :tail].clone() for t in self._k_tail]
        v_tails = [t[:, :tail].clone() for t in self._v_tail]
        self._prefix_snapshot = (tail, k_tails, v_tails)

    def reset(self, *, to_prefix: bool = True) -> None:
        """Reset the cache back to the snapshotted prefix (or to 0 if ``to_prefix=False``)."""
        target = self._prefix_len if to_prefix else 0
        self.length = target
        self._pending_len = 0
        self._place_state = None
        self.seqlens.fill_(target)
        self._k_means = [None] * self.num_layers
        if not to_prefix:
            self._prefix_len = 0
            self._prefix_snapshot = None
            if self.packed and self.fmt == "mxfp8":
                self._v_scale_calibrated = [False] * self.num_layers
                for vs in self.v_scale:
                    vs.fill_(1.0)
            return
        if self.packed and self.fmt == "mxfp6" and self._prefix_snapshot is not None:
            tail, k_tails, v_tails = self._prefix_snapshot
            base = (target // TILE) * TILE
            for i in range(self.num_layers):
                self._k_tail[i][:, :tail].copy_(k_tails[i])
                self._v_tail[i][:, :tail].copy_(v_tails[i])
                # Re-pack the partial boundary tile cleanly from the saved BF16 tail
                saved = self.length
                self.length = base
                self._put_packed(i, k_tails[i], v_tails[i])
                self.length = saved
            self._place_state = None
            self.seqlens.fill_(target)

    def evict(self, tokens: int, *, sink_tokens: int = 0) -> None:
        """Drop ``tokens`` oldest non-sink entries by shifting the remaining window left.

        Supports sliding-window autoregressive models (with optional pinned attention
        sinks) on dense BF16 and row-packed MXFP8 caches.  Tile-packed MXFP6 caches do
        not support mid-tile shifts; use staggered caches or ``reset(to_prefix=True)``.
        """
        if tokens < 0 or sink_tokens < 0:
            raise ValueError(f"tokens ({tokens}) and sink_tokens ({sink_tokens}) must be non-negative")
        if tokens == 0:
            return
        if self.packed and self.fmt == "mxfp6":
            raise NotImplementedError(
                "Sliding-window eviction is not supported on tile-packed MXFP6 caches; "
                "use staggered caches or reset(to_prefix=True)"
            )
        if sink_tokens + tokens > self.length:
            raise ValueError(
                f"Cannot evict {tokens} tokens past {sink_tokens} sink tokens from cache of length {self.length}"
            )
        keep = self.length - sink_tokens - tokens
        src_start = sink_tokens + tokens
        dst_start = sink_tokens
        if keep > 0:
            for i in range(self.num_layers):
                if not self.packed:
                    self.k[i][:, dst_start : dst_start + keep].copy_(self.k[i][:, src_start : src_start + keep].clone())
                    self.v[i][:, dst_start : dst_start + keep].copy_(self.v[i][:, src_start : src_start + keep].clone())
                else:
                    # Row-packed MXFP8: copy via uint8 view so float8_e4m3fn works across PyTorch versions.
                    self.k[i].view(torch.uint8)[:, dst_start : dst_start + keep].copy_(
                        self.k[i].view(torch.uint8)[:, src_start : src_start + keep].clone()
                    )
                    self.ks[i][:, dst_start : dst_start + keep].copy_(
                        self.ks[i][:, src_start : src_start + keep].clone()
                    )
                    self.v[i].view(torch.uint8)[:, dst_start : dst_start + keep].copy_(
                        self.v[i].view(torch.uint8)[:, src_start : src_start + keep].clone()
                    )
        self.length -= tokens
        if self.length < self._prefix_len:
            self._prefix_len = self.length
            self._prefix_snapshot = None
        self._pending_len = 0
        self._place_state = None
        self.seqlens.fill_(self.length)

    def last_written_kv(self) -> Tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return per-layer uncompressed ``(k, v)`` tensors from the most recent ``put()`` call."""
        ks = [t for t in self._last_written_k if t is not None]
        vs = [t for t in self._last_written_v if t is not None]
        if len(ks) != self.num_layers or len(vs) != self.num_layers:
            raise RuntimeError("Not all layers have written K/V yet")
        return ks, vs

    def copy_from(self, other: "PackedKVCache") -> None:
        """Copy committed prefix + history from another cache of matching geometry (e.g. keyframe mirror)."""
        if (
            self.num_layers != other.num_layers
            or self.kv_heads != other.kv_heads
            or self.head_dim != other.head_dim
            or self.packed != other.packed
            or self.fmt != other.fmt
        ):
            raise ValueError("Incompatible caches for copy_from")
        if other.length > self.capacity:
            raise ValueError(f"Source length {other.length} exceeds destination capacity {self.capacity}")
        self.length = other.length
        self._prefix_len = other._prefix_len
        self._pending_len = 0
        self._place_state = None
        self.seqlens.fill_(self.length)
        self._k_means = [None if m is None else m.clone() for m in other._k_means]
        if not self.packed:
            for i in range(self.num_layers):
                self.k[i][:, : self.length].copy_(other.k[i][:, : self.length])
                self.v[i][:, : self.length].copy_(other.v[i][:, : self.length])
        else:
            for i in range(self.num_layers):
                self._k_tail[i].copy_(other._k_tail[i])
                self._v_tail[i].copy_(other._v_tail[i])
                if self.fmt == "mxfp8":
                    self.k[i][:, : self.length].copy_(other.k[i][:, : self.length])
                    self.ks[i][:, : self.length].copy_(other.ks[i][:, : self.length])
                    self.v[i][:, : self.length].copy_(other.v[i][:, : self.length])
                    self.v_scale[i].copy_(other.v_scale[i])
                    self._v_scale_calibrated[i] = other._v_scale_calibrated[i]
                else:
                    # Copy the entire active packed prefix across all heads (MXFP6 K and V tiles are
                    # stored head-major as [1, kv_heads, capacity // TILE, ...]).
                    n_tiles = (self.length + TILE - 1) // TILE
                    n_rows = n_tiles * TILE
                    if n_tiles > 0:
                        if self.capacity == other.capacity:
                            self.k[i].copy_(other.k[i])
                            self.ks[i].copy_(other.ks[i])
                            _storage_bytes(self.v[i]).copy_(_storage_bytes(other.v[i]))
                            self.vs[i].copy_(other.vs[i])
                        else:
                            cap_tiles_dst = self.capacity // TILE
                            cap_tiles_src = other.capacity // TILE
                            k_tb = self._fp6_k_tile_bytes
                            v_tb = self._quant.MHA_V4_MXFP6_V_TILE_BYTES
                            vs_tb = self._quant.MHA_V4_MXFP6_V_SCALE_TILE_BYTES
                            # Buffers may carry trailing guard bytes (e.g. AITER's 256-byte tail pad);
                            # slice to the exact head*tile byte region before reshaping.
                            k_dst = (
                                self.k[i]
                                .reshape(-1)[: self.kv_heads * cap_tiles_dst * k_tb]
                                .view(self.kv_heads, cap_tiles_dst, k_tb)
                            )
                            k_src = (
                                other.k[i]
                                .reshape(-1)[: self.kv_heads * cap_tiles_src * k_tb]
                                .view(self.kv_heads, cap_tiles_src, k_tb)
                            )
                            k_dst[:, :n_tiles].copy_(k_src[:, :n_tiles])
                            ks_row_bytes = self.kv_heads * self.head_dim // BLOCK
                            self.ks[i].reshape(-1)[: n_rows * ks_row_bytes].copy_(
                                other.ks[i].reshape(-1)[: n_rows * ks_row_bytes]
                            )
                            v_dst = _storage_bytes(self.v[i])[: self.kv_heads * cap_tiles_dst * v_tb].view(
                                self.kv_heads, cap_tiles_dst, v_tb
                            )
                            v_src = _storage_bytes(other.v[i])[: self.kv_heads * cap_tiles_src * v_tb].view(
                                self.kv_heads, cap_tiles_src, v_tb
                            )
                            v_dst[:, :n_tiles].copy_(v_src[:, :n_tiles])
                            vs_dst = (
                                self.vs[i]
                                .reshape(-1)[: self.kv_heads * cap_tiles_dst * vs_tb]
                                .view(self.kv_heads, cap_tiles_dst, vs_tb)
                            )
                            vs_src = (
                                other.vs[i]
                                .reshape(-1)[: self.kv_heads * cap_tiles_src * vs_tb]
                                .view(self.kv_heads, cap_tiles_src, vs_tb)
                            )
                            vs_dst[:, :n_tiles].copy_(vs_src[:, :n_tiles])
        if other._prefix_snapshot is not None:
            tail, k_tails, v_tails = other._prefix_snapshot
            self._prefix_snapshot = (
                tail,
                [t.clone() for t in k_tails],
                [t.clone() for t in v_tails],
            )
        else:
            self._prefix_snapshot = None

    def clear(self) -> None:
        """Release all tensor references so memory and graphs free deterministically."""
        self.length = 0
        self._pending_len = 0
        self._prefix_len = 0
        self._place_state = None
        self.k.clear()
        self.v.clear()
        if self.packed:
            self.ks.clear()
            self.vs.clear()
            self.v_scale.clear()
            if self.fmt == "mxfp8":
                self._v_scale_calibrated.clear()
            self._k_tail.clear()
            self._v_tail.clear()
            self._pending_tail_k.clear()
            self._pending_tail_v.clear()
        self._k_means.clear()
        self._last_written_k.clear()
        self._last_written_v.clear()
        self._place_index.clear()
        self._prefix_snapshot = None
        self._raw_first_view_k.clear()
        self._raw_first_view_v.clear()
        self._place_index.clear()
        self._place_state = None
        self._prefix_snapshot = None
        self.length = 0
        self._prefix_len = 0
        self._pending_len = 0
