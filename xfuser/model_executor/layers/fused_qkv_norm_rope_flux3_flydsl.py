"""FLUX.3's per-head QK RMSNorm + interleaved RoPE, written with V into a head group's SDMA send buffer (FlyDSL).

Under --ulysses_sdma_overlap_qkv, FLUX.3 projects Q/K/V one head group at a time
(``usp_sdma.grouped_qkv_attention``): a group's GEMM output is ``[1, S, 3 * G * D]``, Q's
``G`` heads (every rank's ``h = G / P`` heads of the group, rank by rank), then K's, then V's.
The group is sent as one flat buffer, per peer ``p`` its Q, K and V pieces in turn, each
``[S, h, D]`` (``ulysses.pack_group``). This kernel reads the GEMM output in place and stores
every element at its place in that buffer: Q/K normed and rotated, V copied.

Layout / algorithm
------------------
One ``(token, head)`` pair of the group is owned by ``LANES_PER_HEAD = D / VEC`` lanes, each
holding ``VEC`` contiguous channels, and a block packs ``PAIRS_PER_BLOCK`` pairs (the Z-Image
kernel's tiling, ``fused_qk_rope_zimage_flydsl``). The RMS reduction over ``D`` is a
``shuffle_xor`` butterfly inside the head's lane group. ``VEC`` is even, so a RoPE pair
``(2k, 2k+1)`` stays inside one lane. The cos/sin rows are read once per lane and shared by
Q and K.

Numerics
--------
FLUX.3 norms ``query.float()`` with a ``torch.nn.RMSNorm`` (fp32 result) and rotates in
fp32, then rounds to bf16 once (``xFuserFlux3AttnProcessor._norm_rope``). The kernel does
the same, with no intermediate rounding; V is copied bit for bit.

Envelope
--------
gfx950 (not yet run on gfx942), bf16 activations, batch 1, ``torch.nn.RMSNorm`` over ``D`` with
fp32 or bf16 weights, fp32 cos/sin tables of shape ``[S, D]``, whole heads per peer, 32-bit
offsets. The checks stay traceable: a graph break between a group's projection and its send would
reorder the kernel-issued sends. Operands the 16-byte loads cannot read in place (unaligned, or
rows not a whole number of loads apart) are copied inside the op. Outside the envelope the caller
runs the model's norm/RoPE and ``ulysses.pack_group`` instead.
"""

import math
from functools import lru_cache
from typing import Optional, Tuple

import torch

from xfuser.model_executor.layers.flydsl_utils import get_device_wave_size

try:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.arith import FastMathFlags
    from flydsl.expr.typing import Int32, ReductionOp, T

    from aiter.ops.flydsl.kernels.tensor_shim import GTensor, _run_compiled

    _HAS_FLYDSL, _FLYDSL_ERROR = True, None
except Exception as e:  # pragma: no cover - only exercised where FlyDSL is absent or does not load
    _HAS_FLYDSL, _FLYDSL_ERROR = False, e

# One buffer op moves at most 128 bits: 8 bf16 activations, or 4 fp32 table entries.
MAX_VEC_F32 = 4
MAX_VEC_BF16 = 8
TARGET_BLOCK_THREADS = 256


def _pick_tiling(d: int, wave_size: int) -> Optional[Tuple[int, int, int, int]]:
    """``(BLOCK_THREADS, VEC, LANES_PER_HEAD, PAIRS_PER_BLOCK)`` for head_dim ``d``, or None.

    ``VEC`` even and dividing ``d``; ``LANES_PER_HEAD = d / VEC`` a power of two dividing the
    wave, so a head's lanes reduce with a butterfly inside one wave."""
    for vec in (MAX_VEC_BF16, 4, 2):
        if d % vec:
            continue
        lph = d // vec
        if lph > wave_size or (lph & (lph - 1)) or wave_size % lph:
            continue
        bt = max(wave_size, (TARGET_BLOCK_THREADS // wave_size) * wave_size)
        return bt, vec, lph, bt // lph
    return None


if _HAS_FLYDSL:

    @lru_cache(maxsize=32)
    def _build_kernel(
        *,
        G: int,
        H_PEER: int,
        D: int,
        VEC: int,
        BLOCK_THREADS: int,
        LANES_PER_HEAD: int,
        PAIRS_PER_BLOCK: int,
        W_F32: bool,
        eps: float,
    ):
        """Build + cache the @flyc.jit launcher for one config."""
        LOG2_LPH = int(math.log2(LANES_PER_HEAD))
        PAIRS = VEC // 2
        INV_D = 1.0 / D
        GD = G * D
        PIECE_ROW = H_PEER * D  # one token's row of a [S, h, D] piece

        F32_CHUNKS = []
        _off = 0
        while _off < VEC:
            _n = min(MAX_VEC_F32, VEC - _off)
            F32_CHUNKS.append((_off, _n))
            _off += _n
        W_CHUNKS = F32_CHUNKS if W_F32 else [(0, VEC)]
        w_tag = "f32" if W_F32 else "bf16"

        @flyc.kernel(name=f"flux3_qkv_norm_rope_pack_G{G}_h{H_PEER}_D{D}_v{VEC}_p{PAIRS_PER_BLOCK}_w{w_tag}_flydsl")
        def kernel(
            qkv: fx.Tensor,  # [S, 3*G*D] bf16, rows strided by rs, cols stride 1
            out: fx.Tensor,  # [P, 3, S, h, D] bf16, flat
            wq: fx.Tensor,  # [D] fp32 or bf16
            wk: fx.Tensor,  # [D] fp32 or bf16
            cos: fx.Tensor,  # [S, D] fp32
            sin: fx.Tensor,  # [S, D] fp32
            rs: Int32,  # qkv row stride in elements
            seq_len: Int32,  # S
        ):
            fm_fast = FastMathFlags.fast
            tid = fx.Int32(fx.thread_idx.x)

            slot = tid // LANES_PER_HEAD
            lih = tid % LANES_PER_HEAD
            gid = fx.Int32(fx.block_idx.x) * PAIRS_PER_BLOCK + slot
            tok = gid // G
            head = gid % G
            lane = lih * VEC

            in_off = tok * fx.Int32(rs) + head * D + lane
            sl = fx.Int32(seq_len)
            # Piece (peer, tensor) starts at (peer * 3 + tensor) * S * h * D.
            peer_base = (head // H_PEER) * 3
            row_off = tok * PIECE_ROW + (head % H_PEER) * D + lane
            piece = sl * PIECE_ROW

            qkv_ = GTensor(qkv, dtype=T.bf16, shape=(-1,))
            out_ = GTensor(out, dtype=T.bf16, shape=(-1,))
            w_dtype = T.f32 if W_F32 else T.bf16
            wq_ = GTensor(wq, dtype=w_dtype, shape=(-1,))
            wk_ = GTensor(wk, dtype=w_dtype, shape=(-1,))
            cos_ = GTensor(cos, dtype=T.f32, shape=(-1,))
            sin_ = GTensor(sin, dtype=T.f32, shape=(-1,))

            coff = tok * D + lane

            def load_f32(g, base, chunks):
                vals = []
                for ci in range_constexpr(len(chunks)):
                    o, n = chunks[ci]
                    part = fx.Vector(g.load(base + o, vec_size=n)).to(fx.Float32)
                    for i in range_constexpr(n):
                        vals.append(part[i])
                return vals

            cos_f = load_f32(cos_, coff, F32_CHUNKS)
            sin_f = load_f32(sin_, coff, F32_CHUNKS)

            def head_reduce_add(x):
                w = fx.Float32(x)
                for sh_exp in range_constexpr(LOG2_LPH):
                    off = LANES_PER_HEAD // (2 << sh_exp)
                    w = w.addf(w.shuffle_xor(off, LANES_PER_HEAD), fastmath=fm_fast)
                return w

            def norm_rope(src_off, dst_off, g_w):
                x = fx.Vector(qkv_.load(src_off, vec_size=VEC)).to(fx.Float32)
                sq = head_reduce_add((x * x).reduce(ReductionOp.ADD, fastmath=fm_fast))
                rstd = fmath.rsqrt(sq * INV_D + eps, fastmath=fm_fast)
                w = load_f32(g_w, lane, W_CHUNKS)
                y = [x[i] * rstd * w[i] for i in range_constexpr(VEC)]
                outs = [None] * VEC
                for kk in range_constexpr(PAIRS):
                    e = y[2 * kk]
                    o = y[2 * kk + 1]
                    outs[2 * kk] = e * cos_f[2 * kk] - o * sin_f[2 * kk]
                    outs[2 * kk + 1] = o * cos_f[2 * kk + 1] + e * sin_f[2 * kk + 1]
                out_v = fx.Vector.from_elements([v.ir_value() for v in outs], dtype=fx.Float32)
                out_.store(dst_off, out_v.truncf(T.vec(VEC, T.bf16)))

            norm_rope(in_off, peer_base * piece + row_off, wq_)
            norm_rope(in_off + GD, (peer_base + 1) * piece + row_off, wk_)
            out_.store((peer_base + 2) * piece + row_off, qkv_.load(in_off + 2 * GD, vec_size=VEC))

        @flyc.jit
        def launch_flux3_qkv_norm_rope_pack(
            qkv: fx.Tensor,
            out: fx.Tensor,
            wq: fx.Tensor,
            wk: fx.Tensor,
            cos: fx.Tensor,
            sin: fx.Tensor,
            rs: fx.Int32,
            seq_len: fx.Int32,
            n_blocks: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            k = kernel(qkv, out, wq, wk, cos, sin, rs, seq_len)
            # The grid dim goes to launch raw: an index_cast here faults on a dynamo-resumed frame.
            k.launch(grid=(n_blocks, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

        launch_flux3_qkv_norm_rope_pack.compile_hints = {"waves_per_eu": 8, "fast_fp_math": True}
        return launch_flux3_qkv_norm_rope_pack

    @torch.library.custom_op("xfuser::flux3_flydsl_qkv_norm_rope_pack", mutates_args=())
    def _flux3_flydsl_qkv_norm_rope_pack(
        qkv: torch.Tensor,  # [S, 3*G*D] bf16, rows may be strided
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        world: int,
        head_dim: int,
        eps: float,
    ) -> torch.Tensor:
        """Opaque launch boundary for torch.compile (Dynamo would trace into flyc.compile)."""
        s, width = qkv.shape
        g = width // (3 * head_dim)
        bt, vec, lph, ppb = _pick_tiling(head_dim, get_device_wave_size(qkv))
        # Loads are up to 16 bytes wide: give the kernel aligned copies of anything that is not.
        if qkv.data_ptr() % 16 or qkv.stride(0) % vec:
            qkv = qkv.clone(memory_format=torch.contiguous_format)
        wq, wk, cos, sin = (t.clone() if t.data_ptr() % 16 else t for t in (wq, wk, cos, sin))
        # A partial trailing block would read and write past the tensors.
        while ppb > 1 and (s * g) % ppb:
            ppb //= 2
        launcher = _build_kernel(
            G=g,
            H_PEER=g // world,
            D=head_dim,
            VEC=vec,
            BLOCK_THREADS=ppb * lph,
            LANES_PER_HEAD=lph,
            PAIRS_PER_BLOCK=ppb,
            W_F32=wq.dtype == torch.float32,
            eps=eps,
        )
        out = qkv.new_empty(world * 3 * s * (g // world) * head_dim)
        _run_compiled(
            launcher,
            qkv,
            out,
            wq,
            wk,
            cos,
            sin,
            qkv.stride(0),
            s,
            s * g // ppb,
            torch.cuda.current_stream(qkv.device),
        )
        return out

    @_flux3_flydsl_qkv_norm_rope_pack.register_fake
    def _(qkv, wq, wk, cos, sin, world, head_dim, eps):
        return qkv.new_empty(qkv.shape[0] * qkv.shape[1])


def _rmsnorm_weight(norm: torch.nn.Module, head_dim: int) -> Optional[torch.Tensor]:
    if type(norm) is not torch.nn.RMSNorm or tuple(norm.normalized_shape) != (head_dim,) or norm.eps is None:
        return None
    w = norm.weight
    if w is None or w.dtype not in (torch.float32, torch.bfloat16):
        return None
    return w.contiguous()


def _is_gfx950(t: torch.Tensor) -> bool:
    return (torch.cuda.get_device_properties(t.device).gcnArchName or "").split(":")[0] == "gfx950"


def qkv_norm_rope_pack(
    qkv: torch.Tensor,
    norm_q: torch.nn.Module,
    norm_k: torch.nn.Module,
    rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
    *,
    world: int,
    head_dim: int,
) -> Optional[torch.Tensor]:
    """A head group's packed send buffer from its ``[1, S, 3 * G * D]`` Q/K/V projection: Q/K
    normed and rotated as ``xFuserFlux3AttnProcessor._norm_rope`` does, V as is, laid out as
    ``ulysses.pack_group`` lays out the group for ``world`` peers. None outside the envelope."""
    if not _HAS_FLYDSL or torch.is_grad_enabled() or rotary_emb is None:
        return None
    if not qkv.is_cuda or qkv.dtype != torch.bfloat16 or qkv.dim() != 3 or qkv.shape[0] != 1:
        return None
    _, s, width = qkv.shape
    if s == 0 or width % (3 * head_dim) or (width // (3 * head_dim)) % world or qkv.stride(-1) != 1:
        return None
    if not _is_gfx950(qkv):
        return None
    wave_size = get_device_wave_size(qkv)
    tiling = None if wave_size is None else _pick_tiling(head_dim, wave_size)
    if tiling is None:
        return None
    wq, wk = _rmsnorm_weight(norm_q, head_dim), _rmsnorm_weight(norm_k, head_dim)
    if wq is None or wk is None or wq.dtype != wk.dtype or norm_q.eps != norm_k.eps:
        return None
    cos, sin = rotary_emb
    for t in (cos, sin):
        if t.dtype != torch.float32 or tuple(t.shape) != (s, head_dim) or not t.is_contiguous():
            return None
    rows = qkv.reshape(s, width)
    if (s - 1) * rows.stride(0) + width >= 1 << 31 or s * width >= 1 << 31:
        return None
    return torch.ops.xfuser.flux3_flydsl_qkv_norm_rope_pack(rows, wq, wk, cos, sin, world, head_dim, float(norm_q.eps))
