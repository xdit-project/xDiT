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

FP8 communication
-----------------
With the layer's Q/K/V scales the kernel also writes what ``fp8_comms.quantize_inputs`` would: Q
and K rotated by the orthonormal Hadamard matrix of ``hadamard.rotate_qk`` (a butterfly inside
the lane, then across the head's lanes), all three divided by their scale, clamped and stored as
FP8. It stays in fp32 up to that store, within half an FP8 step of exact math; the model's path
rotates in bf16, so about 7% of its Q/K elements differ from the kernel's.

Envelope
--------
gfx950 and gfx942, bf16 activations, batch 1, ``torch.nn.RMSNorm`` over ``D`` with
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

from xfuser.model_executor.layers.flydsl_utils import GTensor, flydsl_check, get_device_wave_size, run_compiled

try:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.arith import FastMathFlags
    from flydsl.expr.rocdl import cvt_pk_fp8_f32
    from flydsl.expr.typing import Int32, ReductionOp, T

    _FLYDSL_IMPORTED = True
except Exception:  # pragma: no cover - only exercised where flydsl is absent
    _FLYDSL_IMPORTED = False

has_flydsl = flydsl_check(_FLYDSL_IMPORTED)

# One buffer op moves at most 128 bits: 8 bf16 activations, or 4 fp32 table entries.
MAX_VEC_F32 = 4
MAX_VEC_BF16 = 8
TARGET_BLOCK_THREADS = 256
# The architectures the kernel runs on, each with the FP8 format its packed conversion writes
# and that format's largest value; and the one head dimension whose rotation is a single
# Hadamard block (hadamard.rotate_qk).
FP8_FORMATS = {"gfx950": (torch.float8_e4m3fn, 448.0), "gfx942": (torch.float8_e4m3fnuz, 240.0)}
FP8_HEAD_DIM = 128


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


if _FLYDSL_IMPORTED:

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
        FP8_MAX: Optional[float] = None,
    ):
        """Build + cache the @flyc.jit launcher for one config; with `FP8_MAX` in FP8 mode."""
        FP8 = FP8_MAX is not None
        LOG2_LPH = int(math.log2(LANES_PER_HEAD))
        # The Hadamard butterfly's stages inside a lane: (low, high) channel pairs per stage.
        LANE_STAGES = [
            [(b, b + (1 << st)) for b in range(VEC) if not b & (1 << st)] for st in range(int(math.log2(VEC)))
        ]
        # hadamard.matrix holds +-1 / sqrt(D) rounded to bf16.
        HADAMARD_NORM = float(torch.tensor(1.0, dtype=torch.bfloat16) / (D**0.5))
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
        if FP8:
            w_tag += f"_fp8max{int(FP8_MAX)}"

        @flyc.kernel(name=f"flux3_qkv_norm_rope_pack_G{G}_h{H_PEER}_D{D}_v{VEC}_p{PAIRS_PER_BLOCK}_w{w_tag}_flydsl")
        def kernel(
            qkv: fx.Tensor,  # [S, 3*G*D] bf16, rows strided by rs, cols stride 1
            out: fx.Tensor,  # [P, 3, S, h, D] bf16 or FP8, flat
            wq: fx.Tensor,  # [D] fp32 or bf16
            wk: fx.Tensor,  # [D] fp32 or bf16
            cos: fx.Tensor,  # [S, D] fp32
            sin: fx.Tensor,  # [S, D] fp32
            sq: fx.Tensor,  # [1] fp32 scale of Q, then K's and V's (FP8; unread otherwise)
            sk: fx.Tensor,
            sv: fx.Tensor,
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

            def norm_rope(src_off, g_w):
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
                return outs

            def store_bf16(vals, dst_off):
                out_v = fx.Vector.from_elements([v.ir_value() for v in vals], dtype=fx.Float32)
                out_.store(dst_off, out_v.truncf(T.vec(VEC, T.bf16)))

            def hadamard(vals):
                for st in range_constexpr(len(LANE_STAGES)):
                    new = list(vals)
                    for i in range_constexpr(len(LANE_STAGES[st])):
                        lo, hi = LANE_STAGES[st][i]
                        new[lo] = vals[lo] + vals[hi]
                        new[hi] = vals[lo] - vals[hi]
                    vals = new
                for st in range_constexpr(LOG2_LPH):
                    off = 1 << st
                    is_high = (lih & fx.Int32(off)) != fx.Int32(0)
                    new = []
                    for i in range_constexpr(VEC):
                        peer = vals[i].shuffle_xor(off, LANES_PER_HEAD)
                        new.append(is_high.select(peer - vals[i], vals[i] + peer))
                    vals = new
                return vals

            def store_fp8(vals, dst_off, factor):
                c_max = fx.Float32(FP8_MAX)
                c_min = fx.Float32(-FP8_MAX)
                q = [(vals[i] * factor).maximumf(c_min).minimumf(c_max) for i in range_constexpr(VEC)]
                words = []
                for dw in range_constexpr(VEC // 4):
                    pk = cvt_pk_fp8_f32(
                        res=T.i32, src_a=q[4 * dw], src_b=q[4 * dw + 1], old=fx.Int32(0), word_sel=False
                    )
                    pk = cvt_pk_fp8_f32(res=T.i32, src_a=q[4 * dw + 2], src_b=q[4 * dw + 3], old=pk, word_sel=True)
                    words.append(fx.Int32(pk))
                # Offsets of this store are in dwords; every piece offset is a multiple of VEC bytes.
                out_.store(dst_off // 4, fx.Vector.from_elements([w.ir_value() for w in words], dtype=fx.Int32))

            q_off = peer_base * piece + row_off
            k_off = (peer_base + 1) * piece + row_off
            v_off = (peer_base + 2) * piece + row_off
            if const_expr(FP8):
                one = fx.Float32(1.0)
                scale_q = fx.Float32(GTensor(sq, dtype=T.f32, shape=(-1,)).load(fx.Int32(0)))
                scale_k = fx.Float32(GTensor(sk, dtype=T.f32, shape=(-1,)).load(fx.Int32(0)))
                scale_v = fx.Float32(GTensor(sv, dtype=T.f32, shape=(-1,)).load(fx.Int32(0)))
                store_fp8(hadamard(norm_rope(in_off, wq_)), q_off, fx.Float32(HADAMARD_NORM) / scale_q)
                store_fp8(hadamard(norm_rope(in_off + GD, wk_)), k_off, fx.Float32(HADAMARD_NORM) / scale_k)
                v = fx.Vector(qkv_.load(in_off + 2 * GD, vec_size=VEC)).to(fx.Float32)
                store_fp8([v[i] for i in range_constexpr(VEC)], v_off, one / scale_v)
            else:
                store_bf16(norm_rope(in_off, wq_), q_off)
                store_bf16(norm_rope(in_off + GD, wk_), k_off)
                out_.store(v_off, qkv_.load(in_off + 2 * GD, vec_size=VEC))

        @flyc.jit
        def launch_flux3_qkv_norm_rope_pack(
            qkv: fx.Tensor,
            out: fx.Tensor,
            wq: fx.Tensor,
            wk: fx.Tensor,
            cos: fx.Tensor,
            sin: fx.Tensor,
            sq: fx.Tensor,
            sk: fx.Tensor,
            sv: fx.Tensor,
            rs: fx.Int32,
            seq_len: fx.Int32,
            n_blocks: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            k = kernel(qkv, out, wq, wk, cos, sin, sq, sk, sv, rs, seq_len)
            # The grid dim goes to launch raw: an index_cast here faults on a dynamo-resumed frame.
            k.launch(grid=(n_blocks, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

        launch_flux3_qkv_norm_rope_pack.compile_hints = {"waves_per_eu": 8, "fast_fp_math": True}
        return launch_flux3_qkv_norm_rope_pack

    def _launch(qkv, wq, wk, cos, sin, world, head_dim, eps, scales=None):
        """Run the kernel on a group's [S, 3*G*D] rows; with `scales` (Q's, K's, V's) in FP8 mode."""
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
            FP8_MAX=None if scales is None else FP8_FORMATS[_arch(qkv)][1],
        )
        out_dtype = qkv.dtype if scales is None else FP8_FORMATS[_arch(qkv)][0]
        out = qkv.new_empty(world * 3 * s * (g // world) * head_dim, dtype=out_dtype)
        run_compiled(
            launcher,
            qkv,
            out,
            wq,
            wk,
            cos,
            sin,
            *(scales or (wq, wq, wq)),
            qkv.stride(0),
            s,
            s * g // ppb,
            torch.cuda.current_stream(qkv.device),
        )
        return out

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
        return _launch(qkv, wq, wk, cos, sin, world, head_dim, eps)

    @_flux3_flydsl_qkv_norm_rope_pack.register_fake
    def _(qkv, wq, wk, cos, sin, world, head_dim, eps):
        return qkv.new_empty(qkv.shape[0] * qkv.shape[1])

    @torch.library.custom_op("xfuser::flux3_flydsl_qkv_norm_rope_quant_pack", mutates_args=())
    def _flux3_flydsl_qkv_norm_rope_quant_pack(
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_scale: torch.Tensor,  # [1] fp32 each
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        world: int,
        head_dim: int,
        eps: float,
    ) -> torch.Tensor:
        """The same boundary for the FP8 mode."""
        return _launch(qkv, wq, wk, cos, sin, world, head_dim, eps, (q_scale, k_scale, v_scale))

    @_flux3_flydsl_qkv_norm_rope_quant_pack.register_fake
    def _(qkv, wq, wk, cos, sin, q_scale, k_scale, v_scale, world, head_dim, eps):
        return qkv.new_empty(qkv.shape[0] * qkv.shape[1], dtype=FP8_FORMATS[_arch(qkv)][0])


def _rmsnorm_weight(norm: torch.nn.Module, head_dim: int) -> Optional[torch.Tensor]:
    if type(norm) is not torch.nn.RMSNorm or tuple(norm.normalized_shape) != (head_dim,) or norm.eps is None:
        return None
    w = norm.weight
    if w is None or w.dtype not in (torch.float32, torch.bfloat16):
        return None
    return w.contiguous()


def _arch(t: torch.Tensor) -> str:
    return (torch.cuda.get_device_properties(t.device).gcnArchName or "").split(":")[0]


def serves_fp8(t: torch.Tensor) -> bool:
    """Whether `qkv_norm_rope_pack` can serve FP8 communication on the device of `t`."""
    return t.is_cuda and has_flydsl() and _arch(t) in FP8_FORMATS


def qkv_norm_rope_pack(
    qkv: torch.Tensor,
    norm_q: torch.nn.Module,
    norm_k: torch.nn.Module,
    rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
    *,
    world: int,
    head_dim: int,
    scales: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    fp8_dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """A head group's packed send buffer from its ``[1, S, 3 * G * D]`` Q/K/V projection: Q/K
    normed and rotated as ``xFuserFlux3AttnProcessor._norm_rope`` does, V as is, laid out as
    ``ulysses.pack_group`` lays out the group for ``world`` peers. With ``scales`` (the layer's
    Q, K and V scales of FP8 communication) the buffer is FP8 (``fp8_dtype``): what
    ``fp8_comms.quantize_inputs`` makes of them with ``hadamard.rotate_qk``, up to rounding.
    None outside the envelope."""
    if not has_flydsl() or torch.is_grad_enabled() or rotary_emb is None:
        return None
    if scales is not None:
        if head_dim != FP8_HEAD_DIM or len(scales) != 3:
            return None
        for t in scales:
            if t.dtype != torch.float32 or t.numel() != 1:
                return None
    if not qkv.is_cuda or qkv.dtype != torch.bfloat16 or qkv.dim() != 3 or qkv.shape[0] != 1:
        return None
    _, s, width = qkv.shape
    if s == 0 or width % (3 * head_dim) or (width // (3 * head_dim)) % world or qkv.stride(-1) != 1:
        return None
    fp8_format = FP8_FORMATS.get(_arch(qkv))
    if fp8_format is None or (scales is not None and fp8_dtype != fp8_format[0]):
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
    ops, eps = torch.ops.xfuser, float(norm_q.eps)
    if scales is None:
        return ops.flux3_flydsl_qkv_norm_rope_pack(rows, wq, wk, cos, sin, world, head_dim, eps)
    return ops.flux3_flydsl_qkv_norm_rope_quant_pack(rows, wq, wk, cos, sin, *scales, world, head_dim, eps)
