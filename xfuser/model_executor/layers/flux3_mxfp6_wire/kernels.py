"""The kernels that write a head group in the MXFP6 buffers of `layout.Layout` (FlyDSL, gfx950).

`pack` follows a head group's projection, whichever GEMM made it: from the bf16 rows `[rows, 3 * G * D]` it norms and
rotates Q and K as FLUX.3 does (`xFuserFlux3AttnProcessor._norm_rope`), converts Q, K and V as AITER's MXFP6
quantizers do (`aiter.ops.mha_v4_quant`: the rotation by a Hadamard matrix, one exponent for 32 values, codes in the
order the attention reads) and stores each at its place in the peers' parts of the image or in this rank's own inbox.
K's codes are those of K itself, as Attention A2A's: AITER's own call may first take a mean over the whole sequence
from K, which no sender has.

`convert_tail` makes, at the receiver, the records of the rows that fill no whole record at their sender.

A workgroup of 256 lanes takes 64 rows of one head. For Q and K a lane holds 32 channels of a row; for V, 32 rows of a
channel, the values that share an exponent.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from aiter.ops.flydsl.kernels.dpp_utils import dpp_xor_f32
from aiter.ops.flydsl.kernels.quant_utils import emit_f32_to_e2m3_native
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    current_stream_arg,
    ptr_buf_tensor,
)

from xfuser.model_executor.layers.flux3_mxfp6_wire.layout import K_REC, V_REC, V_SREC, D, Layout, cdiv

F32, BF16, I32, I64, I8, Vec = fx.Float32, fx.BFloat16, fx.Int32, fx.Int64, fx.Int8, fx.Vector
THREADS, CHUNK = 256, 64  # lanes of a workgroup, rows of a head it takes
Q_MULTIPLIER = D**-0.5 * math.log2(math.e)  # the attention's exponent is base 2: the softmax scale goes into Q
NOWHERE = 0x7FFFFFF0  # a byte offset past every buffer: such a store does nothing


def _store(base, byte, words, ok=None):
    at = (byte if ok is None else ok.select(byte, I32(NOWHERE))) >> 2
    n = len(words)
    view = ptr_buf_tensor(base, I32, unit_elems=n, unit_stride=1, num_records_bytes=0x7FFFFF00)
    buf_copy_store(view, at, Vec.from_elements(words, I32), I32, n)


def _store_byte(base, byte, value, ok=None):
    view = ptr_buf_tensor(base, I8, num_records_bytes=0x7FFFFF00)
    buf_copy_store(view, byte if ok is None else ok.select(byte, I32(NOWHERE)), value.to(I8), I8)


def _bf16(values):
    """Values rounded to bf16, eight a vector."""
    return [Vec.from_elements(values[i : i + 8], F32).to(BF16) for i in range(0, len(values), 8)]


def _f32(vectors):
    vectors = [v.to(F32) for v in vectors]
    return [v[i] for v in vectors for i in range(8)]


def _rotate(v, lane, factor):
    """A row's 128 channels, 32 a lane, times the orthonormal Hadamard matrix and `factor`."""
    for step in (1, 2, 4, 8, 16):
        v = [v[i ^ step] - v[i] if i & step else v[i] + v[i ^ step] for i in range(32)]
    for step in (1, 2):
        sign = ((lane & step) != 0).select(F32(-1.0), F32(1.0))
        v = [fx.fma(x, sign, dpp_xor_f32(x, step)) for x in v]
    return [x * F32(D**-0.5 * factor) for x in v]


def _encode(first, second):
    """32 values as (their exponent, six words of codes)."""
    big = [fmath.absf(x) for x in first + second]
    while len(big) > 1:
        big = [fx.max(big[i], big[i + 1]) for i in range(0, len(big), 2)]
    exponent = (big[0] == F32(0.0)).select(I32(127), ((big[0].bitcast(I32) >> 23) & 255) - 2)
    halves = [Vec.from_elements(x, F32) for x in (first, second)]
    words = emit_f32_to_e2m3_native(*halves, (exponent << 23).bitcast(F32))
    return exponent, [words[i] for i in range(6)]


def _k_record(base, at, token, group, values, ok=None):
    """32 channels of a token of K: its codes in two bands, its exponent in two images, one of them a place earlier."""
    exponent, words = _encode(values[:16], values[16:])
    t = token & 127
    record = at + (token >> 7) * K_REC
    part, t32 = t >> 5, t & 31
    band, slot = part * 2 + (group >> 1), (group & 1) * 32 + t32
    _store(base, record + band * 1024 + slot * 16, words[:4], ok)
    _store(base, record + 8192 + band * 512 + slot * 8, words[4:], ok)
    place = record + 16384 + t32 * 16 + part * 4 + group
    _store_byte(base, place, exponent, ok)
    before = t - 1
    earlier = record + 16384 + 512 + (before & 31) * 16 + (before >> 5) * 4 + 3
    earlier = (t == 0).select(record - 1, earlier)
    _store_byte(base, (group == 0).select(earlier, place + 512 - 1), exponent, ok)
    return exponent


def _v_record(base, at, scales_at, frame, tid, load):
    """32 of a channel's 64 tokens of V in a frame: `load(token)`."""
    channel, half = tid & 127, tid >> 7
    rows = [[load(frame * 64 + 8 * i + 4 * half + j) for j in range(4)] for i in range(8)]
    rows = [[F32(x.to(F32)) for x in row] for row in rows]
    exponent, words = _encode([r[j] for r in rows for j in (0, 2)], [r[j] for r in rows for j in (1, 3)])
    group, place, odd = channel >> 5, half * 32 + (channel & 31), frame & 1
    codes = at + (frame >> 1) * V_REC + ((group * 2 + odd) * 64 + place) * 24
    _store(base, codes, words[:4])
    _store(base, codes + 16, words[4:])
    _store_byte(base, scales_at + (frame >> 1) * V_SREC + odd * 256 + place * 4 + group, exponent)


def _launcher(launch, waves):
    launch.compile_hints = {"waves_per_eu": waves}
    return launch


@functools.lru_cache(maxsize=None)
def _pack_launcher(rows: int, heads: int, world: int, eps: float, waves: int = 3):
    L = Layout(rows, heads, world)
    G, WHOLE, TAIL = world * heads, L.records * 2, L.tail

    @flyc.kernel(name=f"flux3_qkv_mxfp6_pack_m{rows}_h{heads}_p{world}")
    def kernel(
        qkv: fx.Tensor,  # [rows, 3 * G * D] bf16, rows `stride` elements apart
        image: fx.Tensor,
        inbox: fx.Tensor,
        wq: fx.Tensor,  # [D] fp32: Q's norm weight, then K's
        wk: fx.Tensor,
        cos: fx.Tensor,  # [rows, D] fp32, each value twice in a row, as sin's
        sin: fx.Tensor,
        stride: fx.Int32,
        rank: fx.Int32,
    ):
        tid, block = I32(fx.thread_idx.x), I32(fx.block_idx.x)
        lane, group = tid & 63, tid & 3
        head, chunk = block % G, block // G
        peer, h = head // heads, head % heads
        own = peer == rank
        base = own.select(buf_base_i64(inbox), buf_base_i64(image) + I64(peer) * L.stage_bytes)

        def at(piece):
            by_rank, by_head, here = L.steps[piece]
            return own.select(L.inbox[piece] + rank * by_rank + h * by_head, L.stage[piece] + h * here)

        wide, one = ptr_buf_tensor(qkv, BF16, unit_elems=8, unit_stride=1), ptr_buf_tensor(qkv, BF16)
        row = chunk * CHUNK + (tid >> 2)
        ok = row < rows
        r = ok.select(row, I32(rows - 1))

        def quarter(role):
            """The lane's 32 channels of its row of Q, K or V."""
            first = r * stride + (role * G + head) * D + group * 32
            return [Vec(buf_copy_load(wide, first + 8 * i, BF16, 8)) for i in range(4)]

        def table(of, first):
            view = ptr_buf_tensor(of, F32, unit_elems=4, unit_stride=1)
            loaded = [Vec(buf_copy_load(view, first + 4 * i, F32, 4)) for i in range(8)]
            return [v[i] for v in loaded for i in range(4)]

        q = quarter(0)
        cosines, sines = (table(t, r * D + group * 32) for t in (cos, sin))

        def norm_rope(x, weight):
            weight = table(weight, group * 32)
            x = _f32(x)
            squares = x[0] * x[0]
            for v in x[1:]:
                squares = fx.fma(v, v, squares)
            for step in (1, 2):
                squares = squares + dpp_xor_f32(squares, step)
            scale = fmath.rsqrt(fx.fma(squares, F32(1.0 / D), F32(eps)))
            y = [(x[i] * weight[i]) * scale for i in range(32)]
            z = []
            for i in range_constexpr(0, 32, 2):
                c, s = cosines[i], sines[i]
                z += [fx.fma(y[i], c, -(y[i + 1] * s)), fx.fma(y[i + 1], c, y[i] * s)]
            return z

        exponent, words = _encode(*_halves(_rotate(norm_rope(q, wq), lane, Q_MULTIPLIER)))
        codes = at("q") + row * (heads * 96) + group * 24
        _store(base, codes, words[:4], ok)
        _store(base, codes + 16, words[4:], ok)
        _store_byte(base, at("qs") + row * (heads * 4) + group, exponent, ok)

        def keys(values):
            exponent = _k_record(base, at("k"), row, group, _rotate(values, lane, 1.0))
            _store_byte(base, at("ks") + row * (heads * 4) + group, exponent)

        def values():
            def load(token):
                return buf_copy_load(one, token * stride + (2 * G + head) * D + (tid & 127), BF16)

            _v_record(base, at("v"), at("vs"), chunk, tid, load)

        def tail(which, values):
            to = at("tail") + which * (TAIL * D * 2) + (row - WHOLE * CHUNK) * (D * 2) + group * 64
            for i in range_constexpr(4):
                words = values[i].bitcast(I32)
                _store(base, to + 16 * i, [words[j] for j in range(4)], ok)

        # Q, K and V in turn: a lane that held the inputs of all three at once would spill.
        fx.rocdl.sched_barrier(0)
        k = norm_rope(quarter(1), wk)
        if const_expr(TAIL == 0):
            keys(k)
            fx.rocdl.sched_barrier(0)
            values()
        else:
            if chunk < WHOLE:
                keys(k)
                fx.rocdl.sched_barrier(0)
                values()
            else:
                tail(0, _bf16(k))
                tail(1, quarter(2))

    @flyc.jit
    def launch(
        qkv: fx.Tensor,
        image: fx.Tensor,
        inbox: fx.Tensor,
        wq: fx.Tensor,
        wk: fx.Tensor,
        cos: fx.Tensor,
        sin: fx.Tensor,
        stride: fx.Int32,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qkv, image, inbox, wq, wk, cos, sin, stride, rank).launch(
            grid=(G * cdiv(rows, CHUNK), 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return _launcher(launch, waves)


def _halves(values):
    return values[:16], values[16:]


@functools.lru_cache(maxsize=None)
def _tail_launcher(rows: int, heads: int, world: int, groups: int, waves: int = 3):
    L = Layout(rows, heads, world)
    TAIL, TOKENS, FIRST = L.tail, world * L.tail, world * L.records * 128
    by_rank, by_head, _ = L.steps["tail"]
    CHUNKS = 2 * cdiv(TOKENS, 128)

    @flyc.kernel(name=f"mxfp6_tail_m{rows}_h{heads}_p{world}_g{groups}")
    def kernel(inbox: fx.Tensor):
        tid, block = I32(fx.thread_idx.x), I32(fx.block_idx.x)
        lane, group = tid & 63, tid & 3
        h, chunk = block % heads, block // heads % CHUNKS
        base = buf_base_i64(inbox) + I64(block // (heads * CHUNKS)) * L.inbox_bytes
        wide, one = ptr_buf_tensor(base, BF16, unit_elems=8, unit_stride=1), ptr_buf_tensor(base, BF16)

        def source(which, token):
            """The element where a tail token's row of K or V begins."""
            t = fx.min(token, I32(TOKENS - 1))
            byte = L.inbox["tail"] + (t // TAIL) * by_rank + h * by_head + (which * TAIL + t % TAIL) * (D * 2)
            return byte >> 1

        token = chunk * CHUNK + (tid >> 2)
        ok = token < TOKENS
        first = source(0, token) + group * 32
        k = [Vec(buf_copy_load(wide, first + 8 * i, BF16, 8)) for i in range(4)]
        at = L.inbox["k"] + h * L.steps["k"][1] + (FIRST // 128) * K_REC
        exponent = _k_record(base, at, token, group, _rotate(_f32(k), lane, 1.0), ok)
        _store_byte(base, L.inbox["ks"] + ((FIRST + token) * heads + h) * 4 + group, exponent, ok)
        _v_record(
            base,
            L.inbox["v"] + h * L.steps["v"][1] + (FIRST // 128) * V_REC,
            L.inbox["vs"] + h * L.steps["vs"][1] + (FIRST // 128) * V_SREC,
            chunk,
            tid,
            lambda t: buf_copy_load(one, source(1, t) + (tid & 127), BF16),
        )

    @flyc.jit
    def launch(inbox: fx.Tensor, stream: fx.Stream):
        kernel(inbox).launch(grid=(groups * heads * CHUNKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return _launcher(launch, waves)


def pack(qkv, image, inbox, wq, wk, cos, sin, *, heads: int, world: int, rank: int, eps: float) -> None:
    """Launch the packing kernel on `qkv` [rows, 3 * world * heads * D]: into `image` (`Layout.stage_bytes` a peer) and
    `inbox` (`Layout.inbox_bytes`), both bytes."""
    _run_compiled(
        _pack_launcher(qkv.shape[0], heads, world, eps),
        qkv,
        image.view(-1),
        inbox.view(-1),
        wq,
        wk,
        cos.view(-1),
        sin.view(-1),
        qkv.stride(0),
        rank,
        current_stream_arg(qkv.device),
    )


def convert_tail(inbox, *, rows: int, heads: int, world: int, groups: int = 1) -> None:
    """Launch the receiver's kernel, for a layout with a tail, on `groups` head groups' regions that follow one another."""
    _run_compiled(_tail_launcher(rows, heads, world, groups), inbox.view(-1), current_stream_arg(inbox.device))
