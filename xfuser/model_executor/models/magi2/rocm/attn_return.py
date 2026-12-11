"""FP8 Ulysses return of the attention output (--use_fp8_comms), in FlyDSL.

The attention rank folds the sink into its output and quantizes it to FP8 (E4M3, an FP32 scale per
token and head, i.e. per 128 values) straight into the send buffer, laid out per destination rank:

    block p (rows [p*T, (p+1)*T) of the attention output, the rows rank p owns):
        codes  [T, h, D]  fp8      T*h*D bytes
        scales [T, h]     fp32     T*h*4 bytes

so each destination gets one contiguous copy of 1.94x fewer bytes than the bf16 rows. The token owner
dequantizes in the gate/permute pass it already runs before linear_proj (gate_permute_fp8 here for a
bf16 linear_proj; flydsl_gate_quant.py writes the MXFP6 A of the A6W6 one instead).

Same layout as qk_rope.py: one (row, head) of D = 128 per 16 lanes, 8 dims per lane; the amax is a
16-lane xor reduction.
"""

import torch

from xfuser.model_executor.models.magi2.rocm import qk_rope as _qk

FP8_MAX = 448.0
_compiled = {}


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().fp8_return and options.get().sdma


def block_bytes(T: int, h: int, D: int) -> int:
    return T * h * (D + 4)


def _build_fold_quant(h: int, sink: bool):
    flyc, fx, load, store, buf = _qk._flydsl()
    from flydsl.expr import T as MT
    from flydsl.expr import const_expr, range_constexpr, rocdl

    from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

    D = _qk.D_HEAD
    WAVES = _qk.WAVES

    @flyc.kernel(name=f"magi2_fold_quant_fp8_h{h}_{'sink' if sink else 'nosink'}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        o: fx.Int64,
        lse: fx.Int64,
        lse_sink: fx.Int64,
        out: fx.Int64,
        N: fx.Int32,
        T: fx.Int32,
        stride_lse_h: fx.Int32,
        stride_lse_n: fx.Int32,
        out_bytes: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        item = (fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)) * 4 + lane // 16
        ok = item < N * h
        item = ok.select(item, fx.Int32(0))
        n = item // h
        hh = item % h
        j = lane % 16
        ob = buf(o, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(N) * (h * D) * 2)
        x = load(ob, (item * D + j * 8) // 8, fx.BFloat16, 8).to(fx.Float32)
        vals = [x[i] for i in range(8)]
        if const_expr(sink):
            lb = buf(lse, fx.Float32, num_records_bytes=fx.Int64(h) * fx.Int64(stride_lse_h) * 4)
            sb = buf(lse_sink, fx.Float32, num_records_bytes=fx.Int64(h * 4))
            dlt = fx.Float32(lb[hh * stride_lse_h + n * stride_lse_n]) - fx.Float32(sb[hh])
            f = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(dlt * fx.Float32(-1.4426950408889634)))
            vals = [v * f for v in vals]
        amax = vals[0].maximumf(-vals[0])
        for v in vals[1:]:
            amax = amax.maximumf(v.maximumf(-v))
        for off in (8, 4, 2, 1):
            amax = amax.maximumf(amax.shuffle_xor(off, 64))
        scale = (amax / fx.Float32(FP8_MAX)).maximumf(fx.Float32(1e-30))
        qv = [v / scale for v in vals]
        words = []
        for k in range_constexpr(2):
            w = rocdl.cvt_pk_fp8_f32(
                res=MT.i32, src_a=_raw(qv[4 * k]), src_b=_raw(qv[4 * k + 1]), old=_raw(fx.Int32(0)), word_sel=False
            )
            w = rocdl.cvt_pk_fp8_f32(
                res=MT.i32, src_a=_raw(qv[4 * k + 2]), src_b=_raw(qv[4 * k + 3]), old=w, word_sel=True
            )
            words.append(fx.Int32(w))
        p = n // T
        t = n % T
        th = T * h
        blk = p * (th * (D + 4))  # byte offset of destination block p
        codes = buf(out, fx.Int32, unit_elems=2, unit_stride=1, num_records_bytes=fx.Int64(out_bytes))
        scales = buf(out, fx.Float32, num_records_bytes=fx.Int64(out_bytes))
        coff = ok.select((blk + (t * h + hh) * D + j * 8) // 4, fx.Int32(0x3FFFFFF0))
        store(codes, coff, fx.Vector.from_elements(words, fx.Int32), fx.Int32, 2)
        sidx = (ok & (j == 0)).select((blk + th * D) // 4 + t * h + hh, fx.Int32(0x3FFFFFF0))
        store(scales, sidx, scale, fx.Float32, 1)

    @flyc.jit
    def launch(
        o: fx.Int64,
        lse: fx.Int64,
        lse_sink: fx.Int64,
        out: fx.Int64,
        N: fx.Int32,
        T: fx.Int32,
        stride_lse_h: fx.Int32,
        stride_lse_n: fx.Int32,
        out_bytes: fx.Int32,
        stream: fx.Stream,
    ):
        rows_per_block = WAVES * 4
        kernel(o, lse, lse_sink, out, N, T, stride_lse_h, stride_lse_n, out_bytes).launch(
            grid=((N * h + rows_per_block - 1) // rows_per_block, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


def fold_quant(o: torch.Tensor, lse: torch.Tensor, lse_sink, peers: int, out: torch.Tensor = None) -> torch.Tensor:
    """o [P*T, h, D] bf16 (unfolded attention output), lse [h, P*T] fp32, lse_sink [h] fp32 or None ->
    uint8 send buffer [P * block_bytes(T, h, D)]."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    N, h, D = o.shape
    assert D == _qk.D_HEAD and o.dtype == torch.bfloat16 and lse.dtype == torch.float32
    T = N // peers
    nbytes = peers * block_bytes(T, h, D)
    if out is None:
        out = torch.empty(nbytes, dtype=torch.uint8, device=o.device)
    o = o.contiguous()
    sink = lse_sink is not None
    if sink:
        assert lse_sink.dtype == torch.float32 and lse_sink.is_contiguous()
    key = (h, sink)
    k = _compiled.get(("fold",) + key)
    if k is None:
        k = _compiled[("fold",) + key] = _build_fold_quant(*key)
    if N:
        _run_compiled(
            k,
            o.data_ptr(),
            lse.data_ptr(),
            lse_sink.data_ptr() if sink else lse.data_ptr(),
            out.data_ptr(),
            N,
            T,
            lse.stride(0),
            lse.stride(1),
            nbytes,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out


def _build_gate_permute_fp8(peers: int, HP: int, perm64: bool):
    flyc, fx, load, store, buf = _qk._flydsl()
    from flydsl.expr import T as MT
    from flydsl.expr import range_constexpr
    from flydsl.expr.rocdl import cvt_pk_f32_fp8
    from flydsl.expr.typing import Vector as Vec

    D = _qk.D_HEAD
    WAVES = _qk.WAVES
    H = peers * HP

    @flyc.kernel(
        name=f"magi2_gate_permute_fp8_p{peers}_h{HP}_i{64 if perm64 else 32}", known_block_size=[WAVES * 64, 1, 1]
    )
    def kernel(
        box: fx.Int64, g: fx.Int64, perm: fx.Int64, y: fx.Int64, T: fx.Int32, stride_g: fx.Int32, box_bytes: fx.Int32
    ):
        lane = fx.thread_idx.x % 64
        item = (fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)) * 4 + lane // 16
        ok = item < T * H
        item = ok.select(item, fx.Int32(0))
        p = item // H
        h = item % H
        d0 = (lane % 16) * 8
        gb = buf(g, fx.BFloat16, num_records_bytes=fx.Int64(T) * fx.Int64(stride_g) * 2)
        codes = buf(box, fx.Int32, unit_elems=2, unit_stride=1, num_records_bytes=fx.Int64(box_bytes))
        scales = buf(box, fx.Float32, num_records_bytes=fx.Int64(box_bytes))
        yb = buf(y, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(T) * (H * D) * 2)
        src = _qk._index(fx, buf, perm, T, p, perm64)
        peer = h // HP
        hh = h % HP
        th = T * HP
        blk = peer * (th * (D + 4))
        q = load(codes, (blk + (src * HP + hh) * D + d0) // 4, fx.Int32, 2)
        sc = fx.Float32(scales[(blk + th * D) // 4 + src * HP + hh])
        s = _qk._sigmoid_bf16(fx, fx.Float32(gb[p * stride_g + h].to(fx.Float32)))
        v2f32 = MT.vec(2, MT.f32)
        vals = []
        for w in range_constexpr(2):
            lo = Vec(cvt_pk_f32_fp8(res=v2f32, src=q[w], word_sel=False))
            hi = Vec(cvt_pk_f32_fp8(res=v2f32, src=q[w], word_sel=True))
            vals += [lo[0], lo[1], hi[0], hi[1]]
        o = fx.Vector.from_elements([v * sc for v in vals], fx.Float32).to(fx.BFloat16).to(fx.Float32)
        ys = fx.Vector.from_elements([o[i] * s for i in range(8)], fx.Float32).to(fx.BFloat16)
        out = ok.select(p * (H * D) + h * D + d0, fx.Int32(0x7FFFFFF0))
        store(yb, out // 8, ys, fx.BFloat16, 8)

    @flyc.jit
    def launch(
        box: fx.Int64,
        g: fx.Int64,
        perm: fx.Int64,
        y: fx.Int64,
        T: fx.Int32,
        stride_g: fx.Int32,
        box_bytes: fx.Int32,
        stream: fx.Stream,
    ):
        rows_per_block = WAVES * 4
        kernel(box, g, perm, y, T, stride_g, box_bytes).launch(
            grid=((T * H + rows_per_block - 1) // rows_per_block, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


def gate_permute_fp8(box: torch.Tensor, g: torch.Tensor, perm: torch.Tensor, peers: int, T: int, H: int, D: int):
    """box: uint8 outbox, P blocks (block p from rank p: its heads for this rank's T tokens) ->
    [T, H*D] bf16 in permuted (modality) order, gated by sigmoid(g) (g [T, H], permuted order)."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    assert D == _qk.D_HEAD and g.dtype == torch.bfloat16 and g.stride(1) == 1
    perm = _qk._index_tensor(perm)
    hp = H // peers
    y = torch.empty(T, H * D, device=box.device, dtype=torch.bfloat16)
    key = (peers, hp, perm.dtype == torch.int64)
    k = _compiled.get(("gate8",) + key)
    if k is None:
        k = _compiled[("gate8",) + key] = _build_gate_permute_fp8(*key)
    if T:
        _run_compiled(
            k,
            box.data_ptr(),
            g.data_ptr(),
            perm.data_ptr(),
            y.data_ptr(),
            T,
            g.stride(0),
            peers * block_bytes(T, hp, D),
            fx.Stream(torch.cuda.current_stream()),
        )
    return y
