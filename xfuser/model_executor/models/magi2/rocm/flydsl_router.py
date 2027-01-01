"""MAGI-2 multi-head MoE router as one FlyDSL kernel (with the fused MoE kernels).

Replaces, per MoE layer, the fp32 einsum (incl. the x.float() copy), AITER biased_grouped_topk once per
head, and the permute/reshape/head-offset copies that build the MoE kernels' inputs:

    logits[s, h, e] = sum_d x[s, h, d] * gate[h, e, d]          fp32 (x bf16, gate fp32)
    score           = sigmoid(logits)
    chosen          = top-K experts by score + bias[h, e]       (aux-free bias: selection only)
    weight_k        = score_k / sum_k score_k * route_scale     (route_norm)
    topk_ids[s*H + h, k] = chosen_k + h * E                     flattened head*expert id, int32
    topk_w  [s*H + h, k] = weight_k                             fp32

which is exactly what AITER's one-stage fused MoE (aiter.ops.flydsl.fused_moe_onestage) and fused_moe take. Semantics are
flash_mh_moe/route.py::compute_topk_probs_and_indices(score_func="sigmoid", expert_bias, route_norm) times
route_scale (and AITER biased_grouped_topk(..., 1, 1, True, route_scale)).

One workgroup per 32 rows (tokens) of one head, 4 waves:
  logits   bf16 MFMA 16x16x32, wave w owning experts 64w .. 64w+63. x is exact bf16 (the A operand straight
           from global); each fp32 gate element is split exactly into bf16 hi + mid + lo B operands, so every
           product is exact and accumulated in fp32 (the fp32 einsum up to summation order).
  top-K    a wave per 8 rows in lockstep, lane l holding experts 4l .. 4l+3 (bias added in registers): each
           lane sorts its 4 entries once (ties keep the lower expert), then K rounds of a wave max of the lane
           heads (DPP row butterfly, row_bcast15/31) and a ballot whose lowest lane pops its head, so ties go
           to the lower expert index (torch.topk does not define tie order).
  weights  each row's K scores summed over 8 lanes, normalized and scaled; one store per row.
Hill-climbed: 0.102 ms per MoE layer on MI355X against 0.45 ms for the einsum + per-head AITER top-K path.
"""

import functools

import torch
from flydsl._mlir.dialects import llvm as _llvm

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


R = 32  # rows (tokens) per workgroup
RGB = 128  # rows per big workgroup (RG // R top-K passes over one GEMM)
RGS = 64  # rows per tail-tier workgroup
NCU = 256  # big WGs fill whole rounds of NCU


def _nbig(S, H):
    """big (RGB-row) workgroups per head: whole rounds of NCU over full RGB-row blocks only, the rest of the rows
    go to RGS-row WGs. Counting a partial block here could leave the big WGs past the last row by RGS or more,
    which makes the tail count negative in the kernel and leaves rows unwritten."""
    return (H * (S // RGB) // NCU) * NCU // H


GA = 3  # gate N tiles in flight
APF = 0  # X K slices in flight
GROUP = 8  # top-K rows per wave processed in lockstep (the output packing needs 8)
LOG2E = 1.4426950408889634


def _dpp(v, ctrl):
    """Full-row DPP move (every lane reached): undef old + bound_ctrl, so LLVM fuses it into the consumer."""
    dt = v.dtype
    old = _llvm.mlir_undef(dt.ir_type)
    return dt(rocdl.update_dpp(dt.ir_type, old, v.ir_value(), ctrl, 0xF, 0xF, True))


def _okey(v):
    """Order-preserving signed int32 of an fp32 (no -0.0 or NaN reach it: score + bias)."""
    b = v.bitcast(fx.Int32)
    return (b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b)


def _dpp_keep(v, ctrl, rmask):
    """DPP move with a partial row mask: rows not written keep v."""
    dt = v.dtype
    ident = fx.Int32(-(2**31))  # identity of signed max: rows not written fold to v
    return dt(rocdl.update_dpp(dt.ir_type, ident.ir_value(), v.ir_value(), ctrl, rmask, 0xF, False))


def _fmax(a, b):
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith

    return fx.Float32(arith.maxnumf(a.ir_value(), b.ir_value(), fastmath=ir.Attribute.parse("#arith.fastmath<nnan>")))


def _fmin(a, b):
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith

    return fx.Float32(arith.minnumf(a.ir_value(), b.ir_value(), fastmath=ir.Attribute.parse("#arith.fastmath<nnan>")))


def _dpp_keepf(v, ctrl, rmask):
    """DPP move with a partial row mask (fp32): rows not written read -inf, the identity of max."""
    old = fx.Float32(float("-inf"))
    return fx.Float32(rocdl.update_dpp(T.f32, old.ir_value(), v.ir_value(), ctrl, rmask, 0xF, False))


def _I1():
    from flydsl._mlir import ir

    return ir.IntegerType.get_signless(1)


@functools.cache
def compile_router(*, H, E, D, K):
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    assert E == 256 and D % 32 == 0 and K <= 8 and GROUP == 8 and R // 4 == GROUP
    XB, SB = 0, R * E * 4
    lds_bytes = XB + 2 * SB

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=f"magi2_router_h{H}_e{E}_d{D}_k{K}", known_block_size=[256, 1, 1])
    def kernel(
        x: fx.Int64,
        gate: fx.Int64,
        bias: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        S: fx.Int32,
        scale: fx.Float32,
        F: fx.Int32,
    ):
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr))
        lf = lds_typed_ptr(lds, T.f32)
        t = fx.Int32(gpu.thread_id("x"))
        lane = t % fx.Int32(64)
        wave = t // fx.Int32(64)
        bid = fx.Int32(gpu.block_id("x"))

        def body(RG, s0, h):
            nrow = fx.Int64(S) * H
            xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nrow * (D * 2))
            gb = ptr_buf_tensor(gate, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(H * E * D * 4))
            bb = ptr_buf_tensor(bias, fx.Float32, num_records_bytes=fx.Int64(H * E * 4))
            ib = ptr_buf_tensor(ids, fx.Int32, num_records_bytes=nrow * (K * 4))
            wb = ptr_buf_tensor(w, fx.Float32, num_records_bytes=nrow * (K * 4))

            # ---- logits on MFMA: wave w owns experts 64w..64w+63 (4 N tiles of 16) x R rows (MT tiles of 16).
            # x is exact bf16 (A operand straight from global); each fp32 gate element is split exactly into
            # bf16 hi + mid + lo (B operands), so every product is exact and accumulated in fp32.
            MT = RG // 16
            NT = 4
            l16 = lane % fx.Int32(16)
            kg = lane // fx.Int32(16)
            grow = []
            for nt in range_constexpr(NT):
                e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
                grow.append((h * fx.Int32(E) + e_n) * fx.Int32(D // 4) + kg * fx.Int32(2))

            def issue_g1(i):
                dc, nt = i // NT, i % NT
                g0 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8), fx.Float32, 4)
                g1 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8 + 1), fx.Float32, 4)
                return (g0, g1)

            ND = D // 32
            NTOT = ND * NT
            # first GA gate tiles in flight before the X staging waits: their latency overlaps X's
            gq = [issue_g1(i) for i in range(min(GA, NTOT))]
            rocdl.sched_barrier(0)
            # ---- stage X [RG, D] bf16 once per WG into LDS (aliases the score buffers; dead before scores are
            # written). Row r, 16-byte chunk c lives at chunk c ^ (r & 15) of row r (bank-conflict-free A reads).
            CPR = D // 8  # 16-byte chunks per row
            for i in range_constexpr(RG * CPR // 256):
                u = t + fx.Int32(i * 256)
                xr = u // fx.Int32(CPR)
                xc = u % fx.Int32(CPR)
                srow = s0 + xr
                srow = (srow < S).select(srow, S - fx.Int32(1))
                xv = buf_copy_load(xb, (srow * fx.Int32(H) + h) * fx.Int32(CPR) + xc, fx.BFloat16, 8).bitcast(
                    fx.Float32
                )
                xo = (xr * fx.Int32(CPR) + (xc ^ (xr & fx.Int32(15)))) * fx.Int32(4)
                for j in range_constexpr(4):
                    lf[xo + fx.Int32(j)] = fx.Float32(xv[j])
            gpu.barrier()
            xrow = []
            for mt in range_constexpr(MT):
                xr = fx.Int32(mt * 16) + l16
                xrow.append((xr * fx.Int32(CPR), xr & fx.Int32(15)))
            # bias of the 4 experts 4*lane .. 4*lane+3 this lane holds in top-K (added there, not stored in LDS)
            bls = [fx.Float32(bb[h * fx.Int32(E) + lane * fx.Int32(4) + fx.Int32(j)]) for j in range(4)]
            MASK = fx.Int32(-65536)
            acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range(NT)] for _ in range(MT)]

            def issue_a(dc):
                av = []
                for mt in range_constexpr(MT):
                    xo = (xrow[mt][0] + ((kg + fx.Int32(dc * 4)) ^ xrow[mt][1])) * fx.Int32(4)
                    av.append(
                        Vec.from_elements([fx.Float32(lf[xo + fx.Int32(j)]) for j in range(4)], fx.Float32).bitcast(
                            fx.BFloat16
                        )
                    )
                return av

            aq = [issue_a(dc) for dc in range(min(APF, ND))]

            def next_a1(dc):
                a = aq.pop(0)
                aq.extend([issue_a(x) for x in range(dc + APF, min(dc + APF + 1, ND))])
                return a

            next_a = issue_a if APF == 0 else next_a1
            rocdl.sched_barrier(0)
            for dc in range_constexpr(ND):
                av = next_a(dc)
                for nt in range_constexpr(NT):
                    i = dc * NT + nt
                    g0, g1 = gq.pop(0)
                    gq.extend([issue_g1(x) for x in range(i + GA, min(i + GA + 1, NTOT))])
                    rocdl.sched_barrier(0)
                    g8 = g0.shuffle(g1, [0, 1, 2, 3, 4, 5, 6, 7])
                    gi8 = g8.bitcast(fx.Int32)
                    gi, r1i, loi = [], [], []
                    for j in range_constexpr(8):
                        # scalar (VOP2) f32 split: packed f32 stalls beside in-flight MFMAs
                        gij = fx.Int32(gi8[j])
                        hij = (gij & MASK).bitcast(fx.Float32)
                        r1j = fx.Float32(g8[j]) - hij
                        r1ij = r1j.bitcast(fx.Int32)
                        midj = (r1ij & MASK).bitcast(fx.Float32)
                        loj = r1j - midj
                        gi.append(gij)
                        r1i.append(r1ij)
                        loi.append(loj.bitcast(fx.Int32))

                    def pk(vi):
                        # each part is exactly bf16-representable: pack the high halves (truncation is exact)
                        return Vec.from_elements(
                            [
                                fx.Int32(rocdl.perm_b32(vi[2 * i + 1], vi[2 * i], fx.Int32(0x07060302)))
                                for i in range(4)
                            ],
                            fx.Int32,
                        ).bitcast(fx.BFloat16)

                    parts = [pk(loi), pk(r1i), pk(gi)]
                    for mt in range_constexpr(MT):
                        c = acc[mt][nt]
                        for p in parts:
                            c = Vec(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [av[mt], p, c]))
                        acc[mt][nt] = c
            for half in range_constexpr(RG // R):
                s0h = s0 + fx.Int32(half * R)
                gpu.barrier()
                for nt in range_constexpr(NT):
                    e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
                    for mm in range_constexpr(R // 16):
                        mt = half * (R // 16) + mm
                        c = acc[mt][nt]
                        for v in range_constexpr(4):
                            r = fx.Int32(mm * 16 + v) + kg * fx.Int32(4)
                            sc = fx.Float32(
                                rocdl.rcp(
                                    T.f32,
                                    fx.Float32(1.0)
                                    + fx.Float32(rocdl.exp2(T.f32, (fx.Float32(c[v]) * fx.Float32(-LOG2E)).ir_value())),
                                )
                            )
                            lf[fx.Int32(XB // 4) + r * fx.Int32(E) + e_n] = sc
                gpu.barrier()

                # ---- top-K per row: wave w takes rows 8w .. 8w+7, all 8 in lockstep; lane l holds experts 4l .. 4l+3.
                # Score key = order-preserving int32 bits of the biased score. Each lane sorts its 4 entries once
                # (stable, so ties keep the lower expert first). Each of K rounds: wave max of the lane heads
                # (DPP row butterfly fused into v_max, row_bcast15/31, readlane 63); ballot of heads equal to it,
                # its lowest lane holds the lowest such expert (lane-contiguous experts); that lane pops its head.
                G = GROUP
                for g0 in range_constexpr(R // 4 // G):
                    rs = [wave * fx.Int32(R // 4) + fx.Int32(g0 * G + q) for q in range(G)]
                    # lane l holds experts 4l .. 4l+3, so among equal scores the lower lane has the lower expert
                    his, es = [], []
                    epk = lane * fx.Int32(0x04040404) + fx.Int32(0x03020100)
                    for q in range_constexpr(G):
                        hs = []
                        for j in range_constexpr(4):
                            v = (
                                fx.Float32(
                                    lf[fx.Int32(XB // 4) + rs[q] * fx.Int32(E) + lane * fx.Int32(4) + fx.Int32(j)]
                                )
                                + bls[j]
                            )
                            hs.append(v)  # fp32 compare: score + bias is never NaN or -0.0
                        # the 4 expert indices packed one per byte (position p in byte p), permuted along with the keys
                        pk = epk
                        # 5-comparator network (0,1)(2,3)(0,2)(1,3)(1,2); the last one also swaps a tie unless position 1
                        # holds the first pair's second and position 2 the second pair's first (ties -> lower expert first)
                        ts = []
                        for si in range_constexpr(5):
                            a, b = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))[si]
                            swp = (0x03020001, 0x02030100, 0x03000102, 0x01020300, 0x03010200)[si]
                            tq = (hs[b] > hs[a]) if si < 4 else ((hs[b] > hs[a]) | ((hs[b] == hs[a]) & (ts[2] | ts[3])))
                            ts.append(tq)
                            hs[a], hs[b] = _fmax(hs[a], hs[b]), _fmin(hs[a], hs[b])
                            sel = tq.select(fx.Int32(swp), fx.Int32(0x03020100))
                            pk = fx.Int32(rocdl.perm_b32(pk.ir_value(), pk.ir_value(), sel.ir_value()))
                        his.append(hs)
                        es.append(pk)
                    IMIN = fx.Float32(float("-inf"))
                    sel_e = [[] for _ in range(G)]
                    for k in range_constexpr(K):
                        # wave max of the head's score bits: row butterfly in DPP, row_bcast15/31, read lane 63
                        ms = [his[q][0] for q in range(G)]
                        for ci in range_constexpr(4):
                            ctrl = (0xB1, 0x4E, 0x141, 0x128)[ci]
                            for q in range_constexpr(G):
                                o = _dpp(ms[q], ctrl)
                                ms[q] = _fmax(o, ms[q])
                        for ci in range_constexpr(2):
                            ctrl, rmask = ((0x142, 0xA), (0x143, 0xC))[ci]
                            for q in range_constexpr(G):
                                o = _dpp_keepf(ms[q], ctrl, rmask)
                                ms[q] = _fmax(o, ms[q])
                        for q in range_constexpr(G):
                            m = fx.Float32(rocdl.readlane(T.f32, ms[q].ir_value(), fx.Int32(63).ir_value()))
                            # lowest lane whose head has that score holds the lowest such expert
                            bal = fx.Int64(rocdl.ballot(T.i64, (his[q][0] == m).ir_value()))
                            wl64 = fx.Int64(_llvm.intr_cttz(bal.ir_value(), True))
                            wl = fx.Int32(wl64)
                            ew = fx.Int32(
                                rocdl.readlane(T.i32, es[q].ir_value(), wl.ir_value())
                            )  # head in the low byte
                            if k + 1 < K:
                                # lowest set bit of the ballot as a lane mask (scalar), no VALU compare
                                low = fx.Int64(1) << wl64
                                win = fx.Boolean(
                                    _llvm.call_intrinsic(
                                        _I1(), "llvm.amdgcn.inverse.ballot.i64", [low.ir_value()], [], []
                                    )
                                )
                                h_, e_ = his[q], es[q]
                                his[q] = [
                                    win.select(h_[1], h_[0]),
                                    win.select(h_[2], h_[1]),
                                    win.select(h_[3], h_[2]),
                                    win.select(IMIN, h_[3]),
                                ]
                                es[q] = win.select(e_ >> fx.Int32(8), e_)
                            sel_e[q].append(ew)
                    # all G=8 rows' outputs in one register: lane 8q+k holds row q's k-th expert (k < K <= 8)
                    comb = fx.Int32(0)
                    for q in range_constexpr(G):
                        for k in range_constexpr(K):
                            comb = fx.Int32(
                                _llvm.call_intrinsic(
                                    T.i32,
                                    "llvm.amdgcn.writelane",
                                    [sel_e[q][k].ir_value(), fx.Int32(q * 8 + k).ir_value(), comb.ir_value()],
                                    [],
                                    [],
                                )
                            )
                    comb = comb & fx.Int32(255)
                    qL = lane >> fx.Int32(3)
                    kL = lane & fx.Int32(7)
                    rL = wave * fx.Int32(R // 4) + fx.Int32(g0 * G) + qL
                    mine_s = fx.Float32(lf[fx.Int32(XB // 4) + rL * fx.Int32(E) + comb])
                    # each row's sum of its K scores: butterfly inside each 8-lane group
                    z = (kL < fx.Int32(K)).select(mine_s, fx.Float32(0.0))
                    for ci in range_constexpr(3):
                        z = z + _dpp(z, (0xB1, 0x4E, 0x141)[ci])
                    inv = scale * fx.Float32(rocdl.rcp(T.f32, z + fx.Float32(1e-12)))
                    srowL = s0h + rL
                    ok = (srowL < S) & (kL < fx.Int32(K))
                    dst = ok.select((srowL * fx.Int32(H) + h) * fx.Int32(K) + kL, fx.Int32(0x3FFFFFFF))
                    ib[dst] = comb + h * fx.Int32(E)
                    wb[dst] = mine_s * inv

        ns = (S - F * fx.Int32(RGB) + fx.Int32(RGS - 1)) // fx.Int32(RGS)
        nsm = ns * fx.Int32(H)
        if bid >= nsm:
            bb_ = bid - nsm
            body(RGB, (bb_ % F) * fx.Int32(RGB), bb_ // F)
        else:
            body(RGS, F * fx.Int32(RGB) + (bid % ns) * fx.Int32(RGS), bid // ns)

    @flyc.jit
    def launch(
        x: fx.Int64,
        gate: fx.Int64,
        bias: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        S: fx.Int32,
        scale: fx.Float32,
        F: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, gate, bias, ids, w, S, scale, F).launch(
            grid=(F * H + H * ((S - F * RGB + RGS - 1) // RGS), 1, 1), block=(256, 1, 1), stream=stream
        )

    launch.compile_hints["llvm_options"] = {"slp-threshold": 100000}
    launch.compile_hints["waves_per_eu"] = 2
    return launch


def route(
    x_heads: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    ids: torch.Tensor = None,
    w: torch.Tensor = None,
):
    """x_heads [S, H, D] bf16 (contiguous); gate [H*E, D] or [H, E, D] fp32; bias [H, E] fp32 ->
    (topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K]), each row's K entries in
    descending biased-score order. ids / w: optional contiguous output buffers to write into."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    S, H, D = x_heads.shape
    gate = gate.reshape(H, -1, D).float().contiguous()
    E = gate.shape[1]
    bias = bias.reshape(H, E).float().contiguous()
    x_heads = x_heads.contiguous()
    if ids is None:
        ids = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.int32)
    if w is None:
        w = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.float32)
    k = compile_router(H=H, E=E, D=D, K=top_k)
    _run_compiled(
        k,
        x_heads.data_ptr(),
        gate.data_ptr(),
        bias.data_ptr(),
        ids.data_ptr(),
        w.data_ptr(),
        S,
        float(route_scale),
        _nbig(S, H),
        fx.Stream(torch.cuda.current_stream()),
    )
    return ids, w


def precompile(S, H, E, D, K):
    """Compile what route() launches for this problem, launching nothing (COMPILE_ONLY)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        flyc.compile(compile_router(H=H, E=E, D=D, K=K), 0, 0, 0, 0, 0, int(S), 4.9, _nbig(int(S), H), fx.Stream(None))
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
