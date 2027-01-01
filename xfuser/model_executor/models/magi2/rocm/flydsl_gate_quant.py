"""FlyDSL: the FP8 Ulysses return (attn_return.py layout) -> sigmoid gate -> modality permute -> MXFP6 A
of linear_proj, in one pass (--use_fp8_comms with --gemm_quantization fp6).

Replaces attn_return.gate_permute_fp8 (Triton, bf16 out) plus quant_mxfp6_gemm. One wave per output
row p (permuted order; source token perm[p]): lane l holds columns 512 c + 8 l .. + 7 of chunk c,
i.e. head 4 c + l // 16, dims 8 (l % 16) .. + 7, so a 32-column MXFP6 group is a lane quad and
StoreAMxfp6 (AITER aiter/ops/flydsl/kernels/mxfp6_a_store.py) stores A bit for bit as quant_mxfp6_gemm would
from the same BF16 values. Rounding of the values matches gate_permute_fp8: o = bf16(fp8 * scale),
y = bf16(o * bf16(sigmoid(g))).
"""

import torch


WAVES = 4
CHUNK = 512
_compiled = {}
_a_bufs = {}


def _build(P: int, HP: int, D: int):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import T as MT
    from flydsl.expr import range_constexpr
    from flydsl.expr.rocdl import cvt_pk_f32_fp8
    from flydsl.expr.typing import Vector as Vec

    from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    H = P * HP
    K = H * D
    assert D == 128 and K % CHUNK == 0
    CHUNKS = K // CHUNK

    @flyc.kernel(name=f"magi2_fp8_gate_permute_mxfp6_p{P}_h{HP}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        box: fx.Int64,
        g: fx.Int64,
        perm: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
        ld_g: fx.Int32,
        block_bytes: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        p = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)
        valid = p < rows
        pv = valid.select(p, fx.Int32(0))
        permb = ptr_buf_tensor(perm, fx.Int32, num_records_bytes=fx.Int64(rows) * 8)
        src = permb[pv * 2]  # int64 permutation, low word
        box_bytes = fx.Int64(block_bytes) * P
        codes = ptr_buf_tensor(box, fx.Int32, unit_elems=2, unit_stride=1, num_records_bytes=box_bytes)
        scales = ptr_buf_tensor(box, fx.Float32, num_records_bytes=box_bytes)
        gb = ptr_buf_tensor(g, fx.BFloat16, num_records_bytes=fx.Int64(rows) * fx.Int64(ld_g) * 2)
        store_a = StoreAMxfp6(a_packed, a_scales, rows, K, lane)
        th_d = rows * (HP * D)  # code bytes of one block
        v2f32 = MT.vec(2, MT.f32)
        head_in_chunk = lane // 16
        d0 = (lane % 16) * 8
        loads = []
        for c in range_constexpr(CHUNKS):
            h = head_in_chunk + c * 4
            peer = h // HP
            hh = h % HP
            blk = peer * block_bytes
            off = blk + (src * HP + hh) * D + d0
            q = buf_copy_load(codes, off // 4, fx.Int32, 2)
            sc = scales[(blk + th_d) // 4 + src * HP + hh]
            gv = gb[pv * ld_g + h]
            loads.append((q, sc, gv))
        for c in range_constexpr(CHUNKS):
            q, sc, gv = loads[c]
            gf = fx.Float32(gv.to(fx.Float32))
            sig = (
                (fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(gf * fx.Float32(-1.4426950408889634))))
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
            vals = []
            for w in range_constexpr(2):
                lo = Vec(cvt_pk_f32_fp8(res=v2f32, src=q[w], word_sel=False))
                hi = Vec(cvt_pk_f32_fp8(res=v2f32, src=q[w], word_sel=True))
                vals += [lo[0], lo[1], hi[0], hi[1]]
            o = fx.Vector.from_elements([v * sc for v in vals], fx.Float32).to(fx.BFloat16).to(fx.Float32)
            y = fx.Vector.from_elements([o[k] * sig for k in range(8)], fx.Float32).to(fx.BFloat16).to(fx.Float32)
            store_a.store_row([y[k] for k in range(8)], valid.select(p, rows), c * CHUNK + lane * 8)

    @flyc.jit
    def launch(
        box: fx.Int64,
        g: fx.Int64,
        perm: fx.Int64,
        a_packed: fx.Int64,
        a_scales: fx.Int64,
        rows: fx.Int32,
        ld_g: fx.Int32,
        block_bytes: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(box, g, perm, a_packed, a_scales, rows, ld_g, block_bytes).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


def a_sizes(T: int, K: int):
    tiles = (T + 255) // 256 * (K // 128 + 2)
    return tiles * 24576, tiles * 1024


def gate_permute_mxfp6(box, g, perm, peers, T, H, D, out=None):
    """box: the FP8 return outbox (attn_return layout); g [T, H] bf16 (row stride g.stride(0)), perm
    [T] int64 -> (A codes, A scales) of the [T, H*D] gated, permuted rows, as quant_mxfp6_gemm packs."""
    import flydsl.expr as fx

    hp = H // peers
    key = (peers, hp, D)
    k = _compiled.get(key)
    if k is None:
        k = _compiled[key] = _build(peers, hp, D)
    assert g.dtype == torch.bfloat16 and g.stride(1) == 1 and perm.dtype == torch.int64
    nb, ns = a_sizes(T, H * D)
    if out is None:
        # One A per shape, reused layer to layer: the GEMM reading it runs before the next layer's
        # pass on the same stream. Zeroed once: padding rows are never written.
        key_a = (T, H * D, box.device)
        out = _a_bufs.get(key_a)
        if out is None:
            out = _a_bufs[key_a] = (
                torch.zeros(nb, dtype=torch.uint8, device=box.device),
                torch.zeros(ns, dtype=torch.uint8, device=box.device),
            )
    from xfuser.model_executor.models.magi2.rocm.attn_return import block_bytes

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    _run_compiled(
        k,
        box.data_ptr(),
        g.data_ptr(),
        perm.data_ptr(),
        out[0].data_ptr(),
        out[1].data_ptr(),
        T,
        g.stride(0),
        block_bytes(T, hp, D),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out
