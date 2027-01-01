"""FlyDSL residual add + RMSNorm for the refiner's shared-weight layers:

    r = res + delta          (FP32 residual; delta BF16 or FP32, or none)
    y = bf16(r * rsqrt(mean(r^2) + eps) * (w + 1))

r is stored back to `res_out` (FP32, may alias res) and y is the next GEMM's BF16 input, in one pass
per row instead of the reference's FP32 add, square, mean, rsqrt, two multiplies and two casts.
Same math as MultiModalityRMSNorm (num_modality 1) applied to res + delta. One wave per row; lane l
holds columns 256 c + 4 l .. + 3 of chunk c.
"""

import torch


WAVES = 4
_compiled = {}


def _build(D: int, eps: float, delta_kind: str):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr

    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

    assert D % 256 == 0
    C = D // 256

    @flyc.kernel(name=f"magi2_add_rmsnorm_d{D}_{delta_kind}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(res: fx.Int64, delta: fx.Int64, w: fx.Int64, res_out: fx.Int64, y: fx.Int64, rows: fx.Int32):
        lane = fx.thread_idx.x % 64
        row = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)
        ok = row < rows
        row = ok.select(row, fx.Int32(0))
        nb = fx.Int64(rows) * D
        rb = ptr_buf_tensor(res, fx.Float32, unit_elems=4, num_records_bytes=nb * 4)
        ob = ptr_buf_tensor(res_out, fx.Float32, unit_elems=4, num_records_bytes=nb * 4)
        yb = ptr_buf_tensor(y, fx.BFloat16, unit_elems=4, num_records_bytes=nb * 2)
        wb = ptr_buf_tensor(w, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(D * 4))
        db = rb
        if const_expr(delta_kind == "bf16"):
            db = ptr_buf_tensor(delta, fx.BFloat16, unit_elems=4, num_records_bytes=nb * 2)
        if const_expr(delta_kind == "fp32"):
            db = ptr_buf_tensor(delta, fx.Float32, unit_elems=4, num_records_bytes=nb * 4)
        base = row * (D // 4)
        vals = []
        sq = fx.Float32(0.0)
        for c in range_constexpr(C):
            u = base + c * 64 + lane
            r = buf_copy_load(rb, u, fx.Float32, 4)
            if const_expr(delta_kind == "bf16"):
                d = buf_copy_load(db, u, fx.BFloat16, 4).to(fx.Float32)
                r = fx.Vector.from_elements([r[i] + d[i] for i in range(4)], fx.Float32)
            if const_expr(delta_kind == "fp32"):
                d = buf_copy_load(db, u, fx.Float32, 4)
                r = fx.Vector.from_elements([r[i] + d[i] for i in range(4)], fx.Float32)
            vals.append(r)
            for i in range_constexpr(4):
                sq = sq + r[i] * r[i]
        for off in (32, 16, 8, 4, 2, 1):
            sq = sq + sq.shuffle_xor(off, 64)
        rstd = fx.math.rsqrt(sq * fx.Float32(1.0 / D) + fx.Float32(eps))
        for c in range_constexpr(C):
            u = base + c * 64 + lane
            uo = ok.select(u, fx.Int32(0x7FFFFFFF // 16))
            r = vals[c]
            if const_expr(delta_kind != "none"):
                buf_copy_store(ob, uo, r, fx.Float32, 4)
            wv = buf_copy_load(wb, c * 64 + lane, fx.Float32, 4)
            yv = fx.Vector.from_elements([r[i] * rstd * (wv[i] + fx.Float32(1.0)) for i in range(4)], fx.Float32)
            buf_copy_store(yb, uo, yv.to(fx.BFloat16), fx.BFloat16, 4)

    @flyc.jit
    def launch(
        res: fx.Int64, delta: fx.Int64, w: fx.Int64, res_out: fx.Int64, y: fx.Int64, rows: fx.Int32, stream: fx.Stream
    ):
        kernel(res, delta, w, res_out, y, rows).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


def add_rmsnorm(res: torch.Tensor, delta, weight: torch.Tensor, eps: float, out_res: torch.Tensor = None):
    """res FP32 [M, D]; delta BF16/FP32 [M, D] or None; weight FP32 [D] (applied as weight + 1).
    Returns (res + delta in FP32 [in out_res, default in place in res], BF16 normed)."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    M, D = res.shape
    assert res.dtype == torch.float32 and res.is_contiguous()
    kind = "none" if delta is None else ("bf16" if delta.dtype == torch.bfloat16 else "fp32")
    if delta is not None:
        assert delta.shape == res.shape and delta.is_contiguous()
    key = (D, float(eps), kind)
    k = _compiled.get(key)
    if k is None:
        k = _compiled[key] = _build(D, float(eps), kind)
    out_res = res if out_res is None else out_res
    y = torch.empty(M, D, dtype=torch.bfloat16, device=res.device)
    if M:
        _run_compiled(
            k,
            res.data_ptr(),
            0 if delta is None else delta.data_ptr(),
            weight.data_ptr(),
            out_res.data_ptr(),
            y.data_ptr(),
            M,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out_res, y
