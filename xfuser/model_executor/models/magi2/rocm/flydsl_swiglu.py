"""FlyDSL swiglu7 (GPT-OSS SwiGLU with clamp 7, alpha 1.702, +1 on the linear half) on interleaved
(gate, up) columns: x bf16 [M, 2I] -> bf16 [M, I], in FP32 registers. One pass instead of the ~14 FP32
elementwise kernels (and the FP32 copy of the GEMM output) the reference's torch code launches.

Each thread takes 8 inputs (4 pairs) -> 4 outputs; the tensor is treated as flat (2I % 8 == 0).
"""

import torch


_compiled = {}
THREADS = 256


def _build(alpha: float, limit: float):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

    LOG2E = 1.4426950408889634

    @flyc.kernel(name="magi2_swiglu7_bf16", known_block_size=[THREADS, 1, 1])
    def kernel(x: fx.Int64, y: fx.Int64, units: fx.Int32):
        u = fx.Int32(fx.block_idx.x) * THREADS + fx.Int32(fx.thread_idx.x)
        xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(units) * 16)
        yb = ptr_buf_tensor(y, fx.BFloat16, unit_elems=4, num_records_bytes=fx.Int64(units) * 8)
        v = buf_copy_load(xb, u, fx.BFloat16, 8).to(fx.Float32)
        outs = []
        for j in range_constexpr(4):
            g = v[2 * j].minimumf(fx.Float32(limit))
            lin = v[2 * j + 1].minimumf(fx.Float32(limit)).maximumf(fx.Float32(-limit))
            sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(g * fx.Float32(-alpha * LOG2E)))
            outs.append(g * sig * (lin + fx.Float32(1.0)))
        buf_copy_store(yb, u, fx.Vector.from_elements(outs, fx.Float32).to(fx.BFloat16), fx.BFloat16, 4)

    @flyc.jit
    def launch(x: fx.Int64, y: fx.Int64, units: fx.Int32, stream: fx.Stream):
        kernel(x, y, units).launch(grid=((units + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def swiglu7(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] % 8 == 0
    k = _compiled.get((alpha, limit))
    if k is None:
        k = _compiled[(alpha, limit)] = _build(alpha, limit)
    y = torch.empty(*x.shape[:-1], x.shape[-1] // 2, dtype=torch.bfloat16, device=x.device)
    units = x.numel() // 8
    if units:
        _run_compiled(k, x.data_ptr(), y.data_ptr(), units, fx.Stream(torch.cuda.current_stream()))
    return y
