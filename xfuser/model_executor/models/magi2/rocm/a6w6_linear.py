"""A6W6 (MXFP6 activations and weights) GEMMs on AITER's FlyDSL 4-wave host GEMM, for the MAGI-2 linears
that --gemm_quantization fp6 selects (rocm/options.py).

Needs an AITER with the A6W6 host GEMM (gemm_a6w6_4wave_host, ROCm/aiter#8499) and the MXFP6 A store the fused
gate/quant kernel writes with (mxfp6_a_store, ROCm/aiter#9679), both in AITER main since 2026-12-22; available()
says whether the installed AITER has both, and the runner refuses --gemm_quantization fp6 without them.

Quality: MXFP6 linear_proj input and weights were checked at 100 steps with mxfp6_fake.py
(visually the same video; below the bf16 run-to-run spread).
"""

import torch

_compiled = {}


def enabled() -> bool:
    """linear_proj in A6W6 (--gemm_quantization fp6, linear_proj not kept high precision)."""
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().quant("linear_proj")


def available() -> bool:
    """Whether the installed AITER has the A6W6 host GEMM and the MXFP6 A store."""
    import importlib.util

    try:
        return all(
            importlib.util.find_spec(f"aiter.ops.flydsl.kernels.{m}") is not None
            for m in ("gemm_a6w6_4wave_host", "mxfp6_a_store")
        )
    except ImportError:
        return False


def _kernels():
    from aiter.ops.flydsl.kernels import gemm_a6w6_4wave_host as host
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    return host, _run_compiled


def _kernel(K: int):
    k = _compiled.get(K)
    if k is None:
        from aiter.jit.utils.chip_info import get_cu_num

        host, _ = _kernels()
        k = _compiled[K] = host.compile_a6w6_host_4w(K=K, num_cu=get_cu_num())
    return k


class A6W6Linear:
    """y = x @ w.T (bf16 out) with x and w in MXFP6. w [N, K] bf16, N % 256 == 0, K % 128 == 0."""

    def __init__(self, w: torch.Tensor):
        import aiter

        host, run = _kernels()
        self._run = run
        self.N, self.K = w.shape
        assert self.N % 256 == 0 and self.K % 128 == 0, w.shape
        self.b, self.b_scale = aiter.quant_mxfp6_gemm(w[host.host_weight_order(self.N).to(w.device)].contiguous())
        self.kernel = _kernel(self.K)
        # Columns / Tables / Partials: the host's bias, Q/K-prep and maxima operands, unused by a plain GEMM
        self.unused = torch.zeros(1, device=w.device)

    def gemm(self, a, a_scale, m, out=None):
        import flydsl.expr as fx

        if out is None:
            out = torch.empty(m, self.N, dtype=torch.bfloat16, device=a.device)
        self._run(
            self.kernel,
            a.view(-1),
            self.b.view(-1),
            out.view(-1),
            a_scale.view(-1),
            self.b_scale.view(-1),
            self.unused,
            self.unused,
            self.unused,
            m,
            self.N,
            fx.Stream(torch.cuda.current_stream()),
        )
        return out

    def __call__(self, x: torch.Tensor, out=None) -> torch.Tensor:
        import aiter

        a, a_scale = aiter.quant_mxfp6_gemm(x)
        return self.gemm(a, a_scale, x.shape[0], out)


def quantized(target: str) -> bool:
    """Whether a MAGI-2 quantization target (rocm/options.py QUANT_TARGETS) runs in A6W6."""
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().quant(target)


def quant(x: torch.Tensor):
    """(A codes, A scales) of x [M, K] for A6W6Linear.gemm: quantize once, share across GEMMs."""
    import aiter

    return aiter.quant_mxfp6_gemm(x.contiguous())


def cached(owner, attr: str, w: torch.Tensor) -> "A6W6Linear":
    """The A6W6Linear of weight w [N, K], built once and kept on owner."""
    a6 = owner.__dict__.get(attr)
    if a6 is None:
        a6 = A6W6Linear(w.contiguous())
        owner.__dict__[attr] = a6
    return a6
