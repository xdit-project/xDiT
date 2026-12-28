"""A FLUX.3 block's LayerNorm, modulation and per-token FP8 quantization of its input in one Triton kernel.

A FLUX.3 block computes ``(1 + scale) * LayerNorm(x) + shift`` (a LayerNorm without affine; one modulation row for
every token) and hands the result to its Q, K, V and gate-up projections. On per-token FP8 linears
(``fp8_per_token_linear``) each GEMM quantizes that bf16 tensor itself with an AITER kernel, after the kernel
Inductor compiles for the LayerNorm and modulation: Q, K, V and gate-up, or under --ulysses_sdma_overlap_qkv one Q/K/V
GEMM per head group and gate-up. ``ln_modulate_fp8`` computes all of it in one kernel and writes only what those
GEMMs read: the FP8 codes [rows, K] and one float32 scale per row. The joint block's
text rows and content rows, each with its own modulation, go through one launch, text rows first.

The codes and scales are to be the stock path's bit for bit: Inductor's LayerNorm-modulate kernel as the runner
compiles it (one heuristic configuration per reduction), then AITER's quantization of its bf16 output.
So the kernel keeps the tile Inductor takes for FLUX.3's rows, one row per program over chunks of 2,048 lanes with
8 warps, and its arithmetic:

- the mean and variance by Inductor's Welford reduction: per lane over the row's chunks in order, then the
  cross-lane tree (``triton_helpers.welford_combine``'s expressions), each division by an integer count computed
  without the IEEE division sequence: a multiply by 1/2, or ``v_rcp_f32`` and two correcting FMAs;
- the modulation in float32 in Inductor's order, ``(scale + 1) * ((x - mean) * rsqrt(m2 / K + eps)) + shift``,
  rounded to bf16;
- multiply-adds contracted into FMAs where Inductor lets Triton do so (``contracts``);
- AITER's per-token quantization of those bf16 values (``fp8_per_token_linear._quantize_rows``): the row's max |y|,
  the scale ``amax * fp32(1 / 448)``, ``y`` times the scale's ``v_rcp_f32`` reciprocal, clamped to +-448 (NaN, as
  ``0 * inf`` of a zero row, to -448), rounded to nearest even.

``probe_reason`` checks the equality on the device, against the stock path compiled there with the model's compile
options, before a model takes the kernel.
"""

import os
import struct
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
    from torch._inductor.runtime import triton_helpers
except ImportError:  # pragma: no cover - only where Triton is absent; probe_reason then refuses the kernel
    triton = None

GATE = "XFUSER_FLUX3_LN_MOD_FP8"

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
# AITER's inverted_DTYPE_MAX, 1 / FP8_MAX as a float32, which a Python float holds exactly.
INV_FP8_MAX = struct.unpack("f", struct.pack("f", 1.0 / FP8_MAX))[0]

# Inductor's tile for these rows: one row per program, 2,048 lanes, 8 warps. A row is one or two chunks.
R0_BLOCK = 2048
NUM_WARPS = 8
MAX_K = 2 * R0_BLOCK

# The probe's content rows and, in the two-segment case, text rows. Many: a last-bit difference in fp32, from another
# summation order or contraction, changes a handful of codes in thousands of rows.
_PROBE_ROWS = 16384
_PROBE_TEXT_ROWS = 80
# The runner's reduction settings without --inductor_autotune_reductions (base_model's _compile_model).
_REDUCTION_SETTINGS = {"test_configs.force_filter_reduction_configs": True, "dynamic_scale_rblock": False}


def requested() -> bool:
    """Whether XFUSER_FLUX3_LN_MOD_FP8 asks for the kernel (any value but 0; unset is 0)."""
    return os.environ.get(GATE, "0") != "0"


if triton is not None:

    @triton.jit
    def _rcp(x):
        # v_rcp_f32 (1 ulp), the reciprocal AITER's quantization takes of the row scale.
        return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
        # triton_helpers.welford_combine with weight_2 / new_weight as v_rcp_f32 and two correcting FMAs: the
        # weights are integers up to the lane count.
        delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
        new_weight = weight_1 + weight_2
        r = _rcp(new_weight)
        q0 = weight_2 * r
        q = tl.fma(tl.fma(-q0, new_weight, weight_2), r, q0)
        w2_over_w = tl.where(new_weight == 0.0, 0.0, q)
        return mean_1 + delta * w2_over_w, m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w, new_weight

    @triton.jit
    def _load_row(
        xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, C: tl.constexpr, r0_base, K: tl.constexpr, R0: tl.constexpr
    ):
        # Chunk C of the row from its segment: lane j holds element C * R0 + j.
        r0_index = C * R0 + r0_base
        r0_mask = r0_index < K
        m = r0_mask & xmask
        va = tl.load(xa_ptr + (xa_off + r0_index), m & in_a, other=0.0, eviction_policy="evict_first")
        vb = tl.load(xb_ptr + (xb_off + r0_index), m & in_b, other=0.0, eviction_policy="evict_first")
        return tl.where(in_a, va, vb).to(tl.float32), m, r0_index, r0_mask

    @triton.jit
    def _feature(pa, pb, r0_index, r0_mask, in_a, in_b):
        # A modulation row's chunk, the row's segment's.
        paa, maa = tl.broadcast(pa + r0_index, r0_mask & in_a)
        pbb, mbb = tl.broadcast(pb + r0_index, r0_mask & in_b)
        va = tl.load(paa, maa, other=0.0, eviction_policy="evict_last")
        vb = tl.load(pbb, mbb, other=0.0, eviction_policy="evict_last")
        return tl.where(in_a, va, vb).to(tl.float32)

    @triton.jit
    def _modulate(v, mean, m2, sc, sh, K: tl.constexpr, EPS: tl.constexpr):
        # Inductor's order, in float32: (scale + 1) * ((x - mean) * rsqrt(m2 / K + eps)) + shift.
        one = tl.full([1, 1], 1.0, tl.float32)
        rstd = tl.rsqrt(m2 / tl.full([1, 1], K, tl.float32) + tl.full([1, 1], EPS, tl.float32))
        return (sc + one) * ((v - mean) * rstd) + sh

    @triton.jit
    def _bf16_value(y):
        # The bf16 value the stock path stores, widened exactly: AITER's quantization reads the bf16 tensor.
        b = y.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
        return (b * tl.full([1, 1], 65536, tl.int32)).to(tl.float32, bitcast=True)

    @triton.jit
    def _quantize(yf, rcp, FP8_MAX_: tl.constexpr):
        q = yf * rcp
        lo = tl.full([1, 1], -FP8_MAX_, tl.float32)
        hi = tl.full([1, 1], FP8_MAX_, tl.float32)
        qc = tl.minimum(tl.maximum(q, lo, tl.PropagateNan.ALL), hi, tl.PropagateNan.ALL)
        return tl.where(q != q, lo, qc).to(tl.float8e4nv)

    @triton.jit(do_not_specialize=["M", "T"])
    def _ln_modulate_fp8_kernel(
        xa_ptr,
        xb_ptr,
        sha_ptr,
        sca_ptr,
        shb_ptr,
        scb_ptr,
        q_ptr,
        s_ptr,
        M,
        T,
        stride_xa,
        stride_xb,
        stride_q,
        K: tl.constexpr,
        EPS: tl.constexpr,
        INV_FP8_MAX_: tl.constexpr,
        FP8_MAX_: tl.constexpr,
        R0: tl.constexpr,
        NCHUNK: tl.constexpr,
    ):
        # Rows 0..T-1 are segment a (text rows), rows T..M-1 segment b (content rows), each with its shift and scale.
        xindex = tl.program_id(0) + tl.arange(0, 1)[:, None]
        xmask = xindex < M
        r0_base = tl.arange(0, R0)[None, :]
        row = xindex.to(tl.int64)
        in_a = xindex < T
        in_b = xindex >= T
        xa_off = row * stride_xa
        xb_off = (row - T) * stride_xb
        q_off = row * stride_q

        # 1. The mean and m2: a Welford step per lane and chunk, then the cross-lane tree. A lane's count after
        #    chunk 1 is 2, so its division is a multiply by 1/2.
        v0, m0, r0, rm0 = _load_row(xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, 0, r0_base, K, R0)
        mean = tl.where(m0, v0, 0.0)
        m2 = tl.zeros([1, R0], tl.float32)
        weight = tl.where(m0, 1.0, 0.0)
        if NCHUNK > 1:
            v1, m1, r1, rm1 = _load_row(xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, 1, r0_base, K, R0)
            delta = v1 - mean
            mean_n = mean + delta * 0.5
            m2_n = m2 + delta * (v1 - mean_n)
            mean = tl.where(m1, mean_n, mean)
            m2 = tl.where(m1, m2_n, m2)
            weight = tl.where(m1, weight + 1, weight)
        mean_red, m2_red, _ = tl.reduce((mean, m2, weight), 1, _combine)
        mean_r = mean_red[:, None]
        m2_r = m2_red[:, None]

        # 2. Modulate, round to bf16, and the row's max |y| over the bf16 values.
        amax = tl.full([1, R0], float("-inf"), tl.float32)
        sc0 = _feature(sca_ptr, scb_ptr, r0, rm0, in_a, in_b)
        sh0 = _feature(sha_ptr, shb_ptr, r0, rm0, in_a, in_b)
        yf0 = _bf16_value(_modulate(v0, mean_r, m2_r, sc0, sh0, K, EPS))
        amax = tl.where(m0, tl.maximum(amax, tl.abs(yf0), tl.PropagateNan.ALL), amax)
        if NCHUNK > 1:
            sc1 = _feature(sca_ptr, scb_ptr, r1, rm1, in_a, in_b)
            sh1 = _feature(sha_ptr, shb_ptr, r1, rm1, in_a, in_b)
            yf1 = _bf16_value(_modulate(v1, mean_r, m2_r, sc1, sh1, K, EPS))
            amax = tl.where(m1, tl.maximum(amax, tl.abs(yf1), tl.PropagateNan.ALL), amax)

        # 3. AITER's per-token scale and quantization.
        scale = triton_helpers.max2(amax, 1)[:, None] * tl.full([1, 1], INV_FP8_MAX_, tl.float32)
        rcp = _rcp(scale)
        tl.store(s_ptr + xindex, scale, xmask)
        tl.store(q_ptr + (q_off + r0), _quantize(yf0, rcp, FP8_MAX_), m0)
        if NCHUNK > 1:
            tl.store(q_ptr + (q_off + r1), _quantize(yf1, rcp, FP8_MAX_), m1)


def _rows(x: torch.Tensor, k: int, name: str) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{name}: bf16 expected, got {x.dtype}")
    rows = x.reshape(-1, k)
    if rows.shape[0] and rows.stride(1) != 1:
        raise ValueError(f"{name}: the last dimension must be contiguous")
    return rows


def _feature_row(t: torch.Tensor, k: int, name: str) -> torch.Tensor:
    if t.dtype != torch.bfloat16 or t.shape != (k,) or t.stride(0) != 1:
        raise ValueError(f"{name}: a contiguous bf16 [{k}] row expected, got {t.dtype} {tuple(t.shape)}")
    return t


def empty_codes(rows: int, k: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """New FP8 codes [rows, k] and float32 row scales [rows, 1] for the kernel to write."""
    return (
        torch.empty((rows, k), dtype=FP8_DTYPE, device=device),
        torch.empty((rows, 1), dtype=torch.float32, device=device),
    )


def ln_modulate_fp8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    text: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    *,
    eps: float,
    fp_fusion: bool = True,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(1 + scale) * LayerNorm(x) + shift`` (no affine), rounded to bf16, then AITER's per-token FP8 quantization.

    ``x`` [..., K] bf16 with a contiguous last dimension, K at most `MAX_K`; ``shift`` and ``scale`` contiguous bf16 [K] rows, one for
    every row of ``x``. ``text``: None, or (rows, shift, scale) of a second segment, whose rows go first.
    ``fp_fusion``: `contracts` of the stock path's compile options. ``out``: the codes and scales to write, as
    `empty_codes` gives them for all rows; new ones when None. Returns (codes [rows, K] float8_e4m3fn, scales
    [rows, 1] float32)."""
    k = x.shape[-1]
    xb, shb, scb = _rows(x, k, "x"), _feature_row(shift, k, "shift"), _feature_row(scale, k, "scale")
    if text is None:
        xa, sha, sca = xb, shb, scb
        t_rows = 0
    else:
        xa = _rows(text[0], k, "text rows")
        sha, sca = _feature_row(text[1], k, "text shift"), _feature_row(text[2], k, "text scale")
        t_rows = xa.shape[0]
    m_rows = t_rows + xb.shape[0]
    codes, scales = empty_codes(m_rows, k, x.device) if out is None else out
    if m_rows:
        _ln_modulate_fp8_kernel[(m_rows,)](
            xa,
            xb,
            sha,
            sca,
            shb,
            scb,
            codes,
            scales,
            m_rows,
            t_rows,
            xa.stride(0),
            xb.stride(0),
            codes.stride(0),
            K=k,
            EPS=eps,
            INV_FP8_MAX_=INV_FP8_MAX,
            FP8_MAX_=FP8_MAX,
            R0=R0_BLOCK,
            NCHUNK=triton.cdiv(k, R0_BLOCK),
            num_warps=NUM_WARPS,
            num_stages=1,
            enable_fp_fusion=fp_fusion,
        )
    return codes, scales


@torch.library.custom_op("xfuser::fp8_per_token_ln_modulate", mutates_args=("codes", "scales"))
def _fp8_per_token_ln_modulate(
    codes: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    x_text: Optional[torch.Tensor],
    shift_text: Optional[torch.Tensor],
    scale_text: Optional[torch.Tensor],
    eps: float,
    fp_fusion: bool,
) -> None:
    """`ln_modulate_fp8` into the caller's ``codes`` and ``scales`` (`empty_codes`), as an op that torch.compile keeps
    whole; the text segment's three tensors or None."""
    text = None if x_text is None else (x_text, shift_text, scale_text)
    ln_modulate_fp8(x, shift, scale, text, eps=eps, fp_fusion=fp_fusion, out=(codes, scales))


@_fp8_per_token_ln_modulate.register_fake
def _(codes, scales, x, shift, scale, x_text, shift_text, scale_text, eps, fp_fusion):
    return None


def _stock(x, mod, eps):
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    return (1 + scale) * torch.nn.functional.layer_norm(x, (x.shape[-1],), None, None, eps) + shift


def _stock_joint(x, mod, x_text, mod_text, eps):
    return torch.cat([_stock(x_text, mod_text, eps), _stock(x, mod, eps)], dim=1)


def compiled_as_the_runner(fn, options: Optional[dict] = None):
    """``fn`` under torch.compile with the runner's reduction settings and ``options``, those the runner compiles the
    transformer with (None: Inductor's defaults), without their CUDA graphs."""
    from torch._inductor import config

    compiled = torch.compile(fn, fullgraph=True, dynamic=False, options={**(options or {}), "triton.cudagraphs": False})

    def call(*args):
        with config.patch(_REDUCTION_SETTINGS):
            return compiled(*args)

    return call


def contracts(options: Optional[dict] = None) -> bool:
    """Whether Inductor lets Triton contract multiply-adds into FMAs in what it compiles with ``options``. torch 2.16.0
    does not in the deterministic mode of --ulysses_sdma_overlap_qkv (usp_sdma.compile_kwargs)."""
    from torch._inductor import config
    from torch._inductor.codegen.triton import TritonKernel

    with config.patch(options or {}):
        return TritonKernel.triton_meta_common()["enable_fp_fusion"]


def probe_reason(k: int, eps: float, device: torch.device, options: Optional[dict] = None) -> Optional[str]:
    """None where the kernel gives the stock path's codes and scales bit for bit on probe rows of width ``k``, one and
    two segments, on ``device``: Inductor's LayerNorm-modulate as the runner compiles it (`compiled_as_the_runner`),
    then AITER's quantization. Else why not."""
    if k > MAX_K:
        return f"width {k} is above {MAX_K}, two chunks of {R0_BLOCK}"
    if torch.version.hip is None:
        return "its reciprocal is the ROCm instruction v_rcp_f32"
    if triton is None:
        return "Triton is not installed"
    if torch.device(device).type != "cuda":
        return "the weights are not on a GPU"
    from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows

    generator = torch.Generator(device).manual_seed(0)

    def rows(n):
        r = torch.randn(1, n, k, device=device, generator=generator)
        r[..., : max(1, k // 100)] *= 20.0  # 1 % of the channels 20 times larger
        return r.to(torch.bfloat16)

    def mod(n):
        return (torch.randn(1, 1, 3 * k, device=device, generator=generator) * 0.5).to(torch.bfloat16).expand(-1, n, -1)

    try:
        x, x_text = rows(_PROBE_ROWS), rows(_PROBE_TEXT_ROWS)
        m, m_text = mod(_PROBE_ROWS), mod(_PROBE_TEXT_ROWS)
        shift, scale, _ = torch.chunk(m[0, 0], 3)
        shift_text, scale_text, _ = torch.chunk(m_text[0, 0], 3)
        cases = {
            "one segment": (_stock, (x, m, eps), None),
            "two segments": (_stock_joint, (x, m, x_text, m_text, eps), (x_text, shift_text, scale_text)),
        }
        for name, (fn, args, text) in cases.items():
            stock = compiled_as_the_runner(fn, options)(*args)
            stock_codes, stock_scales = _quantize_rows()(stock.reshape(-1, k), quant_dtype=FP8_DTYPE)
            codes, scales = ln_modulate_fp8(x, shift, scale, text, eps=eps, fp_fusion=contracts(options))
            differing = int((codes.view(torch.uint8) != stock_codes.view(torch.uint8)).sum()) + int(
                (scales.reshape(-1).view(torch.int32) != stock_scales.reshape(-1).view(torch.int32)).sum()
            )
            if differing:
                return f"it differs from the stock path in {differing} codes and scales of the {name} probe rows"
    except Exception as error:  # noqa: BLE001 - a kernel or compiler that fails here keeps the stock path
        return f"its probe failed ({type(error).__name__}: {str(error)[:200]})"
    return None
