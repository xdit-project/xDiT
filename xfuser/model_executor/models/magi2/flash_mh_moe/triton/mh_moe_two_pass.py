# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the SGLang project.
# From https://github.com/sgl-project/sglang/pull/62561 at acbb0b902f06629451b6dfed52391bc81d26aa02,
# python/sglang/kernels/ops/diffusion/gemm/magi2_moe_triton.py (Apache License 2.0).
# Modified for xDiT: the BF16 path for ROCm only, with FP32 gate and up values into the SwiGLU, contiguous routes, and
# scratch memory from the caching allocator.
"""Multi-head MoE for ROCm in two grouped GEMMs: rows in expert order -> gate and up GEMM with SwiGLU7 -> down GEMM ->
weighted sum of each token's experts in FP32.

Against the one-pass kernel of mh_moe_fwd.py it writes the intermediate to memory, but its tiles fit the GEMMs of wide
heads (512 features, 2048 per expert), and it has no atomics: equal inputs give equal outputs.
"""

import torch
import triton
import triton.language as tl

__all__ = ["mh_moe_two_pass"]

_ALPHA, _LIMIT = 1.702, 7.0
# Scratch per call; longer inputs run in chunks of tokens.
_MAX_SCRATCH_BYTES = 8 << 30


@triton.jit
def _xcd_remap(pid, num_pids, NUM_XCD: tl.constexpr = 8):
    if num_pids >= NUM_XCD:
        q = num_pids // NUM_XCD
        r = num_pids % NUM_XCD
        xcd = pid % NUM_XCD
        local_id = pid // NUM_XCD
        if local_id < q:
            return xcd * q + tl.minimum(xcd, r) + local_id
        else:
            return xcd * q + xcd + local_id
    return pid


@triton.jit
def _swiglu7_f32_fast(g, u, neg_alpha_log2e, g_floor, limit):
    # Clamp g >= g_floor (-95 / alpha, e.g. -55.8 for alpha=1.702) so g stays
    # finite even for -inf inputs while exp2(neg_alpha_log2e * g_floor) = +inf
    # -> v_rcp_f32(+inf) = 0.0 -> finite g * 0.0 = -0.0 with zero NaNs and zero
    # branch/where overhead. On CDNA4, v_rcp_f32 matches IEEE 1/den in BF16.
    g = tl.maximum(tl.minimum(g, limit), g_floor)
    u = tl.maximum(tl.minimum(u, limit), -limit)
    den = 1.0 + tl.math.exp2(neg_alpha_log2e * g)
    inv = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return g * inv * (u + 1.0)


@triton.jit(do_not_specialize=["n_slots"])
def _slot_order_kernel(
    ids_ptr,
    rank_ptr,
    off_ptr,
    order_ptr,
    n_slots,
    R: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    m = s < n_slots
    e = tl.load(ids_ptr + s, mask=m, other=0)
    rk = tl.load(rank_ptr + s, mask=m, other=0)
    dest = tl.load(off_ptr + e, mask=m, other=0) + rk
    tl.store(order_ptr + dest.to(tl.int64), s.to(tl.int32), mask=m)


@triton.jit
def _exact_scan_mtiles_kernel(
    cnt_ptr,
    off_ptr,
    up_toff_ptr,
    dn_toff_ptr,
    E,
    UP_BM: tl.constexpr,
    DN_BM: tl.constexpr,
    SAME_BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.arange(0, BLOCK)
    m = e < E
    c = tl.load(cnt_ptr + e, mask=m, other=0)
    incl_c = tl.cumsum(c, 0)
    tl.store(off_ptr + e, incl_c - c, mask=m)
    up_nt = (c + UP_BM - 1) // UP_BM
    up_incl = tl.cumsum(up_nt, 0)
    tl.store(up_toff_ptr + e, up_incl - up_nt, mask=m)
    tl.store(up_toff_ptr + E, tl.sum(up_nt, 0))
    if not SAME_BM:
        dn_nt = (c + DN_BM - 1) // DN_BM
        dn_incl = tl.cumsum(dn_nt, 0)
        tl.store(dn_toff_ptr + e, dn_incl - dn_nt, mask=m)
        tl.store(dn_toff_ptr + E, tl.sum(dn_nt, 0))


@triton.jit
def _fill_mtiles_kernel(
    cnt_ptr,
    up_toff_ptr,
    up_te_ptr,
    up_tm0_ptr,
    dn_toff_ptr,
    dn_te_ptr,
    dn_tm0_ptr,
    UP_BM: tl.constexpr,
    DN_BM: tl.constexpr,
    SAME_BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    cnt = tl.load(cnt_ptr + e)
    if cnt == 0:
        return
    t0 = tl.load(up_toff_ptr + e)
    nt = (cnt + UP_BM - 1) // UP_BM
    for base in range(0, nt, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        m = idx < nt
        tl.store(up_te_ptr + t0 + idx, e, mask=m)
        tl.store(up_tm0_ptr + t0 + idx, idx * UP_BM, mask=m)
    if not SAME_BM:
        dt0 = tl.load(dn_toff_ptr + e)
        dnt = (cnt + DN_BM - 1) // DN_BM
        for base in range(0, dnt, BLOCK):
            idx = base + tl.arange(0, BLOCK)
            m = idx < dnt
            tl.store(dn_te_ptr + dt0 + idx, e, mask=m)
            tl.store(dn_tm0_ptr + dt0 + idx, idx * DN_BM, mask=m)


@triton.jit
def _combine_direct_kernel(
    y_ptr,
    w_ptr,
    out_ptr,
    w_stride_t,
    out_stride_t,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_slot = row * TOP_K
    w_base = row * w_stride_t
    for k in tl.static_range(TOP_K):
        w = tl.load(w_ptr + w_base + k)
        y = tl.load(y_ptr + (base_slot + k) * D + d, mask=dm, other=0.0).to(tl.float32)
        acc += w * y
    tl.store(out_ptr + row * out_stride_t + d, acc.to(out_ptr.dtype.element_ty), mask=dm)


@triton.jit(do_not_specialize=["n_tokens", "tok_per_blk"])
def _expert_ranks_pass1_kernel(
    ids_ptr,
    ranks_ptr,
    bhist_ptr,
    n_tokens,
    tok_per_blk,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    BT: tl.constexpr,
):
    """Zero-atomic block-local monotonic expert ranking (Pass 1 of 3).

    Eliminates hot-expert global atomic contention on CDNA4 and preserves monotonic token
    order inside each expert for L2 locality in subsequent UP/DN GEMMs.
    Handles arbitrary expert IDs including duplicates within a row.
    """
    pid = tl.program_id(0)
    t_start = pid * tok_per_blk
    t_end = tl.minimum(t_start + tok_per_blk, n_tokens)
    e_idx = tl.arange(0, E_PAD)
    running = tl.zeros([E_PAD], dtype=tl.int32)
    kk = tl.arange(0, BLOCK_K)
    k_mask = kk[None, :] < TOP_K
    for t0 in range(t_start, t_end, BT):
        ts = t0 + tl.arange(0, BT)
        tm = ts < t_end
        ts64 = ts.to(tl.int64)
        ex = tl.load(ids_ptr + ts64[:, None] * TOP_K + kk[None, :], mask=tm[:, None] & k_mask, other=-1)
        picked_i32 = tl.zeros([BT, E_PAD], dtype=tl.int32)
        for k in tl.static_range(TOP_K):
            ek = tl.sum(tl.where(kk[None, :] == k, ex, 0), axis=1)
            picked_i32 += ((e_idx[None, :] == ek[:, None]) & tm[:, None]).to(tl.int32)
        row_base = tl.cumsum(picked_i32, axis=0) - picked_i32 + running[None, :]
        for k in tl.static_range(TOP_K):
            ek = tl.sum(tl.where(kk[None, :] == k, ex, 0), axis=1)
            rk_k = tl.sum(tl.where(e_idx[None, :] == ek[:, None], row_base, 0), axis=1)
            if k > 0:
                dup_k = tl.sum(((kk[None, :] < k) & (ex == ek[:, None])).to(tl.int32), axis=1)
                rk_k = rk_k + dup_k
            tl.store(ranks_ptr + ts64 * TOP_K + k, rk_k, mask=tm)
        running += tl.sum(picked_i32, axis=0)
    tl.store(bhist_ptr + pid.to(tl.int64) * E + e_idx, running, mask=e_idx < E)


@triton.jit(do_not_specialize=["num_blocks"])
def _expert_ranks_scan_kernel(
    bhist_ptr,
    bbase_ptr,
    counts_ptr,
    num_blocks,
    E: tl.constexpr,
    B_PAD: tl.constexpr,
):
    e = tl.program_id(0)
    b = tl.arange(0, B_PAD)
    m = b < num_blocks
    c = tl.load(bhist_ptr + b * E + e, mask=m, other=0)
    incl = tl.cumsum(c, axis=0)
    tl.store(bbase_ptr + b * E + e, incl - c, mask=m)
    tl.store(counts_ptr + e, tl.sum(c, axis=0))


@triton.jit(do_not_specialize=["n_slots", "chunk_per_blk"])
def _expert_ranks_add_kernel(
    ids_ptr,
    ranks_ptr,
    bbase_ptr,
    n_slots,
    chunk_per_blk,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n_slots
    ex = tl.load(ids_ptr + i, mask=m, other=0)
    blk = i // chunk_per_blk
    base = tl.load(bbase_ptr + blk * E + ex, mask=m, other=0)
    rk = tl.load(ranks_ptr + i, mask=m, other=0)
    tl.store(ranks_ptr + i, rk + base, mask=m)


@triton.jit
def _mtile_coords(
    pid_raw,
    total_tiles,
    num_pn: tl.constexpr,
    GROUP_M: tl.constexpr,
    tile_e_ptr,
    tile_m0_ptr,
    cnt_ptr,
    off_ptr,
):
    """Map an in-bounds XCD program to its expert and M-tile row range."""
    total_pids = total_tiles * num_pn
    pid = _xcd_remap(pid_raw, total_pids, 8)
    if GROUP_M > 1:
        num_pid_in_group = GROUP_M * num_pn
        group_id = pid // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size_m = tl.minimum(total_tiles - first_m, GROUP_M)
        in_group = pid % num_pid_in_group
        t_idx = first_m + (in_group % group_size_m)
        pn = in_group // group_size_m
    else:
        t_idx = pid // num_pn
        pn = pid % num_pn

    e = tl.load(tile_e_ptr + t_idx)
    m0 = tl.load(tile_m0_ptr + t_idx)
    cnt = tl.load(cnt_ptr + e)
    base64 = tl.load(off_ptr + e).to(tl.int64) + m0.to(tl.int64)
    e64 = e.to(tl.int64)
    rem = cnt - m0
    return pn, base64, e64, rem


@triton.jit(do_not_specialize=["n_k"])
def _bf16_up_dual_kernel(
    x_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    h_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    n_k,
    x_stride_t,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    n0 = pn * BNH
    rn = n0 + tl.arange(0, BNH)
    rk = tl.arange(0, BK)

    # Tail lanes clamp to slot 0 (valid row 0 of x_ptr) so the K-loop stays
    # unmasked; only valid rows (rm_loc < rem) are written back to h_ptr.
    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    if INT32_X:
        a_ptrs = x_ptr + ((s // TOP_K) * x_stride_t)[:, None] + rk[None, :]
    else:
        a_ptrs = x_ptr + (s // TOP_K).to(tl.int64)[:, None] * x_stride_t + rk[None, :]
    w_base = w_ptr + e64 * (2 * INTER) * D
    wg_ptrs = w_base + (2 * rn[None, :]) * D + rk[:, None]
    wu_ptrs = w_base + (2 * rn[None, :] + 1) * D + rk[:, None]

    ag = tl.zeros((BM, BNH), dtype=tl.float32)
    au = tl.zeros((BM, BNH), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        wg = tl.load(wg_ptrs + koff)
        wu = tl.load(wu_ptrs + koff)
        ag = tl.dot(a, wg, ag)
        au = tl.dot(a, wu, au)
    h = _swiglu7_f32_fast(ag, au, neg_alpha_log2e, g_floor, limit).to(tl.bfloat16)
    tl.store(
        (h_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        h,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _bf16_up_sacc_kernel(
    x_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    h_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    n_k,
    x_stride_t,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    """Single-accumulator 256x256 BF16 up GEMM + SwiGLU7 for gfx950 (CDNA4).

    Passing ``n_k`` as a non-specialized runtime scalar prevents LLVM from
    fully unrolling the 8-step K-loop (D=512, BK=64), which avoids VGPR spills and unlocks 256x256 W8 S2 with direct global-to-LDS DMA.
    """
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    BN: tl.constexpr = 2 * BNH
    rn2 = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    if INT32_X:
        a_ptrs = x_ptr + ((s // TOP_K) * x_stride_t)[:, None] + rk[None, :]
    else:
        a_ptrs = x_ptr + (s // TOP_K).to(tl.int64)[:, None] * x_stride_t + rk[None, :]
    w_ptrs = (w_ptr + e64 * (2 * INTER) * D) + rn2[None, :] * D + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        w = tl.load(w_ptrs + koff)
        acc = tl.dot(a, w, acc)

    g, u = tl.split(tl.reshape(acc, (BM, BNH, 2)))
    h = _swiglu7_f32_fast(g, u, neg_alpha_log2e, g_floor, limit).to(tl.bfloat16)
    rn = pn * BNH + tl.arange(0, BNH)
    tl.store(
        (h_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        h,
        mask=mask[:, None],
    )


@triton.jit
def _bf16_dn_kernel(
    h_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    y_ptr,
    D: tl.constexpr,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = D // BN
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    # Every active tile has rem >= 1, so clamping tail rows to 0 stays in-bounds
    # and removes per-element masking from the K-loop.
    rm_safe = tl.where(mask, rm_loc, 0)
    n0 = pn * BN
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = (h_ptr + base64 * INTER) + rm_safe[:, None] * INTER + rk[None, :]
    b_ptrs = (w_ptr + e64 * D * INTER) + rn[None, :] * INTER + rk[:, None]
    n_k: tl.constexpr = INTER // BK

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in range(n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        b = tl.load(b_ptrs + koff)
        acc = tl.dot(a, b, acc)

    s64 = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0).to(tl.int64)
    tl.store(
        y_ptr + s64[:, None] * D + rn[None, :],
        acc.to(tl.bfloat16),
        mask=mask[:, None],
    )


def _expert_ranks(ids: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The rank of every route [n, k] within its expert, in token order, and the routes per expert [E]."""
    (n, k), device = ids.shape, ids.device
    blocks = min(512, triton.cdiv(n, 32))
    per_block = triton.cdiv(n, blocks)
    ranks = torch.empty_like(ids)
    counts = torch.empty(num_experts, dtype=torch.int32, device=device)
    histogram, base = (torch.empty(blocks, num_experts, dtype=torch.int32, device=device) for _ in range(2))
    _expert_ranks_pass1_kernel[(blocks,)](
        ids,
        ranks,
        histogram,
        n,
        per_block,
        TOP_K=k,
        BLOCK_K=triton.next_power_of_2(k),
        E=num_experts,
        E_PAD=max(16, triton.next_power_of_2(num_experts)),
        BT=32,
        num_warps=4,
    )
    _expert_ranks_scan_kernel[(num_experts,)](
        histogram, base, counts, blocks, E=num_experts, B_PAD=max(16, triton.next_power_of_2(blocks)), num_warps=4
    )
    _expert_ranks_add_kernel[(triton.cdiv(n * k, 256),)](
        ids, ranks, base, n * k, per_block * k, E=num_experts, BLOCK=256, num_warps=4
    )
    return ranks, counts


def _head(x, ids, weights, gate_up, down, out) -> None:
    """One head: x [n, d] bf16, ids [n, k] int32, weights [n, k] fp32, gate_up [E, 2 * f, d] with gate and up rows
    interleaved, down [E, d, f] -> out [n, d]."""
    (n, d), k, (experts, rows, _), device = x.shape, ids.shape[1], gate_up.shape, x.device
    f, slots, average = rows // 2, n * k, n * k / experts
    ranks, counts = _expert_ranks(ids, experts)

    # The 256-row tiles fill gfx950's local memory and need more than gfx942 has.
    roomy = torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx950")
    wide_up = roomy and f % 128 == 0 and average > 128 and slots * (f // 128) >= 65536
    small = slots < 4096 or average <= 64
    up_bm, up_bn, up_group = (256, 128, 10) if wide_up else (64, 64, 4) if small else (128, 64, 16)
    wide_down = roomy and d % 256 == 0 and average > 128 and slots * (d // 256) >= 65536
    down_bm, down_bn, down_group = (
        (256, 256, 1) if wide_down else (64 if small else 128, 128 if d % 128 == 0 else 64, 4)
    )

    # Slots in expert order, and the (expert, first row) of every tile of at most BM rows, for both GEMMs.
    def ints(size):
        return torch.empty(size, dtype=torch.int32, device=device)

    same = up_bm == down_bm
    offsets, up_first, order = ints(experts), ints(experts + 1), ints(slots)
    down_first = up_first if same else ints(experts + 1)
    _exact_scan_mtiles_kernel[(1,)](
        counts,
        offsets,
        up_first,
        down_first,
        experts,
        UP_BM=up_bm,
        DN_BM=down_bm,
        SAME_BM=same,
        BLOCK=triton.next_power_of_2(experts),
        num_warps=8,
    )
    up_tiles, down_tiles = (min(slots, slots // bm + experts) for bm in (up_bm, down_bm))
    up_e, up_m = ints(up_tiles), ints(up_tiles)
    down_e, down_m = (up_e, up_m) if same else (ints(down_tiles), ints(down_tiles))
    _fill_mtiles_kernel[(experts,)](
        counts,
        up_first,
        up_e,
        up_m,
        down_first,
        down_e,
        down_m,
        UP_BM=up_bm,
        DN_BM=down_bm,
        SAME_BM=same,
        BLOCK=256,
        num_warps=4,
    )
    _slot_order_kernel[(triton.cdiv(slots, 256),)](ids, ranks, offsets, order, slots, R=256, num_warps=4)

    hidden = torch.empty(slots, f, dtype=torch.bfloat16, device=device)
    routed = torch.empty(slots, d, dtype=torch.bfloat16, device=device)
    up_kernel = _bf16_up_sacc_kernel if wide_up else _bf16_up_dual_kernel
    up_kernel[(up_tiles * (f // up_bn),)](
        x,
        gate_up,
        order,
        offsets,
        counts,
        up_e,
        up_m,
        up_first[experts:],
        hidden,
        -_ALPHA * 1.4426950408889634,  # sigmoid(alpha * g) = 1 / (1 + 2 ** (this * g))
        -95.0 / _ALPHA,  # a lower gate gives 0; the clamp keeps -inf from making a NaN
        _LIMIT,
        d // 64,
        x.stride(0),
        D=d,
        INTER=f,
        TOP_K=k,
        BM=up_bm,
        BNH=up_bn,
        BK=64,
        GROUP_M=up_group,
        INT32_X=(n - 1) * x.stride(0) + d < 1 << 31,
        num_warps=8 if wide_up else 4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        **({"waves_per_eu": 1} if wide_up else {}),
    )
    _bf16_dn_kernel[(down_tiles * (d // down_bn),)](
        hidden,
        down,
        order,
        offsets,
        counts,
        down_e,
        down_m,
        down_first[experts:],
        routed,
        D=d,
        INTER=f,
        BM=down_bm,
        BN=down_bn,
        BK=64,
        GROUP_M=down_group,
        num_warps=8 if wide_down else 4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        **({"waves_per_eu": 2} if wide_down else {}),
    )
    _combine_direct_kernel[(n,)](
        routed,
        weights,
        out,
        weights.stride(0),
        out.stride(0),
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        TOP_K=k,
        num_warps=4,
    )


def mh_moe_two_pass(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """Sum of every token's routed experts, per head.

    x [n, H, d] bf16; ids and weights [H, n, k], expert ids within the head; gate_up [H * E, 2 * f, d] bf16 with gate and
    up rows interleaved; down [H * E, d, f] bf16. Returns [n, H, d] bf16."""
    (n, heads, d), k = x.shape, ids.shape[-1]
    experts, f = gate_up.shape[0] // heads, down.shape[-1]
    if d % 64 or f % 64 or experts > 512 or k > 16:
        raise ValueError(f"unsupported MoE shape: head width {d}, expert width {f}, {experts} experts, top {k}")
    if x.stride(-1) != 1:
        x = x.contiguous()  # the kernels step over rows and heads, not within a head's features
    gate_up, down = gate_up.contiguous(), down.contiguous()
    out = x.new_empty(n, heads, d)
    ids, weights = ids.to(torch.int32).contiguous(), weights.float().contiguous()
    chunk = max(1, _MAX_SCRATCH_BYTES // (k * (f + d) * 2))
    chunk = triton.cdiv(n, triton.cdiv(n, chunk)) if n else 1
    for h in range(heads):
        own = slice(h * experts, (h + 1) * experts)
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            _head(x[rows, h], ids[h, rows], weights[h, rows], gate_up[own], down[own], out[rows, h])
    return out
