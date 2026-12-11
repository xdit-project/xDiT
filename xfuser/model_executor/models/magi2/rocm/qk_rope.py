"""Fused attention prologue / epilogue for MAGI-2 (on with the ROCm kernels), in FlyDSL.

Prologue, one kernel instead of split, three clones, two per-modality RMSNorms, three index_selects
and the eager rotate-half RoPE: from the packed QKV projection [T, 3*H*D] in modality-grouped
(permuted) order, write natural-order
    q = rope(rmsnorm(q) * (w_q[modality] + 1)),  k likewise,  v copied,
each [T, H, D] bf16 (or the Ulysses send layout [peers, T, H/peers, D]), computed in fp32 and rounded
once (as the reference, whose norm outputs fp32).

Epilogue: out_perm[p] = out[perm[p]] * bf16(sigmoid(g[p])) in bf16, [T, H*D] in permuted order.

Layout of both kernels: one (token, head) row of D = 128 per 16 lanes, lane j of the group holding dims
8j .. 8j+7, four rows per wave, four waves per workgroup. The RMS sum is a 16-lane xor reduction. RoPE
rotates the first 2R dims as rotate-half (R a multiple of 8, so a lane's 8 dims sit on one side); the
partner half is a second 16-byte load of the same row rather than a lane exchange.
"""

import torch


WAVES = 4
D_HEAD = 128
_compiled = {}


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().fused_kernels


def _flydsl():
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

    return flyc, fx, buf_copy_load, buf_copy_store, ptr_buf_tensor


def _index(fx, buf, ptr, T, i, is64):
    """Element i of an int32 / int64 index tensor of T entries (int64: its low word)."""
    b = buf(ptr, fx.Int32, num_records_bytes=fx.Int64(T) * (8 if is64 else 4))
    return b[i * 2] if is64 else b[i]


def _index_tensor(x):
    """int32 / int64 index tensors as they are; other integer dtypes as int32."""
    return x if x.dtype in (torch.int32, torch.int64) else x.to(torch.int32)


def _sigmoid_bf16(fx, g):
    """bf16(sigmoid(g)) as fp32, g fp32 (rounded like torch.sigmoid on a bf16 tensor)."""
    e = fx.math.exp2(g * fx.Float32(-1.4426950408889634))
    return (fx.Float32(1.0) / (fx.Float32(1.0) + e)).to(fx.BFloat16).to(fx.Float32)


def _build_norm_rope(H: int, R: int, peers: int, do_q: bool, do_kv: bool, cs_bf16: bool, perm64: bool, mod64: bool):
    flyc, fx, load, store, buf = _flydsl()
    from flydsl.expr import const_expr, range_constexpr

    D = D_HEAD
    HP = H // peers
    assert R % 8 == 0 and 2 * R <= D and H % peers == 0
    cs_t = fx.BFloat16 if cs_bf16 else fx.Float32
    name = (
        f"magi2_norm_rope_h{H}_r{R}_p{peers}_{'q' if do_q else ''}{'kv' if do_kv else ''}_{'b' if cs_bf16 else 'f'}"
        f"_i{64 if perm64 else 32}_m{64 if mod64 else 32}"
    )

    @flyc.kernel(name=name, known_block_size=[WAVES * 64, 1, 1])
    def kernel(
        q_src: fx.Int64,
        k_src: fx.Int64,
        v_src: fx.Int64,
        inv_perm: fx.Int64,
        modality: fx.Int64,
        wq: fx.Int64,
        wk: fx.Int64,
        cos: fx.Int64,
        sin: fx.Int64,
        q_out: fx.Int64,
        k_out: fx.Int64,
        v_out: fx.Int64,
        T: fx.Int32,
        stride_q: fx.Int32,
        stride_kv: fx.Int32,
        stride_cs: fx.Int32,
        n_mod: fx.Int32,
        eps: fx.Float32,
        w_bias: fx.Float32,
    ):
        lane = fx.thread_idx.x % 64
        item = (fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)) * 4 + lane // 16
        ok = item < T * H
        item = ok.select(item, fx.Int32(0))
        t = item // H
        h = item % H
        j = lane % 16
        d0 = j * 8
        src = _index(fx, buf, inv_perm, T, t, perm64)
        mod = _index(fx, buf, modality, T, t, mod64)
        cs_unit = 8 if cs_bf16 else 4  # 16-byte loads of the 8 cos / sin values a lane needs
        cs_bytes = fx.Int64(T) * fx.Int64(stride_cs) * (cs_t.width // 8)
        csb = buf(cos, cs_t, unit_elems=cs_unit, num_records_bytes=cs_bytes)
        snb = buf(sin, cs_t, unit_elems=cs_unit, num_records_bytes=cs_bytes)
        # rotate-half: own dims d0.., partner d0 +- R; tail dims (>= 2R) pass through
        first = d0 < R
        rot = d0 < 2 * R
        pd = first.select(d0 + R, d0 - R)
        cd = first.select(d0, d0 - R)
        out_off = ((h // HP) * T + t) * (HP * D) + (h % HP) * D + d0  # [peers, T, HP, D] element offset
        out_ok = ok.select(out_off, fx.Int32(0x7FFFFFF0))  # past the buffer: dropped
        nb_out = fx.Int64(T) * (H * D) * 2

        cs = []
        sn = []
        if const_expr(do_q or do_kv):
            cofs = t * stride_cs + rot.select(cd, fx.Int32(0))
            for u in range_constexpr(8 // cs_unit):
                cv = load(csb, cofs // cs_unit + u, cs_t, cs_unit).to(fx.Float32)
                sv = load(snb, cofs // cs_unit + u, cs_t, cs_unit).to(fx.Float32)
                cs += [cv[i] for i in range(cs_unit)]
                sn += [sv[i] for i in range(cs_unit)]

        def norm_rope(src_ptr, stride, w_ptr, dst):
            sb = buf(src_ptr, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(T) * fx.Int64(stride) * 2)
            wb = buf(w_ptr, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(n_mod) * (D * 4))
            ob = buf(dst, fx.BFloat16, unit_elems=8, num_records_bytes=nb_out)
            row = src * stride + h * D
            x = load(sb, (row + d0) // 8, fx.BFloat16, 8).to(fx.Float32)
            xp = load(sb, (row + pd) // 8, fx.BFloat16, 8).to(fx.Float32)
            wrow = mod * D
            w = [load(wb, (wrow + d0) // 4 + k, fx.Float32, 4) for k in range(2)]
            wp = [load(wb, (wrow + pd) // 4 + k, fx.Float32, 4) for k in range(2)]
            sq = fx.Float32(0.0)
            for i in range_constexpr(8):
                sq = sq + x[i] * x[i]
            for off in (8, 4, 2, 1):
                sq = sq + sq.shuffle_xor(off, 64)
            r = fx.math.rsqrt(sq * fx.Float32(1.0 / D) + eps)
            ys = []
            for i in range_constexpr(8):
                n = x[i] * r * (w[i // 4][i % 4] + w_bias)
                npart = xp[i] * r * (wp[i // 4][i % 4] + w_bias)
                # first half: n1 cos - n2 sin; second half: n2 cos + n1 sin
                rv = first.select(n * cs[i] - npart * sn[i], n * cs[i] + npart * sn[i])
                ys.append(rot.select(rv, n))
            store(ob, out_ok // 8, fx.Vector.from_elements(ys, fx.Float32).to(fx.BFloat16), fx.BFloat16, 8)

        if const_expr(do_q):
            norm_rope(q_src, stride_q, wq, q_out)
        if const_expr(do_kv):
            norm_rope(k_src, stride_kv, wk, k_out)
            vb = buf(v_src, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(T) * fx.Int64(stride_kv) * 2)
            vo = buf(v_out, fx.BFloat16, unit_elems=8, num_records_bytes=nb_out)
            vv = load(vb, (src * stride_kv + h * D + d0) // 8, fx.BFloat16, 8)
            store(vo, out_ok // 8, vv, fx.BFloat16, 8)

    @flyc.jit
    def launch(
        q_src: fx.Int64,
        k_src: fx.Int64,
        v_src: fx.Int64,
        inv_perm: fx.Int64,
        modality: fx.Int64,
        wq: fx.Int64,
        wk: fx.Int64,
        cos: fx.Int64,
        sin: fx.Int64,
        q_out: fx.Int64,
        k_out: fx.Int64,
        v_out: fx.Int64,
        T: fx.Int32,
        stride_q: fx.Int32,
        stride_kv: fx.Int32,
        stride_cs: fx.Int32,
        n_mod: fx.Int32,
        eps: fx.Float32,
        w_bias: fx.Float32,
        stream: fx.Stream,
    ):
        rows_per_block = WAVES * 4
        kernel(
            q_src,
            k_src,
            v_src,
            inv_perm,
            modality,
            wq,
            wk,
            cos,
            sin,
            q_out,
            k_out,
            v_out,
            T,
            stride_q,
            stride_kv,
            stride_cs,
            n_mod,
            eps,
            w_bias,
        ).launch(grid=((T * H + rows_per_block - 1) // rows_per_block, 1, 1), block=(WAVES * 64, 1, 1), stream=stream)

    return launch


def _norm_weight(norm, head_dim):
    """The RMSNorm weight as fp32 [modalities, D], converted once per module."""
    w = norm.weight
    cached = norm.__dict__.get("_rocm_w32")
    if cached is None or cached[0] is not w:
        cached = norm.__dict__["_rocm_w32"] = (w, w.detach().float().reshape(-1, head_dim).contiguous())
    return cached[1]


def _launch(
    q_src,
    k_src,
    v_src,
    stride_q,
    stride_kv,
    T,
    inv_perm,
    modality,
    q_norm,
    k_norm,
    cos,
    sin,
    heads,
    head_dim,
    do_q,
    do_kv,
    out_q,
    out_k,
    out_v,
    peers=1,
):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    ro_half = cos.shape[-1]
    assert head_dim == D_HEAD, head_dim
    assert q_norm.weight_bias == k_norm.weight_bias and q_norm.eps == k_norm.eps
    inv_perm, modality = _index_tensor(inv_perm), _index_tensor(modality)
    wq = _norm_weight(q_norm, head_dim)
    wk = _norm_weight(k_norm, head_dim)
    n_mod = wq.shape[0]
    assert wk.shape[0] == n_mod
    cos = cos.reshape(T, ro_half)
    sin = sin.reshape(T, ro_half)
    assert cos.stride(1) == 1 and sin.stride(1) == 1 and cos.stride(0) == sin.stride(0) and cos.dtype == sin.dtype
    assert cos.dtype in (torch.float32, torch.bfloat16)
    assert cos.stride(0) % 8 == 0 and cos.data_ptr() % 16 == 0 and sin.data_ptr() % 16 == 0, "16-byte cos/sin rows"
    if n_mod == 1:
        modality = _zeros_like(modality)
    key = (
        heads,
        ro_half,
        peers,
        do_q,
        do_kv,
        cos.dtype == torch.bfloat16,
        inv_perm.dtype == torch.int64,
        modality.dtype == torch.int64,
    )
    k = _compiled.get(key)
    if k is None:
        k = _compiled[key] = _build_norm_rope(*key)
    if T:
        _run_compiled(
            k,
            q_src.data_ptr(),
            k_src.data_ptr(),
            v_src.data_ptr(),
            inv_perm.data_ptr(),
            modality.data_ptr(),
            wq.data_ptr(),
            wk.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            out_q.data_ptr(),
            out_k.data_ptr(),
            out_v.data_ptr(),
            T,
            stride_q,
            stride_kv,
            cos.stride(0),
            n_mod,
            float(q_norm.eps),
            float(q_norm.weight_bias),
            fx.Stream(torch.cuda.current_stream()),
        )


_zeros = {}


def _zeros_like(modality):
    key = (modality.numel(), modality.device)
    z = _zeros.get(key)
    if z is None:
        z = _zeros[key] = torch.zeros_like(modality)
    return z


def qk_norm_rope(qkv, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim):
    """qkv [T, 3*H*D] (permuted order); inv_perm [T]; modality [T] (natural order); cos/sin [T, R]
    (natural order, R <= D/2 rotated pairs). Returns q, k, v [T, H, D] bf16 in natural order."""
    T = qkv.shape[0]
    assert qkv.stride(1) == 1 and qkv.dtype == torch.bfloat16
    out = [torch.empty(T, heads, head_dim, device=qkv.device, dtype=torch.bfloat16) for _ in range(3)]
    hd = heads * head_dim
    _launch(
        qkv,
        qkv[:, hd:],
        qkv[:, 2 * hd :],
        qkv.stride(0),
        qkv.stride(0),
        T,
        inv_perm,
        modality,
        q_norm,
        k_norm,
        cos,
        sin,
        heads,
        head_dim,
        True,
        True,
        *out,
    )
    return out


def kv_norm_rope(kv, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim, peers=1):
    """kv [T, 2*H*D] (permuted order) -> k (normed, RoPE'd), v bf16, natural token order, as
    [peers, T, H/peers, D] (peers=1: [T, H, D]); peer-major is the Ulysses exchange's send layout."""
    T = kv.shape[0]
    assert kv.stride(1) == 1 and kv.dtype == torch.bfloat16
    shape = (T, heads, head_dim) if peers == 1 else (peers, T, heads // peers, head_dim)
    k = torch.empty(shape, device=kv.device, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    hd = heads * head_dim
    _launch(
        kv,
        kv,
        kv[:, hd:],
        kv.stride(0),
        kv.stride(0),
        T,
        inv_perm,
        modality,
        q_norm,
        k_norm,
        cos,
        sin,
        heads,
        head_dim,
        False,
        True,
        k,
        k,
        v,
        peers,
    )
    return k, v


def q_norm_rope(q_in, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim, peers=1):
    """q_in [T, H*D] (permuted order) -> q (normed, RoPE'd) bf16, natural token order, [T, H, D] or
    peer-major [peers, T, H/peers, D]."""
    T = q_in.shape[0]
    assert q_in.stride(1) == 1 and q_in.dtype == torch.bfloat16
    shape = (T, heads, head_dim) if peers == 1 else (peers, T, heads // peers, head_dim)
    q = torch.empty(shape, device=q_in.device, dtype=torch.bfloat16)
    _launch(
        q_in,
        q_in,
        q_in,
        q_in.stride(0),
        q_in.stride(0),
        T,
        inv_perm,
        modality,
        q_norm,
        k_norm,
        cos,
        sin,
        heads,
        head_dim,
        True,
        False,
        q,
        q,
        q,
        peers,
    )
    return q


def _build_gate_permute(H: int, peers: int, perm64: bool):
    flyc, fx, load, store, buf = _flydsl()

    D = D_HEAD
    HP = H // peers

    @flyc.kernel(name=f"magi2_gate_permute_h{H}_p{peers}_i{64 if perm64 else 32}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(o: fx.Int64, g: fx.Int64, perm: fx.Int64, y: fx.Int64, T: fx.Int32, stride_g: fx.Int32):
        lane = fx.thread_idx.x % 64
        item = (fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)) * 4 + lane // 16
        ok = item < T * H
        item = ok.select(item, fx.Int32(0))
        p = item // H
        h = item % H
        d0 = (lane % 16) * 8
        nb = fx.Int64(T) * (H * D) * 2
        ob = buf(o, fx.BFloat16, unit_elems=8, num_records_bytes=nb)
        yb = buf(y, fx.BFloat16, unit_elems=8, num_records_bytes=nb)
        gb = buf(g, fx.BFloat16, num_records_bytes=fx.Int64(T) * fx.Int64(stride_g) * 2)
        src = _index(fx, buf, perm, T, p, perm64)
        x = load(ob, (((h // HP) * T + src) * (HP * D) + (h % HP) * D + d0) // 8, fx.BFloat16, 8).to(fx.Float32)
        s = _sigmoid_bf16(fx, fx.Float32(gb[p * stride_g + h].to(fx.Float32)))
        ys = fx.Vector.from_elements([x[i] * s for i in range(8)], fx.Float32).to(fx.BFloat16)
        out = ok.select(p * (H * D) + h * D + d0, fx.Int32(0x7FFFFFF0))
        store(yb, out // 8, ys, fx.BFloat16, 8)

    @flyc.jit
    def launch(
        o: fx.Int64, g: fx.Int64, perm: fx.Int64, y: fx.Int64, T: fx.Int32, stride_g: fx.Int32, stream: fx.Stream
    ):
        rows_per_block = WAVES * 4
        kernel(o, g, perm, y, T, stride_g).launch(
            grid=((T * H + rows_per_block - 1) // rows_per_block, 1, 1), block=(WAVES * 64, 1, 1), stream=stream
        )

    return launch


def gate_permute(out, g, perm, peers=1):
    """out natural token order, [T, H, D] (peers=1) or the Ulysses outbox's peer-major
    [peers, T, H/peers, D]; g [T, H] permuted order -> [T, H*D] bf16 permuted, gated."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    if peers == 1:
        T, H, D = out.shape
    else:
        _, T, hp, D = out.shape
        H = hp * peers
    assert D == D_HEAD and out.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and g.stride(1) == 1
    perm = _index_tensor(perm)
    out = out.contiguous()
    y = torch.empty(T, H * D, device=out.device, dtype=torch.bfloat16)
    key = (H, peers, perm.dtype == torch.int64)
    k = _compiled.get(("gate",) + key)
    if k is None:
        k = _compiled[("gate",) + key] = _build_gate_permute(*key)
    if T:
        _run_compiled(
            k,
            out.data_ptr(),
            g.data_ptr(),
            perm.data_ptr(),
            y.data_ptr(),
            T,
            g.stride(0),
            fx.Stream(torch.cuda.current_stream()),
        )
    return y
