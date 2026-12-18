"""Attention with sink tokens on ROCm, standing in for FA3 and MagiAttention's FA3 sink interface.

AITER FMHA returns the output and its log-sum-exp; sink tokens are logits with no value, so the
sink is folded in afterwards, as MagiAttention's correct_attn_out_lse_with_sink does for layout "sh":
    lse_sink = logsumexp_s(sink[s, h])
    out <- out * sigmoid(lse - lse_sink),   lse <- logaddexp(lse, lse_sink)
Inference only: there is no backward.
"""

from typing import Optional

import torch


def _aiter():
    import aiter

    return aiter


@torch.compile(dynamic=True)
def _sink_fold(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    # One fused kernel (Inductor) instead of ~6 eager ops: logsumexp of the sink logits, sigmoid,
    # scale in fp32, cast back.
    lse_sink = torch.logsumexp(sink.float(), dim=0)  # [H]
    w = torch.sigmoid(lse - lse_sink[:, None])  # [H, T]
    return (out.float() * w.transpose(0, 1).unsqueeze(-1)).to(out.dtype)


def correct_out_lse_with_sink(
    out: torch.Tensor, lse: torch.Tensor, sink: Optional[torch.Tensor], need_lse: bool = False
):
    """out [T, H, D], lse [H, T] fp32, sink [S, H]. The corrected lse is only computed when asked for."""
    if sink is None:
        return out, lse
    out = _sink_fold(out, lse, sink)
    if not need_lse:
        return out, None
    lse_sink = torch.logsumexp(sink.float(), dim=0)
    return out, torch.logaddexp(lse, lse_sink[:, None])


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal):
    if _backend() == "v4" and not causal:
        return _varlen_v4(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
    return _aiter().flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q.int(),
        cu_seqlens_k.int(),
        int(max_seqlen_q),
        int(max_seqlen_k),
        softmax_scale=softmax_scale,
        causal=bool(causal),
        return_lse=True,
    )


def _backend() -> str:
    """v4 (AITER MHA v4) or v3 (AITER v3 varlen), from --attention_backend."""
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().attn_backend


_V4_MIN_SEGMENT = 1024  # shorter segments (CP padding tails) go to v3 rather than pad a v4 batch row


def _format() -> str:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().attn_format


def _attn_format():
    """None for BF16 (batched with per-batch key lengths); else (qk, v, scale-mode kwargs) for mha_v4."""
    fmt_name = _format()
    if fmt_name == "BF16":
        return None
    from aiter.ops.mha_v4 import AttentionFormat as F
    from aiter.ops.mha_v4 import AttentionScaleMode as M
    from aiter.ops.mha_v4 import native_fp8_format

    fp8 = native_fp8_format()
    recipes = {
        "BF16FP8": (F.BF16, fp8, {}),
        "I8FP8": (F.INT8, fp8, {}),
        "MXFP8": (
            fp8,
            fp8,
            dict(q_scale_mode=M.E8M0_PER_1X32, k_scale_mode=M.E8M0_PER_1X32, v_scale_mode=M.F32_PER_TENSOR),
        ),
        "MXFP6": (F.MXFP6, fp8, {}),
        "F8F6": (fp8, F.MXFP6, {}),
        "F6F6": (F.MXFP6, F.MXFP6, {}),
        "F6F4": (F.MXFP6, F.MXFP4, {}),
        "MXFP4": (F.MXFP4, F.MXFP4, {}),
    }
    if fmt_name not in recipes:
        raise ValueError(f"attention format {fmt_name}: one of BF16, {', '.join(recipes)}")
    return recipes[fmt_name]


_CU_PAIRS = {}


def _cu_pair(n: int, device) -> torch.Tensor:
    """[0, n] int32 on device, made once per (n, device): building it from a Python list every call is a
    pageable host-to-device copy that drains the stream (~20 per forward)."""
    key = (n, device)
    t = _CU_PAIRS.get(key)
    if t is None:
        t = _CU_PAIRS[key] = torch.tensor([0, n], device=device, dtype=torch.int32)
    return t


def _varlen_v4(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    """Varlen attention with AITER MHA v4: long segments batched as [B, S_max, H, D] with per-batch
    key lengths (BF16 Q/K carry them), short ones through v3. Returns packed out [T, H, D], lse [H, T]."""
    from aiter.ops.mha_v4 import AttentionFormat, mha_v4

    from xfuser.model_executor.models.magi2.rocm.hostcache import host_list

    bounds = host_list(cu_seqlens_q)  # host copy, once per forward (no per-layer sync)
    assert cu_seqlens_k is cu_seqlens_q or bounds == host_list(cu_seqlens_k), (
        "MAGI-2 self-attention has q and k segments alike"
    )
    lens = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    T, H, D = q.shape
    out = torch.empty_like(q)
    lse = torch.empty(H, T, device=q.device, dtype=torch.float32)
    long = [i for i, n in enumerate(lens) if n >= _V4_MIN_SEGMENT]
    short = [i for i, n in enumerate(lens) if 0 < n < _V4_MIN_SEGMENT]
    fmt = _attn_format()
    if long and fmt is not None:
        # Quantized Q/K carry no per-batch key lengths: one call per segment, each a contiguous slice.
        qk, vf, modes = fmt
        for i in long:
            a, b = bounds[i], bounds[i + 1]
            o, part_lse = mha_v4(
                q[None, a:b],
                k[None, a:b],
                v[None, a:b],
                qk,
                qk,
                vf,
                softmax_scale=softmax_scale,
                return_lse=True,
                **modes,
            )
            out[a:b] = o[0]
            lse[:, a:b] = part_lse[0]
        long = []
    if long:
        smax = max(lens[i] for i in long)
        batch = len(long)

        def pack(x):
            buf = x.new_zeros(batch, smax, H, D)
            for j, i in enumerate(long):
                buf[j, : lens[i]] = x[bounds[i] : bounds[i + 1]]
            return buf

        seqlens = torch.tensor([lens[i] for i in long], device=q.device, dtype=torch.int32)
        bf16 = AttentionFormat.BF16
        o, part_lse = mha_v4(
            pack(q), pack(k), pack(v), bf16, bf16, bf16, softmax_scale=softmax_scale, return_lse=True, seqlens_k=seqlens
        )
        for j, i in enumerate(long):
            out[bounds[i] : bounds[i + 1]] = o[j, : lens[i]]
            lse[:, bounds[i] : bounds[i + 1]] = part_lse[j, :, : lens[i]]
    for i in short:
        a, b = bounds[i], bounds[i + 1]
        cu = _cu_pair(b - a, q.device)
        o, part_lse = _aiter().flash_attn_varlen_func(
            q[a:b], k[a:b], v[a:b], cu, cu, b - a, b - a, softmax_scale=softmax_scale, return_lse=True
        )
        out[a:b] = o
        lse[:, a:b] = part_lse
    return out, lse


class _FA3:
    """flash_attn_3_cuda.fwd for the varlen, non-causal, unwindowed calls MAGI-2 makes."""

    @staticmethod
    def fwd(
        q,
        k,
        v,
        k_new,
        v_new,
        qv,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        softcap,
        *rest,
    ):
        assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
        assert window_size_left < 0 and window_size_right < 0, "windowed attention is not supported on ROCm"
        return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)


flash_attn_3_cuda = _FA3()


class FA3VarlenFuncWithSink:
    @staticmethod
    def correct_out_lse_with_sink(out, lse, sink, sink_layout="sh"):
        if sink is None:
            return out, lse
        assert sink_layout == "sh", sink_layout
        # MAGI-2 discards the corrected lse (out, _ = ...); skip computing it.
        return correct_out_lse_with_sink(out, lse, sink, need_lse=False)


def fa3_varlen_func_with_sink(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softcap=0.0,
    sink=None,
    sink_layout="sh",
    deterministic=False,
    softmax_scale=None,
    causal=False,
    **_,
):
    assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
    assert sink is None or sink_layout == "sh", sink_layout
    o, lse = _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)
    return correct_out_lse_with_sink(o, lse, sink)[0]


def fa3_func_with_sink(
    q, k, v, softcap=0.0, sink=None, sink_layout="sh", deterministic=False, softmax_scale=None, causal=False, **_
):
    """q/k/v [B, S, H, D]; sink [B, S_sink, H] (the caller adds a batch dim) or [S_sink, H]."""
    assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
    b, s = q.shape[:2]
    cu_q = torch.arange(0, (b + 1) * s, s, device=q.device, dtype=torch.int32)
    cu_k = torch.arange(0, (b + 1) * k.shape[1], k.shape[1], device=q.device, dtype=torch.int32)
    o, lse = _varlen(
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu_q, cu_k, s, k.shape[1], softmax_scale, causal
    )
    if sink is not None:
        assert sink_layout == "sh", sink_layout
        o, _ = correct_out_lse_with_sink(o, lse, sink[0] if sink.dim() == 3 else sink)
    return o.view(b, s, *o.shape[1:])
