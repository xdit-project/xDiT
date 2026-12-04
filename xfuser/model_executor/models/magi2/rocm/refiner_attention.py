"""MAGI-2 refiner attention on ROCm: MagiAttention's flex (FFA) attention over (q range, k range) pairs,
as AITER varlen attention.

The refiner's window attention lists, per 128-token query block (8 frames x 4 x 4 latent pixels, tokens
reordered block-major), the key blocks of its 5 x 5 x 5 block neighbourhood, plus the text tail; text
queries attend to everything. FFA takes those (q, k) range pairs as they are; the reference falls back
to one flash-attention call per pair elsewhere, which is ~10^6 calls here.

This module builds a plan once per range set (the ranges are the same for every layer and step):
pairs are grouped by query range (identical ranges merged, as auto_range_merge does), each group's key
ranges sorted and merged. A group whose keys are the whole sequence attends to k, v as they are (one
call for all such groups). The others are attended in chunks: each chunk gathers its groups' queries
and keys into packed varlen batches (one batch entry per group) and makes one AITER call. Softmax over
the union of a group's key ranges is exactly FFA's result when they do not overlap, which holds for
the refiner's ranges (checked when the plan is built).

Inference only. The gather fallback bounds the keys gathered per call (16M).
"""

from typing import Dict, List, Tuple

import numpy as np
import torch

from xfuser.logger import init_logger

logger = init_logger(__name__)

_plans: Dict[tuple, "FlexPlan"] = {}


def _aiter():
    import aiter

    return aiter


def _merge(ranges: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], bool]:
    """Sorted, merged ranges, and whether any two overlapped."""
    ranges = sorted(r for r in ranges if r[1] > r[0])
    out: List[List[int]] = []
    overlap = False
    for s, e in ranges:
        if out and s < out[-1][1]:
            overlap = True
            out[-1][1] = max(out[-1][1], e)
        elif out and s == out[-1][1]:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(r) for r in out], overlap


class FlexPlan:
    def __init__(self, q_ranges: torch.Tensor, k_ranges: torch.Tensor, total: int, device):
        qr = q_ranges.tolist()
        kr = k_ranges.tolist()
        groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for q, k in zip(qr, kr):
            groups.setdefault((q[0], q[1]), []).append((k[0], k[1]))
        qs = sorted(groups)
        for a, b in zip(qs, qs[1:]):
            if b[0] < a[1]:
                raise ValueError(f"overlapping query ranges {a} {b}: not supported by the ROCm flex attention")
        budget = 16 << 20
        full_q: List[int] = []
        chunks = []
        cur = {"q": [], "k": [], "cq": [0], "ck": [0], "mq": 0, "mk": 0}

        def flush():
            if len(cur["cq"]) > 1:
                chunks.append(cur.copy())

        for q in qs:
            ks, overlap = _merge(groups[q])
            if overlap:
                raise ValueError(f"query range {q}: overlapping key ranges")
            nk = sum(e - s for s, e in ks)
            if ks == [(0, total)]:
                full_q.append(q)
                continue
            if cur["ck"][-1] + nk > budget and len(cur["cq"]) > 1:
                flush()
                cur = {"q": [], "k": [], "cq": [0], "ck": [0], "mq": 0, "mk": 0}
            cur["q"].append(q)
            cur["k"].extend(ks)
            cur["cq"].append(cur["cq"][-1] + q[1] - q[0])
            cur["ck"].append(cur["ck"][-1] + nk)
            cur["mq"] = max(cur["mq"], q[1] - q[0])
            cur["mk"] = max(cur["mk"], nk)
        flush()

        def index(ranges):
            if not ranges:
                return torch.empty(0, dtype=torch.int64, device=device)
            r = np.asarray(ranges, dtype=np.int64)
            lens = r[:, 1] - r[:, 0]
            offs = np.repeat(r[:, 0] - (np.cumsum(lens) - lens), lens)
            return torch.from_numpy(offs + np.arange(int(lens.sum()), dtype=np.int64)).to(device)

        self.chunks = [
            dict(
                q_idx=index(c["q"]),
                k_idx=index(c["k"]),
                cu_q=torch.tensor(c["cq"], dtype=torch.int32, device=device),
                cu_k=torch.tensor(c["ck"], dtype=torch.int32, device=device),
                max_q=c["mq"],
                max_k=c["mk"],
            )
            for c in chunks
        ]
        fq, _ = _merge(full_q)
        self.full_q = fq  # contiguous query runs attending to the whole sequence
        self.total = total
        self.keys = sum(int(c["k_idx"].numel()) for c in self.chunks)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """q [N, hq, d], k/v [N, hk, d] bf16 -> (out [N, hq, d], lse [N, hq] fp32)."""
        N = q.shape[0]
        out = torch.zeros_like(q)
        lse = torch.full((N, q.shape[1]), float("-inf"), dtype=torch.float32, device=q.device)
        scale = q.shape[-1] ** -0.5
        fa = _aiter().flash_attn_varlen_func
        for c in self.chunks:
            qq = q.index_select(0, c["q_idx"])
            kk = k.index_select(0, c["k_idx"])
            vv = v.index_select(0, c["k_idx"])
            o, part_lse = fa(
                qq,
                kk,
                vv,
                c["cu_q"],
                c["cu_k"],
                c["max_q"],
                c["max_k"],
                softmax_scale=scale,
                causal=False,
                return_lse=True,
            )
            out.index_copy_(0, c["q_idx"], o)
            lse.index_copy_(0, c["q_idx"], part_lse.transpose(0, 1).float())
        for s, e in self.full_q:
            n = e - s
            cu_q = torch.tensor([0, n], dtype=torch.int32, device=q.device)
            Nk = self.total
            cu_k = torch.tensor([0, Nk], dtype=torch.int32, device=q.device)
            o, part_lse = fa(
                q[s:e], k[:Nk], v[:Nk], cu_q, cu_k, n, Nk, softmax_scale=scale, causal=False, return_lse=True
            )
            out[s:e] = o
            lse[s:e] = part_lse.transpose(0, 1).float()
        return out, lse


PAGE = 16


class PagedPlan:
    """The same attention through AITER batch prefill with K/V read by page index (no gather): pages of
    PAGE consecutive tokens; a query group's key ranges must start on a page and only its last range
    may end inside one (the text tail), whose fill is that entry's last-page length. Query groups must
    tile a prefix of the sequence in order; groups attending to everything go to one dense call."""

    def __init__(self, q_ranges: torch.Tensor, k_ranges: torch.Tensor, total: int, device):
        qr, kr = q_ranges.long().cpu().numpy(), k_ranges.long().cpu().numpy()
        order = np.lexsort((kr[:, 0], qr[:, 0]))
        qr, kr = qr[order], kr[order]
        bounds = np.flatnonzero((np.diff(qr[:, 0]) != 0) | (np.diff(qr[:, 1]) != 0)) + 1
        cu_q, indptr, pages, last, full_q = [0], [0], [], [], []
        max_k = 0
        for seg in np.split(np.arange(len(qr)), bounds):
            qs, qe = int(qr[seg[0], 0]), int(qr[seg[0], 1])
            ks, overlap = _merge([(int(a), int(b)) for a, b in kr[seg]])
            if overlap:
                raise ValueError(f"query range {(qs, qe)}: overlapping key ranges")
            if ks == [(0, total)]:
                full_q.append((qs, qe))
                continue
            if qs != cu_q[-1]:
                raise ValueError("paged plan: query groups must tile the sequence in order")
            n = 0
            for i, (a, b) in enumerate(ks):
                if a % PAGE or (b % PAGE and i != len(ks) - 1):
                    raise ValueError(f"paged plan: key range {(a, b)} not page aligned")
                pages.append(np.arange(a // PAGE, -(-b // PAGE), dtype=np.int32))
                n += -(-b // PAGE) - a // PAGE
            last.append(PAGE if ks[-1][1] % PAGE == 0 else ks[-1][1] % PAGE)
            cu_q.append(qe)
            indptr.append(indptr[-1] + n)
            max_k = max(max_k, sum(b - a for a, b in ks))
        self.rows = cu_q[-1]
        self.cu_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
        self.indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
        self.pages = torch.from_numpy(np.concatenate(pages) if pages else np.zeros(0, np.int32)).to(device)
        self.last = torch.tensor(last, dtype=torch.int32, device=device)
        self.max_q = int(max(b - a for a, b in zip(cu_q, cu_q[1:]))) if len(cu_q) > 1 else 0
        self.max_k = max_k
        self.full_q, _ = _merge(full_q)
        self.total = total

    def __call__(self, q, k, v):
        N, hq, d = q.shape
        hk = k.shape[1]
        out = torch.empty_like(q)
        lse = torch.empty((N, hq), dtype=torch.float32, device=q.device)
        scale = d**-0.5
        npages = -(-N // PAGE)
        if npages * PAGE != N:
            pad = npages * PAGE - N
            k = torch.cat([k, k.new_zeros(pad, hk, d)])
            v = torch.cat([v, v.new_zeros(pad, hk, d)])
        if self.rows:
            o, part_lse = _aiter().mha_batch_prefill_func(
                q[: self.rows],
                k.view(npages, PAGE, hk, d),
                v.view(npages, PAGE, hk, d),
                self.cu_q,
                self.indptr,
                self.pages,
                self.max_q,
                self.max_k,
                softmax_scale=scale,
                return_lse=True,
                kv_last_page_lens=self.last,
                out=out[: self.rows],
            )
            lse[: self.rows] = part_lse.transpose(0, 1)[: self.rows]
        for s, e in self.full_q:
            out[s:e], lse[s:e] = _split_k_attention(q[s:e], k[: self.total], v[: self.total], scale)
        covered = max([self.rows] + [e for _, e in self.full_q])
        if covered < N:
            out[covered:] = 0
            lse[covered:] = 0
        return out, lse


def _split_k_attention(q, k, v, scale, chunk=8192):
    """Few queries over a long sequence: the keys in chunks as separate varlen entries (one call, the
    queries repeated per chunk), then the chunks' outputs merged by their LSE."""
    n, hq, d = q.shape
    N = k.shape[0]
    c = -(-N // chunk)
    cu_k = torch.tensor([min(i * chunk, N) for i in range(c + 1)], dtype=torch.int32, device=q.device)
    cu_q = torch.arange(0, (c + 1) * n, n, dtype=torch.int32, device=q.device)
    o, part_lse = _aiter().flash_attn_varlen_func(
        q.repeat(c, 1, 1), k, v, cu_q, cu_k, n, chunk, softmax_scale=scale, causal=False, return_lse=True
    )
    o = o.view(c, n, hq, d).float()
    part_lse = part_lse.float().view(hq, c, n).permute(1, 2, 0)  # [c, n, hq]
    m = part_lse.amax(0)
    w = torch.exp(part_lse - m)
    tot = w.sum(0)
    out = (o * (w / tot).unsqueeze(-1)).sum(0)
    return out.to(q.dtype), m + torch.log(tot)


def flex_attention(q, k, v, q_ranges, k_ranges):
    """FFA semantics for the refiner: q/k/v [N, h, d]; returns (out, lse [N, hq])."""
    # The data proxy rebuilds the range tensors every forward: key on their content.
    qr, kr = q_ranges.long(), k_ranges.long()
    sig = torch.stack([qr.sum(), kr.sum(), (qr[:, 0] * kr[:, 1]).sum(), (qr[:, 1] * kr[:, 0]).sum()]).tolist()
    key = (tuple(q_ranges.shape), tuple(k_ranges.shape), q.shape[0], *sig)
    plan = _plans.get(key)
    if plan is None:
        # Rows past the last key (CP padding) are dummies: neither keys nor queries of real tokens.
        total = int(kr[:, 1].max().item())
        if len(_plans) > 8:
            _plans.clear()
        try:
            plan = PagedPlan(q_ranges, k_ranges, total, q.device)
        except ValueError as ex:
            logger.warning("MAGI-2 refiner attention: paged plan not applicable (%s); gathering", ex)
            plan = None
        if plan is None:
            plan = FlexPlan(q_ranges, k_ranges, total, q.device)
        _plans[key] = plan
    return plan(q, k, v)


def flash_attn_func(q, k, v):
    """flash_attn_func for [b, s, h, d] (dense, non-causal)."""
    b, s = q.shape[:2]
    sk = k.shape[1]
    cu_q = torch.arange(0, (b + 1) * s, s, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (b + 1) * sk, sk, dtype=torch.int32, device=q.device)
    o = _aiter().flash_attn_varlen_func(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu_q,
        cu_k,
        s,
        sk,
        softmax_scale=q.shape[-1] ** -0.5,
        causal=False,
    )
    if isinstance(o, tuple):
        o = o[0]
    return o.view(b, s, *o.shape[1:])
