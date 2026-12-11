"""MAGI-2 hyper-connections (mHC) on AITER's DeepSeek-V4 mHC kernels (on with the ROCm kernels).

MAGI-2's mHC is DeepSeek's: the 4-stream residual s [T, 4, C] is RMS-normed over 4*C, projected by
phi to 24 logits (4 pre, 4 post, 16 residual), and
    pre  = sigmoid(a_pre  * k * h + b_pre)          layer input = sum_n pre[n] * s[n]
    post = 2 * sigmoid(a_post * k * h + b_post)
    res  = SinkhornKnopp(a_res * k * h + b_res)     (20 iterations, column then row)
    s'[i] = sum_j res[i, j] * s[j] + post[i] * layer_output
with k = 1 / sqrt(4 * C). AITER's mhc_pre_dsv4 / mhc_post_dsv4 compute the same with:
- the RMSNorm's learned per-modality weight (w + 1) folded into phi (one phi per modality; the
  block keeps tokens grouped by modality, so each modality is one contiguous segment);
- scale = a * k per group, base = the biases, pre_eps = 0, post multiplier 2;
- hc_sinkhorn_eps = 0: AITER adds its eps to every entry after the first normalization, which
  turns the exact zeros MAGI's (global-max, eps-in-denominator) Sinkhorn keeps on near-permutation
  matrices into mass that 20 iterations inflate (0.1-0.3 rel. on real activations); with 0 the two
  agree to 1e-4 (AITER's per-row max keeps every row sum >= 1);
- the 4x4 residual logits transposed: AITER normalizes rows then columns and mixes with
  comb[h, j] over h, which on the transposed matrix is MAGI's column-then-row Sinkhorn mixing
  with res[i, j] over j.
"""

import math

import torch

N_STREAM = 4


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().fused_kernels


def _params(layer, which: str):
    """Per modality: (fn [24, 4C] fp32, scale [3] fp32, base [24] fp32) for layer.<which> (attn / mlp)."""
    cache = layer.__dict__.setdefault("_aiter_mhc", {})
    if which in cache:
        return cache[which]
    n = N_STREAM
    phi = getattr(layer, f"mhc_phi_fused_{which}").detach().float()  # [4C, 24]
    k = 1.0 / math.sqrt(float(phi.shape[0]))
    # Residual logits transposed: AITER column h*n+j takes MAGI's j*n+h.
    perm = list(range(2 * n)) + [2 * n + j * n + h for h in range(n) for j in range(n)]
    perm = torch.tensor(perm, device=phi.device)
    a = [getattr(layer, f"mhc_alpha_{g}_{which}").detach().float().reshape(()) for g in ("pre", "post", "res")]
    scale = (torch.stack(a) * k).contiguous()
    base = torch.cat(
        [
            getattr(layer, f"mhc_bias_pre_{which}").detach().float().reshape(-1),
            getattr(layer, f"mhc_bias_post_{which}").detach().float().reshape(-1),
            getattr(layer, f"mhc_bias_res_{which}").detach().float().reshape(n, n).T.reshape(-1),
        ]
    ).contiguous()
    norm = layer.mhc_norm
    weights = norm.weight.detach().float().view(norm.num_modality, -1) + norm.weight_bias
    fns = [(phi * w[:, None])[:, perm].T.contiguous() for w in weights]
    cache[which] = (fns, scale, base, float(norm.eps))
    return cache[which]


def pre(layer, s: torch.Tensor, group_sizes, which: str):
    """s [T, 4, C] bf16 -> (post [T, 4, 1] fp32, comb [T, 4, 4] fp32, layer input [T, C])."""
    from aiter.ops.triton.fusions.mhc import mhc_pre_dsv4

    fns, scale, base, eps = _params(layer, which)
    T, n, C = s.shape
    if len(fns) == 1:  # layers without modality-specific weights: one shared norm weight
        p, c, x = mhc_pre_dsv4(
            s,
            fns[0],
            scale,
            base,
            rms_eps=eps,
            hc_pre_eps=0.0,
            hc_sinkhorn_eps=0.0,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        return p.view(T, n, 1), c, x
    post = torch.empty(T, n, 1, device=s.device, dtype=torch.float32)
    comb = torch.empty(T, n, n, device=s.device, dtype=torch.float32)
    x_in = torch.empty(T, C, device=s.device, dtype=s.dtype)
    start = 0
    for m, size in enumerate(group_sizes):
        if size == 0:
            continue
        p, c, x = mhc_pre_dsv4(
            s[start : start + size],
            fns[m],
            scale,
            base,
            rms_eps=eps,
            hc_pre_eps=0.0,
            hc_sinkhorn_eps=0.0,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        post[start : start + size] = p.view(size, n, 1)
        comb[start : start + size] = c
        x_in[start : start + size] = x
        start += size
    return post, comb, x_in


def post(layer_output: torch.Tensor, s: torch.Tensor, post_mix: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """s'[j] = sum_h comb[h, j] * s[h] + post[j] * layer_output -> [T, 4, C]."""
    from aiter.ops.triton.fusions.mhc import mhc_post_dsv4

    return mhc_post_dsv4(layer_output.to(s.dtype).contiguous(), s, post_mix, comb)


def layer_forward(layer, hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes):
    """TransformerLayer.forward with the mHC on AITER."""
    n = N_STREAM
    T = hidden_states.shape[0]
    s = hidden_states.reshape(T, n, -1)
    sizes = modality_dispatcher.group_size_cpu
    post_a, comb_a, attn_in = pre(layer, s, sizes, "attn")
    attn_out = layer.attention(attn_in, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
    s = post(attn_out, s, post_a, comb_a)
    post_m, comb_m, mlp_in = pre(layer, s, sizes, "mlp")
    mlp_out = layer.mlp(mlp_in, modality_dispatcher)
    s = post(mlp_out, s, post_m, comb_m)
    return s.reshape(T, -1)
