"""MAGI-2 multi-head MoE on AITER's one-stage fused MoE (aiter.ops.flydsl.fused_moe_onestage), with bf16, MXFP8
or MXFP6 experts per --gemm_quantization (rocm/options.py), and its weight prep.

Each (token, head) row of d_head=256 is routed to top-k of its head's experts; flattening the expert id to
``head * num_experts + expert`` turns the multi-head MoE into a standard MoE over H * E small experts, which the
one-stage kernel runs with both GEMMs in one workgroup. SwiGLU7 is gpt-oss's clamped SwiGLU (alpha 1.702,
limit 7, +1 on the linear half), AITER's ActivationType.Swiglu.

The expert weights are converted once, at load, to the kernel's layout (MAGI-2's W_gate / W_up [E, D, I] and
W_down [E, I, D] become AITER's w1 [E, 2I, D], gate rows first, and w2 [E, D, I]) and the bf16 parameters are
released. Without the AITER op (backend() == "triton") the vendored Triton MoE runs.
"""

import functools

import torch

SWIGLU_LIMIT = 7.0


@functools.cache
def available() -> bool:
    """Whether the installed AITER has the one-stage fused MoE."""
    import importlib.util

    try:
        return importlib.util.find_spec("aiter.ops.flydsl.fused_moe_onestage") is not None
    except ImportError:
        return False


def backend() -> str:
    """ "fused" (AITER's one-stage MoE, with the fused router) or "triton" (the vendored reference kernel)."""
    from xfuser.model_executor.models.magi2.rocm import options

    return "fused" if options.get().fused_kernels and available() else "triton"


def expert_format() -> str:
    """ "bf16", or under --gemm_quantization fp6 the MX format of options.moe_format ("mxfp6" or "mxfp8")."""
    from xfuser.model_executor.models.magi2.rocm import options

    o = options.get()
    return o.moe_format if o.quant("moe_experts") else "bf16"


def prepare(moe) -> None:
    """The layer's experts in the kernel's layout (once); the bf16 parameters are released after."""
    if getattr(moe, "_fused", None) is not None:
        return
    from aiter.ops.flydsl.fused_moe_onestage import prepare_fused_moe_onestage_weights

    with torch.no_grad():
        w1 = torch.cat([moe.W_gate.transpose(1, 2), moe.W_up.transpose(1, 2)], dim=1)
        w2 = moe.W_down.transpose(1, 2)
        moe._fused = prepare_fused_moe_onestage_weights(w1, w2, fmt=expert_format())
        del w1, w2
        for name in ("W_gate", "W_up", "W_down"):
            w = getattr(moe, name)
            w.data = torch.empty(0, dtype=w.dtype, device=w.device)
    torch.cuda.empty_cache()


def _flat_routes(moe, x_heads, topk_probs, topk_indices):
    """(topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K]); already flat when the fused
    router produced them."""
    if topk_indices.dim() == 2:
        return topk_indices, topk_probs
    S, H, _ = x_heads.shape
    K = topk_indices.shape[-1]
    head_base = torch.arange(H, device=x_heads.device, dtype=topk_indices.dtype).view(H, 1, 1) * moe.num_experts
    topk_ids = (topk_indices + head_base).permute(1, 0, 2).reshape(S * H, K).to(torch.int32)
    topk_w = topk_probs.permute(1, 0, 2).reshape(S * H, K).float().contiguous()
    return topk_ids, topk_w


def fused_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """x_heads [S, H, D] -> [S, H, D]: the routed-expert sum on AITER's one-stage fused MoE."""
    from aiter.ops.flydsl.fused_moe_onestage import flydsl_fused_moe_onestage

    prepare(moe)
    S, H, D = x_heads.shape
    topk_ids, topk_w = _flat_routes(moe, x_heads, topk_probs, topk_indices)
    out = flydsl_fused_moe_onestage(
        x_heads.reshape(S * H, D).contiguous(), moe._fused, topk_w, topk_ids, swiglu_limit=SWIGLU_LIMIT
    )
    return out.view(S, H, D)
