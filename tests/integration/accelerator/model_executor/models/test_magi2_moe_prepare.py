"""MAGI-2's multi-head MoE on AITER's one-stage fused MoE (magi2/rocm/moe.py): weight mapping and release."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.rocm

E, D, INTER, H, K = 32, 256, 1280, 3, 6  # experts per head, head dim, expert dim, heads, top-k


@pytest.fixture(scope="module", autouse=True)
def _gfx950_with_kernels():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip("requires gfx950")
    from xfuser.model_executor.models.magi2.rocm import moe

    if not moe.available():
        pytest.skip("requires an AITER with the one-stage fused MoE (aiter.ops.flydsl.fused_moe_onestage)")


def _module():
    g = torch.Generator(device="cuda").manual_seed(0)
    n = H * E
    w = SimpleNamespace(
        W_gate=torch.nn.Parameter((torch.randn(n, D, INTER, device="cuda", generator=g) * D**-0.5).bfloat16()),
        W_up=torch.nn.Parameter((torch.randn(n, D, INTER, device="cuda", generator=g) * D**-0.5).bfloat16()),
        W_down=torch.nn.Parameter((torch.randn(n, INTER, D, device="cuda", generator=g) * INTER**-0.5).bfloat16()),
        num_experts=E,
    )
    return w, {k: getattr(w, k).detach().clone() for k in ("W_gate", "W_up", "W_down")}


def _reference(x_heads, w, probs, idx):
    """MAGI-2's multi-head MoE straight from its own layout: head h's experts are h*E .. h*E+E-1."""
    S = x_heads.shape[0]
    out = torch.zeros(S, H, D, device="cuda")
    for h in range(H):
        for k in range(K):
            e = idx[h, :, k] + h * E
            x = x_heads[:, h].float()
            g = torch.einsum("sd,sdi->si", x, w["W_gate"][e].float()).clamp(max=7.0)
            u = torch.einsum("sd,sdi->si", x, w["W_up"][e].float()).clamp(-7.0, 7.0)
            act = (g * torch.sigmoid(1.702 * g) * (u + 1.0)).bfloat16().float()
            out[:, h] += probs[h, :, k, None] * torch.einsum("si,sid->sd", act, w["W_down"][e].float())
    return out


@pytest.mark.parametrize("fmt", ["bf16", "mxfp8", "mxfp6"])
def test_fused_mh_moe_maps_magi2_weights_and_releases_bf16(monkeypatch, fmt):
    from xfuser.model_executor.models.magi2.rocm import moe

    monkeypatch.setattr(moe, "expert_format", lambda: fmt)
    module, w = _module()
    S = 300
    torch.manual_seed(1)
    x_heads = torch.randn(S, H, D, device="cuda").bfloat16()
    idx = torch.rand(H, S, E, device="cuda").topk(K, dim=-1).indices  # per-head expert ids [H, S, K]
    probs = torch.rand(H, S, K, device="cuda")
    probs = probs / probs.sum(-1, keepdim=True)

    out = moe.fused_mh_moe(module, x_heads, probs, idx)
    assert module._fused.fmt == fmt
    assert all(getattr(module, n).numel() == 0 for n in ("W_gate", "W_up", "W_down")), "bf16 weights not released"
    ref = _reference(x_heads, w, probs, idx)
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    # bf16 pins the weight mapping (wrong gate/up order, transposes or head offsets give O(1) errors). The MX
    # formats' own numerics are checked exactly against a fake-quant reference in AITER's op test; here they
    # only have to run on the same mapping and stay near the exact result.
    assert rel < (1e-2 if fmt == "bf16" else 0.3), f"{fmt}: relative error {rel:.4f}"
    # prepared weights are kept; the scatter is a bf16 atomic add, so a rerun matches to rounding, not bitwise
    again = moe.fused_mh_moe(module, x_heads, probs, idx)
    assert ((again.float() - out.float()).norm() / out.float().norm()).item() < 1e-2
