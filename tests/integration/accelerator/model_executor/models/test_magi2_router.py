"""MAGI-2's fused FlyDSL MoE router (magi2/rocm/flydsl_router.py) against fp32 torch, over token counts that exercise
its workgroup tiers: every row written, the same top-K experts and weights."""

import pytest
import torch

pytestmark = pytest.mark.rocm

E, D, K, SCALE = 256, 256, 6, 2.5  # experts per head, head dim, top-K, route scale (MAGI-2-preview's MoE)


@pytest.fixture(scope="module", autouse=True)
def _gfx950_with_flydsl():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip("requires gfx950")
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")


def _reference(x, gate, bias):
    """ids [S*H, K] (flattened head*expert, row s*H + h) and weights, as route() documents them."""
    S, H, _ = x.shape
    score = torch.sigmoid(torch.einsum("shd,hed->she", x.float(), gate))
    chosen = (score + bias).topk(K, dim=-1).indices  # [S, H, K]
    w = score.gather(-1, chosen)
    w = w / w.sum(-1, keepdim=True) * SCALE
    ids = chosen + (torch.arange(H, device=x.device) * E)[None, :, None]
    return ids.reshape(S * H, K).int(), w.reshape(S * H, K)


@pytest.mark.parametrize(
    ("S", "H"),
    [
        (17, 3),
        (333, 1),
        (4096, 3),
        (20000, 3),
        (32704, 3),  # big workgroups past the last row by 64: rows unwritten before the full-block count
        (32768, 3),
        (57840, 3),  # one MAGI-2-preview call (512x896, EP 4)
        (65472, 3),  # 448x576 on 4 GPUs
    ],
)
def test_router_matches_torch_and_writes_every_row(S, H):
    from xfuser.model_executor.models.magi2.rocm import flydsl_router

    g = torch.Generator(device="cuda").manual_seed(S * 7 + H)
    x = torch.randn(S, H, D, device="cuda", generator=g).bfloat16()
    gate = torch.randn(H, E, D, device="cuda", generator=g) * D**-0.5
    bias = torch.randn(H, E, device="cuda", generator=g) * 0.05
    ids = torch.full((S * H, K), -1, dtype=torch.int32, device="cuda")
    w = torch.full((S * H, K), float("nan"), dtype=torch.float32, device="cuda")

    flydsl_router.route(x, gate, bias, K, SCALE, ids=ids, w=w)
    ref_ids, ref_w = _reference(x, gate, bias)

    unwritten = ((ids < 0).any(1) | ~torch.isfinite(w).all(1)).sum().item()
    assert unwritten == 0, f"{unwritten} of {S * H} rows unwritten"
    head = (torch.arange(S * H, device="cuda") % H)[:, None]
    assert ((ids >= head * E) & (ids < (head + 1) * E)).all(), "an expert id outside its head's range"
    # Logits are exact up to summation order, so only near-ties may pick a different expert.
    same = (ids.sort(1).values == ref_ids.sort(1).values).all(1)
    assert (~same).sum().item() <= max(2, S * H // 1000), f"{(~same).sum().item()} rows chose other experts"
    # Where the experts agree, so do the weights (compared in expert order).
    order, ref_order = ids[same].argsort(1), ref_ids[same].argsort(1)
    torch.testing.assert_close(w[same].gather(1, order), ref_w[same].gather(1, ref_order), rtol=1e-4, atol=1e-5)
