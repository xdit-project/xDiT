"""FLUX.3's FlyDSL Q/K norm and RoPE writing a head group's Q/K/V straight into its SDMA send buffer."""

import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.rocm

fused = pytest.importorskip("xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl")
if importlib.util.find_spec("flydsl") is None or not torch.cuda.is_available():
    pytest.skip("requires FlyDSL on a ROCm device", allow_module_level=True)
if fused._arch(torch.empty(0, device="cuda")) not in fused.FP8_FORMATS:
    pytest.skip("the kernel is enabled on gfx950 and gfx942 only", allow_module_level=True)
FP8_DTYPE, FP8_MAX = fused.FP8_FORMATS[fused._arch(torch.empty(0, device="cuda"))]

from xfuser.core.distributed.sdma import ulysses  # noqa: E402
from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3AttnProcessor  # noqa: E402

HEAD_DIM = 128


def test_flydsl_loads():
    # Installed but not loadable (AITER without its FlyDSL kernels, say) must fail here, not skip.
    from xfuser.core.utils.aiter_imports import aiter_import_error
    from xfuser.model_executor.layers.flydsl_utils import _TENSOR_SHIM

    assert fused.has_flydsl(), f"FlyDSL is installed but does not load: {aiter_import_error(_TENSOR_SHIM)!r}"


def _inputs(seq_len, heads, *, row_pad=0, weight_dtype=torch.float32):
    torch.manual_seed(0)
    width = 3 * heads * HEAD_DIM
    qkv = torch.randn(1, seq_len, width + row_pad, device="cuda", dtype=torch.bfloat16) * 3
    qkv = qkv[..., :width]
    attn = SimpleNamespace(
        norm_q=torch.nn.RMSNorm(HEAD_DIM, eps=1e-6).to("cuda", weight_dtype),
        norm_k=torch.nn.RMSNorm(HEAD_DIM, eps=1e-6).to("cuda", weight_dtype),
    )
    with torch.no_grad():
        attn.norm_q.weight.copy_(torch.randn(HEAD_DIM) * 0.2 + 1)
        attn.norm_k.weight.copy_(torch.randn(HEAD_DIM) * 0.2 + 1)
    angles = (torch.rand(seq_len, HEAD_DIM // 2, device="cuda") * 50).repeat_interleave(2, dim=1)
    return qkv, attn, (angles.cos(), angles.sin())


def _reference(qkv, attn, rotary, world):
    # The model holds FLUX.3's QK norms in fp32 (diffusers' _keep_in_fp32_modules). A bf16 weight
    # upcasts exactly, and with an fp32 weight torch.rms_norm runs its fused kernel.
    attn = SimpleNamespace(norm_q=copy.deepcopy(attn.norm_q).float(), norm_k=copy.deepcopy(attn.norm_k).float())
    q, k, v = (x.unflatten(-1, (-1, HEAD_DIM)) for x in qkv.chunk(3, dim=-1))
    q, k, v = xFuserFlux3AttnProcessor._norm_rope(attn, q, k, v, rotary)
    return ulysses.pack_group([ulysses.pieces_from_grouped(x, world) for x in (q, k, v)])


def _pack(qkv, attn, rotary, world):
    return fused.qkv_norm_rope_pack(qkv, attn.norm_q, attn.norm_k, rotary, world=world, head_dim=HEAD_DIM)


@pytest.mark.parametrize(
    ("seq_len", "world", "heads_per_peer"),
    [
        pytest.param(4116, 4, 3, id="c2u4-2048-joint"),
        pytest.param(4096, 4, 3, id="c2u4-2048-image"),
        pytest.param(1029, 4, 3, id="odd-length"),
        pytest.param(7, 4, 3, id="short"),
        pytest.param(2058, 8, 2, id="u8-group-of-2"),
        pytest.param(2058, 8, 1, id="u8-group-of-1"),
        pytest.param(512, 2, 6, id="u2"),
    ],
)
@pytest.mark.parametrize("row_pad", [0, 256], ids=["contiguous-rows", "strided-rows"])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16], ids=["fp32-weight", "bf16-weight"])
def test_packed_group_matches_norm_rope_then_pack(seq_len, world, heads_per_peer, row_pad, weight_dtype):
    heads = world * heads_per_peer
    qkv, attn, rotary = _inputs(seq_len, heads, row_pad=row_pad, weight_dtype=weight_dtype)

    with torch.no_grad():
        want = _reference(qkv, attn, rotary, world)
        got = _pack(qkv, attn, rotary, world)

    assert got is not None and got.shape == want.shape and got.dtype == want.dtype
    got, want = got.view(world, 3, -1), want.view(world, 3, -1)
    # V is copied bit for bit; Q/K differ from the reference only in rounding (fp32 math, one bf16 round).
    assert torch.equal(got[:, 2], want[:, 2])
    torch.testing.assert_close(got[:, :2].float(), want[:, :2].float(), rtol=1.6e-2, atol=1e-3)
    mismatched = (got[:, :2] != want[:, :2]).float().mean().item()
    assert mismatched < 0.02, f"{mismatched:.4f} of Q/K elements differ"


def test_packed_group_under_torch_compile_matches_eager():
    qkv, attn, rotary = _inputs(4116, 12)

    def prologue(x):
        return _pack(x, attn, rotary, 4)

    with torch.no_grad():
        eager = prologue(qkv)
        compiled = torch.compile(prologue, fullgraph=True)(qkv)
    assert torch.equal(compiled, eager)


def _scales():
    # V (3 sigma wide) saturates at its scale.
    return tuple(torch.tensor([s], device="cuda") for s in (0.01, 0.012, 0.02))


def _quantized_reference(qkv, attn, rotary, world, scales):
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import fp8_comms

    q, k, v = (x.unflatten(-1, (-1, HEAD_DIM)) for x in qkv.chunk(3, dim=-1))
    q, k, v = xFuserFlux3AttnProcessor._norm_rope(attn, q, k, v, rotary)
    call = fp8_comms.Fp8CommsCall(*scales, scales[2])
    q, k, v = fp8_comms.quantize_inputs(q, k, v, call, AttentionBackendType.AITER_FP8)
    return ulysses.pack_group([ulysses.pieces_from_grouped(x, world) for x in (q, k, v)])


def _quant_pack(qkv, attn, rotary, world, scales, dtype=FP8_DTYPE):
    return fused.qkv_norm_rope_pack(
        qkv, attn.norm_q, attn.norm_k, rotary, world=world, head_dim=HEAD_DIM, scales=scales, fp8_dtype=dtype
    )


def _quantized_fp64(qkv, attn, rotary, world, scales):
    """The reference's math in fp64, clamped but not rounded to FP8."""
    from xfuser.core.attention.numerics import hadamard

    cos, sin = (t.double()[None, :, None, :] for t in rotary)
    out = []
    for x, norm, scale in zip(qkv.double().chunk(3, dim=-1), (attn.norm_q, attn.norm_k, None), scales):
        x = x.unflatten(-1, (-1, HEAD_DIM))
        if norm is not None:
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight.double()
            even, odd = x[..., 0::2], x[..., 1::2]
            x = torch.stack(
                (even * cos[..., 0::2] - odd * sin[..., 0::2], odd * cos[..., 1::2] + even * sin[..., 1::2]), -1
            ).flatten(-2)
            x = x @ hadamard.matrix(HEAD_DIM, str(x.device)).double()
        out.append((x / scale.double()).clamp(-FP8_MAX, FP8_MAX))
    return ulysses.pack_group([ulysses.pieces_from_grouped(x, world) for x in out])


@pytest.mark.parametrize(
    ("seq_len", "world", "heads_per_peer"),
    [
        pytest.param(4116, 4, 3, id="c2u4-2048-joint"),
        pytest.param(1029, 4, 3, id="odd-length"),
        pytest.param(7, 4, 3, id="short"),
        pytest.param(2058, 8, 1, id="u8-group-of-1"),
    ],
)
@pytest.mark.parametrize("row_pad", [0, 256], ids=["contiguous-rows", "strided-rows"])
def test_quantized_group_matches_norm_rope_quantize_then_pack(seq_len, world, heads_per_peer, row_pad):
    qkv, attn, rotary = _inputs(seq_len, world * heads_per_peer, row_pad=row_pad)
    scales = _scales()

    with torch.no_grad():
        want = _quantized_reference(qkv, attn, rotary, world, scales)
        exact = _quantized_fp64(qkv, attn, rotary, world, scales).view(world, 3, -1)
        got = _quant_pack(qkv, attn, rotary, world, scales)

    assert got is not None and got.shape == want.shape and got.dtype == want.dtype
    got, want = got.view(world, 3, -1).double(), want.view(world, 3, -1).double()
    assert got[:, 2].abs().max() == FP8_MAX
    # The kernel rounds once: within 0.6 of an FP8 step of fp64 (3 mantissa bits; below the
    # format's smallest normal the step stays that of the lowest binade).
    smallest = torch.finfo(FP8_DTYPE).smallest_normal
    step = 2 ** (torch.floor(torch.log2(exact.abs().clamp(min=smallest))) - 3)
    assert ((got - exact).abs() / step).max().item() < 0.6
    # V matches the reference but where the scale's reciprocal rounds; Q/K where its bf16 rotation does.
    v_mismatched = (got[:, 2] != want[:, 2]).double().mean().item()
    qk_mismatched = (got[:, :2] != want[:, :2]).double().mean().item()
    assert v_mismatched < 0.002 and qk_mismatched < 0.1, f"V {v_mismatched:.4f}, Q/K {qk_mismatched:.4f} differ"
    assert (got - exact).abs().mean() <= (want - exact).abs().mean()


def test_quantized_group_under_torch_compile_matches_eager():
    qkv, attn, rotary = _inputs(4116, 12)
    scales = _scales()

    def prologue(x):
        return _quant_pack(x, attn, rotary, 4, scales)

    with torch.no_grad():
        eager = prologue(qkv)
        compiled = torch.compile(prologue, fullgraph=True)(qkv)
    assert eager.dtype == FP8_DTYPE and torch.equal(compiled.view(torch.uint8), eager.view(torch.uint8))


def test_quantized_group_outside_the_envelope_returns_none():
    qkv, attn, rotary = _inputs(64, 12)
    scales = _scales()
    with torch.no_grad():
        other = next(dtype for dtype, _ in fused.FP8_FORMATS.values() if dtype != FP8_DTYPE)
        assert _quant_pack(qkv, attn, rotary, 4, scales, dtype=other) is None
        assert _quant_pack(qkv, attn, rotary, 4, tuple(s.double() for s in scales)) is None
        assert _quant_pack(qkv, attn, rotary, 4, scales[:2]) is None


def test_outside_the_envelope_returns_none():
    qkv, attn, rotary = _inputs(64, 12)
    with torch.no_grad():
        assert _pack(qkv.float(), attn, rotary, 4) is None
        assert _pack(qkv.expand(2, -1, -1), attn, rotary, 4) is None
        assert _pack(qkv, attn, None, 4) is None
        assert _pack(qkv, attn, tuple(t.double() for t in rotary), 4) is None
        assert _pack(qkv, attn, rotary, 5) is None
        mixed = SimpleNamespace(norm_q=attn.norm_q, norm_k=copy.deepcopy(attn.norm_k).to(torch.bfloat16))
        assert _pack(qkv, mixed, rotary, 4) is None
        fp16 = SimpleNamespace(norm_q=copy.deepcopy(attn.norm_q).half(), norm_k=copy.deepcopy(attn.norm_k).half())
        assert _pack(qkv, fp16, rotary, 4) is None
    assert _pack(qkv, attn, rotary, 4) is None  # grad enabled


def test_operands_the_loads_cannot_read_in_place_are_copied_first():
    qkv, attn, rotary = _inputs(64, 12)
    with torch.no_grad():
        want = _pack(qkv, attn, rotary, 4)
        # Rows not a whole number of 16-byte loads apart, then a start 2 bytes off.
        odd_rows = torch.zeros(1, 64, qkv.shape[-1] + 4, device="cuda", dtype=torch.bfloat16)
        odd_rows[..., : qkv.shape[-1]] = qkv
        shifted = torch.zeros(1, 64, qkv.shape[-1] + 8, device="cuda", dtype=torch.bfloat16)
        shifted[..., 1 : 1 + qkv.shape[-1]] = qkv
        tables = []
        for t in rotary:
            flat = torch.zeros(t.numel() + 1, device="cuda")
            flat[1:] = t.flatten()
            tables.append(flat[1:].view_as(t))
        for got in (
            _pack(odd_rows[..., : qkv.shape[-1]], attn, rotary, 4),
            _pack(shifted[..., 1 : 1 + qkv.shape[-1]], attn, rotary, 4),
            _pack(qkv, attn, tuple(tables), 4),
        ):
            assert got is not None and torch.equal(got, want)
