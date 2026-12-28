"""Which FLUX.3 blocks take their FP8 input from one LayerNorm-modulate-quantize kernel, and what they compute.

On the CPU, AITER's quantization and GEMM and the kernel are replaced by torch ops: the kernel by the block's own
eager LayerNorm and modulation followed by the replaced quantization. A block on the kernel then computes what the
stock block computes, so the outputs match bit for bit when the codes reach the right projections in the right
row order.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# The real check, kept before the fixture replaces it.
_is_compiling = torch.compiler.is_compiling

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

from xfuser.model_executor.layers import fp8_per_token_linear, fp8_per_token_ln_modulate, usp_sdma  # noqa: E402

TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 2,
    "num_single_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
    "flow_map": False,
}
TEXT_LEN, IMAGE_GRID = 5, (2, 3)
FP8 = torch.float8_e4m3fn


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _inputs():
    generator = torch.Generator().manual_seed(0)
    image_len = IMAGE_GRID[0] * IMAGE_GRID[1]
    return {
        "hidden_states": torch.randn(1, image_len, 8, generator=generator, dtype=torch.bfloat16),
        "encoder_hidden_states": torch.randn(1, TEXT_LEN, 12, generator=generator, dtype=torch.bfloat16),
        "timestep": torch.tensor([0.7], dtype=torch.bfloat16),
        "img_ids": _ids(*IMAGE_GRID),
        "txt_ids": torch.stack([torch.zeros(TEXT_LEN)] * 3 + [torch.arange(TEXT_LEN).float()], dim=-1),
    }


def _quantize(x, quant_dtype):
    """Per-row FP8 codes and scales in torch ops, standing in for AITER's."""
    scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    return (x.float() / scale).to(quant_dtype), scale


def _hipb_mm(x_fp8, weight_t, *, solution_index, out_dtype, scaleA, scaleB):
    return ((x_fp8.float() * scaleA) @ (weight_t.float() * scaleB)).to(out_dtype)


def _kernel(x, shift, scale, text=None, *, eps, fp_fusion, out=None):
    """The block's eager LayerNorm and modulation of each segment, text first, then the quantization; written into
    ``out`` when given, as the kernel writes."""

    def segment(rows, shift, scale):
        normed = nn.functional.layer_norm(rows, (rows.shape[-1],), None, None, eps)
        return ((1 + scale) * normed + shift).reshape(-1, rows.shape[-1])

    rows = [segment(*text)] if text is not None else []
    codes, scales = _quantize(torch.cat([*rows, segment(x, shift, scale)]), FP8)
    if out is None:
        return codes, scales
    out[0].copy_(codes)
    out[1].copy_(scales)
    return out


def _per_token(linear):
    """``linear`` as a per-token FP8 linear holding host tensors."""
    layer = fp8_per_token_linear.xFuserFP8PerTokenLinear(
        linear.in_features, linear.out_features, bias=False, device="meta", dtype=torch.bfloat16
    )
    weight_fp8, scale = _quantize(linear.weight.detach(), FP8)
    layer.weight_fp8 = nn.Parameter(weight_fp8, requires_grad=False)
    layer.register_buffer("weight_scale", scale.reshape(1, -1))
    return layer


def _usp(query, key, value, **kwargs):
    return nn.functional.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def flux3(monkeypatch):
    """A tiny FLUX.3 transformer on one rank whose block linears are per-token FP8, with AITER and the kernel
    replaced; ``calls`` counts the kernel's and the stock quantization's calls."""
    calls = {"kernel": 0, "quantize": 0}

    def kernel(*args, **kwargs):
        calls["kernel"] += 1
        return _kernel(*args, **kwargs)

    def quantize(*args, **kwargs):
        calls["quantize"] += 1
        return _quantize(*args, **kwargs)

    runtime = SimpleNamespace(get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "USP", _usp)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_hipblaslt", lambda: SimpleNamespace(hipb_mm=_hipb_mm))
    monkeypatch.setattr(fp8_per_token_ln_modulate, "ln_modulate_fp8", kernel)
    monkeypatch.setattr(fp8_per_token_ln_modulate, "probe_reason", lambda k, eps, device, options: None)
    # The blocks take the kernel only while torch.compile traces them; here they run eagerly as if traced.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    torch.manual_seed(0)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).to(torch.bfloat16).eval()
    for blocks in transformer_flux3.flux3_block_lists(wrapper):
        for block in blocks:
            attn, ff = block.attn, block.ff
            for owner, name in ((attn, "to_q"), (attn, "to_k"), (attn, "to_v"), (ff, "linear_in"), (ff, "linear_out")):
                setattr(owner, name, _per_token(getattr(owner, name)))
            attn.to_out[0] = _per_token(attn.to_out[0])
    return wrapper, calls


def _blocks(wrapper):
    return [block for blocks in transformer_flux3.flux3_block_lists(wrapper) for block in blocks]


@torch.no_grad()
def test_blocks_on_the_kernel_give_the_stock_blocks_output(flux3):
    wrapper, calls = flux3
    taken = copy.deepcopy(wrapper)
    blocks = _blocks(taken)

    expected = wrapper(**_inputs()).sample
    # 6 blocks run (the reference-image mode's 2 do not), each quantizing for its 6 projections.
    assert calls == {"kernel": 0, "quantize": 6 * 6}

    assert transformer_flux3.use_fp8_input_kernel(blocks) == (8, None)
    calls.update(kernel=0, quantize=0)
    actual = taken(**_inputs()).sample

    # One kernel per block; the attention's output and down projections quantize their own inputs.
    assert calls == {"kernel": 6, "quantize": 2 * 6}
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _joint_args(text_rows, rows):
    generator = torch.Generator().manual_seed(1)

    def segment(n):
        mod = torch.randn(1, 1, 96, generator=generator, dtype=torch.bfloat16)
        return torch.randn(1, n, 32, generator=generator, dtype=torch.bfloat16), mod.expand(-1, n, -1)

    (text, text_mod), (content, mod) = segment(text_rows), segment(rows)
    return content, text, mod, text_mod, (torch.ones(text_rows + rows, 16), torch.zeros(text_rows + rows, 16))


@pytest.mark.parametrize(("text_rows", "rows"), [(2, 4), (0, 4), (4, 0)])
@torch.no_grad()
def test_a_compiled_joint_block_takes_the_kernel_for_any_chunk_of_the_sequence(flux3, monkeypatch, text_rows, rows):
    """A rank's chunk of [text, image] may hold rows of both, or of one. The graph holds the kernel's op, which
    writes into tensors it allocates, without a break."""
    monkeypatch.setattr(torch.compiler, "is_compiling", _is_compiling)
    wrapper, calls = flux3
    block = wrapper.single_transformer_blocks[0]
    args = _joint_args(text_rows, rows)

    def run():
        torch._dynamo.reset()
        calls.update(kernel=0, quantize=0)
        return torch.compile(block, backend="aot_eager", fullgraph=True)(*args)

    expected = run()
    assert calls == {"kernel": 0, "quantize": 6}
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    actual = run()
    assert calls == {"kernel": 1, "quantize": 2}
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))


def _beside_the_exchange(blocks, monkeypatch, calls):
    """Set ``blocks`` up as `usp_sdma.prepare` does under --ulysses_sdma_overlap_qkv, with the exchange replaced:
    `grouped_qkv_attention` attends on one process, in one head group. ``calls`` records of each call whether the
    feed-forward ran beside it and whether it took codes."""

    def grouped(attn, hidden_states, norm_rope, *, beside=None, x_scale=None, **kwargs):
        calls.append((beside is not None, x_scale is not None))
        projections = (m(hidden_states, x_scale) for m in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = norm_rope(*(x.unflatten(-1, (attn.heads, -1)) for x in projections))
        out = _usp(*(x.transpose(1, 2) for x in (q, k, v)))
        if beside is None:
            return out
        module, x = beside(torch.empty(0))
        return out, module(x)

    monkeypatch.setattr(usp_sdma, "grouped_qkv_attention", grouped)
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)
    for block in blocks:
        block.attn.processor.__class__ = transformer_flux3.xFuserFlux3SdmaAttnProcessor
        block.attn._xfuser_sdma_qkv_layout = (1, ((2,),), 16)
        assert transformer_flux3._feed_forward_beside_attention(block)


@torch.no_grad()
def test_blocks_on_the_kernel_hand_its_codes_to_the_grouped_exchange(flux3, monkeypatch):
    """The codes serve every head group's GEMM and the gate-up GEMM beside the exchange."""
    wrapper, calls = flux3
    taken = copy.deepcopy(wrapper)
    exchanges = []
    for model in (wrapper, taken):
        _beside_the_exchange(_blocks(model), monkeypatch, exchanges)
    assert transformer_flux3.use_fp8_input_kernel(_blocks(taken)) == (8, None)

    expected = wrapper(**_inputs()).sample
    assert exchanges == [(True, False)] * 6
    exchanges.clear()
    calls.update(kernel=0, quantize=0)
    actual = taken(**_inputs()).sample

    assert exchanges == [(True, True)] * 6
    assert calls == {"kernel": 6, "quantize": 2 * 6}
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("case", ["eager", "modulation", "batch", "fp32"])
@torch.no_grad()
def test_a_call_the_kernel_cannot_serve_runs_as_without_it(flux3, monkeypatch, case):
    wrapper, calls = flux3
    block = wrapper.mode_blocks["image"][0]
    stock = copy.deepcopy(block)
    exchanges = []
    _beside_the_exchange([stock, block], monkeypatch, exchanges)
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    rows, _, mod, _, rotary = _joint_args(0, 4)
    if case == "eager":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    elif case == "modulation":
        mod = torch.cat([mod[:, :2], mod[:, 2:] + 1], dim=1)
    elif case == "batch":
        rows, mod = rows.expand(2, -1, -1), mod.expand(2, -1, -1)
    else:
        rows, mod = rows.float(), mod.float()

    assert torch.equal(block(rows, mod, rotary), stock(rows, mod, rotary))
    assert calls["kernel"] == 0
    assert exchanges == [(True, False)] * 2


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda b: setattr(b.attn, "to_v", nn.Linear(32, 32, bias=False)),
            "its Q, K, V and gate-up projections are not per-token FP8 linears",
        ),
        (
            lambda b: b.ff.register_forward_pre_hook(lambda module, args: None),
            "it, its attention or its feed-forward has a hook",
        ),
        (
            lambda b: setattr(
                b.ff.linear_in,
                "weight_fp8",
                nn.Parameter(b.ff.linear_in.weight_fp8.to(torch.float8_e5m2), requires_grad=False),
            ),
            "its FP8 weights are not torch.float8_e4m3fn",
        ),
        # As FSDP2's fully_shard does.
        (lambda b: setattr(b, "__class__", type("Sharded", (type(b),), {})), "not a FLUX.3 block of diffusers"),
    ],
    ids=["bf16-linear", "hook", "fp8-dtype", "subclass"],
)
def test_a_block_the_kernel_cannot_serve_keeps_its_forward(flux3, change, reason):
    wrapper, _ = flux3
    block, other = wrapper.mode_blocks["image"]
    change(block)

    assert transformer_flux3.use_fp8_input_kernel([block, other]) == (1, reason)
    assert "forward" not in vars(block) and "forward" in vars(other)


def test_the_kernel_is_checked_and_run_with_the_transformers_compile_options(flux3, monkeypatch):
    """Where it does not give the stock path's bits, every block keeps its forward."""
    wrapper, _ = flux3
    blocks, options, checked = _blocks(wrapper), {"deterministic": True}, []
    module = fp8_per_token_ln_modulate
    monkeypatch.setattr(module, "contracts", lambda options: not options)
    monkeypatch.setattr(module, "probe_reason", lambda k, eps, device, options: checked.append(options) or "it differs")
    assert transformer_flux3.use_fp8_input_kernel(blocks, options) == (0, "it differs")
    assert all("forward" not in vars(block) for block in blocks)

    monkeypatch.setattr(module, "probe_reason", lambda k, eps, device, options: checked.append(options))
    assert transformer_flux3.use_fp8_input_kernel(blocks, options) == (8, None)
    assert checked == [options] * 2, "once for the transformer, whose blocks have one width"
    seen = []
    kernel = module.ln_modulate_fp8
    monkeypatch.setattr(module, "ln_modulate_fp8", lambda *a, **kw: seen.append(kw["fp_fusion"]) or kernel(*a, **kw))
    with torch.no_grad():
        wrapper(**_inputs())
    assert seen == [False] * 6


@pytest.mark.parametrize(
    ("k", "device", "reason"),
    [
        (8192, "cuda", "width 8192 is above 4096, two chunks of 2048"),
        # Weights offloaded to the host, or by accelerate's sequential offload.
        (3072, "cpu", "the weights are not on a GPU"),
        (3072, "meta", "the weights are not on a GPU"),
    ],
)
def test_the_check_refuses_other_widths_and_offloaded_weights(monkeypatch, k, device, reason):
    monkeypatch.setattr(torch.version, "hip", "7.18")
    monkeypatch.setattr(fp8_per_token_ln_modulate, "triton", object())
    assert fp8_per_token_ln_modulate.probe_reason(k, 1e-6, torch.device(device), None) == reason
