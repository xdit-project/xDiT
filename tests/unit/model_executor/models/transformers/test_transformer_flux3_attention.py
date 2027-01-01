"""What each FLUX.3 attention stage hands the attention layer.

The text stage attends the prompt alone, too few KV blocks for a backend that selects blocks, so it
runs on the cross-attention backend. The joint stage marks the prompt's keys and rows exact for
such a backend, with one mask tensor per shape. Each forward advances the per-step schedules once.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 1,
    "num_single_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
    "flow_map": False,
}
TEXT_LEN, IMAGE_GRID = 5, (2, 3)


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _inputs(text_len=TEXT_LEN):
    generator = torch.Generator().manual_seed(0)
    image_len = IMAGE_GRID[0] * IMAGE_GRID[1]
    return {
        "hidden_states": torch.randn(1, image_len, 8, generator=generator),
        "encoder_hidden_states": torch.randn(1, text_len, 12, generator=generator),
        "timestep": torch.tensor([0.7]),
        "img_ids": _ids(*IMAGE_GRID),
        "txt_ids": torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1),
    }


def test_each_stage_gets_its_backend_and_the_joint_stage_marks_the_prompt(monkeypatch):
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY, AttentionBackendType

    steps = []
    runtime = SimpleNamespace(
        get_cross_attention_backend=lambda: AttentionBackendType.AITER,
        increment_step_counter=lambda: steps.append(True),
    )
    calls = []

    def usp(query, key, value, *, attn_layer=None, backend=None, attention_kwargs=None, **kwargs):
        calls.append((attn_layer, backend, attention_kwargs))
        return query

    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "USP", usp)
    # One rank and no pad: gathering is the identity, and there is no process group to ask.
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).eval()

    # Sequential CFG: the prompt and the shorter negative prompt alternate.
    with torch.no_grad():
        for text_len in (TEXT_LEN, TEXT_LEN - 2, TEXT_LEN, TEXT_LEN - 2):
            wrapper(**_inputs(text_len))

    assert len(steps) == 4, "one step per forward"
    text = {id(block.attn) for block in wrapper.txt_mode_blocks}
    joint = {id(block.attn) for block in wrapper.single_transformer_blocks}
    first_forward = calls[: len(calls) // 4]
    for attn, backend, kwargs in first_forward:
        if id(attn) in text:
            assert backend is AttentionBackendType.AITER, "the text stage runs on the cross-attention backend"
        else:
            assert backend is None, "the other stages run on the selected backend"
        if id(attn) in joint:
            exact = kwargs[EXACT_KV_TOKENS_KEY]
            expected = torch.zeros(TEXT_LEN + IMAGE_GRID[0] * IMAGE_GRID[1], dtype=torch.bool)
            expected[:TEXT_LEN] = True
            assert torch.equal(exact, expected), "the prompt's keys, and only those, are exact"
            assert torch.equal(kwargs[EXACT_Q_TOKENS_KEY], expected), "and so are the prompt's own rows"
        else:
            assert kwargs is None or (
                kwargs.get(EXACT_KV_TOKENS_KEY) is None and kwargs.get(EXACT_Q_TOKENS_KEY) is None
            )
    assert {id(attn) for attn, _, _ in first_forward} >= text | joint
    # The compiled joint blocks capture CUDA graphs that read the mask as a static input.
    masks = {}
    for attn, _, kwargs in calls:
        if id(attn) in joint:
            mask = kwargs[EXACT_KV_TOKENS_KEY]
            masks.setdefault(int(mask.sum()), set()).add(id(mask))
    assert set(masks) == {TEXT_LEN, TEXT_LEN - 2}
    assert all(len(ids) == 1 for ids in masks.values()), "each shape keeps one mask tensor across forwards"


def test_the_sdma_path_exchanges_over_the_ulysses_group_of_the_sp_group(monkeypatch):
    """xDiT makes its groups after the transformer module loads; the SDMA path must use them."""
    from xfuser.core.distributed import parallel_state

    group = object()
    monkeypatch.setattr(parallel_state, "_SP", SimpleNamespace(ulysses_group=group))
    groups = []

    def grouped_qkv_attention(
        attn,
        hidden_states,
        norm_rope,
        *,
        backend,
        attention_kwargs,
        group,
        pack=None,
        quant_pack=None,
        beside=None,
        x_scale=None,
    ):
        groups.append(group)
        return torch.zeros(1, 2, 3, 4)

    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped_qkv_attention)
    attn = SimpleNamespace(to_out=[nn.Identity(), nn.Identity()])

    output = transformer_flux3.xFuserFlux3SdmaAttnProcessor()(attn, torch.zeros(1, 3, 8))

    assert groups == [group]
    assert output.shape == (1, 3, 8)


def _sdma_blocks():
    """A mode block and a joint block whose attention `prepare` set up to project Q/K/V per head
    group: the SDMA processor, and the layout mark it leaves (a stand-in, nothing reads it here)."""
    from diffusers.models.transformers.transformer_flux3 import Flux3ModeTransformerBlock, Flux3SingleTransformerBlock

    torch.manual_seed(0)
    blocks = Flux3ModeTransformerBlock(32, 2, 16).eval(), Flux3SingleTransformerBlock(32, 2, 16).eval()
    for block in blocks:
        block.attn.processor = transformer_flux3.xFuserFlux3SdmaAttnProcessor()
        block.attn._xfuser_sdma_qkv_layout = (2, ((1,),), 16)
    return blocks


def _grouped_in_one_piece(calls):
    """`grouped_qkv_attention` on one process: USP's [b, H, s, d] attention output, and with
    `beside` the output of the module it names as well; `calls` records whether it had one."""

    def grouped(attn, hidden_states, norm_rope, *, beside=None, **kwargs):
        q, k, v = (m(hidden_states).unflatten(-1, (attn.heads, -1)) for m in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = norm_rope(q, k, v)
        out = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
        calls.append(beside is not None)
        if beside is None:
            return out
        module, x = beside(torch.empty(0))
        return out, module(x)

    return grouped


def test_set_up_blocks_compute_what_diffusers_blocks_do(monkeypatch):
    """The forwards bound in `prepare` are diffusers' with the feed-forward issued beside the attention."""
    calls = []
    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", _grouped_in_one_piece(calls))
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)
    mode, joint = _sdma_blocks()
    generator = torch.Generator().manual_seed(1)
    image, text = torch.randn(1, 6, 32, generator=generator), torch.randn(1, 3, 32, generator=generator)
    mod, text_mod = torch.randn(1, 1, 96, generator=generator), torch.randn(1, 1, 96, generator=generator)
    rotary = {
        rows: (torch.randn(rows, 16, generator=generator), torch.randn(rows, 16, generator=generator))
        for rows in (6, 9)
    }

    def run(forward_mode, forward_joint):
        with torch.no_grad():
            return (
                forward_mode(image, mod, rotary[6]),
                *forward_joint(
                    hidden_states=image,
                    encoder_hidden_states=text,
                    temb_mod=mod,
                    temb_mod_context=text_mod,
                    image_rotary_emb=rotary[9],
                ),
            )

    expected = run(mode, joint)
    assert calls == [False, False]
    assert transformer_flux3._feed_forward_beside_attention(mode)
    assert transformer_flux3._feed_forward_beside_attention(joint)
    calls.clear()
    actual = run(mode, joint)
    assert calls == [True, True], "each block hands its feed-forward to the grouped path"
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


_HOOKS = {
    "a hook on the linear": lambda ff: ff.linear_in.register_forward_hook(_no_hook),
    "a pre-hook on the linear": lambda ff: ff.linear_in.register_forward_pre_hook(_no_hook),
    "a wrapped forward of the linear": lambda ff: setattr(ff.linear_in, "forward", ff.linear_in.forward),
    "a hook on the activation": lambda ff: ff.act_fn.register_forward_hook(_no_hook),
    "a hook inside the activation": lambda ff: ff.act_fn.gate_fn.register_forward_hook(_no_hook),
    "another linear": lambda ff: setattr(ff, "linear_in", copy.copy(ff.linear_in)),
    "another activation": lambda ff: setattr(ff, "act_fn", copy.copy(ff.act_fn)),
}


@pytest.mark.parametrize("hooked", [None, *_HOOKS])
def test_a_set_up_block_runs_its_fp8_gate_up_and_swiglu_in_one_launch(monkeypatch, hooked):
    """The launch replaces the linear and the activation after it, unless something hooks or replaces one of them."""
    from xfuser.model_executor.layers import fp8_per_token_linear as fp8

    launches = []

    def gemm(x, weight, x_scale, weight_scale, swiglu=False):
        launches.append(swiglu)
        out = x.float() @ weight.float().t() * weight_scale
        if swiglu:
            gate, up = out.chunk(2, dim=-1)
            out = torch.nn.functional.silu(gate) * up
        return out.bfloat16()

    monkeypatch.setattr(fp8, "_hipblaslt", lambda: None)
    monkeypatch.setattr(fp8, "_quantize_rows", lambda: lambda x, quant_dtype: (x, None))
    monkeypatch.setattr(fp8, "_four_wave_gemm", lambda: gemm)
    monkeypatch.setattr(fp8, "takes_four_waves", lambda rows, weight: True)
    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", _grouped_in_one_piece([]))
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)
    block, _ = _sdma_blocks()
    block.bfloat16()
    linear = block.ff.linear_in
    quantized = fp8.xFuserFP8PerTokenLinear(linear.in_features, linear.out_features, bias=False)
    quantized.weight_fp8 = nn.Parameter(linear.weight.detach(), requires_grad=False)
    quantized.register_buffer("weight_scale", torch.rand(1, linear.out_features) + 0.5)
    block.ff.linear_in = quantized
    generator = torch.Generator().manual_seed(1)
    x, mod = (torch.randn(1, *shape, generator=generator).bfloat16() for shape in ((6, 32), (1, 96)))
    rotary = (torch.randn(6, 16, generator=generator), torch.randn(6, 16, generator=generator))
    with torch.no_grad():
        expected = type(block).forward(block, x, mod, rotary)
        assert transformer_flux3._feed_forward_beside_attention(block)
        if hooked:
            _HOOKS[hooked](block.ff)
        launches.clear()
        actual = block(x, mod, rotary)
    assert launches == [hooked is None]
    # The launch keeps the product in float32 up to the SwiGLU; the linear rounds it to bf16 first.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def _no_hook(*args):
    return None


# Each a change after which `prepare` leaves the block's own forward, and why.
_REFUSALS = {
    "base processor": lambda b: setattr(b.attn, "processor", transformer_flux3.xFuserFlux3AttnProcessor()),
    "no grouped layout": lambda b: delattr(b.attn, "_xfuser_sdma_qkv_layout"),
    "attention forward hook": lambda b: b.attn.register_forward_hook(_no_hook),
    "attention pre-hook": lambda b: b.attn.register_forward_pre_hook(_no_hook),
    "feed-forward forward hook": lambda b: b.ff.register_forward_hook(_no_hook),
    "feed-forward pre-hook": lambda b: b.ff.register_forward_pre_hook(_no_hook),
    # Diffusers' HookRegistry and accelerate's add_hook_to_module wrap a module's forward.
    "diffusers hook on the block": lambda b: setattr(b, "_diffusers_hook", object()),
    "accelerate hook on the attention": lambda b: setattr(b.attn, "_hf_hook", object()),
    "diffusers hook on the feed-forward": lambda b: setattr(b.ff, "_diffusers_hook", object()),
    "other feed-forward": lambda b: setattr(b.ff, "__class__", type("OtherFeedForward", (type(b.ff),), {})),
}


@pytest.mark.parametrize("change", list(_REFUSALS))
def test_a_block_keeps_its_forward_unless_its_attention_is_grouped_and_nothing_hooks_it(change):
    """The bound forward calls the processor and the feed-forward's parts itself."""
    block, _ = _sdma_blocks()
    _REFUSALS[change](block)
    assert not transformer_flux3._feed_forward_beside_attention(block)
    assert "forward" not in vars(block)


@pytest.mark.parametrize("call", ["local", "declined"])
def test_set_up_blocks_run_other_calls_as_diffusers_does(monkeypatch, call):
    """A local call (the text stage, whole on every rank) never tries the grouped path, and a call
    it declines tries it once: both then run the attention, then the feed-forward."""
    order, attempts = [], []

    def grouped(attn, hidden_states, norm_rope, *, beside=None, **kwargs):
        attempts.append(beside is not None)

    def attend(query, key, value, **kwargs):
        order.append("attention")
        return torch.nn.functional.scaled_dot_product_attention(query, key, value)

    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped)
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)
    monkeypatch.setattr(transformer_flux3, "USP", attend)
    monkeypatch.setattr(transformer_flux3, "attention", attend)
    block, _ = _sdma_blocks()
    block.attn.processor.local = call == "local"
    generator = torch.Generator().manual_seed(1)
    x, mod = torch.randn(1, 6, 32, generator=generator), torch.randn(1, 1, 96, generator=generator)
    rotary = (torch.randn(6, 16, generator=generator), torch.randn(6, 16, generator=generator))
    with torch.no_grad():
        expected = type(block).forward(block, x, mod, rotary)
        assert transformer_flux3._feed_forward_beside_attention(block)
        block.ff.register_forward_hook(lambda *args: order.append("feed-forward"))
        attempts.clear()
        order.clear()
        actual = block(x, mod, rotary)
    assert attempts == ([] if call == "local" else [True])
    assert order == ["attention", "feed-forward"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
