"""What each FLUX.3 attention stage hands the attention layer.

The text stage attends the prompt alone, too few KV blocks for a backend that selects blocks, so it
runs on the cross-attention backend. The joint stage marks the prompt's keys and rows exact for
such a backend, with one mask tensor per shape. Each forward advances the per-step schedules once.
"""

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

    def grouped_qkv_attention(attn, hidden_states, norm_rope, *, group, **kwargs):
        groups.append(group)
        return torch.zeros(1, 2, 3, 4)

    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped_qkv_attention)
    attn = SimpleNamespace(to_out=[nn.Identity(), nn.Identity()])

    output = transformer_flux3.xFuserFlux3SdmaAttnProcessor()(attn, torch.zeros(1, 3, 8))

    assert groups == [group]
    assert output.shape == (1, 3, 8)


@pytest.mark.parametrize(
    ("backend", "dtype", "sent"),
    [("mxfp6", torch.bfloat16, True), ("bf16", torch.bfloat16, False), ("mxfp6", torch.float16, False)],
)
def test_the_image_and_the_joint_blocks_send_operands(monkeypatch, backend, dtype, sent):
    """Both get the RoPE tables' pairs and may take the packed path; the text blocks run whole on every rank."""
    from xfuser.model_executor.layers import flux3_mxfp6_wire

    config = {**TINY, "num_single_layers": 1, "attention_head_dim": 128, "axes_dims_rope": (32, 32, 32, 32)}
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**config).eval()
    for module in wrapper.modules():
        if type(getattr(module, "processor", None)) is transformer_flux3.xFuserFlux3AttnProcessor:
            module.processor.__class__ = transformer_flux3.xFuserFlux3SdmaAttnProcessor
    calls = []

    def grouped(attn, hidden_states, norm_rope, *, attention_kwargs, operands, **kwargs):
        batch, rows = hidden_states.shape[:2]
        calls.append((attn, operands is not None and operands(batch, rows, attention_kwargs) is not None))
        return torch.zeros(batch, attn.heads, rows, 128, dtype=hidden_states.dtype)

    # The stage's backend and not the runtime's decides.
    monkeypatch.setattr(transformer_flux3.xFuserFlux3AttnProcessor, "_backend", lambda self: backend)
    monkeypatch.setattr(flux3_mxfp6_wire, "serves", lambda backend: backend == "mxfp6")
    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped)
    monkeypatch.setattr(transformer_flux3, "attention", lambda query, key, value, **kwargs: query)
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    runtime = SimpleNamespace(get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setitem(globals(), "IMAGE_GRID", (8, 16))
    wrapper.to(dtype)
    for module in wrapper.modules():
        if isinstance(module, torch.nn.RMSNorm):
            module.float()
    with torch.no_grad():
        wrapper(**{k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in _inputs().items()})

    blocks = (*wrapper.mode_blocks["image"], *wrapper.single_transformer_blocks)
    taken = dict((id(attn), taken) for attn, taken in calls)
    assert [taken[id(block.attn)] for block in blocks] == [sent] * len(blocks)


@pytest.mark.parametrize("tables", [0, 2, 3], ids=["no RoPE", "cos and sin", "and their pairs"])
def test_a_call_that_sends_its_values_packs_them_with_the_rope_tables(monkeypatch, tables):
    """`qkv_norm_rope_pack` takes cos and sin, or None; the operands' kernel alone reads the pairs."""
    rope, packed = tuple(torch.zeros(3, 4) for _ in range(tables)) or None, []
    monkeypatch.setattr(transformer_flux3, "qkv_norm_rope_pack", lambda qkv, q, k, rope, **kwargs: packed.append(rope))
    monkeypatch.setattr(transformer_flux3, "serves_fp8", lambda x: True)
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: None)

    def grouped(attn, hidden_states, norm_rope, *, pack, quant_pack, **kwargs):
        pack(hidden_states, 4, 128), quant_pack(hidden_states, 4, 128, None, None)

    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped)
    processor = transformer_flux3.xFuserFlux3SdmaAttnProcessor()
    monkeypatch.setattr(processor, "_backend", lambda: None)
    monkeypatch.setattr(processor, "_attention_kwargs", lambda: None)
    attn = SimpleNamespace(norm_q=None, norm_k=None)
    assert processor._grouped(attn, torch.zeros(1, 3, 8, dtype=torch.bfloat16), rope) is None
    assert [None if r is None else len(r) for r in packed] == [None if rope is None else 2] * 2


def test_the_sdma_processor_has_the_ranks_agree_on_the_operands():
    from xfuser.model_executor.layers import flux3_mxfp6_wire

    assert transformer_flux3.xFuserFlux3SdmaAttnProcessor.sdma_resolve is flux3_mxfp6_wire.resolve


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
