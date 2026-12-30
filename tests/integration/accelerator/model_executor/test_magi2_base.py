"""MAGI-2's kernels against fp32 torch, and its sequence and expert parallelism against one device."""

import functools
import importlib

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from xfuser.config.ulysses_a2a import UlyssesA2AConfig
from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import (
    get_runtime_state,
    init_distributed_environment,
    initialize_model_parallel,
    initialize_runtime_state,
)
from xfuser.model_executor.models.customized.magi2_base import parallel, transformer
from xfuser.model_executor.models.customized.magi2_base.config import ModelConfig, MoEConfig
from xfuser.model_executor.models.customized.magi2_base.sequence import Sequence

kernels = pytest.importorskip("xfuser.model_executor.models.customized.magi2_base.kernels")

_BACKENDS = ("AITER_BF16", "AITER", "FLASH")

# 3 MoE heads: padded with zero heads at every degree above 1 but 3.
_CONFIG = ModelConfig(
    num_layers=3,
    hidden_size=512,
    head_dim=128,
    num_heads_q=8,
    num_heads_kv=4,
    text_in_channels=32,
    intermediate_size=256,
    mm_layers=(0,),
    moe=MoEConfig(
        num_experts=6,
        top_k=2,
        num_heads=3,
        moe_layers=(1, 2),
        expert_intermediate_size=64,
        shared_expert_intermediate_size=64,
        modality_specific_expert_intermediate_size=64,
        split_merge_intermediate_size=384,
    ),
)


def _available():
    return [name for name in _BACKENDS if registry.available(AttentionBackendType[name]) is None]


def _parallel_backends():
    """The backends the multi-rank tests run: FLASH is for CUDA."""
    return [name for name in _available() if name != "FLASH" or torch.version.hip is None]


@pytest.fixture
def _needs_a_backend():
    if not _parallel_backends():
        pytest.skip("no attention backend that returns a log-sum-exp is available")


def _use_backend(name):
    get_runtime_state().attention_backend = AttentionBackendType[name]


def _rel(value, reference):
    return ((value.float() - reference.float()).norm() / reference.float().norm()).item()


@pytest.fixture(scope="module", autouse=True)
def _device():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")


@pytest.mark.parametrize("name", _BACKENDS)
@pytest.mark.parametrize("valid", [23, 1500])
def test_grouped_query_attention_with_sinks(monkeypatch, name, valid):
    if name not in _available():
        pytest.skip(f"{name} is unavailable")
    select = functools.partial(transformer._get_attention_function, backend=AttentionBackendType[name])
    monkeypatch.setattr(transformer, "_get_attention_function", select)
    rows, heads, groups, dim = valid + 5, 16, 2, 128
    generator = torch.Generator("cuda").manual_seed(0)
    q, k, v = (
        torch.randn(rows, h, dim, generator=generator, device="cuda").bfloat16() for h in (heads, groups, groups)
    )
    sinks = torch.linspace(2.0, 12.0, heads, device="cuda")

    out = transformer.attention_with_sinks(q, k, v, sinks, valid, torch.zeros(rows, dtype=torch.bool, device="cuda"))

    keys, values = (t[:valid].float().repeat_interleave(heads // groups, 1) for t in (k, v))
    logits = torch.einsum("shd,khd->hsk", q[:valid].float(), keys) * dim**-0.5
    # The sink is one more key whose value is zero.
    logits = torch.cat([logits, sinks[:, None, None].expand(-1, valid, 1)], dim=-1)
    expected = torch.einsum("hsk,khd->shd", logits.softmax(-1)[..., :-1], values)
    assert _rel(out[:valid], expected) < 1e-2
    assert not out[valid:].any()


@pytest.mark.parametrize("name", ["AITER_BF16_SOL", "AITER_MXFP8_SOL", "AITER_MXFP6_SOL", "AITER_MXFP4_SOL"])
def test_sparse_attention_keeps_the_exact_rows(monkeypatch, name):
    """Audio and text rows attend to every key as dense attention does, video rows to every audio and text key, and to
    the video keys approximately."""
    if (reason := registry.available(AttentionBackendType[name])) is not None:
        pytest.skip(reason)
    select = transformer._get_attention_function
    valid, video, heads, dim = 5003, 4608, 8, 128  # the last query tile and key block are partial
    generator = torch.Generator("cuda").manual_seed(0)
    q, k, v = (_bf16(generator, valid + 3, h, dim) for h in (heads, 1, 1))
    q, k = q * 2, k * 2  # attention that is not uniform, which pooled blocks would give as well
    # One key of the text draws every video row, and hides in its block's mean.
    k[4900, 0], q[:video] = q[0, 0] * 2, q[:video] * 0.1 + q[0, 0]
    k[4864:4900], k[4901:4992] = -k[4900], -k[4900]
    sinks = torch.linspace(2.0, 12.0, heads, device="cuda")
    exact = torch.arange(valid + 3, device="cuda") >= video

    def attend(backend):
        select_backend = functools.partial(select, backend=AttentionBackendType[backend])
        monkeypatch.setattr(transformer, "_get_attention_function", select_backend)
        return transformer.attention_with_sinks(q, k, v, sinks, valid, exact)

    dense, out = attend(name.removesuffix("_SOL")), attend(name)
    kept, routed = _rel(out[video:valid], dense[video:valid]), _rel(out[:video], dense[:video])
    assert kept < 0.05 and routed < 0.05, f"audio and text rows {kept}, video rows {routed}"
    assert not out[valid:].any()


def _routed_experts(monkeypatch, d_head, rows):
    """A MoE of 2 heads, an input, and its output from one dense FP32 GEMM per expert."""
    monkeypatch.setattr(parallel, "world_size", lambda: 1)
    monkeypatch.setattr(parallel, "rank", lambda: 0)
    heads, experts, inner = 2, 6, 128
    config = MoEConfig(num_experts=experts, top_k=3, num_heads=heads, expert_intermediate_size=inner)
    generator = torch.Generator("cuda").manual_seed(0)
    moe = transformer.MultiHeadMoE(heads * d_head, config).cuda().requires_grad_(False)
    for parameter in moe.parameters():
        parameter.data.normal_(0, parameter.shape[-1] ** -0.5, generator=generator)
    moe.router.expert_bias.normal_(0, 0.1, generator=generator)
    x = torch.randn(rows, heads * d_head, generator=generator, device="cuda").bfloat16()

    expected = torch.zeros(rows, heads, d_head, device="cuda")
    for h in range(heads):
        own = slice(h * experts, (h + 1) * experts)
        tokens = x.view(rows, heads, d_head)[:, h].float()
        scores = torch.sigmoid(tokens @ moe.router.weight[own].T)
        chosen = (scores + moe.router.expert_bias[own]).topk(3, dim=-1).indices
        mask = torch.zeros_like(scores).scatter_(1, chosen, 1.0)
        weights = F.normalize(scores * mask, p=1, dim=-1) * config.route_scale
        for e in range(experts):
            gate_up, down = (w[h * experts + e].float() for w in (moe.W_gate_up, moe.W_down))
            gate, up = (tokens @ gate_up[0::2].T).clamp(max=7), (tokens @ gate_up[1::2].T).clamp(-7, 7)
            expected[:, h] += weights[:, e, None] * ((gate * torch.sigmoid(1.702 * gate) * (up + 1)) @ down.T)
    return moe, x, expected.flatten(1)


@pytest.mark.parametrize("rows", [1, 301, 30000])
@pytest.mark.parametrize("d_head", [128, 256, 512])
def test_routed_experts(monkeypatch, d_head, rows):
    """The platform's MoE kernel, at the head widths of MAGI-2 (512) and the parallel test (128)."""
    moe, x, expected = _routed_experts(monkeypatch, d_head, rows)
    assert _rel(moe(x)[0], expected) < 2e-2


@pytest.mark.rocm
@pytest.mark.parametrize("rows", [301, 30000])
def test_routed_experts_tiles_and_chunks(monkeypatch, rows):
    """The tiles that full-size clips use, and inputs whose scratch memory does not fit in one piece."""
    module = importlib.import_module("xfuser.model_executor.models.magi2.flash_mh_moe.triton.mh_moe_two_pass")
    moe, x, expected = _routed_experts(monkeypatch, 512, rows)
    wide, kernel = [], module._bf16_up_sacc_kernel

    class Counted:
        def __getitem__(self, grid):
            wide.append(grid)
            return kernel[grid]

    monkeypatch.setattr(module, "_bf16_up_sacc_kernel", Counted())
    whole = moe(x)[0]
    gfx950 = torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    assert bool(wide) == (gfx950 and rows == 30000)
    monkeypatch.setattr(module, "_MAX_SCRATCH_BYTES", 100 * 3 * (128 + 512) * 2)  # 100 tokens
    if rows == 301:
        assert _rel(moe(x)[0], expected) < 2e-2
    assert _rel(whole, expected) < 2e-2


@pytest.mark.parametrize("d_head", [128, 256, 512])
def test_one_pass_experts(monkeypatch, d_head):
    """The kernel of MAGI-2-preview (256) and of MAGI-2 on CUDA (512)."""
    from xfuser.model_executor.models.magi2.flash_mh_moe.route import flash_mh_moe_global_sort
    from xfuser.model_executor.models.magi2.flash_mh_moe.triton import mh_moe_fwd_func

    moe, x, expected = _routed_experts(monkeypatch, d_head, 301)
    heads = x.view(len(x), moe.num_heads, d_head).contiguous()
    tokens, weights, offsets = flash_mh_moe_global_sort(*moe._route(heads), moe.num_experts)
    gate, up = (moe.W_gate_up[:, i::2].transpose(1, 2) for i in range(2))
    out = mh_moe_fwd_func(heads, tokens, weights, offsets, gate, up, moe.W_down.transpose(1, 2))
    assert _rel(out.flatten(1), expected) < 2e-2


def _bf16(generator, *shape):
    return torch.randn(*shape, generator=generator, device="cuda").bfloat16()


@pytest.mark.parametrize("width", [64, 512, 1300])
def test_hyper_connection_kernels(width):
    """The sums they stand for, rounded once, at widths below, at and across the kernels' tile."""
    generator = torch.Generator("cuda").manual_seed(0)
    s, out, pre, post, res = (_bf16(generator, 301, *n) for n in ((4, width), (width,), (4,), (4,), (4, 4)))
    scale = torch.rand(width, generator=generator, device="cuda") + 0.5
    x = sum(pre[:, j, None].float() * s[:, j].float() for j in range(4)).bfloat16().float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * scale
    assert _rel(kernels.mix_in(s, pre, scale, 1e-6), x) < 3e-3
    mixed = torch.einsum("tij,tjc->tic", res.double(), s.double()) + post.double()[..., None] * out.double()[:, None]
    assert _rel(kernels.mix_out(s, out, post, res), mixed) < 3e-3

    weight = torch.randn(24, 4 * width, generator=generator, device="cuda") * 1.2345678
    flat = s.flatten(1).double()
    logits = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6) @ weight.double().T
    assert ((kernels.stream_logits(s.flatten(1), weight, 1e-6) - logits).norm() / logits.norm()).item() < 1e-5


@pytest.mark.parametrize(("ranks", "heads"), [(1, 8), (4, 8), (2, 6), (1, 3)])
def test_head_kernels(ranks, heads):
    """Q / K norm, scale and rotation into a strided send buffer, and heads by rank back into rows with a gate."""
    generator = torch.Generator("cuda").manual_seed(0)
    rows, d = 301, 128
    x = _bf16(generator, rows, heads + 2, d)[:, 1:-1]  # part of a wider row
    weight = torch.rand(d, generator=generator, device="cuda") + 0.5
    rope = torch.randn(rows, 96, generator=generator, device="cuda")
    send = torch.zeros(ranks, rows, heads // ranks + 2, d, dtype=torch.bfloat16, device="cuda")
    kernels.place_heads(x, send[:, :, : heads // ranks], weight, rope)
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * weight
    sin, cos = rope[:, None, :48], rope[:, None, 48:]
    a, b, rest = y[..., :48], y[..., 48:96], y[..., 96:]
    expected = torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1)
    assert _rel(send[:, :, : heads // ranks].transpose(0, 1).reshape(rows, heads, d), expected) < 3e-3
    assert not send[:, :, heads // ranks :].any()

    kernels.place_heads(x, send[:, :, : heads // ranks])
    assert torch.equal(kernels.merge_heads(send[:, :, : heads // ranks]), x.flatten(1))
    g = torch.randn(rows, heads, generator=generator, device="cuda")
    gated = kernels.merge_heads(send[:, :, : heads // ranks], g)
    expected = (x.float() * torch.sigmoid(g)[..., None]).bfloat16().flatten(1)
    assert _rel(gated, expected) < 5e-4  # the two sigmoids can differ in the last bit


def test_kernels_take_or_refuse_strided_inputs():
    """A view must not be read as if it were contiguous."""
    generator = torch.Generator("cuda").manual_seed(0)
    rows, heads, d = 37, 4, 128
    x = _bf16(generator, rows, heads, d)
    weight = torch.rand(2, d, generator=generator, device="cuda").repeat_interleave(2, 1)
    rope = torch.randn(rows, 192, generator=generator, device="cuda")
    placed = [torch.zeros(1, rows, heads, d, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    kernels.place_heads(x, placed[0], weight[0, ::2], rope[:, ::2])
    kernels.place_heads(x, placed[1], weight[0, ::2].contiguous(), rope[:, ::2].contiguous())
    assert torch.equal(*placed)
    with pytest.raises(ValueError, match="not contiguous"):
        kernels.route(
            _bf16(generator, rows, heads, 2 * d)[..., ::2], weight.new_ones(heads * 6, d), weight[0, :24], 2, 1.0
        )


@pytest.mark.rocm
def test_routed_experts_take_a_strided_input(monkeypatch):
    from xfuser.model_executor.models.magi2.flash_mh_moe.triton import mh_moe_two_pass

    moe, x, _ = _routed_experts(monkeypatch, 128, 301)
    heads = x.view(301, 2, 128)
    probs, ids = moe._route(heads)
    wide = heads.repeat_interleave(2, dim=-1)
    args = (ids, probs, moe.W_gate_up, moe.W_down)
    assert torch.equal(mh_moe_two_pass(wide[..., ::2], *args), mh_moe_two_pass(heads, *args))


@pytest.mark.parametrize("experts", [6, 256])
def test_router(experts):
    generator = torch.Generator("cuda").manual_seed(0)
    rows, heads, d, top_k = 301, 2, 128, 5
    x = _bf16(generator, rows, heads, d)
    weight = torch.randn(heads * experts, d, generator=generator, device="cuda") * 0.123456789
    bias = torch.randn(heads * experts, generator=generator, device="cuda") * 0.2
    probs, ids = kernels.route(x, weight, bias, top_k, 2.0)
    scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), weight.view(heads, experts, d)))
    expected = (scores + bias.view(heads, 1, experts)).topk(top_k, dim=-1).indices
    assert (ids == expected).float().mean().item() > 0.999  # near ties
    chosen = scores.gather(-1, ids)
    torch.testing.assert_close(probs, chosen / chosen.sum(-1, keepdim=True) * 2.0, atol=1e-5, rtol=1e-5)


def test_compiled_hyper_connection_weights_match_eager():
    generator = torch.Generator("cuda").manual_seed(0)
    logits = torch.randn(301, 24, generator=generator, device="cuda") * 3
    outputs = []
    try:
        for compiled in (False, True):
            transformer.compile_pointwise(compiled)
            outputs.append(transformer._mhc_weights(logits, 4))
    finally:
        transformer.compile_pointwise(False)
    for eager, fused in zip(*outputs):
        assert eager.dtype == fused.dtype == torch.bfloat16
        # The compiler can skip a BF16 round trip inside a chain, so the results agree to BF16 precision.
        assert _rel(fused, eager) < 5e-3
    # The residual mix is doubly stochastic.
    torch.testing.assert_close(outputs[0][2].float().sum(-1), torch.ones(301, 4, device="cuda"), atol=1e-2, rtol=0)


def _model(config, state=None):
    """The model for this rank's degree, from one seeded single-rank state dict."""
    model = transformer.Magi2Transformer(config).cuda().eval().requires_grad_(False)
    if state is None:
        generator = torch.Generator("cuda").manual_seed(0)
        for name, value in model.state_dict().items():
            if name.endswith("norm.weight"):
                value.fill_(1.0)
            elif value.dim() == 1:
                value.normal_(0, 0.1, generator=generator)
            else:
                value.normal_(0, value.shape[-1] ** -0.5, generator=generator)
        return model
    for name, value in model.state_dict().items():
        source = state[name]
        if ".moe_mlp." in name:
            # Head-major rows: every head for the router, this rank's for the experts, zeros for padded heads.
            experts = config.moe.num_experts
            moe = model.get_submodule(name.partition(".moe_mlp.")[0] + ".moe_mlp")
            first = 0 if ".router." in name else moe.head_start * experts
            source = source[first : first + value.shape[0]]
            value.zero_()
            value[: source.shape[0]].copy_(source)
        else:
            value.copy_(source)
    return model


def _forward(model, text_len):
    generator = torch.Generator().manual_seed(1)
    grid, audio_len = (2, 3, 5), 4
    text = torch.randn(text_len, 32, generator=generator).cuda()
    video, audio = (
        torch.randn(48, *grid, generator=generator).cuda(),
        torch.randn(audio_len, 64, generator=generator).cuda(),
    )
    seq = Sequence(grid=grid, fps=25.0, audio_len=audio_len, text=text, device=torch.device("cuda"))
    out = seq.forward(model, video, torch.tensor([0.0, 0.7]), audio, 0.4)
    return torch.cat([t.flatten() for t in out]), seq.total - seq.valid


def _single_rank_state():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel, "world_size", lambda: 1)
        patch.setattr(parallel, "rank", lambda: 0)
        return _model(_CONFIG).state_dict()


def _check_sol(model, patch, expected):
    """The model on a Sol backend: with every block exact it is the dense model, and every rank marks the audio and text
    of the whole sequence, not of its own rows."""
    masks, attend = [], transformer.attention_with_sinks
    patch.setattr(transformer, "attention_with_sinks", lambda *args: masks.append((args[0], args[5])) or attend(*args))
    patch.setattr(get_runtime_state().runtime_config, "solattn_beta", -10.0)
    coords, hook = [], model.pre_adapter.rope.register_forward_pre_hook(lambda _, args: coords.append(args[0]))
    for backend in ("AITER_BF16", "AITER_BF16_SOL"):
        _use_backend(backend)
        out, pad = _forward(model, 7)
    hook.remove()
    assert _rel(out, expected) < 1.5e-2
    # The video runs in another order there, and comes back in its own. One rank's rows of this small clip can stay.
    moved = [None] * dist.get_world_size()
    dist.all_gather_object(moved, not torch.equal(*coords))
    assert any(moved)
    masks = masks[len(masks) // 2 :]
    for q, exact in masks:
        assert len(exact) == len(q) == 30 + 4 + 7 + pad
        assert exact.tolist() == [False] * 30 + [True] * (4 + 7 + pad)


def _parallel_worker(rank, world_size, init_method, ulysses_a2a):
    torch.cuda.set_device(rank)
    init_distributed_environment(world_size, rank, init_method, rank)
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size)
    initialize_runtime_state()
    get_runtime_state().runtime_config.ulysses_a2a = UlyssesA2AConfig(mode=ulysses_a2a)
    names = _parallel_backends()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel, "world_size", lambda: 1)
        patch.setattr(parallel, "rank", lambda: 0)
        single = _model(_CONFIG)
        reference = {}
        for name in names:
            _use_backend(name)
            reference[name] = [_forward(single, text_len)[0] for text_len in (7, 10)]
    model, pads, used, finish = _model(_CONFIG, single.state_dict()), set(), [], parallel.ulysses.finish
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel.ulysses, "finish", lambda *args, **kwargs: used.append(1) or finish(*args, **kwargs))
        for name in names:
            _use_backend(name)
            for text_len, expected in zip((7, 10), reference[name]):
                out, pad = _forward(model, text_len)
                pads.add(pad)
                error = _rel(out, expected)
                assert error < 1.5e-2, f"{name}, {text_len} text rows, {pad} padded: {error}"
        if registry.available(AttentionBackendType.AITER_BF16_SOL) is None:
            _check_sol(model, patch, reference["AITER_BF16"][0])
    assert max(pads) > 0
    assert bool(used) == (ulysses_a2a == "sdma")


@pytest.mark.multi_gpu
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("ulysses_a2a", ["default", pytest.param("sdma", marks=pytest.mark.rocm)])
def test_parallel_model_matches_one_device(accelerator_ranks, _needs_a_backend, world_size, ulysses_a2a):
    """Row counts the degree does not divide, and 3 MoE heads the degree does not divide."""
    accelerator_ranks(_parallel_worker, world_size=world_size, args=(ulysses_a2a,))


def _decode_worker(rank, world_size, init_method):
    from xfuser.model_executor.models.customized.magi2_base.pipeline import decode_video

    torch.cuda.set_device(rank)
    init_distributed_environment(world_size, rank, init_method, rank)
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size)

    class Decoder:
        """Four frames per latent frame, one for the clip's first, 16 x 16 pixels per latent pixel."""

        first_chunk_size, step_size, temporal_compression_ratio = 3, 2, 4
        scale = (torch.zeros(4), torch.ones(4))

        def decoder(self, z, is_first_chunk):
            x = z[:, :3].repeat_interleave(4, 2).repeat_interleave(16, 3).repeat_interleave(16, 4)
            return x[:, :, 3:] if is_first_chunk else x

    for latents in (2, 3, 8, 13):  # fewer windows than ranks, and more
        latent = torch.rand(4, latents, 2, 3, generator=torch.Generator().manual_seed(latents)).cuda() - 0.5
        clip = decode_video(Decoder(), latent, tail=1, distributed=True)
        assert (clip is None) == (rank != world_size - 1)
        if clip is not None:
            assert len(clip) == 1 + 4 * (latents - 1) + 1
            assert (clip == decode_video(Decoder(), latent, tail=1, distributed=False)).all()


@pytest.mark.multi_gpu
def test_decode_on_every_rank_matches_one_rank(accelerator_ranks):
    accelerator_ranks(_decode_worker, world_size=4)


def _schedule_worker(rank, world_size, init_method):
    from types import SimpleNamespace

    from xfuser import xFuserArgs
    from xfuser.core.distributed.attention_schedule import AttentionSchedule

    torch.cuda.set_device(rank)
    init_distributed_environment(world_size, rank, init_method, rank)
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size)
    names = [AttentionBackendType[name] for name in _available() if name != "FLASH"]
    if len(names) < 2:
        pytest.skip("needs two attention backends")
    first, second = names[:2]
    config = SimpleNamespace(num_attention_heads=8, attention_head_dim=128, patch_size=1, in_channels=48)
    engine_config, _ = xFuserArgs(ulysses_degree=world_size, attention_backend=first.name).create_config()
    # Not a diffusers pipeline: what the runner hands to the runtime state.
    initialize_runtime_state(
        SimpleNamespace(transformer=SimpleNamespace(config=config), vae_scale_factor=16), engine_config
    )
    state, used, attend = get_runtime_state(), [], transformer.attention_with_sinks
    state.set_attention_schedule(AttentionSchedule([first, second, second]), total_steps=3)
    state.reset_step_counter()
    model = _model(_CONFIG, _single_rank_state())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            transformer, "attention_with_sinks", lambda *args: used.append(state.attention_backend) or attend(*args)
        )
        for _ in range(3):
            _forward(model, 7)
    layers = _CONFIG.num_layers
    assert used == [first] * layers + [second] * 2 * layers


@pytest.mark.multi_gpu
@pytest.mark.rocm
def test_every_forward_takes_the_next_backend_of_the_schedule(accelerator_ranks):
    accelerator_ranks(_schedule_worker, world_size=2)


def _compiled_kernels():
    """Compiled variants of the Triton kernels whose arguments follow the row count."""
    from triton.runtime.jit import JITFunction

    functions = [f for f in vars(kernels).values() if isinstance(f, JITFunction)]
    return sum(len(caches[0]) for f in functions for caches in f.device_caches.values())


def _recompile_worker(rank, world_size, init_method):
    from torch._dynamo.utils import counters

    torch.cuda.set_device(rank)
    init_distributed_environment(world_size, rank, init_method, rank)
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size)
    initialize_runtime_state()
    _use_backend(_parallel_backends()[0])
    model = _model(_CONFIG, _single_rank_state())
    transformer.compile_pointwise(True)
    try:
        _forward(model, 90)  # the last rank holds text rows only
        compiled = counters["stats"]["unique_graphs"]
        assert compiled > 0
        for text_len in (7, 10, 33, 91):  # and here video rows too
            _forward(model, text_len)
            assert counters["stats"]["unique_graphs"] == compiled, f"{text_len} text rows compiled a new graph"
        variants = _compiled_kernels()  # every modality has been on every rank that it can be on
        assert variants > 0
        for text_len in range(11, 43):  # row counts that are and are not multiples of 16
            _forward(model, text_len)
            assert _compiled_kernels() == variants, f"{text_len} text rows compiled a new Triton kernel"
    finally:
        transformer.compile_pointwise(False)


@pytest.mark.multi_gpu
def test_new_prompt_lengths_do_not_recompile(accelerator_ranks, _needs_a_backend):
    accelerator_ranks(_recompile_worker, world_size=2)
