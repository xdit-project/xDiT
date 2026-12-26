"""FLUX.3's per-call constants under the runner's compilation, on one GPU.

The runner compiles each block with CUDA graphs and marks a step boundary before each forward.
After a call's first step the text blocks no longer run, the RoPE buffers are not filled again,
and the text output is a copy taken out of the graphs' memory. Every step's output must still
equal, bit for bit, the same step run with the call's constants released before it.

One rank of a simulated 4-rank sequence-parallel group runs, as in the unit test: the text runs
whole, the image is a quarter, a stand-in attention attends this rank's tokens and the gather
tiles them. The joint chunk takes the previous rank's last image rows, which under that tiling
are this rank's own. The transformer has FLUX.3 klein base's hidden size and a 2,048-wide text
input (the checkpoint's is 20,480), two blocks of each kind and random weights.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")

WORLD, RANK = 4, 1
TEXT_LEN, IMAGE_GRID, STEPS = 80, (32, 32), 4


def _sdpa(query, key, value, **kwargs):
    return F.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def compiled(monkeypatch):
    runtime = SimpleNamespace(
        get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None, step_counter=None
    )

    def gather_and_unpad(x, pad, dim):
        x = torch.cat([x] * WORLD, dim=dim)
        return x.narrow(dim, 0, x.shape[dim] - pad)

    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: WORLD)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: RANK)
    monkeypatch.setattr(transformer_flux3, "USP", _sdpa)
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", gather_and_unpad)

    torch.manual_seed(0)
    wrapper = (
        transformer_flux3.xFuserFlux3Transformer2DWrapper(
            num_layers=2, num_single_layers=2, joint_attention_dim=2048, flow_map=False
        )
        .to("cuda", torch.bfloat16)
        .eval()
    )
    # As the runner compiles FLUX.3: block by block, CUDA graphs, a step boundary per forward.
    for blocks in (wrapper.txt_mode_blocks, wrapper.mode_blocks["image"], wrapper.single_transformer_blocks):
        for index in range(len(blocks)):
            blocks[index] = torch.compile(blocks[index], mode="reduce-overhead", dynamic=False)
    wrapper.register_forward_pre_hook(lambda *_: torch.compiler.cudagraph_mark_step_begin())
    yield wrapper
    torch._dynamo.reset()


@pytest.fixture
def exchanges(monkeypatch):
    """The halo's all-to-all on the simulated rank, counted: the tiling gather has the previous
    rank's shard equal to this rank's own, so its last rows arrive."""
    from xfuser.model_executor.models.transformers import transformers_utils

    calls = []
    halo_chunk = transformers_utils.halo_chunk

    def chunk(prefix, shard, chunks, sp_rank):
        def all_to_all_single(output, input, output_split_sizes, input_split_sizes, group):
            calls.append(output.shape[0])
            output.copy_(shard[:, shard.shape[1] - output.shape[0] :].transpose(0, 1))

        monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", all_to_all_single)
        return halo_chunk(prefix, shard, chunks, sp_rank)

    monkeypatch.setattr(transformers_utils, "get_sp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(transformer_flux3, "halo_chunk", chunk)
    return calls


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float().cuda()


def _call(seed, prompts):
    generator = torch.Generator().manual_seed(seed)
    txt_ids = torch.stack([torch.zeros(TEXT_LEN)] * 3 + [torch.arange(TEXT_LEN).float()], dim=-1).cuda()
    embeds = [torch.randn(1, TEXT_LEN, 2048, generator=generator).cuda().bfloat16() for _ in range(prompts)]
    # Each prompt has its own ids, as the pipeline's two branches do.
    branches = [(embed, txt_ids.clone()) for embed in embeds]
    img_ids = _ids(*IMAGE_GRID)
    forwards = []
    for step in range(STEPS):
        latents = torch.randn(1, IMAGE_GRID[0] * IMAGE_GRID[1], 128, generator=generator).cuda().bfloat16()
        for prompt_embeds, ids in branches:
            forwards.append(
                {
                    "hidden_states": latents,
                    "encoder_hidden_states": prompt_embeds,
                    "timestep": torch.tensor([1.0 - step / STEPS]).cuda(),
                    "img_ids": img_ids,
                    "txt_ids": ids,
                }
            )
    return forwards


def _run(wrapper, forwards, release_every_step):
    text_calls = []
    handle = wrapper.txt_mode_blocks[0].register_forward_pre_hook(lambda *_: text_calls.append(1))
    outputs = []
    with torch.inference_mode():
        for forward in forwards:
            if release_every_step:
                wrapper.release_step_constants()
            # A copy: the next replay of the last graph overwrites its output.
            outputs.append(wrapper(**forward).sample.clone())
        wrapper.release_step_constants()
    handle.remove()
    return outputs, len(text_calls)


@pytest.mark.parametrize("prompts", [1, 2], ids=["one branch per rank", "sequential CFG"])
def test_compiled_steps_reuse_the_calls_constants_bit_for_bit(compiled, exchanges, prompts):
    # Warm-up: the first call records the graphs of both paths, the reused and the recomputed.
    _run(compiled, _call(0, prompts), release_every_step=False)
    _run(compiled, _call(0, prompts), release_every_step=True)

    for seed in (1, 2):
        forwards = _call(seed, prompts)
        expected, every_step = _run(compiled, forwards, release_every_step=True)
        actual, once = _run(compiled, forwards, release_every_step=False)

        assert (every_step, once) == (len(forwards), prompts)
        # 80 text and 1,024 image tokens over 4 ranks: rank 1 takes rank 0's last 60 image rows.
        assert exchanges[-2 * len(forwards) :] == [60] * (2 * len(forwards))
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert torch.equal(a, e), f"call {seed}, forward {index}"
