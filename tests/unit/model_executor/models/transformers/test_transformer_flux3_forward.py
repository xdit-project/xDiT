"""What the FLUX.3 transformer computes once per call, and how a rank gets its joint chunk.

The text and the references run at timestep 0, so a call's steps share their conditioning and,
while the text stream runs whole on every rank, the text blocks' output. Each step's output must
stay what it is when the step computes everything again: the same call with the per-call
constants released before each step. With the text on every rank, a rank's joint chunk takes the
previous rank's last image rows instead of the gathered image, and must equal the gathered one.

One rank of a simulated sequence-parallel group runs here: a stand-in attention on its own tokens,
and a gather that tiles its piece.
"""

import gc
import logging
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xfuser import logger as xfuser_logger

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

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
}
TEXT_LEN, NEGATIVE_LEN, IMAGE_GRID, REFERENCE_GRID = 5, 3, (2, 3), (1, 4)
STEPS = 3
# 4 text and 8 image tokens over 2 ranks: rank 1's joint chunk is rank 0's last 2 image rows and
# its own 4.
HALO_TEXT_LEN, HALO_IMAGE_GRID = 4, (2, 4)


def _ids(height, width, layer=0):
    grid = torch.meshgrid(
        torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([layer]), indexing="ij"
    )
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _txt_ids(length):
    return torch.stack([torch.zeros(length)] * 3 + [torch.arange(length).float()], dim=-1)


def _sdpa(query, key, value, **kwargs):
    return F.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def rank(monkeypatch):
    """Rank 1 of 2: replicated text, sharded image. Records each gather's dim."""
    world = 2
    runtime = SimpleNamespace(
        get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None, step_counter=None
    )
    gathers = []

    def gather_and_unpad(x, pad, dim):
        gathers.append(dim)
        x = torch.cat([x] * world, dim=dim)
        return x.narrow(dim, 0, x.shape[dim] - pad)

    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: world)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "USP", _sdpa)
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", gather_and_unpad)
    return SimpleNamespace(runtime=runtime, gathers=gathers)


def _wrapper(flow_map=False):
    torch.manual_seed(0)
    return transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY, flow_map=flow_map).eval()


def _call(
    flow_map=False, references=False, negative=False, seed=1, text_len=TEXT_LEN, image_grid=IMAGE_GRID, steps=STEPS
):
    """The forwards of one pipeline call: the same prompt embeddings and ids on every step, new
    latents and timestep; under sequential CFG, the prompt's and the negative prompt's in turn."""
    generator = torch.Generator().manual_seed(seed)
    image_len = image_grid[0] * image_grid[1]
    prompts = [(torch.randn(1, text_len, 12, generator=generator), _txt_ids(text_len))]
    if negative:
        prompts.append((torch.randn(1, NEGATIVE_LEN, 12, generator=generator), _txt_ids(NEGATIVE_LEN)))
    img_ids = _ids(*image_grid)
    reference = {}
    if references:
        reference = {
            "image_cond_hidden_states": torch.randn(1, REFERENCE_GRID[0] * REFERENCE_GRID[1], 8, generator=generator),
            "image_cond_ids": _ids(*REFERENCE_GRID, layer=-1),
        }
    forwards = []
    for step in range(steps):
        latents = torch.randn(1, image_len, 8, generator=generator)
        for prompt_embeds, txt_ids in prompts:
            forward = {
                "hidden_states": latents,
                "encoder_hidden_states": prompt_embeds,
                "timestep": torch.tensor([1.0 - step / steps]),
                "img_ids": img_ids,
                "txt_ids": txt_ids,
                **reference,
            }
            if flow_map:
                forward["target_timestep"] = torch.tensor([1.0 - (step + 1) / steps])
            forwards.append(forward)
    return forwards


def _run(wrapper, forwards, release_every_step, release_at_end=True):
    """Each forward's output, and how often the first text block and the timestep embedder ran.
    The runner releases the per-call constants after each call."""
    counts = {"txt": 0, "timestep_embedder": 0}
    handles = [
        wrapper.txt_mode_blocks[0].register_forward_hook(lambda *_: counts.__setitem__("txt", counts["txt"] + 1)),
        wrapper.timestep_embedder.register_forward_hook(
            lambda *_: counts.__setitem__("timestep_embedder", counts["timestep_embedder"] + 1)
        ),
    ]
    outputs = []
    with torch.no_grad():
        for forward in forwards:
            if release_every_step:
                wrapper.release_step_constants()
            outputs.append(wrapper(**forward).sample)
        if release_at_end:
            wrapper.release_step_constants()
    for handle in handles:
        handle.remove()
    return outputs, counts


@pytest.mark.parametrize(
    ("references", "negative"),
    [(False, False), (False, True), (True, False)],
    ids=["one prompt", "sequential CFG", "references"],
)
def test_a_call_runs_its_text_blocks_and_timestep_zero_conditioning_once_per_prompt(rank, references, negative):
    wrapper = _wrapper()
    forwards = _call(references=references, negative=negative)
    prompts = 2 if negative else 1

    expected, every_step = _run(wrapper, forwards, release_every_step=True)
    actual, once = _run(wrapper, forwards, release_every_step=False)

    assert every_step == {"txt": len(forwards), "timestep_embedder": 2 * len(forwards)}
    assert once == {"txt": prompts, "timestep_embedder": len(forwards) + prompts}
    for step, (a, e) in enumerate(zip(actual, expected)):
        assert torch.equal(a, e), f"forward {step}"


def test_a_call_with_new_prompt_embeddings_computes_its_constants_again_unreleased(rank):
    wrapper = _wrapper()
    second = _call(seed=2)

    _run(wrapper, _call(seed=1), release_every_step=False, release_at_end=False)
    actual, counts = _run(wrapper, second, release_every_step=False)
    expected, _ = _run(_wrapper(), second, release_every_step=True)

    assert counts["txt"] == 1
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))


def test_the_text_output_is_kept_per_prompt_and_text_ids(rank):
    wrapper = _wrapper()
    forwards = _call()
    forwards[1] = {**forwards[1], "txt_ids": forwards[1]["txt_ids"].clone()}

    expected, _ = _run(wrapper, forwards, release_every_step=True)
    actual, counts = _run(wrapper, forwards, release_every_step=False)

    assert counts["txt"] == 2, "the second ids are new; the third forward's are the first's again"
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))


def test_the_rope_block_inputs_are_filled_on_a_calls_first_step_only(rank):
    wrapper = _wrapper()
    forwards = _call()[:2]
    expected, _ = _run(wrapper, forwards, release_every_step=True)
    with torch.no_grad():
        wrapper(**forwards[0])
        # Only the block inputs write their buffers, so a value planted in one stays until they copy again.
        for name, buffers in wrapper._block_inputs._buffers.items():
            if name.endswith((".cos", ".sin")):
                for buffer in buffers:
                    buffer.zero_()
        planted = wrapper(**forwards[1]).sample
        wrapper.release_step_constants()
        refilled = wrapper(**forwards[1]).sample

    assert not torch.equal(planted, expected[1]), "the second step read the planted tables"
    assert torch.equal(refilled, expected[1]), "a new call fills them again"


def test_releasing_a_calls_constants_releases_the_tensors_the_block_inputs_copied(rank):
    wrapper = _wrapper()
    _run(wrapper, _call(), release_every_step=False, release_at_end=False)
    copied = [weakref.ref(source) for source, _ in wrapper._block_inputs._sources.values()]

    wrapper.release_step_constants()
    gc.collect()

    assert copied and all(ref() is None for ref in copied)


@pytest.mark.parametrize(
    ("text_len", "grids"),
    [(TEXT_LEN, (IMAGE_GRID, (4, 3))), (HALO_TEXT_LEN, (HALO_IMAGE_GRID, (4, 4)))],
    ids=["gathered image", "halo"],
)
def test_a_grid_change_within_a_call_takes_the_new_grids_tables(rank, exchanges, monkeypatch, text_len, grids):
    # SPD denoises a call's first steps on a reduced grid: new latents and image ids, the same prompt.
    reduced, full = (_call(text_len=text_len, image_grid=grid, steps=2) for grid in grids)
    prompt = {key: reduced[0][key] for key in ("encoder_hidden_states", "txt_ids")}
    forwards = reduced + [{**forward, **prompt} for forward in full]
    wrapper = _wrapper()

    actual, counts = _run(wrapper, forwards, release_every_step=False)
    exchanged = len(exchanges)
    monkeypatch.setattr(transformer_flux3, "halo_chunks", lambda *args: None)
    expected, _ = _run(wrapper, forwards, release_every_step=True)

    assert counts["txt"] == 1
    assert exchanged == (len(forwards) if text_len == HALO_TEXT_LEN else 0)
    for step, (a, e) in enumerate(zip(actual, expected)):
        assert torch.equal(a, e), f"forward {step}"


@pytest.mark.parametrize("reason", ["flow map", "schedule", "fsdp", "group offloading", "sharded text"])
def test_the_text_blocks_run_on_every_step_when_their_inputs_can_vary(rank, monkeypatch, reason):
    wrapper = _wrapper(flow_map=reason == "flow map")
    if reason == "schedule":
        rank.runtime.step_counter = torch.tensor(0)
    elif reason == "fsdp":
        monkeypatch.setattr(transformer_flux3, "_FSDP_MODULES", (type(wrapper.txt_mode_blocks[0]),))
    elif reason == "group offloading":
        from diffusers.hooks import apply_group_offloading

        # As the runner applies it, here between host and host: a hook on each top-level block.
        apply_group_offloading(
            wrapper, onload_device=torch.device("cpu"), offload_type="block_level", num_blocks_per_group=1
        )
    elif reason == "sharded text":
        wrapper.replicate_text_max_tokens = TEXT_LEN - 1
    forwards = _call(flow_map=reason == "flow map")

    expected, _ = _run(wrapper, forwards, release_every_step=True)
    actual, counts = _run(wrapper, forwards, release_every_step=False)

    assert counts["txt"] == len(forwards)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
    if reason == "flow map":
        assert counts["timestep_embedder"] == 2 * len(forwards), "the target timestep moves the zero embedding"


@pytest.fixture
def exchanges(monkeypatch):
    """The halo's all-to-all on the simulated rank, recorded. As the tiling gather has it, the
    previous rank's shard is this rank's own."""
    from xfuser.model_executor.models.transformers import transformers_utils

    calls = []
    halo_chunk = transformers_utils.halo_chunk

    def chunk(prefix, shard, chunks, sp_rank):
        def all_to_all_single(output, input, output_split_sizes, input_split_sizes, group):
            calls.append((list(output_split_sizes), list(input_split_sizes)))
            output.copy_(shard[:, shard.shape[1] - output.shape[0] :].transpose(0, 1))

        monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", all_to_all_single)
        return halo_chunk(prefix, shard, chunks, sp_rank)

    monkeypatch.setattr(transformers_utils, "get_sp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(transformer_flux3, "halo_chunk", chunk)
    return calls


def test_the_joint_chunk_takes_the_previous_ranks_last_rows_instead_of_the_gathered_image(rank, exchanges, monkeypatch):
    wrapper = _wrapper()
    forwards = _call(text_len=HALO_TEXT_LEN, image_grid=HALO_IMAGE_GRID)

    actual, _ = _run(wrapper, forwards, release_every_step=False)
    halo_gathers = rank.gathers.copy()
    monkeypatch.setattr(transformer_flux3, "halo_chunks", lambda *args: None)
    rank.gathers.clear()
    expected, _ = _run(wrapper, forwards, release_every_step=False)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
    assert exchanges == [([2, 0], [0, 0])] * len(forwards), "2 rows from rank 0; the last rank sends none"
    # Each forward gathers its output; without the halo, the image stream too.
    assert (len(halo_gathers), len(rank.gathers)) == (len(forwards), 2 * len(forwards))


@pytest.mark.parametrize("layout", ["references", "SP pad", "sharded text"])
def test_the_image_is_gathered_where_the_halo_does_not_apply(rank, exchanges, layout):
    wrapper = _wrapper()
    if layout == "sharded text":
        wrapper.replicate_text_max_tokens = HALO_TEXT_LEN - 1
    text_len = HALO_TEXT_LEN + 1 if layout == "SP pad" else HALO_TEXT_LEN
    forwards = _call(references=layout == "references", text_len=text_len, image_grid=HALO_IMAGE_GRID)

    _run(wrapper, forwards, release_every_step=False)

    assert exchanges == []
    assert len(rank.gathers) >= 2 * len(forwards), "the image and the output, at least"


@pytest.fixture
def flux3_logs(monkeypatch):
    """(level, message) pairs the FLUX.3 transformer logged during this test.

    The xfuser loggers do not propagate to root, so caplog does not see them.
    """
    records = []
    handler = logging.Handler(level=logging.DEBUG)
    handler.emit = records.append
    # log_once drops repeats across the whole session.
    monkeypatch.setattr(xfuser_logger, "_logged_once", set())
    transformer_flux3.logger.addHandler(handler)
    yield lambda: [(record.levelno, record.getMessage()) for record in records]
    transformer_flux3.logger.removeHandler(handler)


@pytest.mark.parametrize("primary", [True, False], ids=["primary rank", "other rank"])
def test_each_path_that_engages_logs_one_info_line_from_the_primary_rank(
    rank, exchanges, monkeypatch, flux3_logs, primary
):
    monkeypatch.setattr(xfuser_logger, "is_primary_rank", lambda: primary)

    _run(_wrapper(), _call(text_len=HALO_TEXT_LEN, image_grid=HALO_IMAGE_GRID), release_every_step=False)

    engaged = [
        (logging.INFO, "FLUX.3 runs its text blocks on a call's first step; its later steps reuse their output."),
        (
            logging.INFO,
            "FLUX.3 builds each SP rank's joint chunk for 4 text and 8 image tokens from its image shard and the "
            "previous rank's last image rows, without gathering the image: 0, 2 rows on SP ranks 0 to 1.",
        ),
    ]
    assert flux3_logs() == (engaged if primary else [])


@pytest.mark.parametrize(
    ("text_len", "image_grid"),
    [(TEXT_LEN, IMAGE_GRID), (HALO_TEXT_LEN, HALO_IMAGE_GRID)],
    ids=["gathered image", "halo"],
)
def test_step_caching_skips_the_same_joint_blocks_while_the_calls_constants_are_reused(
    rank, exchanges, monkeypatch, text_len, image_grid
):
    pytest.importorskip("cache_dit")
    from xfuser.core import distributed
    from xfuser.model_executor.cache.adapters.cache_dit.apply import apply_cache_dit_cache
    from xfuser.model_executor.models.runner_models import flux3

    # The cache decides on this rank alone: there is no process group to agree over.
    monkeypatch.setattr(distributed, "get_pipeline_parallel_world_size", lambda: 1)
    monkeypatch.setattr(distributed, "get_sequence_parallel_world_size", lambda: 1)
    cache = flux3.xFuserFlux3KleinBaseModel.settings.step_cache_config["dbcache"]
    forwards = _call(text_len=text_len, image_grid=image_grid, steps=8)
    # The latents drift a little from step to step, as a denoise loop's do, so the cache can reuse.
    for step, forward in enumerate(forwards):
        forward["hidden_states"] = forwards[0]["hidden_states"] * (1 - 0.01 * step)
    runs = []
    for release_every_step in (False, True):
        if release_every_step:
            # The reference: everything computed on every step, the image gathered.
            monkeypatch.setattr(transformer_flux3, "halo_chunks", lambda *args: None)
        torch.manual_seed(0)
        # Two more joint blocks than the cache always computes, so a cached step skips the last.
        wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**{**TINY, "num_single_layers": 4}).eval()
        last_block, text = [], []
        wrapper.single_transformer_blocks[-1].register_forward_hook(lambda *_: last_block.append(1))
        wrapper.txt_mode_blocks[0].register_forward_hook(lambda *_: text.append(1))
        apply_cache_dit_cache(
            wrapper,
            len(forwards),
            None,
            cache.preset,
            cache_config='{"max_warmup_steps":1,"residual_diff_threshold":0.99}',
            adapter_config=cache.adapter,
        )
        outputs, computed = [], []
        with torch.no_grad():
            for step, forward in enumerate(forwards):
                if release_every_step:
                    wrapper.release_step_constants()
                before = len(last_block)
                outputs.append(wrapper(**forward).sample)
                if len(last_block) > before:
                    computed.append(step)
        runs.append((outputs, computed, len(text)))
    (actual, computed, text_once), (expected, computed_every_step, text_every_step) = runs

    assert computed == computed_every_step and 0 < len(computed) < len(forwards)
    assert (text_once, text_every_step) == (1, len(forwards))
    assert len(exchanges) == (len(forwards) if image_grid == HALO_IMAGE_GRID else 0)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
