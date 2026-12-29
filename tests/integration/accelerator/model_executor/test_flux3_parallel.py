"""FLUX.3 sequence- and CFG-parallel parity against stock diffusers on tiny random transformers."""

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_flux3",
    reason="installed diffusers does not include FLUX.3",
)

pytestmark = pytest.mark.multi_gpu

# SDPA refuses ring attention; the efficient kernel serves Ulysses and ring alike.
BACKEND = "SDPA_EFFICIENT"
NUM_HEADS = 24
# 7 text tokens, a 3x5 image and two references (2x3 and 1x7, 13 tokens): every stream
# needs SP padding at degrees 2, 4 and 8. The joint sequence needs it at 4 and 8 without
# references (22 tokens) and at every degree with them (35 tokens).
TEXT_LEN = 7
IMAGE_GRID = (3, 5)
REFERENCE_GRIDS = ((2, 3), (1, 7))
# Shapes that divide by 2, 4 and 8, so no stream or joint sequence is padded.
EVEN_SHAPES = (16, (4, 8), ((2, 4), (2, 4)))
LAYOUTS = {"padded": (TEXT_LEN, IMAGE_GRID, REFERENCE_GRIDS), "even": EVEN_SHAPES}


def _tiny_model(device, flow_map=True):
    import torch
    from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

    torch.manual_seed(0)
    return (
        Flux3Transformer2DModel(
            in_channels=8,
            cond_in_channels=8,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=16,
            num_attention_heads=NUM_HEADS,
            joint_attention_dim=32,
            timestep_channels=32,
            axes_dims_rope=(4, 4, 4, 4),
            flow_map=flow_map,
        )
        .to(device)
        .eval()
    )


def _txt_ids(length):
    import torch

    return torch.stack([torch.zeros(length)] * 3 + [torch.arange(length).float()], dim=-1)


def _ids(height, width, l_coord):
    import torch

    grid = torch.meshgrid(
        torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([l_coord]), indexing="ij"
    )
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _inputs(device, layout, with_references):
    import torch

    text_len, image_grid, reference_grids = LAYOUTS[layout]
    generator = torch.Generator().manual_seed(1)
    image_len = image_grid[0] * image_grid[1]
    inputs = {
        "hidden_states": torch.randn(1, image_len, 8, generator=generator),
        "encoder_hidden_states": torch.randn(1, text_len, 32, generator=generator),
        "timestep": torch.tensor([0.7]),
        "target_timestep": torch.tensor([0.5]),
        "img_ids": _ids(*image_grid, 0),
        "txt_ids": _txt_ids(text_len),
    }
    if with_references:
        reference_len = sum(h * w for h, w in reference_grids)
        inputs["image_cond_hidden_states"] = torch.randn(1, reference_len, 8, generator=generator)
        inputs["image_cond_ids"] = torch.cat(
            [_ids(h, w, -(1 + index)) for index, (h, w) in enumerate(reference_grids)], dim=0
        )
    return {name: value.to(device) for name, value in inputs.items()}


def _setup(rank, world_size, init_method, ulysses_degree, ring_degree=1, cfg_degree=1):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        distributed_init_method=init_method,
    )
    initialize_model_parallel(
        classifier_free_guidance_degree=cfg_degree, ulysses_degree=ulysses_degree, ring_degree=ring_degree
    )
    engine_config, _ = xFuserArgs(
        attention_backend=BACKEND,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_cfg_parallel=cfg_degree > 1,
    ).create_config()
    initialize_runtime_state(engine_config=engine_config)
    get_runtime_state().set_attention_backend(BACKEND)
    # Without a pipeline there is no denoising schedule to advance, but the wrapper's forward asks to.
    get_runtime_state().increment_step_counter = lambda: None
    return torch.device(f"cuda:{rank}")


def _wrapper_of(stock, device):
    from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3Transformer2DWrapper

    wrapper = xFuserFlux3Transformer2DWrapper.from_config(stock.config).to(device).eval()
    wrapper.load_state_dict(stock.state_dict())
    return wrapper


def _sp_worker(rank, world_size, init_method, ulysses_degree, ring_degree):
    import torch

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    try:
        device = _setup(rank, world_size, init_method, ulysses_degree, ring_degree)
        stock = _tiny_model(device)
        wrapper = _wrapper_of(stock, device)

        for layout in LAYOUTS:
            for with_references in (False, True):
                inputs = _inputs(device, layout, with_references)
                with torch.no_grad():
                    reference = stock(**inputs).sample
                # The text stream either runs whole on every rank or is sharded.
                for replicate_text in (True, False):
                    wrapper.replicate_text_max_tokens = 512 if replicate_text else 0
                    with torch.no_grad():
                        actual = wrapper(**inputs).sample
                    torch.testing.assert_close(
                        actual,
                        reference,
                        rtol=1e-4,
                        atol=1e-4,
                        msg=lambda m: (
                            f"Ulysses {ulysses_degree} x ring {ring_degree}, {layout} layout, "
                            f"references={with_references}, replicated text={replicate_text}: {m}"
                        ),
                    )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    ("ulysses_degree", "ring_degree"),
    [(2, 1), (4, 1), (8, 1), (1, 2), (2, 2), (2, 4), (4, 2)],
)
def test_sequence_parallel_matches_single_gpu_diffusers(accelerator_ranks, ulysses_degree, ring_degree):
    accelerator_ranks(
        _sp_worker,
        world_size=ulysses_degree * ring_degree,
        timeout=300,
        args=(ulysses_degree, ring_degree),
    )


def _cfg_worker(rank, world_size, init_method, transposed, shared):
    import torch
    from diffusers.guiders import ClassifierFreeGuidance
    from diffusers.modular_pipelines.flux3.denoise import Flux3LoopDenoiser
    from diffusers.modular_pipelines.modular_pipeline import BlockState

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.layers.transposed_linear import transpose_plain_linears
    from xfuser.model_executor.pipelines.guiders import xFuserCFGParallelGuidance

    try:
        device = _setup(rank, world_size, init_method, ulysses_degree=world_size // 2, cfg_degree=2)
        stock = _tiny_model(device, flow_map=False)
        wrapper = _wrapper_of(stock, device)
        if transposed:
            # As the FLUX.3-klein-base runner does on gfx942 once the weights are placed.
            assert transpose_plain_linears(wrapper) > 0
        # As the runner does: the image blocks run once, on the ranks of both branches.
        image_grid = EVEN_SHAPES[1] if shared else IMAGE_GRID
        if shared:
            assert wrapper.share_image_blocks()

        # The branches differ in text length, as a prompt and an empty negative prompt do,
        # so they cannot simply be batched.
        generator = torch.Generator().manual_seed(1)
        negative_len = TEXT_LEN + 2
        fields = {
            "prompt_embeds": torch.randn(1, TEXT_LEN, 32, generator=generator),
            "negative_prompt_embeds": torch.randn(1, negative_len, 32, generator=generator),
            "txt_ids": _txt_ids(TEXT_LEN),
            "negative_txt_ids": _txt_ids(negative_len),
            "img_ids": _ids(*image_grid, 0),
        }
        fields = {name: value.to(device) for name, value in fields.items()}
        latents = torch.randn(1, image_grid[0] * image_grid[1], 8, generator=generator).to(device)

        def noise_pred(transformer, guider):
            # The stock denoise step, as in the pipeline: only the guider differs.
            components = type("Components", (), {})()
            components.transformer = transformer
            components.guider = guider
            state = BlockState(latents=latents, denoiser_input_fields=dict(fields), num_inference_steps=2)
            _, state = Flux3LoopDenoiser()(components, state, i=0, t=torch.tensor(700.0, device=device))
            return state.noise_pred

        with torch.no_grad():
            reference = noise_pred(stock, ClassifierFreeGuidance(guidance_scale=3.5))
            actual = noise_pred(wrapper, xFuserCFGParallelGuidance(guidance_scale=3.5))
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    ("transposed", "shared"),
    [(False, False), (True, False), (False, True)],
    ids=["default", "transposed", "shared image blocks"],
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_cfg_parallel_matches_single_gpu_diffusers(accelerator_ranks, world_size, transposed, shared):
    accelerator_ranks(_cfg_worker, world_size=world_size, timeout=300, args=(transposed, shared))


# 16 text and 8x16 image tokens: neither stream needs SP padding at degrees 2, 4 and 8, and each
# rank's joint chunk is text, the previous rank's last image rows and its own first ones.
CALL_TEXT_LEN, CALL_IMAGE_GRID, CALL_STEPS = 16, (8, 16), 3


def _shared_call_worker(rank, world_size, init_method, compiled):
    """A call's steps with the image blocks run on the ranks of both branches, against each step computed from scratch."""
    import torch

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    try:
        device = _setup(rank, world_size, init_method, ulysses_degree=world_size // 2, cfg_degree=2)
        wrapper = _wrapper_of(_tiny_model(device, flow_map=False), device)
        assert wrapper.share_image_blocks()
        if compiled:
            _compile_blocks(wrapper)
        forwards = _call_forwards(device)

        def run(release_every_step):
            outputs = []
            with torch.inference_mode():
                for forward in forwards:
                    if release_every_step:
                        wrapper.release_step_constants()
                    outputs.append(wrapper(**forward).sample.clone())
                wrapper.release_step_constants()
            return outputs

        # Compiled, the first run records the graphs; the later ones replay them.
        for _ in range(2 if compiled else 1):
            actual = run(release_every_step=False)
        expected = run(release_every_step=True)
        for step, (a, e) in enumerate(zip(actual, expected)):
            assert torch.equal(a, e), f"compiled={compiled}, step {step}"
        assert not torch.equal(actual[0], actual[1])
    finally:
        torch._dynamo.reset()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_shared_image_blocks_give_every_step_its_own_output(accelerator_ranks, compiled):
    accelerator_ranks(_shared_call_worker, world_size=8, timeout=600, args=(compiled,))


def _compile_blocks(wrapper):
    """As the runner compiles FLUX.3: block by block, CUDA graphs, a step boundary per forward."""
    import torch

    for blocks in (wrapper.txt_mode_blocks, wrapper.mode_blocks["image"], wrapper.single_transformer_blocks):
        for index in range(len(blocks)):
            blocks[index] = torch.compile(blocks[index], mode="reduce-overhead", dynamic=False)
    wrapper.register_forward_pre_hook(lambda *_: torch.compiler.cudagraph_mark_step_begin())


def _call_forwards(device):
    """The forwards of one call: new latents and a new timestep on every step."""
    import torch

    generator = torch.Generator().manual_seed(1)
    image_len = CALL_IMAGE_GRID[0] * CALL_IMAGE_GRID[1]
    prompt_embeds = torch.randn(1, CALL_TEXT_LEN, 32, generator=generator).to(device)
    txt_ids, img_ids = _txt_ids(CALL_TEXT_LEN).to(device), _ids(*CALL_IMAGE_GRID, 0).to(device)
    return [
        {
            "hidden_states": torch.randn(1, image_len, 8, generator=generator).to(device),
            "encoder_hidden_states": prompt_embeds,
            "timestep": torch.tensor([1.0 - step / CALL_STEPS], device=device),
            "img_ids": img_ids,
            "txt_ids": txt_ids,
        }
        for step in range(CALL_STEPS)
    ]


def _call_worker(rank, world_size, init_method, ulysses_degree, ring_degree, cfg_degree, compiled):
    """A call's steps as the transformer runs them, against each step computed from scratch with
    the image gathered: the per-call constants released before each step, and no halo."""
    import torch

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    from xfuser.model_executor.models.transformers import transformer_flux3, transformers_utils

    halo_chunk, halo_chunks = transformer_flux3.halo_chunk, transformer_flux3.halo_chunks
    try:
        device = _setup(rank, world_size, init_method, ulysses_degree, ring_degree, cfg_degree)
        wrapper = _wrapper_of(_tiny_model(device, flow_map=False), device)
        if compiled:
            _compile_blocks(wrapper)
        forwards = _call_forwards(device)
        counts = {}

        def counted(*args):
            counts["halo"] += 1
            return halo_chunk(*args)

        transformer_flux3.halo_chunk = counted
        wrapper.txt_mode_blocks[0].register_forward_pre_hook(lambda *_: counts.__setitem__("txt", counts["txt"] + 1))

        def run(release_every_step):
            counts.update(halo=0, txt=0)
            outputs = []
            with torch.inference_mode():
                for forward in forwards:
                    if release_every_step:
                        wrapper.release_step_constants()
                    outputs.append(wrapper(**forward).sample.clone())
                wrapper.release_step_constants()
            return outputs, dict(counts)

        # Compiled, the first run of each path records its graphs; the second replays them.
        for _ in range(2 if compiled else 1):
            actual, reused = run(release_every_step=False)
        transformer_flux3.halo_chunks = lambda *args: None
        for _ in range(2 if compiled else 1):
            expected, every_step = run(release_every_step=True)

        layout = f"cfg {cfg_degree} x Ulysses {ulysses_degree} x ring {ring_degree}, compiled={compiled}"
        assert reused == {"halo": CALL_STEPS, "txt": 1}, layout
        assert every_step == {"halo": 0, "txt": CALL_STEPS}, layout
        for step, (a, e) in enumerate(zip(actual, expected)):
            assert torch.equal(a, e), f"{layout}, step {step}"
    finally:
        transformer_flux3.halo_chunk, transformer_flux3.halo_chunks = halo_chunk, halo_chunks
        assert transformers_utils.halo_chunks is halo_chunks
        torch._dynamo.reset()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    ("ulysses_degree", "ring_degree", "cfg_degree", "compiled"),
    [(2, 1, 1, False), (4, 1, 1, False), (8, 1, 1, False), (2, 2, 1, False), (4, 1, 2, False), (4, 1, 2, True)],
)
def test_a_calls_steps_reuse_its_constants_and_exchange_only_the_halo_bit_for_bit(
    accelerator_ranks, ulysses_degree, ring_degree, cfg_degree, compiled
):
    accelerator_ranks(
        _call_worker,
        world_size=ulysses_degree * ring_degree * cfg_degree,
        timeout=600,
        args=(ulysses_degree, ring_degree, cfg_degree, compiled),
    )
