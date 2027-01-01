"""FLUX.3's image blocks run once for both guidance branches under CFG parallelism.

Over gloo, two branches of two sequence-parallel ranks each: every rank's output must be the one-process output of its
branch's prompt, with the image blocks shared and without, and with Q, K and V projected whole and one head group at a
time.
"""

import traceback
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.gloo, pytest.mark.slow]

pytest.importorskip(
    "diffusers.models.transformers.transformer_flux3", reason="installed diffusers does not include FLUX.3"
)

BRANCHES, SP = 2, 2
WHOLE_TEXT = 5  # Text of more tokens is sharded over the SP ranks.
TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 2,
    "num_single_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 8,  # Two a rank where all ranks share a block: two head groups.
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
}
LOCAL = "an attention that takes blocks of neighbouring tokens"
WINDOWED = {"an attention window": (0, 1), "an attention window in one branch": (1,)}  # The branches that pass one.
# (text tokens of each branch, image grid, reference grid of each branch, whether the image blocks are shared)
CASES = {
    "even": ((4, 4), (2, 4), None, True),
    "SP pad and other text lengths": ((5, 3), (4, 4), None, True),
    "an image of 6 tokens": ((4, 4), (2, 3), None, False),
    "references": ((4, 4), (2, 4), ((1, 4), (1, 4)), False),
    "references in one branch": ((4, 4), (2, 4), ((1, 4), None), False),
    "one branch's text sharded": ((6, 4), (2, 4), None, False),
    LOCAL: ((4, 4), (2, 4), None, False),
    **{case: ((4, 4), (2, 4), None, False) for case in WINDOWED},
}


# Text tokens of each branch on the steps of one model. Before its next step, a branch whose number stays keeps its
# prompt tensor and the other gets a new one: a prompt of another length, one sharded over the SP ranks, and back.
STEPS = [(4, 4), (4, 3), (6, 3), (6, 4), (4, 4)]


def _inputs(branch, text_lens, image_grid, reference_grids):
    import torch

    def ids(height, width, layer=0):
        grid = torch.meshgrid(
            torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([layer]), indexing="ij"
        )
        return torch.stack(grid, dim=-1).reshape(-1, 4).float()

    generator = torch.Generator().manual_seed(3)
    prompts = [torch.randn(1, n, 12, generator=generator) for n in text_lens]
    text_len = text_lens[branch]
    inputs = {
        "hidden_states": torch.randn(1, image_grid[0] * image_grid[1], 8, generator=generator),
        "encoder_hidden_states": prompts[branch],
        "timestep": torch.tensor([0.7]),
        "img_ids": ids(*image_grid),
        "txt_ids": torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1),
    }
    reference_grid = reference_grids and reference_grids[branch]
    if reference_grid is not None:
        inputs["image_cond_hidden_states"] = torch.randn(
            1, reference_grid[0] * reference_grid[1], 8, generator=generator
        )
        inputs["image_cond_ids"] = ids(*reference_grid, layer=-1)
    return inputs


def _without_window(kwargs, windows):
    """The call without its window, which covers every token here: SDPA serves none. `windows` records if it had one."""
    from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY

    options = dict(kwargs.get("attention_kwargs") or {})
    windows.append(options.pop(ATTENTION_WINDOW_KEY, None) is not None)
    return {**kwargs, "attention_kwargs": options}


def _usp(worlds, windows):
    """USP, recording in `worlds` how many ranks each call exchanges over, and in `windows` if it has a window."""
    from xfuser.core.distributed import get_ulysses_parallel_world_size
    from xfuser.model_executor.layers.usp import USP

    def attention(*args, **kwargs):
        worlds.append(get_ulysses_parallel_world_size())
        return USP(*args, **_without_window(kwargs, windows))

    return attention


def _grouped(worlds, windows):
    """usp_sdma.grouped_qkv_attention, which must take every call, recording as `_usp` does."""
    from xfuser.core.distributed import get_ulysses_parallel_world_size
    from xfuser.model_executor.layers.usp_sdma import grouped_qkv_attention

    def attention(*args, **kwargs):
        output = grouped_qkv_attention(*args, **_without_window(kwargs, windows))
        assert output is not None, "the call left the head-group path"
        worlds.append(get_ulysses_parallel_world_size())
        return output

    return attention


def _worker(rank, world_size, init_method, result_queue, a2a, steps=False):
    try:
        import torch
        import torch.nn.functional as F
        from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

        from xfuser.config.ulysses_a2a import UlyssesA2AConfig
        from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY, AttentionBackendType, AttentionWindow
        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.layers import usp, usp_sdma
        from xfuser.model_executor.models.transformers import transformer_flux3

        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo", distributed_init_method=init_method, local_rank=rank, rank=rank, world_size=world_size
            )
        parallel_state.initialize_model_parallel(
            backend="gloo", classifier_free_guidance_degree=BRANCHES, ulysses_degree=SP
        )
        runtime = SimpleNamespace(
            get_cross_attention_backend=lambda: None,
            increment_step_counter=lambda: None,
            step_counter=None,
            attention_backend=AttentionBackendType.SDPA,
            fp8_comms=None,
            runtime_config=SimpleNamespace(
                use_sparseattn_head_balance=False, ulysses_a2a=UlyssesA2AConfig(a2a, 2, overlap_qkv=a2a != "default")
            ),
            current_step=lambda: None,
        )
        worlds, windows, facts = [], [], {}
        names = {
            "get_runtime_state": lambda: runtime,
            "USP": _usp(worlds, windows),
            "attention": lambda q, k, v, **kwargs: F.scaled_dot_product_attention(q, k, v),
        }

        def registry(local):
            return SimpleNamespace(get=lambda backend: SimpleNamespace(type=backend, prefers_local_token_order=local))

        branch = parallel_state.get_classifier_free_guidance_rank()
        with (
            patch.multiple(transformer_flux3, **names),
            patch.object(usp, "get_runtime_state", lambda: runtime),
            patch.object(usp_sdma, "get_runtime_state", lambda: runtime),
            patch.object(usp_sdma, "runtime_state_is_initialized", lambda: True),
            patch.object(usp_sdma, "grouped_qkv_attention", _grouped(worlds, windows)),
            patch.object(torch.version, "hip", "7.0"),
            torch.inference_mode(),
        ):
            if steps:
                torch.manual_seed(0)
                stock = Flux3Transformer2DModel(**TINY, flow_map=False).eval()
                wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY, flow_map=False).eval()
                wrapper.load_state_dict(stock.state_dict())
                wrapper.replicate_text_max_tokens = WHOLE_TEXT
                assert wrapper.share_image_blocks()
                usp_sdma.prepare(SimpleNamespace(transformer=wrapper), ["transformer"], cpu_offload=False)
                prompt = {}
                for step, text_lens in enumerate(STEPS):
                    inputs = _inputs(branch, text_lens, (2, 4), None)
                    if step and text_lens[branch] == STEPS[step - 1][branch]:
                        inputs.update(prompt)
                    prompt = {name: inputs[name] for name in ("encoder_hidden_states", "txt_ids")}
                    worlds.clear()
                    with patch.object(transformer_flux3, "attention_registry", registry(False)):
                        actual = wrapper(**inputs).sample
                    facts[step] = (float((actual - stock(**inputs).sample).abs().max()), tuple(worlds))
            for case, (text_lens, image_grid, reference_grids, _) in ({} if steps else CASES).items():
                inputs = _inputs(branch, text_lens, image_grid, reference_grids)
                torch.manual_seed(0)
                stock = Flux3Transformer2DModel(**TINY, flow_map=False).eval()
                expected = stock(**inputs).sample
                windowed = branch in WINDOWED.get(case, ())
                if windowed:
                    inputs["attention_kwargs"] = {ATTENTION_WINDOW_KEY: AttentionWindow(torch.tensor(99))}
                for share in (False, True):
                    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY, flow_map=False).eval()
                    wrapper.load_state_dict(stock.state_dict())
                    wrapper.replicate_text_max_tokens = WHOLE_TEXT
                    if share:
                        assert wrapper.share_image_blocks()
                    usp_sdma.prepare(SimpleNamespace(transformer=wrapper), ["transformer"], cpu_offload=False)
                    worlds.clear()
                    windows.clear()
                    with patch.object(transformer_flux3, "attention_registry", registry(case == LOCAL)):
                        actual = wrapper(**inputs).sample
                    assert set(windows) == {windowed}, (case, windows)
                    facts[case, share] = (float((actual - expected).abs().max()), tuple(worlds))
        parallel_state.destroy_model_parallel()
        assert parallel_state._SHARED_SP is None
        result_queue.put(("returned", rank, facts))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.parametrize("a2a", ["default", "packed"])
def test_both_branches_get_their_one_process_output(tmp_path, run_spawned, a2a):
    """`packed` is SDMA's exchange with --ulysses_sdma_overlap_qkv over the default all-to-all."""
    init_method = f"file://{tmp_path / 'flux3-shared-gloo-init'}"
    results = run_spawned(_worker, init_method, world_size=BRANCHES * SP, args=(a2a,))

    assert all(result[0] == "returned" for result in results), results
    for _, rank, facts in results:
        for (case, share), (error, worlds) in facts.items():
            assert error < 1e-5, (rank, case, share)
            shared = share and CASES[case][3]
            image_blocks = (BRANCHES * SP,) * TINY["num_layers"] if shared else (SP,) * TINY["num_layers"]
            if CASES[case][0][rank // SP] > WHOLE_TEXT:  # Its text blocks come first.
                worlds = worlds[TINY["num_layers"] :]
            assert worlds[: TINY["num_layers"]] == image_blocks, (rank, case, share, worlds)
            assert set(worlds[TINY["num_layers"] :]) == {SP}, (rank, case, share, worlds)


def test_a_new_prompt_in_one_branch_alone_reaches_both(tmp_path, run_spawned):
    """All ranks take the same exchanges on every step, whichever branch passes the prompt tensor of the step before."""
    init_method = f"file://{tmp_path / 'flux3-steps-gloo-init'}"
    results = run_spawned(_worker, init_method, world_size=BRANCHES * SP, args=("default", True))

    assert all(result[0] == "returned" for result in results), results
    for _, rank, facts in results:
        assert list(facts) == list(range(len(STEPS)))
        for step, (error, worlds) in facts.items():
            assert error < 1e-5, (rank, step)
            shared = max(STEPS[step]) <= WHOLE_TEXT
            assert (BRANCHES * SP in worlds) is shared, (rank, step, worlds)
