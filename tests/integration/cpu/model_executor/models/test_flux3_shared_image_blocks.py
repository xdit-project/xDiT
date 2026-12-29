"""FLUX.3's image blocks run once for both guidance branches under CFG parallelism.

Over gloo, two branches of two sequence-parallel ranks each: every rank's output must be the one-process output of its
branch's prompt, with the image blocks shared and without. The attention is a plain Ulysses exchange around SDPA on the
group xDiT's getters name, since xDiT's own exchange needs an accelerator.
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
    "num_attention_heads": 4,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
}
# (text tokens of each branch, image grid, reference grid, whether the image blocks are shared)
CASES = {
    "even": ((4, 4), (2, 4), None, True),
    "SP pad and other text lengths": ((5, 3), (4, 4), None, True),
    "an image of 6 tokens": ((4, 4), (2, 3), None, False),
    "references": ((4, 4), (2, 4), (1, 4), False),
    "one branch's text sharded": ((6, 4), (2, 4), None, False),
}


def _inputs(branch, text_lens, image_grid, reference_grid):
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
    if reference_grid is not None:
        inputs["image_cond_hidden_states"] = torch.randn(
            1, reference_grid[0] * reference_grid[1], 8, generator=generator
        )
        inputs["image_cond_ids"] = ids(*reference_grid, layer=-1)
    return inputs


def _ulysses(worlds):
    """Ulysses attention over the group of the moment; records its size in `worlds`."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    from xfuser.core.distributed import get_ulysses_parallel_group

    def exchange(x, group):
        """[1, heads, rows, d] to [1, heads / n, rows * n, d]."""
        n = dist.get_world_size(group)
        parts = torch.stack(x[0].chunk(n)).contiguous()
        out = torch.empty_like(parts)
        dist.all_to_all_single(out, parts, group=group)
        return torch.cat(out.unbind(), dim=1)[None]

    def attention(query, key, value, attention_kwargs=None, **kwargs):
        group = get_ulysses_parallel_group()
        n = dist.get_world_size(group)
        worlds.append(n)
        valid = (attention_kwargs or {}).get("valid_kv_len")
        q, k, v = (exchange(x, group) for x in (query, key, value))
        out = F.scaled_dot_product_attention(q, k[:, :, :valid], v[:, :, :valid])
        parts = torch.stack(out[0].chunk(n, dim=1)).contiguous()
        back = torch.empty_like(parts)
        dist.all_to_all_single(back, parts, group=group)
        return torch.cat(back.unbind(), dim=0)[None]

    return attention


def _worker(rank, world_size, init_method, result_queue):
    try:
        import torch
        import torch.nn.functional as F
        from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

        from xfuser.core.attention.spec import AttentionBackendType
        from xfuser.core.distributed import parallel_state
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
        )
        worlds, facts = [], {}
        names = {
            "get_runtime_state": lambda: runtime,
            "USP": _ulysses(worlds),
            "attention": lambda q, k, v, **kwargs: F.scaled_dot_product_attention(q, k, v),
        }
        branch = parallel_state.get_classifier_free_guidance_rank()
        with (
            patch.multiple(transformer_flux3, **names),
            patch.object(parallel_state.envs, "get_torch_distributed_backend", lambda: "gloo"),
            torch.inference_mode(),
        ):
            for case, (text_lens, image_grid, reference_grid, _) in CASES.items():
                inputs = _inputs(branch, text_lens, image_grid, reference_grid)
                torch.manual_seed(0)
                stock = Flux3Transformer2DModel(**TINY, flow_map=False).eval()
                expected = stock(**inputs).sample
                for share in (False, True):
                    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY, flow_map=False).eval()
                    wrapper.load_state_dict(stock.state_dict())
                    wrapper.replicate_text_max_tokens = WHOLE_TEXT
                    if share:
                        assert wrapper.share_image_blocks()
                    worlds.clear()
                    actual = wrapper(**inputs).sample
                    facts[case, share] = (float((actual - expected).abs().max()), tuple(worlds))
        result_queue.put(("returned", rank, facts))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


def test_both_branches_get_their_one_process_output(tmp_path, run_spawned):
    results = run_spawned(_worker, f"file://{tmp_path / 'flux3-shared-gloo-init'}", world_size=BRANCHES * SP)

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
