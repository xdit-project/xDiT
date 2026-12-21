"""Under FLUX.3 CFG parallel, each rank encodes only its branch's prompt, and the latents stay the same.

Two Gloo ranks run a tiny FLUX.3 pipeline with its text encoder (``flux3_cfg_text_pipeline``) three ways:
on one process with diffusers' guider, under CFG parallel with only the guider split, and after
``split_cfg_branches``, which also splits the text encoding.
"""

import traceback

import pytest

pytestmark = pytest.mark.gloo

pytest.importorskip("diffusers.modular_pipelines.flux3.encoders", reason="installed diffusers has no FLUX.3")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3-VL", allow_module_level=True)

WORLD_SIZE = 2


def _worker(rank, world_size, init_method, result_queue):
    try:
        from unittest.mock import patch

        import torch
        from diffusers.guiders import ClassifierFreeGuidance

        import xfuser.envs as envs
        from tests.integration.flux3_cfg_text_pipeline import generate, tiny_pipeline
        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.pipelines.guiders import xFuserCFGParallelGuidance
        from xfuser.model_executor.pipelines.pipeline_flux3 import split_cfg_branches

        # Torch is a CUDA build even on CPU-only machines; keep xDiT on the CPU.
        with patch.object(envs, "_is_cuda", lambda: False), patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
            parallel_state.initialize_model_parallel(backend="gloo", classifier_free_guidance_degree=world_size)

            def pipeline():
                return tiny_pipeline(torch.device("cpu"), torch.float32, ClassifierFreeGuidance(guidance_scale=3.5))

            one_process = generate(pipeline())
            guider_split = pipeline()
            guider_split.update_components(guider=xFuserCFGParallelGuidance.from_config(guider_split.guider.config))
            guider_split = generate(guider_split)
            both_split = pipeline()
            split_cfg_branches(both_split)
            both_split = generate(both_split)

        # This rank's branch: the conditional one on rank 0, the unconditional one on rank 1.
        own_texts = one_process[2][rank::2]
        outcome = {
            "text-encoder forwards": (one_process[1], guider_split[1], both_split[1]),
            "latents as one process": torch.equal(both_split[0], one_process[0]),
            "latents as the guider split alone": torch.equal(both_split[0], guider_split[0]),
            "transformer text as one process": len(both_split[2]) == len(own_texts)
            and all(torch.equal(a, b) for a, b in zip(both_split[2], own_texts)),
            "finite latents": bool(torch.isfinite(both_split[0]).all()),
        }
        result_queue.put(("returned", rank, outcome))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.slow
def test_each_rank_encodes_one_prompt_and_the_latents_do_not_change(tmp_path, run_spawned):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    results = run_spawned(_worker, f"file://{tmp_path / 'dist-init'}", world_size=WORLD_SIZE, timeout=300)

    for status, rank, outcome in results:
        assert status == "returned", outcome
        assert outcome == {
            "text-encoder forwards": (2, 2, 1),
            "latents as one process": True,
            "latents as the guider split alone": True,
            "transformer text as one process": True,
            "finite latents": True,
        }, f"rank {rank}"
