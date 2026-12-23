from types import SimpleNamespace

import pytest


@pytest.fixture
def flux_runtime_state(monkeypatch):
    """Build a fresh DiT runtime state with FLUX.1 geometry (16 pixels per
    token row) on ``sp_degree`` sequence-parallel ranks, without a process
    group, as a runner sees it before its first request."""
    # Import the runtime only for tests that use this fixture. Importing it
    # loads xfuser.envs, and that module can initialize the GPU runtime.
    from xfuser.config.config import InputConfig
    from xfuser.core.distributed import runtime_state as runtime_state_module
    from xfuser.core.distributed.runtime_state import DiTRuntimeState

    def make(sp_degree: int, vae_scale_factor: int = 16, backbone_patch_size: int = 1):
        monkeypatch.setattr(runtime_state_module, "get_sequence_parallel_world_size", lambda: sp_degree)
        monkeypatch.setattr(runtime_state_module, "get_sequence_parallel_rank", lambda: 0)
        monkeypatch.setattr(
            runtime_state_module,
            "get_pp_group",
            lambda: SimpleNamespace(reset_buffer=lambda: None, set_config=lambda **_: None),
        )
        state = DiTRuntimeState.__new__(DiTRuntimeState)
        state.parallel_config = SimpleNamespace(pp_config=SimpleNamespace(num_pipeline_patch=1))
        state.runtime_config = SimpleNamespace(warmup_steps=0, dtype=None)
        state.input_config = InputConfig()
        state.num_pipeline_patch = 1
        state.ready = False
        state.split_latents_by_rows = True
        state.vae_scale_factor = vae_scale_factor
        state.backbone_patch_size = backbone_patch_size
        return state

    return make
