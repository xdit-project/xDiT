"""The Optimist router keeps the three streams apart, and a cached observation is reused as keys only."""

import pytest
import torch

from xfuser import xFuserArgs

from xfuser.model_executor.models.runner_models.optimist_blockwise import (
    StreamQKV,
    obs_stream_from_cache,
    route_blockwise_attention,
)


def _stream(batch, heads, tokens, dim, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, heads, tokens, dim, generator=g)
    k = torch.randn(batch, heads, tokens, dim, generator=g)
    v = torch.randn(batch, heads, tokens, dim, generator=g)
    return StreamQKV(q, k, v)


def _route(obs, video, action, **kwargs):
    return route_blockwise_attention(
        action,
        obs,
        video,
        num_candidate_actions=2,
        tokens_per_candidate_action=4,
        action_horizon=4,
        **kwargs,
    )


def test_observation_does_not_see_video_or_actions():
    obs = _stream(1, 2, 5, 8, 1)
    action = _stream(1, 2, 8, 8, 2)
    first, _ = _route(obs, _stream(1, 2, 6, 8, 3), action)
    second, _ = _route(obs, _stream(1, 2, 6, 8, 4), action)
    torch.testing.assert_close(first.obs, second.obs)


def test_candidates_do_not_see_each_other():
    obs = _stream(1, 2, 5, 8, 1)
    video = _stream(1, 2, 6, 8, 3)
    action = _stream(1, 2, 8, 8, 2)
    other = _stream(1, 2, 8, 8, 9)
    # Candidate 0 keeps its keys. Candidate 1 is replaced.
    mixed = StreamQKV(
        query=torch.cat([action.query[:, :, :4], other.query[:, :, 4:]], dim=2),
        key=torch.cat([action.key[:, :, :4], other.key[:, :, 4:]], dim=2),
        value=torch.cat([action.value[:, :, :4], other.value[:, :, 4:]], dim=2),
    )
    first, _ = _route(obs, video, action)
    second, _ = _route(obs, video, mixed)
    torch.testing.assert_close(first.value[:, :4], second.value[:, :4])
    assert not torch.allclose(first.value[:, 4:], second.value[:, 4:])
    assert first.value.shape[-1] == 2 * 8


def test_video_sees_observation_keys():
    video = _stream(1, 2, 6, 8, 3)
    action = _stream(1, 2, 8, 8, 2)
    first, _ = _route(_stream(1, 2, 5, 8, 1), video, action)
    second, _ = _route(_stream(1, 2, 5, 8, 5), video, action)
    assert not torch.allclose(first.video, second.video)


def test_cached_observation_is_keys_only_and_matches_a_fresh_route():
    obs = _stream(1, 2, 5, 8, 1)
    video = _stream(1, 2, 6, 8, 3)
    action = _stream(1, 2, 8, 8, 2)
    fresh, cached = _route(obs, video, action)
    later_video = _stream(1, 2, 6, 8, 7)
    reused, _ = _route(obs_stream_from_cache(cached), later_video, action)
    direct, _ = _route(StreamQKV(None, obs.key, obs.value), later_video, action)
    assert reused.obs is None
    torch.testing.assert_close(reused.video, direct.video)
    assert fresh.obs is not None


def _tiny_arch():
    from xfuser.model_executor.models.runner_models.optimist_joint import OptimistArch

    return OptimistArch(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        text_context_length=4,
        connector_layers=1,
        connector_registers=2,
        action_dim=4,
        action_horizon=3,
        expert_hidden=8,
        expert_ffn=16,
        expert_proprio_dim=4,
        expert_lags=2,
        expert_encoder_hidden=8,
        proprio_dim=2,
        pdd_intervals=4,
        pdd_steps=2,
        freq_dim=8,
    )


def test_optimist_registers_apart_from_ltx25_and_loads_a_mapped_state_dict(tmp_path):
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY
    from xfuser.model_executor.models.runner_models.optimist import xFuserOptimistModel
    from xfuser.model_executor.models.runner_models.optimist_joint import build_optimist_policy

    assert MODEL_REGISTRY["CMU-AIRe/Optimist"] is xFuserOptimistModel
    assert MODEL_REGISTRY["Optimist"] is xFuserOptimistModel
    assert MODEL_REGISTRY["LTX-2.5"] is not xFuserOptimistModel
    empty = tmp_path / "empty-checkpoint"
    empty.mkdir()
    model = xFuserOptimistModel(
        xFuserArgs(model="Optimist", output_directory=str(tmp_path), download_dir=str(empty))
    )
    with pytest.raises(FileNotFoundError, match="99999"):
        model._load_model()
    assert model.pipe is None
    arch = _tiny_arch()
    with torch.device("meta"):
        donor = build_optimist_policy(arch)
    state = {key: torch.randn(value.shape) for key, value in donor.state_dict().items()}
    loaded = model.load_from_state_dict(state, arch)
    assert loaded is model.pipe is model.policy
    assert callable(model.pipe.predict)
    torch.testing.assert_close(model.pipe.backbone.proj_in.weight, state["backbone.proj_in.weight"])
    torch.testing.assert_close(model.pipe.pdd_heads.kernel, state["pdd_heads.kernel"])
    actions = model.pipe.predict(
        torch.randn(1, arch.in_channels, 1, 2, 2),
        torch.randn(1, 3, arch.text_dim),
        torch.randn(1, arch.expert_proprio_dim),
        torch.randn(1, arch.expert_lags, arch.expert_proprio_dim),
        video_latents=torch.randn(1, arch.in_channels, 1, 2, 2),
        proprio=torch.randn(1, arch.proprio_dim),
    )
    assert actions.shape == (1, arch.action_horizon, arch.action_dim)


def test_eligibility_zero_drops_the_action_residual():
    obs = _stream(1, 2, 5, 8, 1)
    video = _stream(1, 2, 6, 8, 3)
    action = _stream(1, 2, 8, 8, 2)
    plain, _ = _route(obs, video, action)
    gated, _ = _route(obs, video, action, video_action_eligibility_mask=torch.zeros(1, 6))
    live, _ = _route(obs, video, action, video_action_eligibility_mask=torch.ones(1, 6))
    torch.testing.assert_close(plain.video, gated.video)
    assert not torch.allclose(plain.video, live.video)
