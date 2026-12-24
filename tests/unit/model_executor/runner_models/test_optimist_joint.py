"""JointLtxDiT shapes follow the Orbax policy tree, and a distilled step reuses observation keys."""

import pytest
import torch

from xfuser.model_executor.models.runner_models.optimist_blockwise import AttentionKV
from xfuser.model_executor.models.runner_models.optimist_joint import (
    JointLtxDiT,
    OptimistArch,
    build_optimist_policy,
)
from xfuser.model_executor.models.runner_models.optimist_modules import PddHeads
from xfuser.model_executor.models.runner_models.optimist_orbax import (
    OptimistWeightError,
    map_orbax_to_torch_state_dict,
)


def _tiny_arch() -> OptimistArch:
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


def _orbax_flat(policy: torch.nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    flat: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    for key, value in policy.state_dict().items():
        source = torch.randn(value.shape)
        expected[key] = source
        parts = key.split(".")
        tensor = source
        if key.endswith(".weight") and value.ndim == 2:
            parts[-1] = "kernel"
            tensor = source.transpose(0, 1).contiguous()
        elif key.endswith(".weight") and value.ndim == 1:
            parts[-1] = "scale"
        flat["critic/params/" + "/".join(parts) + "/value"] = tensor
    return flat, expected


def test_yam_state_dict_matches_the_orbax_leaf_count():
    with torch.device("meta"):
        policy = build_optimist_policy()
    state = policy.state_dict()
    assert len(state) == 2772
    assert sum(1 for key in state if key.startswith("backbone.blocks.")) == 1344
    assert sum(1 for key in state if key.startswith("backbone.mot_experts.")) == 1277
    assert sum(1 for key in state if key.startswith("backbone.text_connector.")) == 129
    assert sum(1 for key in state if key.startswith("backbone.prompt_adaln.")) == 6
    assert sum(1 for key in state if key.startswith("backbone.time_embed.")) == 6
    assert sum(1 for key in state if key.startswith("pdd_heads.")) == 2
    expected = {
        "backbone.proj_in.weight": (4096, 128),
        "backbone.proj_in.bias": (4096,),
        "backbone.proj_out.weight": (128, 4096),
        "backbone.blocks.0.attn1.to_q.weight": (4096, 4096),
        "backbone.blocks.0.attn1.to_gate_logits.weight": (32, 4096),
        "backbone.blocks.0.attn1.norm_q.weight": (4096,),
        "backbone.blocks.0.ff.net_0.weight": (16384, 4096),
        "backbone.blocks.0.ff.net_2.weight": (4096, 16384),
        "backbone.blocks.0.scale_shift_table": (9, 4096),
        "backbone.blocks.0.prompt_scale_shift_table": (2, 4096),
        "backbone.time_embed.linear.weight": (36864, 4096),
        "backbone.time_embed.emb.timestep_embedder.linear_1.weight": (4096, 256),
        "backbone.prompt_adaln.linear.weight": (8192, 4096),
        "backbone.proprio_encoder.weight": (4096, 2),
        "backbone.keyframes_abs_pos_embedding": (1, 4096),
        "backbone.scale_shift_table": (2, 4096),
        "backbone.text_connector.learnable_registers": (128, 4096),
        "backbone.text_connector.blocks.0.ff.net_0.weight": (16384, 4096),
        "backbone.text_connector.blocks.0.ff.net_0.bias": (16384,),
        "backbone.mot_experts.0.layers.0.self_attn.query.weight": (4096, 1024),
        "backbone.mot_experts.0.layers.0.self_attn.norm_q.weight": (4096,),
        "backbone.mot_experts.0.layers.0.ffn.act_fn.proj.weight": (4096, 1024),
        "backbone.mot_experts.0.layers.0.ffn.proj_out.weight": (1024, 4096),
        "backbone.mot_experts.0.layers.0.norm2.layer_norm.weight": (1024,),
        "backbone.mot_experts.0.modulation_table": (48, 1, 6, 1024),
        "backbone.mot_experts.0.velocity_heads.0.weight": (20, 1024),
        "backbone.mot_experts.0.action_token_embed.fc1.weight": (4096, 20),
        "backbone.mot_experts.0.condition_embedder.time_proj.weight": (6144, 1024),
        "backbone.mot_experts.0.condition_embedder.time_embedder.linear_1.weight": (1024, 256),
        "backbone.mot_experts.0.condition_embedder.text_embedder.linear_1.weight": (1024, 4096),
        "backbone.mot_experts.0.proprio_prefix_current_embed.fc1.weight": (1024, 20),
        "backbone.mot_experts.0.proprio_prefix_current_embed.norm.layer_norm.weight": (1024,),
        "pdd_heads.kernel": (256, 4096, 128),
        "pdd_heads.bias": (256, 128),
    }
    for key, shape in expected.items():
        assert tuple(state[key].shape) == shape
    assert "backbone.blocks.0.ff.net_0.bias" not in state
    assert "backbone.blocks.0.norm1.weight" not in state
    assert "backbone.norm_out.weight" not in state
    assert "backbone.mot_experts.0.layers.0.norm1.weight" not in state


def test_orbax_kernels_transpose_onto_matching_shapes():
    policy = build_optimist_policy(_tiny_arch())
    flat, expected = _orbax_flat(policy)
    mapped = map_orbax_to_torch_state_dict(policy, flat)
    assert set(mapped) == set(expected)
    for key, source in expected.items():
        torch.testing.assert_close(mapped[key], source)


def test_shape_mismatch_lists_the_leaf_and_does_not_assign(tmp_path):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.optimist import xFuserOptimistModel

    policy = build_optimist_policy(_tiny_arch())
    flat, _ = _orbax_flat(policy)
    kernel = next(key for key in flat if key.endswith("proj_in/kernel/value"))
    flat[kernel] = torch.zeros(3, 3)
    with pytest.raises(OptimistWeightError, match="proj_in"):
        map_orbax_to_torch_state_dict(policy, flat)

    empty = tmp_path / "empty-checkpoint"
    empty.mkdir()
    runner = xFuserOptimistModel(
        xFuserArgs(model="Optimist", output_directory=str(tmp_path), download_dir=str(empty))
    )
    state = {key: torch.randn(value.shape) for key, value in policy.state_dict().items()}
    state["backbone.proj_in.weight"] = torch.zeros(1, 1)
    with pytest.raises(OptimistWeightError, match="proj_in"):
        runner.load_from_state_dict(state, _tiny_arch())
    assert runner.pipe is None


def test_joint_block_reuses_cached_observation_keys(monkeypatch):
    import xfuser.model_executor.models.runner_models.optimist_joint as joint

    model = JointLtxDiT(_tiny_arch()).eval()
    queries = []
    real = joint.route_blockwise_attention

    def spy(value, obs, video, **kwargs):
        queries.append(obs.query)
        return real(value, obs, video, **kwargs)

    monkeypatch.setattr(joint, "route_blockwise_attention", spy)
    inner = model.arch.inner_dim
    rope = model.latent_rope(1, 2, 2, 2, torch.device("cpu"))
    obs_rope = (rope[0][:, :, :4], rope[1][:, :, :4])
    video_rope = (rope[0][:, :, 4:], rope[1][:, :, 4:])
    block_mod = torch.randn(1, 9, inner)
    prompt_mod = torch.randn(1, 2, inner)
    text = torch.randn(1, model.arch.text_context_length, inner)
    x_obs, x_video, cached = model.joint_block(
        model.blocks[0],
        torch.randn(1, 4, inner),
        torch.randn(1, 4, inner),
        obs_rope=obs_rope,
        video_rope=video_rope,
        obs_block_mod=block_mod,
        video_block_mod=block_mod,
        obs_prompt_mod=prompt_mod,
        video_prompt_mod=prompt_mod,
        text_context=text,
    )
    assert x_obs is not None and x_obs.shape == (1, 4, inner)
    assert x_video.shape == (1, 4, inner)
    reused_obs, reused_video, _ = model.joint_block(
        model.blocks[0],
        None,
        x_video,
        obs_rope=None,
        video_rope=video_rope,
        obs_block_mod=None,
        video_block_mod=block_mod,
        obs_prompt_mod=None,
        video_prompt_mod=prompt_mod,
        text_context=text,
        cached_obs=cached,
    )
    assert reused_obs is None
    assert reused_video.shape == (1, 4, inner)
    assert queries[0] is not None
    assert queries[1] is None
    assert cached.k_obs.shape[2] == 4


def test_flow_expert_layer_and_pdd_heads_keep_their_shapes():
    model = JointLtxDiT(_tiny_arch()).eval()
    expert = model.mot_experts[0]
    tokens = torch.randn(1, expert.tokens_per_candidate, expert.hidden_dim)
    rope = model.expert_rope(1, 1, 2, 2, torch.device("cpu"))
    assert rope[0].shape == (1, model.arch.num_attention_heads, expert.tokens_per_candidate, model.arch.attention_head_dim // 2)
    shared = AttentionKV(
        torch.randn(1, model.arch.num_attention_heads, 4, model.arch.attention_head_dim),
        torch.randn(1, model.arch.num_attention_heads, 4, model.arch.attention_head_dim),
    )
    updated = expert.layers[0](
        tokens,
        shared_kv=shared,
        rope=rope,
        modulation=torch.randn(1, 6, expert.hidden_dim),
        clean_modulation=torch.randn(1, 6, expert.hidden_dim),
        clean_token_mask=expert.clean_token_mask(tokens.device),
        context=torch.randn(1, 4, expert.hidden_dim),
    )
    assert updated.shape == tokens.shape
    velocity = expert.extract_velocity(updated, 1)
    assert velocity.shape == (1, 1, model.arch.action_horizon, model.arch.action_dim)

    heads = PddHeads(model.arch.pdd_intervals, model.arch.inner_dim, model.arch.out_channels)
    hidden = torch.randn(2, 5, model.arch.inner_dim)
    weights = torch.zeros(2, model.arch.pdd_intervals)
    weights[:, 0] = -0.25
    projected = heads.weighted(hidden, weights)
    assert projected.shape == (2, 5, model.arch.out_channels)


def test_rms_norm_eager_matches_the_separate_pow_mean_and_adaln():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8)
    weight = torch.randn(8)
    scale = torch.randn(2, 8)
    shift = torch.randn(2, 8)
    from xfuser.model_executor.models.runner_models.optimist_rms_norm import rms_norm_eager

    got = rms_norm_eager(x, weight, 1e-6, scale, shift)
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y = (y * weight.float()).to(dtype=x.dtype)
    expected = y * (1 + scale[:, None, :]) + shift[:, None, :]
    assert torch.equal(got, expected)


def test_plain_norm_tries_aiter_and_adaln_does_not(monkeypatch):
    import xfuser.model_executor.models.runner_models.optimist_rms_norm as rms

    calls = []

    def fake_aiter(x, weight, eps):
        calls.append(tuple(x.shape))
        return x

    monkeypatch.setattr(rms, "_aiter_plain", fake_aiter)
    x = torch.randn(2, 3, 8)
    weight = torch.randn(8)
    scale = torch.randn(2, 8)
    shift = torch.randn(2, 8)
    plain = rms.optimist_rms_norm(x, weight, 1e-6)
    modulated = rms.optimist_rms_norm(x, None, 1e-6, scale, shift)
    assert calls == [(2, 3, 8)]
    assert plain.shape == x.shape
    assert modulated.shape == x.shape


def test_cpu_rms_modulate_matches_the_separate_norm_and_scale():
    from xfuser.model_executor.models.runner_models.optimist_joint import _modulate, _rms_modulate
    from xfuser.model_executor.models.runner_models.optimist_modules import RMSNorm

    torch.manual_seed(1)
    norm = RMSNorm(8, elementwise_affine=False)
    hidden = torch.randn(2, 5, 8)
    ada = torch.randn(2, 9, 8)
    got = _rms_modulate(norm, hidden, ada, 0, 1)
    expected = _modulate(norm(hidden), ada, 0, 1)
    assert torch.equal(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused RMSNorm runs on CUDA")
def test_fused_rms_norm_matches_the_eager_formula():
    from xfuser.model_executor.models.runner_models.optimist_rms_norm import fused_rms_norm, rms_norm_eager

    torch.manual_seed(2)
    x = torch.randn(2, 17, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    fused = fused_rms_norm(x, weight, 1e-6, scale, shift)
    assert fused is not None
    expected = rms_norm_eager(x, weight, 1e-6, scale, shift)
    torch.testing.assert_close(fused, expected, atol=2e-2, rtol=1e-2)


def test_predict_actions_returns_a_batch_of_chunks():
    policy = build_optimist_policy(_tiny_arch()).eval()
    arch = policy.backbone.arch
    observation = torch.randn(2, arch.in_channels, 1, 2, 2)
    video = torch.randn(2, arch.in_channels, 1, 2, 2)
    text = torch.randn(2, 3, arch.text_dim)
    actions = policy.predict(
        observation,
        text,
        torch.randn(2, arch.expert_proprio_dim),
        torch.randn(2, arch.expert_lags, arch.expert_proprio_dim),
        video_latents=video,
        proprio=torch.randn(2, arch.proprio_dim),
    )
    assert actions.shape == (2, arch.action_horizon, arch.action_dim)
