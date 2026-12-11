import pytest

from xfuser.config.args import xFuserArgs


@pytest.fixture
def npu_off(monkeypatch):
    """Pin a non-NPU device premise so the ROCm-only --ulysses_a2a sdma path stays reachable.

    args.py imports _is_npu lazily inside _validate_ulysses_a2a, so patching the
    envs module attribute (the real import source) keeps the mock effective.
    """
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: False)


@pytest.mark.usefixtures("npu_off")
def test_per_config_builders_populate_expected_fields():
    args = xFuserArgs(
        model="black-forest-labs/FLUX.1-dev",
        download_dir="/tmp/models",
        trust_remote_code=True,
        warmup_steps=3,
        use_parallel_vae=True,
        use_torch_compile=True,
        attention_backend="sdpa",
        cross_attention_backend="sdpa",
        mha_v4_kv_splits=4,
        sparseattn_block_size=(64, 128),
        attention_a2a="none",
        ulysses_a2a="sdma",
        ulysses_sdma_head_groups=None,
        ulysses_sdma_group_streams=True,
        data_parallel_degree=4,
        use_cfg_parallel=False,
        ulysses_degree=1,
        ring_degree=1,
        tensor_parallel_degree=1,
        pipefusion_parallel_degree=1,
        fully_shard_degree=2,
        shard_t5_encoder=True,
        use_fast_attn=True,
        num_inference_steps=12,
        n_calib=4,
        threshold=0.25,
        window_size=32,
        coco_path="/tmp/coco",
        use_cache=True,
        height=768,
        width=512,
        num_frames=25,
        no_use_resolution_binning=True,
        prompt=["first prompt", "second prompt"],
        negative_prompt=["neg one", "neg two"],
        max_sequence_length=128,
        seed=99,
        output_type="latent",
        guidance_scale=4.5,
    )
    args.world_size = 4
    args.dit_parallel_size = 4

    model_cfg = args._build_model_config()
    assert model_cfg.model == "black-forest-labs/FLUX.1-dev"
    assert model_cfg.download_dir == "/tmp/models"
    assert model_cfg.trust_remote_code is True

    runtime_cfg = args._build_runtime_config()
    assert runtime_cfg.warmup_steps == 3
    assert runtime_cfg.use_parallel_vae is True
    assert runtime_cfg.use_torch_compile is True
    assert runtime_cfg.attention_backend == "sdpa"
    assert runtime_cfg.cross_attention_backend == "sdpa"
    assert runtime_cfg.mha_v4_kv_splits == 4
    assert runtime_cfg.sparseattn_block_size == (64, 128)
    assert runtime_cfg.ulysses_a2a.mode == "sdma"
    assert runtime_cfg.ulysses_a2a.head_groups is None
    assert runtime_cfg.ulysses_a2a.group_streams is True

    parallel_cfg = args._build_parallel_config()
    assert parallel_cfg.world_size == 4
    assert parallel_cfg.dit_parallel_size == 4
    assert parallel_cfg.dp_config.dp_degree == 4
    assert parallel_cfg.dp_config.cfg_degree == 1
    assert parallel_cfg.fs_config.fs_degree == 2
    assert parallel_cfg.vae_config.use_parallel_vae is True
    assert parallel_cfg.shard_t5_encoder is True

    fast_attn_cfg = args._build_fast_attn_config()
    assert fast_attn_cfg.use_fast_attn is True
    assert fast_attn_cfg.n_step == 12
    assert fast_attn_cfg.n_calib == 4
    assert fast_attn_cfg.threshold == 0.25
    assert fast_attn_cfg.window_size == 32
    assert fast_attn_cfg.coco_path == "/tmp/coco"
    assert fast_attn_cfg.use_cache is True

    engine_cfg = args._build_engine_config()
    assert engine_cfg.model_config == model_cfg
    assert engine_cfg.runtime_config == runtime_cfg
    assert engine_cfg.parallel_config == parallel_cfg
    assert engine_cfg.fast_attn_config == fast_attn_cfg

    input_cfg = args._build_input_config()
    assert input_cfg.height == 768
    assert input_cfg.width == 512
    assert input_cfg.num_frames == 25
    assert input_cfg.use_resolution_binning is False
    assert input_cfg.batch_size == 2
    assert input_cfg.prompt == ["first prompt", "second prompt"]
    assert input_cfg.negative_prompt == ["neg one", "neg two"]
    assert input_cfg.num_inference_steps == 12
    assert input_cfg.max_sequence_length == 128
    assert input_cfg.seed == 99
    assert input_cfg.output_type == "latent"
    assert input_cfg.guidance_scale == 4.5


def test_create_config_matches_builders_and_runs_validations_in_order(monkeypatch):
    import torch.distributed

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    args = xFuserArgs(
        model="tiny",
        use_cfg_parallel=True,
        attention_backend="sdpa",
        prompt="hello world",
    )
    engine_cfg, input_cfg = args.create_config()

    assert args.world_size == 2
    assert args.dit_parallel_size == 2
    assert engine_cfg == args._build_engine_config()
    assert input_cfg == args._build_input_config()
    assert input_cfg.batch_size == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"use_hybrid_attn_schedule": True, "attention_backend": "sdpa"},
            "attention_backend must not be set",
        ),
        (
            {"use_hybrid_attn_schedule": True},
            "both hybrid_attn_low_precision_backend and hybrid_attn_high_precision_backend must be set",
        ),
        (
            {
                "use_hybrid_attn_schedule": True,
                "hybrid_attn_schedule": "sdpa,sdpa",
                "hybrid_attn_low_precision_backend": "sdpa",
            },
            "neither hybrid_attn_low_precision_backend nor hybrid_attn_high_precision_backend may be set",
        ),
        (
            {"solattn_beta_schedule": "not-a-float"},
            "Sol-Attn beta schedule",
        ),
        (
            {"group_offload_low_cpu_mem": True, "enable_group_cpu_offload": False},
            "--enable_group_cpu_offload",
        ),
    ],
)
def test_create_config_rejects_invalid_post_init_options(monkeypatch, kwargs, message):
    import torch.distributed

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    with pytest.raises(ValueError, match=message):
        xFuserArgs(**kwargs).create_config()
