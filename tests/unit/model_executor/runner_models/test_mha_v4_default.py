"""Runners that default to AITER MHA v4 BF16 with split KV where AITER can run it."""

import pytest

from xfuser.core.attention.spec import AttentionBackendType


@pytest.fixture
def build(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.core.attention import requirements
    from xfuser.model_executor.models.runner_models import base_model
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    def _build(name, mha_v4, arch="gfx950:sramecc+:xnack-", kernel_missing=None, **cli):
        monkeypatch.setattr(requirements, "device_arch", lambda: arch)
        monkeypatch.setattr(base_model.attention_registry, "available", lambda backend: None if mha_v4 else "absent")
        monkeypatch.setattr(base_model, "missing_mha_v4_kernel", lambda backend: kernel_missing)
        monkeypatch.setattr(base_model, "_MHA_V4_KV_SPLITS", requirements.ALWAYS if mha_v4 else requirements.NEVER)
        if "H3" in name:
            # MiniMax-H3 runners infer the task from input images, which these runs have none of.
            cli.setdefault("task", "t2va")
        if "HunyuanVideo-1.5" in name:
            cli.setdefault("task", "t2v")
        config = xFuserArgs(model=name, **cli)
        MODEL_REGISTRY[name](config)
        return config

    return _build


@pytest.mark.parametrize(
    ("name", "splits"),
    [
        ("Qwen/Qwen-Image-Edit", "auto"),
        ("Qwen/Qwen-Image-2512", "auto"),
        ("black-forest-labs/FLUX.1-Kontext-dev", "auto"),
        ("black-forest-labs/FLUX.2-dev", "auto"),
        ("MiniMax-H3", "auto"),
        ("black-forest-labs/FLUX.1-dev", "auto"),
        ("black-forest-labs/FLUX.2-klein-9B", "auto"),
        ("black-forest-labs/FLUX.2-klein-4B", "auto"),
        ("Qwen/Qwen-Image-2.1", "auto"),
        ("Tongyi-MAI/Z-Image", "auto"),
        ("black-forest-labs/flux-3-image-klein-base", "auto"),
        ("tencent/HunyuanVideo-1.5", "auto"),
    ],
)
def test_default_is_mha_v4_with_the_model_split(build, name, splits):
    config = build(name, mha_v4=True)
    assert config.attention_backend == AttentionBackendType.AITER_BF16.name
    assert config.mha_v4_kv_splits == splits


def test_explicit_choices_are_kept(build):
    config = build("Qwen/Qwen-Image-Edit", mha_v4=True, attention_backend="AITER", mha_v4_kv_splits="2")
    assert config.attention_backend == "AITER"
    assert config.mha_v4_kv_splits == 2

    config = build("Qwen/Qwen-Image-Edit", mha_v4=True, mha_v4_kv_splits="8")
    assert config.attention_backend == AttentionBackendType.AITER_BF16.name
    assert config.mha_v4_kv_splits == 8

    config = build("Qwen/Qwen-Image-Edit", mha_v4=True, mha_v4_kv_splits="1")
    assert config.attention_backend == AttentionBackendType.AITER_BF16.name
    assert config.mha_v4_kv_splits == 1


def test_without_split_kv_the_global_default_stays(build):
    config = build("Qwen/Qwen-Image-Edit", mha_v4=False)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


_GFX942 = "gfx942:sramecc+:xnack-"


@pytest.mark.parametrize(
    "name",
    [
        "Qwen/Qwen-Image-2512",
        "black-forest-labs/FLUX.1-Kontext-dev",
        "black-forest-labs/FLUX.2-dev",
        "black-forest-labs/FLUX.1-dev",
        "MiniMax-H3",
        "black-forest-labs/flux-3-image-klein-base",
        "tencent/HunyuanVideo-1.5",
    ],
)
def test_gfx942_default_is_mha_v4_where_it_pays(build, name):
    config = build(name, mha_v4=True, arch=_GFX942)
    assert config.attention_backend == AttentionBackendType.AITER_BF16.name
    assert config.mha_v4_kv_splits == "auto"


@pytest.mark.parametrize(
    "name",
    [
        "Qwen/Qwen-Image-Edit",
        "black-forest-labs/FLUX.2-klein-9B",
        "Qwen/Qwen-Image-2.1",
        "Tongyi-MAI/Z-Image",
    ],
)
def test_gfx942_keeps_the_global_default_elsewhere(build, name):
    config = build(name, mha_v4=True, arch=_GFX942)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


@pytest.mark.parametrize("name", ["Qwen/Qwen-Image-2512", "black-forest-labs/FLUX.2-dev"])
def test_other_archs_keep_the_global_default(build, name):
    config = build(name, mha_v4=True, arch="gfx90a:sramecc+:xnack-")
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


@pytest.mark.parametrize(("ring_ok", "expected"), [(True, AttentionBackendType.AITER_BF16.name), (False, None)])
def test_ring_runs_take_the_default_only_where_it_serves_ring(build, monkeypatch, ring_ok, expected):
    from types import SimpleNamespace

    from xfuser.core.attention import requirements
    from xfuser.model_executor.models.runner_models import base_model

    spec = SimpleNamespace(ring=requirements.ALWAYS if ring_ok else requirements.NEVER)
    monkeypatch.setattr(base_model.attention_registry, "get", lambda backend: spec)
    config = build("black-forest-labs/FLUX.2-dev", mha_v4=True, arch=_GFX942, ring_degree=2)
    assert config.attention_backend == expected


def test_flux2_pipefusion_keeps_the_global_default(build):
    config = build("black-forest-labs/FLUX.2-dev", mha_v4=True, pipefusion_parallel_degree=2)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


@pytest.mark.parametrize(("name", "cli"), [("MiniMax-H3", {"use_hybrid_attn_schedule": True}), ("FastH3-Dense", {})])
def test_minimax_h3_default_is_only_for_the_base_runner(build, name, cli):
    config = build(name, mha_v4=True, **cli)
    assert config.attention_backend != AttentionBackendType.AITER_BF16.name
    assert config.mha_v4_kv_splits is None


def test_flux1_pipefusion_keeps_the_global_default(build):
    config = build("black-forest-labs/FLUX.1-dev", mha_v4=True, pipefusion_parallel_degree=2)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


def test_flux2_klein_pipefusion_keeps_the_global_default(build):
    config = build("black-forest-labs/FLUX.2-klein-9B", mha_v4=True, pipefusion_parallel_degree=2)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


def test_qwen_image21_turbo_keeps_the_global_default(build):
    config = build("Qwen/Qwen-Image-2.1-Turbo", mha_v4=True)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None


@pytest.mark.parametrize("name", ["Qwen/Qwen-Image-2512", "black-forest-labs/FLUX.1-dev"])
def test_gfx942_keeps_the_global_default_without_the_kernel(build, name):
    """gfx942 admits MHA v4 BF16, but an AITER before ROCm/aiter#7394 has no gfx942 BF16 kernel."""
    reason = "AITER_BF16: the installed AITER has no MHA v4 dense kernel for this format on gfx942"
    config = build(name, mha_v4=True, arch=_GFX942, kernel_missing=reason)
    assert config.attention_backend is None
    assert config.mha_v4_kv_splits is None
