from types import SimpleNamespace

import pytest
import torch

from xfuser import xFuserArgs
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.cache_manager import packed_kv_cache
from xfuser.model_executor.models.runner_models import causal_wan
from xfuser.model_executor.models.runner_models.causal_wan import xFuserCausalWanModel


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _preprocess(num_frames):
    model = xFuserCausalWanModel(xFuserArgs(model="CausalWan", task="t2v"))
    args = {"prompt": "a fox", "dataset_path": None, "input_images": [], "seed": 0, "num_frames": num_frames}
    model.preprocess_args(args)


@pytest.mark.parametrize("num_frames", [9, 45, 81, 83])  # 83 is rounded down to 81 by the pipeline
def test_num_frames_the_pipeline_can_denoise_are_accepted(num_frames):
    _preprocess(num_frames)


# 84 rounds up to 85 = 22 latent frames (over the KV cache); 49 = 13 latent frames and 5 = 2 are not whole blocks of 3.
@pytest.mark.parametrize("num_frames", [84, 93, 49, 5])
def test_num_frames_the_pipeline_cannot_denoise_are_rejected_with_the_largest_value(num_frames):
    with pytest.raises(ValueError, match=r"multiple of 3 latent frames, at most 21 .*--num_frames 81\."):
        _preprocess(num_frames)


def _packed_kv_format(monkeypatch, backend, **args):
    model = xFuserCausalWanModel(xFuserArgs(model="CausalWan", task="t2v", **args))
    monkeypatch.setattr(model, "_local_onload_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(causal_wan, "get_runtime_state", lambda: SimpleNamespace(attention_backend=backend))
    return model._packed_kv_format()


@pytest.mark.parametrize(
    "backend, expected",
    [
        (AttentionBackendType.AITER_BF16, "bf16"),
        (AttentionBackendType.AITER_MXFP8, "mxfp8"),
        (AttentionBackendType.AITER_MXFP6, "mxfp6"),
        (AttentionBackendType.SDPA, None),
    ],
)
def test_packed_kv_format_follows_the_attention_backend(monkeypatch, backend, expected):
    monkeypatch.setattr(packed_kv_cache, "_can_use_bf16_aiter", lambda device, head_dim: True)
    monkeypatch.setattr(packed_kv_cache, "_can_use_packed_aiter", lambda fmt, device, head_dim: True)
    assert _packed_kv_format(monkeypatch, backend) == expected


@pytest.mark.parametrize("backend", [AttentionBackendType.AITER_BF16, AttentionBackendType.AITER_MXFP8])
def test_packed_kv_cache_needs_the_aiter_kernels(monkeypatch, backend):
    assert _packed_kv_format(monkeypatch, backend) is None


def test_step_caching_keeps_the_plain_kv_cache(monkeypatch):
    monkeypatch.setattr(packed_kv_cache, "_can_use_bf16_aiter", lambda device, head_dim: True)
    assert _packed_kv_format(monkeypatch, AttentionBackendType.AITER_BF16, cache_method="dbcache") is None
