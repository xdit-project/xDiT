"""Qwen-Image computes Q, K and V of each stream with one GEMM under the SDMA all-to-all."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xfuser.model_executor.models.runner_models import qwen as qwen_runner
from xfuser.model_executor.models.runner_models.qwen import xFuserQwenImageEditModel, xFuserQwenImageModel
from xfuser.model_executor.models.transformers import transformer_qwen as qwen


def _npu_host() -> bool:
    """These upstream CUDA/ROCm/CPU unit tests cannot run on an NPU host: with
    torch_npu installed, diffusers routes RMSNorm to ``torch_npu.npu_rms_norm``,
    which has no CPU backend, so the CPU-tensor attention path fails. On
    CUDA/ROCm hosts this guard is inert."""
    try:
        from xfuser.envs import _npu_is_effective

        return _npu_is_effective()
    except Exception:
        return False


def _model():
    torch.manual_seed(0)
    return qwen.xFuserQwenImageTransformerWrapper(
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 4),
    ).eval()


def _local_usp(query, key, value, **_):
    return F.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def attention(monkeypatch):
    """Runs a block's attention on one rank, with USP stubbed at the boundary."""
    monkeypatch.setattr(qwen, "USP", _local_usp)
    monkeypatch.setattr(qwen, "plain_ulysses_exchange", lambda attn: False)
    monkeypatch.setattr(qwen, "has_flydsl", lambda: False)
    generator = torch.Generator().manual_seed(1)
    image, text = torch.randn(1, 6, 16, generator=generator), torch.randn(1, 4, 16, generator=generator)

    def run(attn):
        with torch.no_grad():
            return attn.processor(attn, hidden_states=image, encoder_hidden_states=text)

    return run


def _layers(model):
    return [block.attn for block in model.transformer_blocks]


@pytest.mark.skipif(
    _npu_host(),
    reason="torch_npu routes RMSNorm to npu_rms_norm, which has no CPU backend",
)
def test_fusing_keeps_what_attention_computes(attention):
    model = _model()
    expected = [attention(layer) for layer in _layers(model)]

    assert model.fuse_projections_for_inference() == {"qkv": 2}

    for layer, (image, text) in zip(_layers(model), expected):
        assert layer.fused_projections and hasattr(layer, "to_added_qkv")
        fused_image, fused_text = attention(layer)
        torch.testing.assert_close(fused_image, image)
        torch.testing.assert_close(fused_text, text)


def _weight_bytes(model):
    storages = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in model.parameters()}
    return sum(storages.values())


def test_fusing_costs_no_memory():
    model = _model()
    before = _weight_bytes(model)

    model.fuse_projections_for_inference()

    assert _weight_bytes(model) == before


@pytest.mark.skipif(
    _npu_host(),
    reason="torch_npu routes RMSNorm to npu_rms_norm, which has no CPU backend",
)
def test_a_layer_with_a_projection_that_is_not_a_plain_linear_stays_separate(attention):
    class QuantizedLinear(torch.nn.Linear):
        pass

    model = _model()
    first = _layers(model)[0]
    quantized = QuantizedLinear(first.add_v_proj.in_features, first.add_v_proj.out_features)
    quantized.load_state_dict(first.add_v_proj.state_dict())
    first.add_v_proj = quantized
    expected = attention(first)

    assert model.fuse_projections_for_inference() == {"qkv": 1}

    assert [layer.fused_projections for layer in _layers(model)] == [False, True]
    torch.testing.assert_close(attention(first), expected)


def _runner(model_cls, **config):
    runner = object.__new__(model_cls)
    runner.config = SimpleNamespace(**{"ulysses_a2a": "default", "pipefusion_parallel_degree": 1, **config})
    return runner


@pytest.mark.parametrize("model_cls", [xFuserQwenImageModel, xFuserQwenImageEditModel])
@pytest.mark.parametrize(
    ("config", "rdna4", "expected"),
    [
        ({"ulysses_a2a": "sdma"}, False, True),
        ({}, False, False),
        ({"ulysses_a2a": "sdma", "pipefusion_parallel_degree": 2}, False, False),
        ({"ulysses_a2a": "sdma"}, True, False),
    ],
)
def test_runs_under_the_sdma_all_to_all_fuse(monkeypatch, model_cls, config, rdna4, expected):
    monkeypatch.setattr(qwen_runner.PACKAGES_CHECKER, "_on_rdna4", lambda: rdna4)

    assert _runner(model_cls, **config)._fuses_projections() is expected
