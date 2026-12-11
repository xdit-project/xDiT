"""The registered Wan runners accept the supported Attention2D combinations."""

import pytest

from xfuser import xFuserArgs
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY


@pytest.mark.parametrize("name", ["Wan2.1-T2V-1.3B", "Wan2.2-TI2V", "Wan2.1-I2V", "Wan2.2-I2V"])
@pytest.mark.parametrize("ulysses", [1, 2])
def test_wan_runner_accepts_attention2d_before_loading_weights(monkeypatch, name, ulysses):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = xFuserArgs(
        model=name,
        task="t2v" if name == "Wan2.2-TI2V" else None,
        ulysses_degree=ulysses,
        attn2d_row_degree=2,
        attn2d_col_degree=2,
        attention_backend="CUDNN",
    )
    runner = MODEL_REGISTRY[name](config)
    assert runner.pipe is None
    assert runner.config.attn2d_row_degree * runner.config.attn2d_col_degree == 4
