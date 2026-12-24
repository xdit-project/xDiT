"""Every Wan runner that declares text-encoder FP8 targets accepts --use_fp8_text_encoder.

Config validation only -- no weights, no device.
"""

import pytest

# The registered name and any extra args its own validation demands.
MODELS = [
    ("Wan2.1-I2V", {}),
    ("Wan2.2-I2V", {}),
    ("Wan2.2-Distilled-I2V", {}),
    ("Wan2.1-T2V", {}),
    ("Wan2.1-T2V-1.3B", {}),
    ("Wan2.2-T2V", {}),
    ("Wan2.2-TI2V", {"task": "t2v"}),
    ("Wan2.1-VACE-14B", {}),
    ("Wan2.1-VACE-1.3B", {}),
]


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _build(model_name, **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models import wan  # noqa: F401  registers
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, **config))


@pytest.mark.parametrize("model,extra", MODELS)
def test_wan_runners_with_text_encoder_fp8_targets_accept_the_flag(model, extra):
    runner = _build(model, gemm_quantization="fp8", use_fp8_text_encoder=True, **extra)

    assert runner.settings.fp8_text_encoder_module_list == ["text_encoder.encoder.block"]
