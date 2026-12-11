"""The released high-resolution preset forwards the two stage sizes independently."""

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _cuda_runner_names(monkeypatch):
    """On ROCm these names select runner_models/magi2.py; these tests are about the CUDA runner on any platform."""
    from xfuser.model_executor.models.runner_models import magi2_usp
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    for name, cls in {
        "MAGI-2-preview": magi2_usp.xFuserMagi2PreviewUSPModel,
        "sand-ai/MAGI-2-preview": magi2_usp.xFuserMagi2PreviewUSPModel,
        "MAGI-2-preview-1080p": magi2_usp.xFuserMagi2RefinedModel,
    }.items():
        monkeypatch.setitem(MODEL_REGISTRY, name, cls)


def test_refiner_routes_the_full_preset(monkeypatch, tmp_path):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    name = "MAGI-2-preview-1080p"
    runner = MODEL_REGISTRY[name](xFuserArgs(model=name, output_directory=str(tmp_path)))
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return None, None

    runner.pipe = SimpleNamespace(
        evaluator=SimpleNamespace(inference_engine=SimpleNamespace(cfg_config=SimpleNamespace(), evaluate=evaluate)),
        config=SimpleNamespace(evaluation_config=SimpleNamespace(magi2_refiner_num_inference_steps=5)),
    )
    runner._default_negative_prompt = "checkpoint default"
    args = runner.preprocess_args({"prompt": ["a fox"], "seed": 42})
    runner._run_pipe(args)
    assert calls == [
        dict(
            prompt="a fox",
            image=None,
            seconds=10.0,
            preview_width=896,
            preview_height=512,
            refiner_width=1920,
            refiner_height=1088,
            br_num_inference_steps=100,
            magi2_refiner_num_inference_steps=5,
        )
    ]
    with pytest.raises(ValueError, match="249"):
        runner.preprocess_args({"prompt": ["a fox"], "num_frames": 125})
    with pytest.raises(ValueError, match="1920"):
        runner.preprocess_args({"prompt": ["a fox"], "width": 896, "height": 512})
