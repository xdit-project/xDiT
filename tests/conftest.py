import os
from unittest.mock import Mock

import pytest


def pytest_configure():
    """Keep a GPU fault from writing a core dump into the working tree.

    The ROCm HSA runtime writes ``gpucore.<pid>.gpu`` on a GPU exception unless
    this is set before the first device call. pytest_configure runs before
    collection imports those tests.
    """
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")


def pytest_collection_modifyitems(config, items):
    """Skip ``not_npu``-marked tests when an Ascend NPU is the effective device.

    The repo expresses hardware requirements as markers registered in pytest.ini
    (``accelerator``, ``nvidia``, ``rocm``, ``multi_gpu``); ``not_npu`` is the
    NPU counterpart. A module or test that cannot run when the process runs on
    an Ascend NPU marks itself ``not_npu``, and this single hook skips it on
    such hosts -- a per-file ``_npu_host()`` helper copied into every module
    would have to be found and edited each time the predicate changed.
    """
    marked = [item for item in items if item.get_closest_marker("not_npu") is not None]
    if not marked:
        return
    try:
        import xfuser.envs as envs
    except Exception:
        return
    if not envs._is_npu():
        return
    for item in marked:
        marker = item.get_closest_marker("not_npu")
        reason = marker.kwargs.get("reason") or "cannot run when an Ascend NPU is the effective device"
        item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture
def tiny_vae_module(monkeypatch):
    import torch

    from xfuser.envs import _TORCH_GROUPNORM
    from xfuser.model_executor.models.runner_models.loading import tiny_vae

    monkeypatch.setattr(torch.nn, "GroupNorm", _TORCH_GROUPNORM)
    for downloader in ("hf_hub_download", "urlopen"):
        monkeypatch.setattr(tiny_vae, downloader, Mock(side_effect=AssertionError("unexpected download")))
    return tiny_vae


@pytest.fixture
def tiny_vae_checkpoint(tiny_vae_module, tmp_path, monkeypatch):
    from _tiny_vae import make_tiny_vae_checkpoint

    return make_tiny_vae_checkpoint(tiny_vae_module, tmp_path, monkeypatch)


@pytest.fixture
def build_tiny_vae_runner(monkeypatch, tmp_path):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    def build(name="flux-3-image-klein", **kwargs):
        return MODEL_REGISTRY[name](xFuserArgs(model=name, output_directory=str(tmp_path), **kwargs))

    return build
