"""Prism ``WanModel.patchify`` chooses the patch-embedding layout from the input device.

torch_npu's ``contiguous`` does not implement ``channels_last_3d`` and raises on it, so
the video tower keeps its patch-embedding input in the plain contiguous format when the
input's ``x.device.type`` is an Ascend NPU. CUDA/ROCm/CPU inputs keep the original
``channels_last_3d`` layout, which matches the Conv3d weights converted by
``convert_model_convs_to_channels_last``.

The tests run on CPU. An NPU input is a CPU tensor wrapped to report an npu device, so
the real ``patchify`` runs and the layout it actually hands to the patch embedding is
inspected through a forward pre-hook.
"""

import types

import pytest
import torch

from xfuser.model_executor.models.customized.prism.wan_dit import WanModel


class _NpuTensor:
    """A CPU tensor that reports an Ascend NPU device and forwards ``contiguous``.

    The device is a plain ``types.SimpleNamespace`` carrying ``type="npu"`` so the
    module keeps running on a host without torch_npu installed; ``patchify`` only
    reads ``x.device.type`` to pick the memory format. The wrapped tensor stays a
    real CPU tensor and is the only object that reaches ``Conv3d`` / ``flatten`` /
    ``transpose``.
    """

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    @property
    def device(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(type="npu")

    def contiguous(self, memory_format=None) -> torch.Tensor:
        if memory_format is None:
            return self._tensor.contiguous()
        return self._tensor.contiguous(memory_format=memory_format)


def _video_tower() -> WanModel:
    torch.manual_seed(0)
    return WanModel(
        dim=16,
        in_dim=4,
        ffn_dim=32,
        out_dim=4,
        text_dim=8,
        freq_dim=256,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=2,
        num_layers=1,
    )


def _patch_embedding_input(model: WanModel, x) -> tuple:
    """Run the real ``patchify`` and return the tensor the patch embedding received."""
    seen = []
    handle = model.patch_embedding.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        with torch.no_grad():
            out, grid = model.patchify(x)
    finally:
        handle.remove()
    return seen[0], out, grid


@pytest.mark.parametrize("device_kind", ["npu", "cpu"])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_patchify_picks_the_layout_from_the_input_device(device_kind, non_contiguous):
    model = _video_tower()
    base = torch.randn(1, 4, 2, 8, 8)
    # A spatial transpose is non-contiguous and is not already channels_last_3d.
    x = base.permute(0, 1, 2, 4, 3) if non_contiguous else base
    assert x.is_contiguous() != non_contiguous
    if device_kind == "npu":
        x = _NpuTensor(x)

    embedded_input, out, grid = _patch_embedding_input(model, x)

    if device_kind == "npu":
        assert embedded_input.is_contiguous()
        assert not embedded_input.is_contiguous(memory_format=torch.channels_last_3d)
    else:
        assert embedded_input.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.shape == (1, 32, 16)  # (batch, tokens, dim) after patch_size (1, 2, 2)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert grid == (2, 4, 4)  # (f, h, w) the head reshapes back from
