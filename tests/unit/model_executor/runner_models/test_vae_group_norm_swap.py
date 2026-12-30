from unittest import mock

import pytest
import torch
from torch import nn

from xfuser.model_executor.models.runner_models.vae_manager import _swap_group_norms

diffusers = pytest.importorskip("diffusers")


class _OtherGroupNorm(nn.GroupNorm):
    """Stands in for AITER's GroupNorm, which has torch's constructor."""


def _encoder():
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=8,
    )
    return vae.encoder.eval()


def test_resident_group_norms_move_to_the_given_class_with_their_parameters():
    encoder = _encoder()
    before = {name: (m.weight, m.bias) for name, m in encoder.named_modules() if isinstance(m, nn.GroupNorm)}
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        ref = encoder(x)

    # Only the residency check sees a CUDA device. The math still uses CPU tensors.
    with mock.patch.object(nn.Parameter, "device", new_callable=mock.PropertyMock, return_value=torch.device("cuda")):
        assert _swap_group_norms(encoder, _OtherGroupNorm) == len(before)

    after = {name: m for name, m in encoder.named_modules() if isinstance(m, nn.GroupNorm)}
    assert after.keys() == before.keys()
    for name, m in after.items():
        assert type(m) is _OtherGroupNorm
        assert m.weight is before[name][0] and m.bias is before[name][1]
        assert not m.training, "keeps the encoder's eval mode"
    with torch.no_grad():
        assert torch.equal(encoder(x), ref)
    assert _swap_group_norms(encoder, _OtherGroupNorm) == 0, "nothing left to swap"


def test_without_a_class_nothing_changes():
    encoder = _encoder()
    assert _swap_group_norms(encoder, None) == 0
    assert all(type(m) is not _OtherGroupNorm for m in encoder.modules())
