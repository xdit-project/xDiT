"""Reject unsupported attention contracts before starting collectives."""

import pytest


@pytest.mark.parametrize("name", ["attn_mask", "indices_q", "indices_k", "cu_seqlens_q", "cu_seqlens_k"])
def test_attention2d_rejects_masks_and_packing_before_communication(name):
    import torch

    from xfuser.model_executor.layers.attention2d import attention2d_attn

    tensor = torch.zeros(1, 2, 3, 4)
    with pytest.raises(NotImplementedError, match=name):
        attention2d_attn(
            None,
            tensor,
            tensor,
            tensor,
            row_group=None,
            col_group=None,
            attention_kwargs={name: torch.ones(1)},
        )


def test_attention2d_rejects_training_before_communication():
    import torch

    from xfuser.model_executor.layers.attention2d import attention2d_attn

    query = torch.zeros(1, 2, 3, 4, requires_grad=True)
    with pytest.raises(NotImplementedError, match="inference"):
        attention2d_attn(None, query, query, query, row_group=None, col_group=None)
