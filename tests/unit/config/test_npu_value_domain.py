"""Behavioral regression tests for the NPU attention value-domain narrowing.

Each test pins ``xfuser.envs._is_npu`` at its module boundary and asserts the
externally observable behavior, so these run on the CPU CI host with no Ascend
hardware. On an effective NPU the explicitly requested sparse options and
``--use_fast_attn`` are refused, while the default-on sparse tuning options stay
accepted; off an NPU the upstream value domain is unchanged.

The VDN window backend is resolved (and refused) while the model loads, not at
``xFuserArgs`` construction; that is covered in
tests/unit/model_executor/runner_models/test_vdn_window_backend_npu.py.
"""

import pytest

from xfuser.config.args import xFuserArgs


@pytest.fixture
def npu_effective(monkeypatch):
    """Simulate an Ascend NPU as the effective device (single predicate)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: True)


@pytest.fixture
def npu_absent(monkeypatch):
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: False)


def test_sparse_attention_flags_rejected_on_effective_npu(npu_effective):
    """Sparge/VSA/SSTA kernels are ROCm/CUDA-only; an effective NPU refuses them,
    including the deprecated head-balance alias."""
    for flag in (
        "use_ssta_sparse_text_to_image",
        "use_sparseattn_head_balance",
        "use_spargeattn_head_balance",
    ):
        with pytest.raises(ValueError, match="Sparse-attention options"):
            xFuserArgs(model="m", **{flag: True})


def test_default_sparse_tuning_options_stay_accepted_on_effective_npu(npu_effective):
    """Default-True tuning options are not requests to enable sparsity; they stay
    accepted (and are inert without a sparse backend)."""
    args = xFuserArgs(
        model="m",
        spargeattn_reorder_sequence=True,
        use_spargeattn_static_block_mask=True,
    )
    assert args.spargeattn_reorder_sequence
    assert args.use_spargeattn_static_block_mask


def test_sparse_attention_flags_accepted_off_npu(npu_absent):
    assert xFuserArgs(model="m", use_sparseattn_head_balance=True).use_sparseattn_head_balance
    assert xFuserArgs(model="m", use_ssta_sparse_text_to_image=True).use_ssta_sparse_text_to_image


def test_use_fast_attn_rejected_on_effective_npu(npu_effective):
    """DiTFastAttn's inner flash_attn kernels are CUDA-only."""
    with pytest.raises(ValueError, match=r"--use_fast_attn .* not supported on NPU"):
        xFuserArgs(model="m", use_fast_attn=True)


def test_use_fast_attn_accepted_off_npu(npu_absent):
    assert xFuserArgs(model="m", use_fast_attn=True).use_fast_attn is True
