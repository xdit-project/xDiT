import pytest

from xfuser.config.args import xFuserArgs


def _as_npu(monkeypatch):
    monkeypatch.setattr("xfuser.envs._npu_is_effective", lambda: True)


def _as_non_npu(monkeypatch):
    monkeypatch.setattr("xfuser.envs._npu_is_effective", lambda: False)


def test_sparse_attention_flags_rejected_on_effective_npu(monkeypatch):
    """The Sparge/VSA/SSTA kernels are ROCm/CUDA-only; an effective NPU refuses them."""
    _as_npu(monkeypatch)
    for flag in ("use_ssta_sparse_text_to_image", "use_sparseattn_head_balance"):
        with pytest.raises(ValueError, match="ROCm/CUDA-only"):
            xFuserArgs(model="m", **{flag: True})


def test_sparse_attention_flags_accepted_off_npu(monkeypatch):
    """Off an effective NPU the sparse flags stay accepted (CUDA/ROCm/CPU unchanged)."""
    _as_non_npu(monkeypatch)
    assert xFuserArgs(model="m", use_sparseattn_head_balance=True).use_sparseattn_head_balance


def test_vdn_window_backend_non_sdpa_rejected_on_effective_npu(monkeypatch):
    """The aiter / aiter_ck / aiter_fp8 varlen kernels are AITER (CUDA/ROCm-only)."""
    _as_npu(monkeypatch)
    for backend in ("aiter", "aiter_ck", "aiter_fp8"):
        with pytest.raises(ValueError, match="must be 'sdpa'"):
            xFuserArgs(model="m", vdn_window_backend=backend)


def test_vdn_window_backend_sdpa_accepted_on_effective_npu(monkeypatch):
    _as_npu(monkeypatch)
    assert xFuserArgs(model="m", vdn_window_backend="sdpa").vdn_window_backend == "sdpa"
