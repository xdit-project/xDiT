"""Sequence parallelism needs yunchang only for ring attention before PyTorch 2.5."""

import pytest

from xfuser.config import config as config_module
from xfuser.config.config import SequenceParallelConfig


class _UncheckedPackages(dict):
    """Package flags that the test must not read."""

    def __getitem__(self, key):
        raise AssertionError(f"the config checked {key!r}")


@pytest.mark.parametrize("ulysses_degree, ring_degree", [(2, 1), (1, 2), (2, 2)])
def test_sequence_parallelism_does_not_check_for_yunchang(monkeypatch, ulysses_degree, ring_degree):
    # The yunchang check imports yunchang, which imports AITER and initializes the GPU (#1043).
    monkeypatch.setattr(config_module.torch, "__version__", "2.5.0")
    monkeypatch.setattr(config_module, "env_info", _UncheckedPackages())

    config = SequenceParallelConfig(
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        dit_parallel_size=ulysses_degree * ring_degree,
    )

    assert config.sp_degree == ulysses_degree * ring_degree


def test_ring_attention_before_pytorch_2_5_needs_yunchang(monkeypatch):
    monkeypatch.setattr(config_module.torch, "__version__", "2.4.1")
    monkeypatch.setattr(config_module, "env_info", {"has_long_ctx_attn": False})

    with pytest.raises(ImportError, match="ring_degree is 2.*needs yunchang"):
        SequenceParallelConfig(ring_degree=2, dit_parallel_size=2)


def test_ulysses_before_pytorch_2_5_does_not_check_for_yunchang(monkeypatch):
    monkeypatch.setattr(config_module.torch, "__version__", "2.4.1")
    monkeypatch.setattr(config_module, "env_info", _UncheckedPackages())

    assert SequenceParallelConfig(ulysses_degree=2, dit_parallel_size=2).sp_degree == 2
