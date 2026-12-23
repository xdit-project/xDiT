"""Sage v1 copies Q/K/V only for an AITER that misreads their layout.

AITER before 0.1.26 quantized Q/K/V through the wrong strides; v1_readable then copies
the layouts it misreads. From 0.1.26 every layout is read correctly, and the copies
only cost bandwidth.
"""

from importlib.metadata import PackageNotFoundError

import pytest
import torch

from xfuser.core.attention.backends.aiter_sage import layout


@pytest.fixture
def installed_aiter(monkeypatch):
    """Make ``version("amd-aiter")`` return the given version, or raise when it is None."""

    def install(installed):
        def version(name):
            assert name == "amd-aiter"
            if installed is None:
                raise PackageNotFoundError(name)
            return installed

        monkeypatch.setattr(layout, "version", version)
        layout.aiter_reads_own_strides.cache_clear()

    yield install
    layout.aiter_reads_own_strides.cache_clear()


def _sliced_qkv():
    """Q/K/V sliced along the sequence, as USP's pad trim and setup_sparge's strip leave them."""
    generator = torch.Generator().manual_seed(0)
    return [torch.randn(1, 2, 20, 8, generator=generator)[:, :, :16] for _ in range(3)]


@pytest.mark.parametrize(
    "installed",
    ["0.1.25", "0.1.26.dev30", "0.1.26.dev30+g1234567", None, "not-a-version"],
    ids=["before-the-fix", "dev-build-before-0.1.26", "local-dev-build", "not-installed", "unparseable"],
)
def test_an_aiter_that_may_misread_gets_dense_copies(installed_aiter, installed):
    installed_aiter(installed)
    query, key, value = _sliced_qkv()

    out_query, out_key, out_value = layout.v1_readable(query, key, value)

    for before, after in ((query, out_query), (key, out_key), (value, out_value)):
        assert after.is_contiguous()
        assert torch.equal(after, before)


@pytest.mark.parametrize("installed", ["0.1.26", "0.1.30.dev146+g04913fc85"])
def test_an_aiter_that_reads_its_own_strides_gets_the_tensors_unchanged(installed_aiter, installed):
    installed_aiter(installed)
    query, key, value = _sliced_qkv()

    out = layout.v1_readable(query, key, value)

    assert all(after is before for after, before in zip(out, (query, key, value)))


def test_dense_layouts_are_never_copied(installed_aiter):
    """Even before the fix, layouts the kernel reads correctly keep their results."""
    installed_aiter("0.1.25")
    generator = torch.Generator().manual_seed(0)
    query, key, value = (torch.randn(1, 2, 16, 8, generator=generator) for _ in range(3))

    out = layout.v1_readable(query, key, value)

    assert all(after is before for after, before in zip(out, (query, key, value)))
