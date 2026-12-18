"""Which rows the SDMA output unpack for per-token FP8 linears takes, and how it loads."""

import subprocess

import pytest

from xfuser.core.distributed.sdma import unpack_fp8


@pytest.mark.parametrize(
    ("world", "group_heads", "head_dim", "supported"),
    [
        (4, (3, 3), 128, True),  # FLUX.3 klein base: rows of 3072, 16 elements a thread
        (8, (3, 3), 128, True),  # 6144, 32 a thread
        (2, (3, 2), 64, True),  # 640, 8 a thread
        (16, (2, 2), 128, True),  # 8192: the longest row of one vector a thread
        (16, (3, 2), 128, False),  # 10240: AITER loops over vectors there
        (1, (1,), 128, False),  # 128, as 32 and 64: AITER's per-group kernel
        (1, (2,), 32, False),
        (2, (3,), 20, False),  # 120 in vectors of 8: one would span two heads
        (2, (9,), 120, False),  # 2160 in vectors of 16, which heads of 120 split
        (4, (3, 3), 96, True),  # 2304 in vectors of 16
    ],
)
def test_the_fp8_unpack_takes_the_rows_aiter_quantizes_one_vector_a_thread(world, group_heads, head_dim, supported):
    assert (unpack_fp8.unsupported(world, group_heads, head_dim) is None) == supported


def test_a_failed_build_is_raised_again_not_retried(monkeypatch):
    builds = []

    def build():
        builds.append(1)
        raise subprocess.CalledProcessError(1, ["hipcc"])

    monkeypatch.setattr(unpack_fp8, "_lib", None)
    monkeypatch.setattr(unpack_fp8, "_failure", None)
    monkeypatch.setattr(unpack_fp8, "_load", build)
    for _ in range(2):
        with pytest.raises(subprocess.CalledProcessError):
            unpack_fp8.load()
    assert len(builds) == 1
