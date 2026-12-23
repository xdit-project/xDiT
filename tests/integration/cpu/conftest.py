"""Shared harness for tests that run one process per distributed rank."""

import pytest

from tests.integration.cpu._ranks import CpuRanks


@pytest.fixture(scope="session")
def cpu_ranks():
    """Stop the CPU pool ranks when the session ends."""
    ranks = CpuRanks()
    yield ranks
    ranks.close()


@pytest.fixture
def run_spawned(cpu_ranks, tmp_path):
    """Return one result per rank after the worker bodies and rank resets pass. See ``CpuRanks.run``."""

    def run(worker, init_method, **kwargs):
        return cpu_ranks.run(worker, init_method, output_dir=tmp_path, **kwargs)

    return run
