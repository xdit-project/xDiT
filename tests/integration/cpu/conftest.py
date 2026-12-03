"""Shared harness for tests that spawn one process per distributed rank."""

import pytest

from tests.integration.cpu._processes import run_spawned as _run_spawned


@pytest.fixture
def run_spawned():
    """Return worker results after the shared harness verifies clean exits."""
    return _run_spawned
