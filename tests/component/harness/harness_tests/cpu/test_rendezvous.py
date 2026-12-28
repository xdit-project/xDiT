"""Tests of the helpers for the start of ranks (harness_tests.md: 5)."""

import errno
import socket

import pytest

from harness.testing import rendezvous
from harness.testing.import_probe import probe_imports


PORTS = range(29500, 30001)


@pytest.fixture
def bind_attempts(monkeypatch):
    """A function that makes the next binds fail, and returns the list that gets the address of each bind."""

    def install(failures):
        addresses = []

        class FakeSocket(socket.socket):
            def bind(self, address):
                addresses.append(address)
                if len(addresses) <= failures:
                    raise OSError(errno.EADDRINUSE, f"bind {len(addresses)} failed")

        monkeypatch.setattr(socket, "socket", FakeSocket)
        return addresses

    return install


def test_free_port_gives_a_port_of_the_range_that_a_socket_can_bind():
    port = rendezvous.free_port()

    assert port in PORTS
    with socket.socket() as other:
        other.bind(("", port))


def test_free_port_tries_other_ports_on_all_addresses_after_failed_binds(bind_attempts):
    addresses = bind_attempts(failures=2)

    port = rendezvous.free_port()

    hosts, ports = zip(*addresses)
    assert len(ports) == 3
    assert port == ports[2]
    assert len(set(ports)) == 3 and set(ports) <= set(PORTS)
    assert set(hosts) <= {"", "0.0.0.0"}


def test_free_port_raises_the_exception_of_the_third_failed_bind(bind_attempts):
    addresses = bind_attempts(failures=3)

    with pytest.raises(OSError, match="bind 3 failed"):
        rendezvous.free_port()
    assert len(addresses) == 3


def test_single_rank_env_gives_the_variables_of_one_rank():
    assert rendezvous.single_rank_env() == {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_WORLD_SIZE": "1",
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": "0",
    }


def test_import_loads_no_torch_or_xfuser():
    assert probe_imports("harness.testing.rendezvous").loaded("torch", "xfuser") == []
