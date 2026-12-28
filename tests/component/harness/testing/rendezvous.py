"""Master address and master port for the tests that start ranks (harness_tests.md: 5).

The pytest process uses this module without an import of torch, so the module imports no torch and no xfuser.
"""

import random
import socket


# The assumption is that these ports are usually free (harness_tests.md: 5.5.1).
_PORTS = range(29500, 30001)
_ATTEMPTS = 3


def free_port() -> int:
    """Return a random port from 29500-30000 that is free on all IPv4 addresses, for the `--master_port` of torchrun.

    Tries three different ports, and raises the exception of the last bind if none of them is free. The port is not
    reserved: another process can take it before torchrun does (harness_tests.md: 5.4).
    """
    for port in random.sample(_PORTS, _ATTEMPTS):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                # All addresses, as the store of torchrun: a listener on any of them can stop it
                # (_facts/tcpstore-bind-scope.md).
                probe.bind(("", port))
            return port
        except OSError as error:
            last_error = error
    raise last_error


def single_rank_env() -> dict[str, str]:
    """Return the variables that a test adds to the environment of one rank that it starts without torchrun.

    They replace the values that an import of `xfuser.runner` can leave in the environment of the pytest process
    (harness_tests.md: 5.2.2).
    """
    return {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_WORLD_SIZE": "1",
        "MASTER_ADDR": "localhost",
        # The system selects a free port. This works only for a single rank, because no other rank must know the port.
        "MASTER_PORT": "0",
    }
