# An IPv6-only listener on the port makes torchrun hang

## Facts

On a host where `localhost` resolves to `::1` first and then to `127.0.0.1`, with a listener that accepts connections in its backlog but never answers:

1. If the listener is on `[::1]:<port>`, or on `[::]:<port>` with `IPV6_V6ONLY=1`, a probe socket binds `0.0.0.0:<port>` without an error. `torch.distributed.TCPStore("localhost", <port>, 1, True, timeout=4 s)` then did not return within 20 seconds, and it did not raise.
2. With the listener on `[::1]:<port>`, `torchrun --nproc_per_node=2 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=<port>` was still running after 60 seconds. No rank finished the initialization of the process group, and the output had no `EADDRINUSE`. The same command on a free port ended after 3 seconds.
3. If the listener is on `[::]:<port>` with `IPV6_V6ONLY=0`, or on `127.0.0.2:<port>`, the probe on `0.0.0.0` fails, and the store raises `DistNetworkError`.
4. A running `TCPStore` listens on `[::]:<port>`, and the probe on `0.0.0.0` fails for its port.

The [libuv backend](/app/_my_src/pytorch/torch/csrc/distributed/c10d/TCPStoreLibUvBackend.cpp#L1260-L1270) binds `::` first and falls back to `0.0.0.0` if that fails. Assumption, not traced: in item: facts 1-2, the fallback succeeds, and the client then connects to the other listener on `::1`.

## Consequences

1. A probe on `0.0.0.0` finds the port of another torchrun, but not each listener that breaks torchrun.
2. A busy port does not always give `EADDRINUSE`: a test that starts torchrun needs a time limit.

## How the facts were established

[CPU probes](tcpstore-ipv6-listener-hang_code.md) on Linux on 2026-12-23, CPython 3.12.3, torch `2.13.0+git3369fa2`. A listener that answers or closes the connection was not tested.
