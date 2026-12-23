# A port free on localhost can be busy for TCPStore

## Facts

1. With an IPv4 TCP listener already on `127.0.0.2:46685`, a socket bound to `localhost:46685` successfully (`127.0.0.1`). With the probe socket closed and the same listener still active, `torch.distributed.TCPStore` as master on `localhost` raised `DistNetworkError` with `EADDRINUSE` on that port.
2. The static [torchrun rendezvous](/venv/lib/python3.12/site-packages/torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py#L63-L77) starts this store on rank zero. In the available PyTorch source, the [libuv backend](/app/_my_src/pytorch/torch/csrc/distributed/c10d/TCPStoreLibUvBackend.cpp#L1260-L1270) tries IPv6 and then IPv4. It [binds a wildcard address](/app/_my_src/pytorch/torch/csrc/distributed/c10d/TCPStoreLibUvBackend.cpp#L268-L295) (`::` or `0.0.0.0`), not only the client address.

## Consequences

1. Probing a single loopback address cannot certify that the store can listen. A wildcard bind checks a wider address scope.
2. This failure is separate from another process taking a port after the probe closes ([torchrun-master-port-zero.md](torchrun-master-port-zero.md): consequence 1).

## How the facts were established

[CPU probe](tcpstore-bind-scope_code.md) on Linux on 2026-12-23, CPython 3.12.3, torch `2.13.0+git3369fa2`. The probe tests a specific candidate, not how often a port allocator selects it. No other host, backend or IPv6-only environment tested. The source describes the mechanism; the probe tested the installed binary directly.
