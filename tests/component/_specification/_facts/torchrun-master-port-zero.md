# Port 0 works for one directly started rank, not for `torchrun --master_port`

## Facts

In torch `2.13.0+git3369fa2`, one node, backend `gloo`:

1. `torchrun --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=0` fails. The agent creates its store on a
   port that the system selects, but it gives the literal port of the command line to the ranks, so each rank gets
   `MASTER_PORT=0` and cannot connect
   ([static_tcp_rendezvous.py](/venv/lib/python3.12/site-packages/torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py),
   `next_rendezvous()`).
2. `torchrun` without `--master_port` on one node does not use port 29500. It selects the rendezvous `c10d` with the
   endpoint `localhost:0`, as `--standalone` does, and the ranks get the port that the system selected. Two such runs work
   at the same time ([run.py:988-1016](/venv/lib/python3.12/site-packages/torch/distributed/run.py#L988-L1016)).
3. Two runs at the same time work if each gets its own free port in `--master_port`. With the same port, the second run
   fails with `EADDRINUSE`. Three runs one after the other on the same port worked, without a wait between them.
4. One rank that is started directly, without torchrun, with `RANK=0`, `WORLD_SIZE=1`, `MASTER_ADDR=localhost` and
   `MASTER_PORT=0`, initializes a process group with `env://`, also two such ranks at the same time. This works only
   with a world size of 1, because no other rank must learn the port.
5. The `xdit` launcher always gives `--master_port` to torchrun, with the default 29500
   ([cli.py:23](../../../../xfuser/cli.py#L23), [cli.py:210](../../../../xfuser/cli.py#L210)), so the case of item: fact 2
   does not occur there.
6. An import of `xfuser.runner` in a process without `RANK` sets `RANK=0`, `WORLD_SIZE=1`, `MASTER_ADDR=localhost` and
   `MASTER_PORT=12355` in `os.environ` ([runner.py:18-22](../../../../xfuser/runner.py#L18-L22)). A child process inherits
   them.

## Consequences

1. A test that starts torchrun with `--master_port` can select a port by binding a socket to port 0, reading the
   number and closing the socket. Another process can take the port before torchrun binds it. A conflict can give
   `EADDRINUSE` or a timeout ([tcpstore-ipv6-listener-hang.md](tcpstore-ipv6-listener-hang.md): facts 1-3).
2. A test that starts one rank directly uses `MASTER_PORT=0` and has no such race.
3. Two instances that run one after the other can use the same port.
4. A test sets all these variables explicitly for a directly started rank, because an earlier import can have left
   other values in the environment (item: fact 6).

## How the facts were established

item: facts 1-4: CPU probe on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2 at `/venv`
([torchrun-master-port-zero_code.md](torchrun-master-port-zero_code.md)), and the cited source. The runs one after the
other used `rank.py` of the appendix with two ranks and `HOLD=0`. item: facts 5-6: source
only, xDiT commit `e44bd6b`.
