"""Halo-row exchange of the row-sharded VAE decode: begin(buf, f0) after the edge rows of frames f0.. are written,
finish(token) before the conv that reads them."""

from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

from xfuser.model_executor.layers.vae_sharded import kernels as K


class HaloNccl:
    """Neighbour rows over NCCL point-to-point (any backend that supports batch_isend_irecv)."""

    def __init__(self, group, rank: int, world: int):
        self.group, self.rank, self.world = group, rank, world
        self.global_rank = lambda i: dist.get_global_rank(group, i)
        self.replicate = False  # image-edge halo rows: zeros, or copies of the edge row

    def begin(self, buf: torch.Tensor, f0: int, depth: int = 1):
        r, n = self.rank, self.world
        F, H2, W, C = buf.shape
        nF = F - f0
        up = torch.empty(nF * depth * W * C, device=buf.device, dtype=buf.dtype) if r > 0 else None
        dn = torch.empty(nF * depth * W * C, device=buf.device, dtype=buf.dtype) if r < n - 1 else None
        K.halo_pack(buf, f0, up, dn, depth)
        ops, recv_up, recv_dn = [], None, None
        if up is not None:
            recv_up = torch.empty_like(up)
            ops += [
                dist.P2POp(dist.isend, up, self.global_rank(r - 1), self.group),
                dist.P2POp(dist.irecv, recv_up, self.global_rank(r - 1), self.group),
            ]
        if dn is not None:
            recv_dn = torch.empty_like(dn)
            ops += [
                dist.P2POp(dist.isend, dn, self.global_rank(r + 1), self.group),
                dist.P2POp(dist.irecv, recv_dn, self.global_rank(r + 1), self.group),
            ]
        reqs = dist.batch_isend_irecv(ops) if ops else []
        return (buf, f0, reqs, recv_up, recv_dn, up, dn, depth)

    def finish(self, token) -> None:
        buf, f0, reqs, recv_up, recv_dn, _, _, depth = token
        for req in reqs:
            req.wait()
        K.halo_unpack(buf, f0, recv_up, recv_dn, depth, self.replicate)


class HaloSdma:
    """Neighbour rows on the SDMA copy engines (xfuser.core.distributed.sdma.transport), one 2-rank process group
    per neighbouring pair. A neighbour can run one exchange ahead, and a channel's signal reads 1 until its waiter
    resets it, so inbox slots and channels are kept per exchange parity. Slots grow with the largest halo message
    (both ranks of a pair exchange the same shape at the same call, so the growth is collective)."""

    def __init__(self, group, rank: int, world: int, kernel_issue: bool = False):
        from xfuser.core.distributed.sdma import transport

        self.rank, self.world = rank, world
        ranks = dist.get_process_group_ranks(group)
        assert world == dist.get_world_size(), "SDMA halos need the VAE group to be the whole world"
        # pair i = ranks (i, i + 1) of the VAE group. new_group is collective over the world and its group names
        # come from a per-process counter, so every rank creates every pair, in the same order.
        pgs = [dist.new_group([ranks[i], ranks[i + 1]]) for i in range(world - 1)]
        self.pairs: Dict[int, Tuple[dist.ProcessGroup, object]] = {}
        for i in (rank - 1, rank):  # my upper pair first: a chain, so the pairwise setups never wait in a cycle
            if 0 <= i < world - 1:
                self.pairs[i] = (pgs[i], transport.group_for(pgs[i], kernel_issue))
        self.seq = 0
        self.slot = 0
        self.replicate = False  # image-edge halo rows: zeros, or copies of the edge row
        self.send: Optional[torch.Tensor] = None
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _inbox(self, g):
        return g.buffer("vae_halo_inbox", 2 * self.slot)

    def _grow(self, nb: int) -> None:
        if nb <= self.slot:
            return
        self.slot = 1 << (nb - 1).bit_length()
        # our last outbound copies may still be reading the old send buffer (a neighbour's signal says its data
        # landed here, not that ours landed there): let them finish before the allocator can reuse that memory
        torch.cuda.synchronize(self.device)
        self.send = torch.empty(4 * self.slot, dtype=torch.uint8, device=self.device)
        # Inbox slots sit at parity * slot, so the new layout overlaps the old one: a neighbour must not write in
        # the new layout before this rank has unpacked everything it sent in the old one (it may run one exchange
        # ahead). Device work is drained above; a barrier per pair (in pair order: a chain, no cycle) holds both
        # members until each is drained. The buffer itself may be reused (another install on the same ranks).
        for i in sorted(self.pairs):  # collective per pair; same order on both members
            pg, g = self.pairs[i]
            self._inbox(g)
            dist.barrier(group=pg)

    def begin(self, buf: torch.Tensor, f0: int, depth: int = 1):
        r = self.rank
        F, H2, W, C = buf.shape
        nb = (F - f0) * depth * W * C * 2
        legs = [(self.pairs[i], side) for i, side in ((r - 1, "up"), (r, "dn")) if i in self.pairs]
        if not legs:
            return (buf, f0, [], nb, 0, depth)
        self._grow(nb)
        self.seq += 1
        par = self.seq % 2
        sends = {}
        for _, side in legs:
            j = 0 if side == "up" else 1
            sends[side] = self.send[(par * 2 + j) * self.slot : (par * 2 + j) * self.slot + nb].view(torch.bfloat16)
        K.halo_pack(buf, f0, sends.get("up"), sends.get("dn"), depth)
        stream = torch.cuda.current_stream()
        calls = []
        for (_, g), side in legs:
            inbox = self._inbox(g)
            slot = self.slot
            route = g.route(
                ("vae_halo", par, nb, slot),
                lambda inbox=inbox, slot=slot: [[(0, inbox, par * slot, nb)]],
                par,
            )
            call = g.begin()
            call.send(route, sends[side], stream, last=True)
            calls.append((call, g, side))
        return (buf, f0, calls, nb, par, depth)

    def finish(self, token) -> None:
        buf, f0, calls, nb, par, depth = token
        stream = torch.cuda.current_stream()
        recv = {}
        for call, g, side in calls:
            call.wait(par, stream, last=True)
            call.end(stream)
            recv[side] = self._inbox(g).local[par * self.slot : par * self.slot + nb].view(torch.bfloat16)
        K.halo_unpack(buf, f0, recv.get("up"), recv.get("dn"), depth, self.replicate)


def exchange(halo, buf, f0, depth=1):
    halo.finish(halo.begin(buf, f0, depth))


def auto_halo() -> str:
    """SDMA with kernel-issued copies where the transport validates them, else host-issued SDMA, else NCCL."""
    try:
        from xfuser.core.distributed.sdma import transport

        if torch.version.hip is None or not transport.available():
            return "nccl"
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        return "sdma_kernel" if arch in transport.KERNEL_ISSUE_ARCHS else "sdma"
    except Exception:  # noqa: BLE001
        return "nccl"
