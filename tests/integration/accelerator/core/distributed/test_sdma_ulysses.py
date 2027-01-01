"""Ulysses attention with its all-to-alls on SDMA engines: the exchange, and USP on it."""

import contextlib

import pytest

pytestmark = [pytest.mark.multi_gpu, pytest.mark.rocm]

# The backend the SDMA path runs with in production. SDPA, reading the bshd inbox views
# directly, has given rare run-to-run differences under heavy neighbour traffic even though
# the views it read held the right data before and after.
BACKEND = "AITER"
HEAD_DIM = 64
# Options every Ulysses all-to-all config of a worker carries (`_configure`); a worker whose
# sends a kernel issues sets kernel_issue here before its first call. Without it the host issues
# them (`_configure`).
_OPTIONS = {}


def _kernel_issue_built():
    """Whether the transport library has, or would be built with, the kernel-issued path. Asked
    without a GPU: the test process starts no device context."""
    import ctypes
    import os

    from xfuser.core.distributed.sdma import build

    prebuilt = os.environ.get("XDIT_SDMA_LIB")
    if prebuilt:
        return bool(ctypes.CDLL(prebuilt).sx_kernel_issue())
    return bool(build.thunk_flags(build.find_hipcc()))


@pytest.fixture(params=[False, True], ids=["host-issued", "kernel-issued"])
def kernel_issue(request):
    """Who issues the SDMA sends: the host, or a kernel on the stream."""
    if request.param and not _kernel_issue_built():
        pytest.skip("the SDMA transport library has no kernel-issued path here (no static KFD thunk)")
    return request.param


@pytest.fixture
def kernel_issued():
    if not _kernel_issue_built():
        pytest.skip("the SDMA transport library has no kernel-issued path here (no static KFD thunk)")


def _setup(rank, world_size, init_method, ulysses, cfg=1, **args):
    import torch

    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(classifier_free_guidance_degree=cfg, ulysses_degree=ulysses)
    engine_config, _ = xFuserArgs(
        attention_backend=BACKEND, ulysses_degree=ulysses, use_cfg_parallel=cfg > 1, **args
    ).create_config()
    initialize_runtime_state(engine_config=engine_config)
    get_runtime_state().set_attention_backend(BACKEND)
    return torch.device("cuda", rank)


def _set_config(config):
    """Make `config` the runtime's Ulysses all-to-all options; returns the previous ones."""
    from xfuser.core.distributed import get_runtime_state

    runtime_config = get_runtime_state().runtime_config
    previous, runtime_config.ulysses_a2a = runtime_config.ulysses_a2a, config
    return previous


def _configure(mode, head_groups, **options):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig

    return _set_config(UlyssesA2AConfig(mode, head_groups, **{"kernel_issue": "off", **_OPTIONS, **options}))


@contextlib.contextmanager
def _ranks(rank, world_size, init_method, cfg=1, compiled=False, **args):
    """This rank's parallel state (`_setup`, Ulysses over `world_size // cfg` ranks, xFuserArgs
    `args`); yields its device. The state is torn down either way."""
    import torch

    from xfuser.core.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    try:
        yield _setup(rank, world_size, init_method, world_size // cfg, cfg, **args)
    finally:
        _OPTIONS.clear()
        if compiled:
            # Graphs that captured RCCL kernels keep destroying their communicator from returning.
            torch.compiler.reset()
            torch.cuda.synchronize()
        destroy_model_parallel()
        destroy_distributed_environment()


@contextlib.contextmanager
def _configured(mode, head_groups, **options):
    """The runtime's Ulysses all-to-all options set as `_configure` does, restored on exit."""
    previous = _configure(mode, head_groups, **options)
    try:
        yield
    finally:
        _set_config(previous)


@contextlib.contextmanager
def _on_timeout(mode, wait_s):
    """The transport's flag waits give up after `wait_s` seconds and then act per `mode`, as of
    its first use; yields the transport module."""
    import os

    os.environ["XDIT_SDMA_WAIT_S"] = wait_s
    from xfuser.core.distributed.sdma import transport

    previous = transport.set_on_timeout(mode)
    try:
        yield transport
    finally:
        transport.set_on_timeout(previous)


@contextlib.contextmanager
def _counted_begins():
    """Count the calls that go through the SDMA transport (one `PeerGroup.begin` each)."""
    from xfuser.core.distributed.sdma import transport

    original, calls = transport.PeerGroup.begin, []

    def counted(group):
        calls.append(1)
        return original(group)

    transport.PeerGroup.begin = counted
    try:
        yield calls
    finally:
        transport.PeerGroup.begin = original


@contextlib.contextmanager
def _fp8_comms(attn, scale):
    """FP8 communication with the AITER FP8 backend and synced scales, as after calibration (a
    fixed --fp8_comms_scale): `attn` is the one eligible layer, `owner` stands for the transformer."""
    import torch

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import fp8_comms, get_runtime_state

    runtime = get_runtime_state()
    # As the runtime's backend it prepares the rotation its FP8 path applies to Q and K.
    runtime.set_attention_backend(AttentionBackendType.AITER_FP8.name)
    owner = torch.nn.Module()
    fp8_comms.register_fp8_comms_eligible_modules(owner, [attn])
    fp8_comms.install_fp8_comms_layer_state(owner, [attn])
    runtime.fp8_comms = fp8_comms.Fp8CommsState(fixed_scale=scale)
    runtime.fp8_comms.register_model(owner, 1)
    try:
        yield
    finally:
        runtime.fp8_comms = None


def _bhsd(generator, device, batch, seq, heads, head_dim=HEAD_DIM):
    """A [b, H, s, d] view of a [b, s, H, d] tensor, as models hand Q/K/V to USP."""
    import torch

    x = torch.randn(batch, seq, heads, head_dim, generator=generator, device=device, dtype=torch.bfloat16)
    return x.transpose(1, 2)


def exchange_mismatches(group, case, seed, rccl=False, qk_first=False, kernel_issue=False):
    """Run one exchange and count wrong elements, over every view attention sees and the output.

    Each rank all-gathers the inputs to know what each head group's views must hold, joint rows
    included; the stand-in for attention returns 2 * Q + 1, exact in any layout, so the output
    of this rank must be 2 * Q + 1 for its own rows. `kernel_issue`: a kernel issues the sends.
    """
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed.sdma import ulysses

    batch, s_q, s_kv, hq, hkv, extras, joint_rows, front, groups = case
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(seed * 1000 + dist.get_rank())
    q = _bhsd(generator, device, batch, s_q, hq * world)
    k, v = (_bhsd(generator, device, batch, s_kv, hkv * world) for _ in range(2))
    tensors = [q, k, v, *(_bhsd(generator, device, batch, s_q, hq * world) for _ in range(extras))]
    joint = [_bhsd(generator, device, batch, joint_rows, hkv).contiguous() for _ in range(2)] if joint_rows else None
    full = []
    for x in tensors:
        parts = [torch.empty_like(x.contiguous()) for _ in range(world)]
        dist.all_gather(parts, x.contiguous(), group=group)
        full.append(torch.cat(parts, dim=2))
    heads = [x.shape[1] // world for x in tensors]
    sizes = ulysses.head_split(heads, groups)
    counts = [torch.zeros((), dtype=torch.int64, device=device) for _ in sizes]
    calls = []

    def attend(*views):
        gi = len(calls)
        calls.append(gi)
        for t, view in enumerate(views):
            off, h = sum(sizes[i][t] for i in range(gi)), sizes[gi][t]
            want = full[t][:, rank * heads[t] + off : rank * heads[t] + off + h]
            if joint and t in (1, 2):
                own = joint[t - 1][:, off : off + h]
                want = torch.cat([own, want] if front else [want, own], dim=2)
            counts[gi].add_((view != want).sum())
        return views[0] * 2 + 1

    kv = (joint_rows, 0) if front else (0, joint_rows)
    reserved = [(0, 0), kv, kv] + [(0, 0)] * extras
    local = [None, *joint] + [None] * extras if joint else None
    if qk_first:
        # Each head group in two sends: Q and K first, then the rest.
        rows = [x.shape[2] for x in tensors]
        exchange = ulysses.Exchange.make(world, batch, HEAD_DIM, q.dtype, rows, heads, reserved, groups)
        ulysses.begin(group, exchange, kernel_issue=kernel_issue)
        offsets = [0] * len(tensors)
        for gi, group_sizes in enumerate(sizes):
            pieces = [ulysses.pieces_from_heads(x, world, offsets[t], group_sizes[t]) for t, x in enumerate(tensors)]
            offsets = [o + h for o, h in zip(offsets, group_sizes)]
            ulysses.send(group, gi, ulysses.pack_group(pieces[:2]), (0, 1))
            ulysses.send(group, gi, ulysses.pack_group(pieces[2:]))
        out = ulysses.finish(group, attend, local)
    else:
        out = ulysses.attention(tensors, attend, group, groups, reserved, local, rccl, kernel_issue)
    wrong = (out != q.transpose(1, 2) * 2 + 1).sum() + sum(counts)
    return int(wrong.item())


# (batch, Q rows, K/V rows, Q heads per rank, K/V heads per rank, extra tensors, joint rows,
#  joint in front, head groups)
EXCHANGES = [
    (1, 96, 96, 5, 5, 0, 0, True, 1),
    (1, 96, 96, 5, 5, 0, 0, True, 2),
    (1, 96, 96, 5, 5, 0, 0, True, 5),
    (2, 64, 64, 6, 6, 0, 0, True, 3),
    # Joint text in front and behind: Q carries the joint rows, K/V get them locally.
    (1, 72, 64, 6, 6, 0, 8, True, 2),
    (1, 72, 64, 6, 6, 0, 8, False, 3),
    # Grouped-query K/V (4 query heads per K/V head) and an extra Q-shaped tensor.
    (1, 64, 64, 8, 2, 1, 0, True, 2),
    # Larger than every call before it: the shared buffers grow.
    (1, 1024, 1024, 5, 5, 0, 0, True, 2),
]


def _exchange_worker(rank, world_size, init_method, cfg, rccl, kernel_issue=False):
    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group

    def mismatches(case, seed):
        return exchange_mismatches(get_ulysses_parallel_group(), case, seed, rccl, kernel_issue=kernel_issue)

    with _ranks(rank, world_size, init_method, cfg):
        for index, case in enumerate(EXCHANGES):
            # Several calls in a row, as layers make them, each with new data.
            for call in range(3):
                wrong = mismatches(case, 10 * index + call)
                assert wrong == 0, f"{case}: {wrong} wrong elements"
        # Then every call a different shape, head-group count and stream setting than the one
        # before, as a model's different attention layers make them: the layout, copy plans and
        # flag words change between consecutive calls.
        for sweep in range(2):
            for index, case in enumerate(EXCHANGES):
                wrong = mismatches(case, 1000 + 100 * sweep + index)
                assert wrong == 0, f"interleaved {case}: {wrong} wrong elements"
        dist.barrier()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_sdma_exchange(accelerator_ranks, world_size, kernel_issue):
    accelerator_ranks(_exchange_worker, world_size=world_size, timeout=600, args=(1, False, kernel_issue))


@pytest.mark.parametrize("world_size", [4, 8])
def test_sdma_exchange_under_cfg_parallel(accelerator_ranks, world_size, kernel_issue):
    accelerator_ranks(_exchange_worker, world_size=world_size, timeout=600, args=(2, False, kernel_issue))


def _reinit_worker(rank, world_size, init_method):
    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group

    small, large = EXCHANGES[0], EXCHANGES[-1]
    # The same process sets up the same Ulysses group again, as a long-lived runner can. The
    # second time, the large call grows the shared buffers, which is collective on the group.
    for setup, cases in enumerate([[small], [small, large]]):
        with _ranks(rank, world_size, f"{init_method}-{setup}"):
            for index, case in enumerate(cases):
                wrong = exchange_mismatches(get_ulysses_parallel_group(), case, 10 * setup + index)
                assert wrong == 0, f"setup {setup}, {case}: {wrong} wrong elements"
            dist.barrier()


def test_sdma_exchange_after_the_parallel_state_is_set_up_again(accelerator_ranks):
    accelerator_ranks(_reinit_worker, world_size=2, timeout=300)


def _many_releases_worker(rank, world_size, init_method, releases, kernel_issue):
    import torch
    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group

    nbytes = 1 << 20
    # A lost flag then raises in the next check, and does not abort the process.
    with _on_timeout("raise", "5") as transport, _ranks(rank, world_size, init_method) as device:
        group = get_ulysses_parallel_group()
        stream = torch.cuda.current_stream()
        for release in range(releases):
            # As destroy_model_parallel() does each time a long-lived process sets up again.
            transport.close_all()
            g = transport.group_for(group, kernel_issue)
            inbox = g.buffer("inbox", nbytes)
            route = g.route("inbox", lambda: [[(0, inbox, 0, nbytes)]], 0)
            src = torch.full((nbytes // 8,), release * world_size + rank, dtype=torch.int64, device=device)
            call = g.begin()
            # A kernel-issued call's last send and wait also use the group's own-sends words.
            call.send(route, src, stream, last=True)
            call.wait(0, stream, last=True)
            received = inbox.local.view(torch.int64)
            torch.cuda.synchronize()
            peer = g.peers[0]
            try:
                transport.raise_if_waits_gave_up()
                failure = 0 if bool((received == release * world_size + peer).all()) else 2
            except RuntimeError:
                failure = 1
            # Both ranks fail the same release, so neither waits in a collective for the other.
            failures = torch.tensor([failure], device=device)
            dist.all_reduce(failures, op=dist.ReduceOp.MAX)
            assert not failures.item(), (
                f"release {release}: {['', 'a flag wait gave up', 'wrong data'][int(failures.item())]}"
            )


def test_sdma_exchange_after_many_releases(accelerator_ranks, kernel_issue):
    accelerator_ranks(_many_releases_worker, world_size=2, timeout=300, args=(300, kernel_issue))


def test_packed_exchange_over_rccl(accelerator_ranks):
    accelerator_ranks(_exchange_worker, world_size=4, timeout=600, args=(1, True))


def _split_send_worker(rank, world_size, init_method, kernel_issue):
    from xfuser.core.distributed import get_ulysses_parallel_group

    with _ranks(rank, world_size, init_method):
        for call in range(12):
            case = (1, 96 if call % 3 else 1024, 96 if call % 3 else 1024, 5, 5, 0, 0, True, 1 + call % 2)
            for qk_first in (False, True):
                wrong = exchange_mismatches(
                    get_ulysses_parallel_group(), case, call, qk_first=qk_first, kernel_issue=kernel_issue
                )
                assert wrong == 0, f"qk_first={qk_first}, call={call}: {wrong} wrong elements"


def test_head_groups_sent_in_parts(accelerator_ranks, kernel_issue):
    """Q and K sent before V, with one and two head groups, between calls sent whole."""
    accelerator_ranks(_split_send_worker, world_size=2, timeout=300, args=(kernel_issue,))


PACKED_HEAD_DIM = 128


def _rows_format(rank, world, rows, heads, valid_kv_len):
    """A stand-in packed format: a receiver's payload holds each head's rows from every sender in
    turn (BF16), its scales one byte per (sender, row, head), with padding past the view. A
    sender's part of its staging image is its rows head by head, then their scale bytes. K and V
    rows past `valid_kv_len` are not sent."""
    from xfuser.core.distributed.sdma import ulysses

    h = heads // world
    head_bytes = rows * PACKED_HEAD_DIM * 2
    layouts = []
    for role in range(3):
        sent = rows if role == 0 or valid_kv_len is None else max(0, min(rows, valid_kv_len - rank * rows))
        ranges = [
            ulysses.PackedRange("payload", j * head_bytes, (j * world + rank) * head_bytes, sent * PACKED_HEAD_DIM * 2)
            for j in range(h)
        ]
        ranges.append(ulysses.PackedRange("scale", h * head_bytes, rank * rows * h, sent * h))
        layouts.append(
            ulysses.PackedLayout(
                payload_bytes=world * h * head_bytes,
                scale_bytes=world * rows * h + 64,
                scale_view_bytes=world * rows * h,
                stage_bytes=h * head_bytes + rows * h,
                ranges=tuple(r for r in ranges if r.length),
            )
        )
    return layouts


def _rows_image(values, scales):
    """A sender's staging image in `_rows_format`: values [rows, world, h, d], scales [world, rows, h]."""
    import torch

    parts = []
    for p in range(values.shape[1]):
        payload = values[:, p].transpose(0, 1).contiguous().view(torch.uint8).reshape(-1)
        parts += [payload, scales[p].reshape(-1)]
    return torch.cat(parts)


def _packed_wire_worker(rank, world_size, init_method, kernel_issue):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import get_ulysses_parallel_group
    from xfuser.core.distributed.sdma import ulysses

    with _ranks(rank, world_size, init_method) as device, torch.set_grad_enabled(False):
        ulysses.register_packed_format("test-rows", _rows_format)
        group = get_ulysses_parallel_group()
        failures = []
        # (rows per rank, heads, K/V rows trimmed off the end, head groups), each after a dense call.
        for call, (rows, heads, trim, groups) in enumerate([(64, 8, 0, 1), (64, 8, 40, 2), (256, 16, 100, 4)]):
            wrong = exchange_mismatches(group, (1, 96, 96, 5, 5, 0, 0, True, 2), call, kernel_issue=kernel_issue)
            if wrong:
                failures.append(f"dense call before packed call {call}: {wrong} wrong elements")
            valid = rows * world_size - trim if trim else None
            per_rank = heads // world_size
            wire = ulysses.PackedWire("test-rows", valid)
            ex = ulysses.Exchange.make(
                world_size, 1, PACKED_HEAD_DIM, torch.bfloat16, [rows] * 3, [per_rank] * 3, [(0, 0)] * 3, groups, wire
            )

            def generator(p, t):
                return torch.Generator(device).manual_seed(100 * call + 3 * p + t)

            # Every rank's inputs, so each rank knows what every sender put in its buffers.
            values = [
                [
                    torch.randn(
                        rows, world_size, per_rank, PACKED_HEAD_DIM, generator=generator(p, t), device=device
                    ).to(torch.bfloat16)
                    for t in range(3)
                ]
                for p in range(world_size)
            ]
            scales = [
                [
                    torch.randint(0, 256, (world_size, rows, per_rank), generator=generator(p, t), device=device).to(
                        torch.uint8
                    )
                    for t in range(3)
                ]
                for p in range(world_size)
            ]
            seen = []

            def attend(*views, heads):
                seen.append([v.clone() for v in views])
                out = torch.full((1, heads, world_size * rows, PACKED_HEAD_DIM), rank + 1.0, device=device)
                return out.to(torch.bfloat16)

            ulysses.begin(group, ex, kernel_issue=kernel_issue)
            for gi, (h, _, _) in enumerate(ex.sizes):
                off = ex.head_offset(gi, 0)
                for t in range(3):
                    image = _rows_image(values[rank][t][:, :, off : off + h], scales[rank][t][:, :, off : off + h])
                    ulysses.send(group, gi, image, [t])
            out = ulysses.finish(group, attend)

            wrong = []
            for gi, (h, _, _) in enumerate(ex.sizes):
                off = ex.head_offset(gi, 0)
                for t in range(3):
                    payload = seen[gi][2 * t].view(torch.bfloat16).view(h, world_size, rows, PACKED_HEAD_DIM)
                    scale = seen[gi][2 * t + 1].view(world_size, rows, h)
                    for p in range(world_size):
                        sent = rows if t == 0 or valid is None else max(0, min(rows, valid - p * rows))
                        if not torch.equal(
                            payload[:, p, :sent], values[p][t][:sent, rank, off : off + h].transpose(0, 1)
                        ):
                            wrong.append(f"group {gi} {'QKV'[t]} payload from rank {p}")
                        if not torch.equal(scale[p, :sent], scales[p][t][rank, :sent, off : off + h]):
                            wrong.append(f"group {gi} {'QKV'[t]} scales from rank {p}")
            # Output: rank p's attention returned p + 1 for its heads.
            order = [
                p * per_rank + ex.head_offset(gi, 0) + j
                for gi, (h, _, _) in enumerate(ex.sizes)
                for p in range(world_size)
                for j in range(h)
            ]
            expect = torch.tensor([o // per_rank + 1.0 for o in order])
            if not torch.equal(out[0, :, order].float().mean((0, 2)).cpu(), expect):
                wrong.append("output")
            if wrong:
                failures.append(f"rows {rows}, heads {heads}, trim {trim}, groups {groups}: {wrong}")
        assert not failures, failures
        dist.barrier()


def test_packed_wire_carries_a_format_buffers(accelerator_ranks, kernel_issue):
    """Q, K and V in a packed format land in every rank's buffers where the senders' layouts place
    them, with head groups and trimmed K/V, each call after a dense one; the output comes back dense."""
    accelerator_ranks(_packed_wire_worker, world_size=4, timeout=600, args=(kernel_issue,))


def _ring_wrap_worker(rank, world_size, init_method, batch):
    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group
    from xfuser.core.distributed.sdma import transport

    # Many head groups: many small sends per call, so the commands fill a queue quickly.
    case = (batch, 32, 32, 16, 16, 0, 0, True, 16)
    with _ranks(rank, world_size, init_method):
        group = get_ulysses_parallel_group()
        call = 0
        # Until every queue has been written twice over.
        while call == 0 or min(transport.debug_issued_bytes(group)) < 2 * transport.RING_BYTES + 4096:
            wrong = exchange_mismatches(group, case, call, kernel_issue=True)
            assert wrong == 0, f"call {call}: {wrong} wrong elements"
            call += 1
            assert call < 20000, transport.debug_issued_bytes(group)
        dist.barrier()


@pytest.mark.parametrize("batch", [1, 4], ids=["3 copies a send", "12 copies a send"])
def test_kernel_issued_sends_wrap_their_queue(accelerator_ranks, kernel_issued, batch):
    """The kernel writes its commands into a ring it starts over in; every call stays right, whether
    one thread or a wave writes a peer's."""
    accelerator_ranks(_ring_wrap_worker, world_size=2, timeout=900, args=(batch,))


def _qk_first_compiled_worker(rank, world_size, init_method):
    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group
    from xfuser.core.distributed.sdma import ulysses
    from xfuser.model_executor.layers import usp_sdma
    from xfuser.model_executor.layers.usp import USP

    with _ranks(rank, world_size, init_method) as device:
        group = get_ulysses_parallel_group()

        @torch.compile(fullgraph=True)
        def layer(hidden, weight, qk_first):
            query = torch.nn.functional.linear(hidden, weight).unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)
            key = query * 2
            if qk_first:
                spec = ulysses.encode(world_size, 1, HEAD_DIM, [hidden.shape[1]] * 3, [5] * 3, [(0, 0)] * 3, 1)
                token = torch.ops.xfuser.sdma_ulysses_begin(query, spec, group.group_name, "sdma")
                packed_qk = ulysses.pack_group(
                    [ulysses.pieces_from_heads(tensor, world_size, 0, 5) for tensor in (query, key)]
                )
                token = torch.ops.xfuser.sdma_ulysses_send(token, packed_qk, 0, [0, 1], group.group_name)
                value = usp_sdma.after(token, linear, hidden) * 3
                value = value.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)
                packed_value = ulysses.pack_group([ulysses.pieces_from_heads(value, world_size, 0, 5)])
                token = torch.ops.xfuser.sdma_ulysses_send(token, packed_value, 0, [2], group.group_name)
                return usp_sdma.finish(
                    token,
                    [packed_qk, packed_value],
                    spec,
                    joint_key=None,
                    joint_value=None,
                    extra_names=(),
                    backend=BACKEND,
                    dropout_p=0.0,
                    is_causal=False,
                    attention_kwargs={},
                    kv_head_repeat=1,
                    group=group,
                )
            value = (torch.nn.functional.linear(hidden, weight) * 3).unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)
            return USP(query, key, value)

        generator = torch.Generator(device=device).manual_seed(rank)
        weight = (
            torch.randn(5 * world_size * HEAD_DIM, 128, generator=generator, device=device, dtype=torch.bfloat16) * 0.05
        )
        linear = torch.nn.Linear(128, weight.shape[0], bias=False)
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        linear._xfuser_sdma_after = "weight"
        usp_sdma._order(linear, "weight")
        for call in range(8):
            hidden = torch.randn(1, 256, 128, generator=generator, device=device, dtype=torch.bfloat16)
            expected = _usp_call(lambda inputs, weights: layer(inputs, weights, False), hidden, weight, "packed", 1)
            actual = layer(hidden, weight, True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda message: f"call {call}: {message}")


def test_qk_first_ops_compiled_match_packed(accelerator_ranks):
    """The ops sending Q/K, then V projected behind the send, in one compiled graph."""
    accelerator_ranks(_qk_first_compiled_worker, world_size=2, timeout=600)


def _lifetime_worker(rank, world_size, init_method):
    import torch.distributed as dist
    import gc
    import weakref

    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group

    from xfuser.core.distributed.sdma import ulysses

    with _ranks(rank, world_size, init_method) as device:
        group = get_ulysses_parallel_group()
        generator = torch.Generator(device=device).manual_seed(rank)
        q, k, v = (_bhsd(generator, device, 1, 256, 4 * world_size) for _ in range(3))
        ex = ulysses.Exchange.make(world_size, 1, HEAD_DIM, q.dtype, [256] * 3, [4] * 3, [(0, 0)] * 3, 1)
        ulysses.begin(group, ex)
        packed = ulysses.pack_group([ulysses.pieces_from_heads(x, world_size, 0, 4) for x in (q, k, v)])
        alive = weakref.ref(packed)
        ulysses.send(group, 0, packed)
        # The caller drops its tensor, as compiled code may right after the send: the engines may
        # still be reading it, so the call must keep it until finish.
        del packed
        gc.collect()
        assert alive() is not None
        out = ulysses.finish(group, lambda q, k, v: q * 2 + 1)
        gc.collect()
        assert alive() is None
        torch.testing.assert_close(out, q.transpose(1, 2) * 2 + 1, rtol=0, atol=0)
        dist.barrier()


def test_packed_tensors_live_until_finish(accelerator_ranks):
    accelerator_ranks(_lifetime_worker, world_size=2, timeout=300)


def _compiled_worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    with _ranks(rank, world_size, init_method) as device, torch._dynamo.config.patch(recompile_limit=64):

        @torch.compile
        def layer(x, w):
            # A projection and the exchange in one graph, as a compiled block runs them; the pack
            # fuses into the kernel producing Q/K/V.
            q, k, v = (torch.nn.functional.linear(x, w) * (i + 1) for i in range(3))
            q, k, v = (t.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2) for t in (q, k, v))
            from xfuser.model_executor.layers.usp import USP

            return USP(q, k, v)

        generator = torch.Generator(device=device).manual_seed(rank)
        heads = 6 * world_size
        w = torch.randn(heads * HEAD_DIM, 256, generator=generator, device=device, dtype=torch.bfloat16) * 0.05
        # Head groups change from call to call, which changes how buffers are laid out and reused.
        for call, groups in enumerate((1, 2, 1, 3, 2, 1, 2, 1)):
            x = torch.randn(1, 384, 256, generator=generator, device=device, dtype=torch.bfloat16)
            expected = _usp_call(layer, x, w, "packed", groups)
            actual = _usp_call(layer, x, w, "sdma", groups)
            # The same layout either way, so the backend rounds both the same.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda m: f"call {call}: {m}")
        dist.barrier()


def _usp_call(fn, x, w, mode, head_groups):
    with _configured(mode, head_groups):
        return fn(x, w)


def test_compiled_sdma_matches_its_layout_over_rccl(accelerator_ranks):
    accelerator_ranks(_compiled_worker, world_size=4, timeout=900)


def _cuda_graph_worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    from xfuser.model_executor.layers.usp import USP

    with (
        _ranks(rank, world_size, init_method, compiled=True) as device,
        _counted_begins() as calls,
        torch._dynamo.config.patch(recompile_limit=64),
    ):

        def layer(x, w):
            q, k, v = (torch.nn.functional.linear(x, w) * (i + 1) for i in range(3))
            q, k, v = (t.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2) for t in (q, k, v))
            return USP(q, k, v)

        # CUDA graph trees run their warmup in the graph's memory pool: the ops must not leave an
        # allocation of theirs alive there (this process has not used the SDMA transport yet).
        graphed = torch.compile(layer, mode="reduce-overhead")
        generator = torch.Generator(device=device).manual_seed(rank)
        w = torch.randn(6 * world_size * HEAD_DIM, 256, generator=generator, device=device, dtype=torch.bfloat16)
        w = w * 0.05
        for call in range(4):
            x = torch.randn(1, 384, 256, generator=generator, device=device, dtype=torch.bfloat16)
            packed = _usp_call(graphed, x, w, "packed", 2).clone()
            expected = _usp_call(layer, x, w, "packed", 2)
            torch.testing.assert_close(packed, expected, msg=lambda m: f"call {call}: {m}")
            # The SDMA ops run between the graph's partitions, on the transport, not captured.
            before = len(calls)
            actual = _usp_call(graphed, x, w, "sdma", 2).clone()
            assert len(calls) == before + 1, f"call {call}: the SDMA transport did not run"
            torch.testing.assert_close(actual, packed, rtol=0, atol=0, msg=lambda m: f"call {call}, sdma: {m}")
        dist.barrier()


def test_compiled_with_cuda_graphs_the_ops_run_between_graphs(accelerator_ranks):
    accelerator_ranks(_cuda_graph_worker, world_size=4, timeout=900)


def _captured_worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    from xfuser.model_executor.layers.usp import USP

    with (
        _ranks(rank, world_size, init_method, compiled=True) as device,
        _counted_begins() as calls,
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = True

        def layer(x, w):
            # Two attentions, as consecutive blocks are: the second works in memory the first freed.
            for _ in range(2):
                q, k, v = (torch.nn.functional.linear(x, w) * (i + 1) for i in range(3))
                q, k, v = (t.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2) for t in (q, k, v))
                x = x + USP(q, k, v).transpose(1, 2).flatten(2)[..., : x.shape[-1]]
            return x

        # One compilation per shape, each with a CUDA graph of its own.
        graphed = torch.compile(layer, mode="reduce-overhead", dynamic=False)
        reference = torch.compile(layer, dynamic=False)
        generator = torch.Generator(device=device).manual_seed(rank)
        w = torch.randn(6 * world_size * HEAD_DIM, 256, generator=generator, device=device, dtype=torch.bfloat16)
        w = w * 0.05
        # Each shape's first call is a warm-up run, its second the capture, the rest replays. The
        # shapes take turns so that a graph is captured after another shape's warm-up has grown the
        # transport's buffers (its routes are made anew inside the capture), and replayed after a
        # third shape has grown them again (it still sends into the buffers it captured, on every
        # rank).
        schedule = [384, 1536, 384, 1536, 384, 1536, 2304, 2304, 2304, 384, 1536, 2304]
        seen = {}
        for step, rows in enumerate(schedule):
            x = torch.randn(1, rows, 256, generator=generator, device=device, dtype=torch.bfloat16)
            expected = _usp_call(reference, x, w, "packed", 2)
            before = len(calls)
            with _configured("sdma", 2):
                actual = graphed(x, w).clone()
            # The same layout and the same compiled code either way.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda m: f"step {step}: {m}")
            # A warm-up run and the capture go through the transport; a replay runs no host code.
            replayed = seen.get(rows, 0) >= 2
            seen[rows] = seen.get(rows, 0) + 1
            assert (len(calls) == before) == replayed, f"step {step}: {len(calls) - before} calls on the transport"
        dist.barrier()


@pytest.mark.parametrize("world_size", [2, 8])
def test_kernel_issued_calls_replay_in_cuda_graphs(accelerator_ranks, kernel_issued, world_size):
    """Compiled with CUDA graphs, the exchange is captured with the model's kernels and replayed."""
    accelerator_ranks(_captured_worker, world_size=world_size, timeout=900)


def _usp(q, k, v, mode, head_groups, **kwargs):
    from xfuser.model_executor.layers.usp import USP

    with _configured(mode, head_groups):
        return USP(q, k, v, **kwargs)


def _usp_worker(rank, world_size, init_method, kernel_issue):
    import torch
    import torch.distributed as dist

    with _ranks(rank, world_size, init_method) as device:
        _OPTIONS["kernel_issue"] = kernel_issue
        generator = torch.Generator(device=device).manual_seed(rank)
        heads = 6 * world_size
        q, k, v = (_bhsd(generator, device, 1, 256, heads) for _ in range(3))
        jq, jk, jv = (_bhsd(generator, device, 1, 24, heads) for _ in range(3))
        calls = {
            "plain": {},
            "trailing pad": {"attention_kwargs": {"valid_kv_len": world_size * 256 - 7}},
            "joint front": dict(joint_query=jq, joint_key=jk, joint_value=jv, joint_strategy="front"),
            "joint rear": dict(joint_query=jq, joint_key=jk, joint_value=jv, joint_strategy="rear"),
            "joint front, trailing pad": dict(
                joint_query=jq,
                joint_key=jk,
                joint_value=jv,
                joint_strategy="front",
                attention_kwargs={"valid_kv_len": world_size * 256 - 7},
            ),
        }
        for name, kwargs in calls.items():
            expected = _usp(q, k, v, "default", 1, **kwargs)
            packed = _usp(q, k, v, "packed", 2, **kwargs)
            for mode in ("sdma", "packed"):
                actual = _usp(q, k, v, mode, 2, **kwargs)
                # The same layout either way, so SDMA must match it exactly.
                torch.testing.assert_close(
                    actual, packed, rtol=0, atol=0, msg=lambda m: f"{name}, {mode} vs packed: {m}"
                )
                # The backend reads bshd views on this path and contiguous bhsd on RCCL's, and may
                # round differently for the two.
                torch.testing.assert_close(actual, expected, msg=lambda m: f"{name}, {mode}: {m}")
        # Grouped-query K/V: 2 query heads per K/V head.
        kq, kk = _bhsd(generator, device, 1, 128, 4 * world_size), _bhsd(generator, device, 1, 128, 2 * world_size)
        kv = _bhsd(generator, device, 1, 128, 2 * world_size)
        expected = _usp(kq, kk, kv, "default", 1, kv_head_repeat=2, combine_qkv_a2a=True)
        actual = _usp(kq, kk, kv, "sdma", 2, kv_head_repeat=2)
        torch.testing.assert_close(actual, expected, msg=lambda m: f"grouped-query: {m}")
        dist.barrier()


def test_usp_on_sdma_matches_rccl(accelerator_ranks, kernel_issue):
    accelerator_ranks(_usp_worker, world_size=4, timeout=600, args=(kernel_issue,))


def _auto_worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import get_ulysses_parallel_group
    from xfuser.core.distributed.sdma import transport
    from xfuser.model_executor.layers import usp_sdma
    from xfuser.model_executor.layers.usp import USP

    # The runtime state decides auto once per process: anew here, whatever this rank decided before.
    previous, usp_sdma._kernel_issue_available = usp_sdma._kernel_issue_available, None
    try:
        # --ulysses_a2a sdma, and --ulysses_sdma_kernel_issue at its default, auto.
        with _ranks(rank, world_size, init_method, ulysses_a2a="sdma") as device:
            assert usp_sdma.kernel_issued()
            generator = torch.Generator(device=device).manual_seed(rank)
            q, k, v = (_bhsd(generator, device, 1, 256, 6 * world_size) for _ in range(3))
            packed = _usp(q, k, v, "packed", 2)
            # The runtime's own options: two head groups at 6 heads per rank, as `packed`.
            torch.testing.assert_close(USP(q, k, v), packed, rtol=0, atol=0)
            assert not transport.group_for(get_ulysses_parallel_group()).host_issued
            dist.barrier()
    finally:
        usp_sdma._kernel_issue_available = previous


def test_auto_issues_the_sends_by_a_kernel_where_one_can(accelerator_ranks, kernel_issued):
    """Where the kernel-issued tests run (a library with the KFD thunk, on their GPUs)."""
    accelerator_ranks(_auto_worker, world_size=4, timeout=600)


def _usp_fp8_worker(rank, world_size, init_method, kernel_issue):
    import torch
    import torch.distributed as dist

    from xfuser.model_executor.layers import usp_sdma

    scale = 0.02
    with _ranks(rank, world_size, init_method) as device:
        _OPTIONS["kernel_issue"] = kernel_issue
        attn = torch.nn.Linear(1, 1, device=device)
        with _fp8_comms(attn, scale):
            generator = torch.Generator(device=device).manual_seed(rank)
            q, k, v = (_bhsd(generator, device, 1, 256, 2 * world_size, head_dim=128) for _ in range(3))
            for name, kwargs in {
                "plain": {},
                "trailing pad": {"attention_kwargs": {"valid_kv_len": world_size * 256 - 7}},
            }.items():
                expected = _usp(q, k, v, "default", 1, attn_layer=attn, **kwargs)
                packed = _usp(q, k, v, "packed", 2, attn_layer=attn, **kwargs)
                actual = _usp(q, k, v, "sdma", 2, attn_layer=attn, **kwargs)
                assert not usp_sdma._warned, f"{name}: the call left the path: {usp_sdma._warned}"
                assert actual.dtype == q.dtype
                torch.testing.assert_close(actual, packed, rtol=0, atol=0, msg=lambda m: f"{name}, sdma vs packed: {m}")
                # Both dequantize the output's FP8 grid; the backend may round bshd views and
                # contiguous bhsd differently.
                error = (actual.float() - expected.float()).abs()
                assert error.max().item() <= 3 * scale and error.mean().item() <= scale / 4, (
                    f"{name}: max {error.max().item():.4f}, mean {error.mean().item():.5f}"
                )
        dist.barrier()


def test_usp_on_sdma_carries_fp8_communication(accelerator_ranks, kernel_issue):
    accelerator_ranks(_usp_fp8_worker, world_size=4, timeout=600, args=(kernel_issue,))


def _flydsl_installed():
    import importlib.util

    return importlib.util.find_spec("flydsl") is not None


@pytest.fixture(params=[False, True], ids=["norm-rope", "flydsl-pack"])
def fused(request):
    """Whether a group's norm, rotation and pack run as FLUX.3's one FlyDSL kernel (`pack`)."""
    if request.param and not _flydsl_installed():
        pytest.skip("FlyDSL is not installed")
    return request.param


def _grouped_model(fused=False, head_dim=HEAD_DIM):
    """An attention module whose Q/K/V `usp_sdma.prepare` sets up to project per head group, with
    FLUX.3's fp32 `torch.nn.RMSNorm` Q/K norms, and `make(attn, rotary)`, which gives the
    `norm_rope` and `pack` for `grouped_qkv_attention`: a norm and rotation per head, as the
    models' QK norm and RoPE are, and no `pack`; or, `fused`, FLUX.3's norm/RoPE and its FlyDSL
    `pack`, which on gfx950 replaces it and `ulysses.pack_group`."""
    import torch

    class Processor:
        sdma_grouped_qkv = True

    class Attention(torch.nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.heads, self.processor = heads, Processor()
            self.to_q, self.to_k, self.to_v = (torch.nn.Linear(dim, heads * head_dim) for _ in range(3))
            self.norm_q, self.norm_k = (torch.nn.RMSNorm(head_dim, eps=1e-6) for _ in range(2))

        def keep_norms_in_fp32(self):
            # As diffusers loads FLUX.3 (`_keep_in_fp32_modules`), with weights that are not all ones.
            with torch.no_grad():
                for norm in (self.norm_q, self.norm_k):
                    norm.float().weight.copy_(torch.randn(head_dim) * 0.2 + 1)
            return self

    def norm_rope(q, k, v):
        # [b, s, h, d] with any subset of heads.
        q, k = (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) for x in (q, k))
        return q, k.flip(-1), v

    def make(attn, rotary):
        if not fused:
            return norm_rope, None
        from xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl import qkv_norm_rope_pack
        from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3AttnProcessor

        def flux3_norm_rope(q, k, v):
            return xFuserFlux3AttnProcessor._norm_rope(attn, q, k, v, rotary)

        def pack(qkv, world, head_dim):
            return qkv_norm_rope_pack(qkv, attn.norm_q, attn.norm_k, rotary, world=world, head_dim=head_dim)

        return flux3_norm_rope, pack

    return Attention, make


def _rotary(generator, device, rows, head_dim=HEAD_DIM):
    """Interleaved-pair RoPE tables of FLUX.3's form: fp32 [rows, head_dim]."""
    import torch

    angles = torch.rand(rows, head_dim // 2, generator=generator, device=device) * 50
    return tuple(t.repeat_interleave(2, dim=1) for t in (angles.cos(), angles.sin()))


def _assert_pack_engages(attn, make, generator, device, world_size, head_groups):
    """Where its kernel runs the FlyDSL pack must take the call, so that a FlyDSL that is installed
    but does not load fails the fused cases rather than passing them on the fallback; elsewhere it
    must leave the call to the fallback."""
    import torch

    from xfuser.model_executor.layers import fused_qkv_norm_rope_flux3_flydsl as fused_module
    from xfuser.core.utils.aiter_imports import aiter_import_error
    from xfuser.model_executor.layers.flydsl_utils import _TENSOR_SHIM

    rows = 192
    qkv = torch.randn(1, rows, 3 * attn.heads // head_groups * HEAD_DIM, device=device, dtype=torch.bfloat16)
    _, pack = make(attn, _rotary(generator, device, rows))
    with torch.no_grad():
        packed = pack(qkv, world_size, HEAD_DIM)
    if fused_module._arch(qkv) in fused_module.FP8_FORMATS:
        error = aiter_import_error(_TENSOR_SHIM)
        assert fused_module.has_flydsl(), f"FlyDSL is installed but does not load: {error!r}"
        assert packed is not None, "the FlyDSL pack declined the call"
    else:
        assert packed is None, "the FlyDSL pack took a call on an architecture it does not serve"


def _grouped_qkv_worker(rank, world_size, init_method, kernel_issue, fused, quantized=None):
    import torch.distributed as dist
    from types import SimpleNamespace

    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group

    from xfuser.model_executor.layers import usp_sdma
    from xfuser.model_executor.layers.transposed_linear import transpose_plain_linears
    from xfuser.model_executor.layers.usp import USP

    Attention, make = _grouped_model(fused)

    def plain(attn, x, rotary):
        q, k, v = (m(x).unflatten(-1, (-1, HEAD_DIM)) for m in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = make(attn, rotary)[0](q, k, v)
        return USP(*(t.transpose(1, 2) for t in (q, k, v)))

    def grouped(attn, x, rotary, x_scale=None):
        norm_rope, pack = make(attn, rotary)
        return usp_sdma.grouped_qkv_attention(
            attn,
            x,
            norm_rope,
            backend=None,
            attention_kwargs={},
            group=get_ulysses_parallel_group(),
            pack=pack,
            x_scale=x_scale,
        )

    # The FlyDSL pack serves inference only; the grad mode is restored for the pool rank's next test.
    with (
        _ranks(rank, world_size, init_method) as device,
        torch.set_grad_enabled(not fused),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = kernel_issue
        torch.manual_seed(0)  # the same weights on every rank
        attn = Attention(256, 6 * world_size).to(device, torch.bfloat16)
        if fused:
            attn.keep_norms_in_fp32()
        if quantized is not None:
            from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows, xFuserFP8PerTokenLinear
            from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear

            linear_type = {"mxfp6": xFuserMXFP6Linear, "fp8": xFuserFP8PerTokenLinear}[quantized]
            for name in ("to_q", "to_k", "to_v"):
                linear = getattr(attn, name)
                layer = linear_type(linear.in_features, linear.out_features, device=device)
                layer.load_and_quantize_weights(linear.weight.detach(), linear.bias.detach())
                setattr(attn, name, layer)
        generator = torch.Generator(device=device).manual_seed(rank)
        for groups, transposed in ((2, False), (3, False)) + (() if quantized else ((2, True),)):
            if transposed:
                # As the runner stores them on gfx942.
                transpose_plain_linears(attn)
            with _configured("sdma", groups, overlap_qkv=True):
                usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
                assert attn._xfuser_sdma_qkv_layout[0] == world_size
                assert attn._xfuser_sdma_qkv_transposed == transposed
                assert attn._xfuser_sdma_qkv_format == quantized, "the Q/K/V linears were split as the wrong kind"
                if fused:
                    _assert_pack_engages(attn, make, generator, device, world_size, groups)
                for compiled in (False, True):
                    fn = torch.compile(grouped) if compiled else grouped
                    for call in range(3):
                        x = torch.randn(1, 192, 256, generator=generator, device=device, dtype=torch.bfloat16)
                        rotary = _rotary(generator, device, 192) if fused else None
                        actual = fn(attn, x, rotary)
                        assert actual is not None, "the grouped path declined the call"
                        _configure("default", 1)
                        expected = plain(attn, x, rotary)
                        _configure("sdma", groups, overlap_qkv=True)
                        # Each group's GEMM (MXFP6 too) computes its rows of the whole projection
                        # exactly; a wider FP8 group's may take another hipBLASLt kernel, with bf16
                        # rounding differences. Compiled, the norm stays in fp32 where the eager
                        # reference rounds to bf16 in between; the FlyDSL pack rounds once, after its
                        # fp32 rotation, with a fast rsqrt. rtol 1.6e-2 allows two to four bf16 steps.
                        torch.testing.assert_close(
                            actual,
                            expected,
                            atol=1e-2 if compiled or fused else 1e-5,
                            rtol=1.6e-2,
                            msg=lambda m: (
                                f"{groups} groups, transposed {transposed}, compiled {compiled}, call {call}: {m}"
                            ),
                        )
                        if quantized == "fp8":
                            # The input quantized once, for every group's GEMM: the same bits.
                            codes, scales = _quantize_rows()(x[0], quant_dtype=torch.float8_e4m3fn)
                            assert torch.equal(fn(attn, codes[None], rotary, scales), actual)
        dist.barrier()


def test_grouped_qkv_projection_matches_the_plain_path(accelerator_ranks, kernel_issue, fused):
    accelerator_ranks(_grouped_qkv_worker, world_size=4, timeout=900, args=(kernel_issue, fused))


def test_grouped_qkv_projection_takes_mxfp6_linears(accelerator_ranks, kernel_issue):
    import importlib.util

    import torch

    if importlib.util.find_spec("aiter") is None or not torch.cuda.is_available():
        pytest.skip("requires AITER on a ROCm device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip(f"AITER's MXFP6 GEMM requires gfx950, found {arch}")
    accelerator_ranks(_grouped_qkv_worker, world_size=4, timeout=900, args=(kernel_issue, False, "mxfp6"))


def test_grouped_qkv_projection_takes_fp8_per_token_linears(accelerator_ranks, kernel_issue):
    import importlib.util

    import torch

    if importlib.util.find_spec("aiter") is None or not torch.cuda.is_available():
        pytest.skip("requires AITER on a ROCm device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip(f"AITER's per-token FP8 linear is selected on gfx950, found {arch}")
    accelerator_ranks(_grouped_qkv_worker, world_size=4, timeout=900, args=(kernel_issue, False, "fp8"))


def _grouped_fp8_worker(rank, world_size, init_method, kernel_issue, fused):
    import torch.distributed as dist
    from types import SimpleNamespace

    import torch

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import fp8_comms, get_ulysses_parallel_group
    from xfuser.model_executor.layers import usp_sdma
    from xfuser.model_executor.layers.usp import USP

    # The head dimension of the FP8 kernels; one scale for Q, K, V and the output, as a fixed
    # --fp8_comms_scale gives every layer.
    head_dim, scale, rows = 128, 0.02, 192
    Attention, make = _grouped_model(fused, head_dim)

    def plain(attn, x, rotary):
        q, k, v = (m(x).unflatten(-1, (-1, head_dim)) for m in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = make(attn, rotary)[0](q, k, v)
        return USP(*(t.transpose(1, 2) for t in (q, k, v)), attn_layer=attn)

    def quant_pack(attn, rotary):
        from xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl import qkv_norm_rope_pack

        def pack(qkv, world, head_dim, scales, dtype):
            return qkv_norm_rope_pack(
                qkv, attn.norm_q, attn.norm_k, rotary, world=world, head_dim=head_dim, scales=scales, fp8_dtype=dtype
            )

        return pack

    def grouped(attn, x, rotary):
        norm_rope, pack = make(attn, rotary)
        return usp_sdma.grouped_qkv_attention(
            attn,
            x,
            norm_rope,
            backend=None,
            attention_kwargs={},
            group=get_ulysses_parallel_group(),
            pack=pack,
            quant_pack=quant_pack(attn, rotary) if fused else None,
        )

    with (
        _ranks(rank, world_size, init_method) as device,
        torch.set_grad_enabled(False),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = kernel_issue
        torch.manual_seed(0)  # the same weights on every rank
        attn = Attention(256, 6 * world_size).to(device, torch.bfloat16)
        if fused:
            attn.keep_norms_in_fp32()
        generator = torch.Generator(device=device).manual_seed(rank)
        with _fp8_comms(attn, scale), _configured("sdma", 2, overlap_qkv=True):
            usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
            if fused:
                from xfuser.model_executor.layers import fused_qkv_norm_rope_flux3_flydsl as fused_module

                qkv = torch.randn(1, rows, 3 * attn.heads // 2 * head_dim, device=device, dtype=torch.bfloat16)
                scales = (attn.fp8_q_scale, attn.fp8_k_scale, attn.fp8_v_scale)
                packed = quant_pack(attn, _rotary(generator, device, rows, head_dim))(
                    qkv, world_size, head_dim, scales, fp8_comms.hadamard_wire_dtype(AttentionBackendType.AITER_FP8)
                )
                assert (packed is not None) == fused_module.serves_fp8(qkv), (
                    "the quantizing pack takes the call where its kernel runs and nowhere else"
                )
            for compiled in (False, True):
                fn = torch.compile(grouped) if compiled else grouped
                for call in range(3):
                    x = torch.randn(1, rows, 256, generator=generator, device=device, dtype=torch.bfloat16)
                    rotary = _rotary(generator, device, rows, head_dim) if fused else None
                    actual = fn(attn, x, rotary)
                    if not fused:
                        # No quantizing pack: the call stays with USP's path and the default all-to-all.
                        assert actual is None
                        continue
                    assert actual is not None, "the grouped path declined the FP8 call"
                    assert actual.dtype == x.dtype
                    _configure("default", 1)
                    expected = plain(attn, x, rotary)
                    _configure("sdma", 2, overlap_qkv=True)
                    # Both dequantize the output's FP8 grid; Q/K reach attention rounded differently
                    # (per group, compiled, or by the pack kernel's fp32 rotation).
                    error = (actual.float() - expected.float()).abs()
                    assert error.max().item() <= 3 * scale and error.mean().item() <= scale / 4, (
                        f"compiled {compiled}, call {call}: max {error.max().item():.4f}, mean {error.mean().item():.5f}"
                    )
        dist.barrier()


def test_grouped_qkv_projection_carries_fp8_communication(accelerator_ranks, kernel_issue, fused):
    accelerator_ranks(_grouped_fp8_worker, world_size=4, timeout=900, args=(kernel_issue, fused))


def _captured_grouped_worker(rank, world_size, init_method, fused):
    import torch.distributed as dist
    from types import SimpleNamespace

    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group

    from xfuser.model_executor.layers import usp_sdma

    Attention, make = _grouped_model(fused)

    def layer(attn, x, rotary):
        # Two attentions, as consecutive blocks are: the second works in memory the first freed.
        norm_rope, pack = make(attn, rotary)
        for _ in range(2):
            out = usp_sdma.grouped_qkv_attention(
                attn, x, norm_rope, backend=None, attention_kwargs={}, group=get_ulysses_parallel_group(), pack=pack
            )
            x = x + out.transpose(1, 2).flatten(2)[..., : x.shape[-1]]
        return x

    # The FlyDSL pack serves inference only; the grad mode is restored for the pool rank's next test.
    with (
        _ranks(rank, world_size, init_method, compiled=True) as device,
        torch.set_grad_enabled(not fused),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = True
        torch.manual_seed(0)  # the same weights on every rank
        attn = Attention(256, 6 * world_size).to(device, torch.bfloat16)
        if fused:
            attn.keep_norms_in_fp32()
        generator = torch.Generator(device=device).manual_seed(rank)
        with _configured("sdma", 2, overlap_qkv=True):
            usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
            if fused:
                _assert_pack_engages(attn, make, generator, device, world_size, 2)
            # As the runner compiles such a model: without Inductor's deterministic mode each
            # compilation picks the block size of the norm's reduction by timing.
            exact = hasattr(torch._inductor.config, "deterministic")
            options = {"deterministic": True, "triton.persistent_reductions": False} if exact else {}
            graphed = torch.compile(layer, options={**options, "triton.cudagraphs": True}, dynamic=False)
            reference = torch.compile(layer, options=options, dynamic=False)
            # Per shape a warm-up run, the capture, then replays, each with new data.
            for step, rows in enumerate([192, 768] * 4):
                x = torch.randn(1, rows, 256, generator=generator, device=device, dtype=torch.bfloat16)
                rotary = _rotary(generator, device, rows) if fused else None
                _configure("packed", 2, overlap_qkv=True)
                expected = reference(attn, x, rotary)
                _configure("sdma", 2, overlap_qkv=True)
                actual = graphed(attn, x, rotary).clone()
                # The same layout and the same compiled code either way.
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=0 if exact else 1.6e-2,
                    atol=0 if exact else 1e-2,
                    msg=lambda m: f"step {step}: {m}",
                )
        dist.barrier()


@pytest.mark.parametrize("world_size", [4, 8])
def test_kernel_issued_grouped_qkv_replays_in_cuda_graphs(accelerator_ranks, kernel_issued, world_size, fused):
    """Each head group's send, captured between the groups' projections, replays with them; with
    `fused`, each send reads the buffer the FlyDSL pack, an opaque op, wrote in the graph."""
    accelerator_ranks(_captured_grouped_worker, world_size=world_size, timeout=900, args=(fused,))


def _mxfp6_operands_worker(rank, world_size, init_method, compiled):
    import torch.distributed as dist
    from types import SimpleNamespace

    import torch
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import get_ulysses_parallel_group

    from xfuser.model_executor.layers import flux3_mxfp6_wire, usp_sdma
    from xfuser.model_executor.layers.usp import USP

    head_dim, backend = 128, AttentionBackendType.AITER_F6F6
    Attention, make = _grouped_model(fused=True, head_dim=head_dim)

    def attend(attn, x, rotary, pairs=None):
        def operands(*call):
            taken = flux3_mxfp6_wire.operands(attn, pairs, *call)
            assert taken is not None, "the call left the packed path"
            return taken

        norm_rope, pack = make(attn, rotary)
        return usp_sdma.grouped_qkv_attention(
            attn,
            x,
            norm_rope,
            backend=backend,
            # As FLUX.3's joint blocks: the tokens that a sparse attention would compute exactly.
            attention_kwargs={"valid_kv_len": None, "exact_kv_tokens": torch.ones(1, device=x.device)},
            group=get_ulysses_parallel_group(),
            pack=pack,
            operands=None if pairs is None else operands,
        )

    def exact(attn, x, rotary):
        q, k, v = (m(x).unflatten(-1, (-1, head_dim)) for m in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = make(attn, rotary)[0](q, k, v)
        return USP(*(t.transpose(1, 2) for t in (q, k, v)))

    with (
        _ranks(rank, world_size, init_method, compiled=compiled) as device,
        torch.no_grad(),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = True
        torch.manual_seed(0)  # the same weights on every rank
        # Three heads a rank: head groups of two and one.
        attn = Attention(256, 3 * world_size).to(device, torch.bfloat16).keep_norms_in_fp32()
        generator = torch.Generator(device=device).manual_seed(rank)
        with _configured("sdma", 2, overlap_qkv=True):
            usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
            fn = torch.compile(attend, options={"triton.cudagraphs": True}, dynamic=False) if compiled else attend
            # Rows that fill whole records of 128, and rows that leave some to the receiver. Compiled, each
            # shape has a warm-up run, the capture and then replays, each with new data.
            for step, rows in enumerate([192, 256] * (4 if compiled else 1)):
                x = torch.randn(1, rows, 256, generator=generator, device=device, dtype=torch.bfloat16)
                rotary = _rotary(generator, device, rows, head_dim)
                packed = fn(attn, x, rotary, flux3_mxfp6_wire.rope_pairs(rotary)).clone()
                converted = attend(attn, x, rotary)
                _configure("default", 1)
                expected = exact(attn, x, rotary)
                _configure("sdma", 2, overlap_qkv=True)
                error, reference = (
                    ((out.float() - expected.float()).norm() / expected.float().norm()).item()
                    for out in (packed, converted)
                )
                assert error <= 1.05 * reference + 1e-3, (
                    f"step {step}, {rows} rows: {error:.4f} against {reference:.4f}"
                )
        dist.barrier()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "cuda graphs"])
@pytest.mark.parametrize("world_size", [4, 8])
def test_mxfp6_operands_on_the_wire_attend_as_closely_as_bf16_ones(
    accelerator_ranks, kernel_issued, world_size, compiled
):
    """FLUX.3's Q, K and V converted at the sender: the attention is as close to a bf16 one as when AITER's MXFP6
    attention converts them itself."""
    import torch

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950" or not _flydsl_installed():
        pytest.skip(f"requires FlyDSL and AITER's MXFP6 attention on gfx950, found {arch}")
    accelerator_ranks(_mxfp6_operands_worker, world_size=world_size, timeout=900, args=(compiled,))


def _grouped_call_order_worker(rank, world_size, init_method):
    import torch.distributed as dist
    from types import SimpleNamespace

    import torch
    from xfuser.core.distributed import get_ulysses_parallel_group

    from xfuser.model_executor.layers import usp_sdma

    Attention, make = _grouped_model()
    norm_rope, _ = make(None, None)

    def layer(attn, x):
        for _ in range(2):
            out = usp_sdma.grouped_qkv_attention(
                attn, x, norm_rope, backend=None, attention_kwargs={}, group=get_ulysses_parallel_group()
            )
            x = x + out.transpose(1, 2).flatten(2)[..., : x.shape[-1]]
        return x

    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def inputs_of(node):
        seen, stack = set(), [node]
        while stack:
            for n in stack.pop().all_input_nodes:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        return seen

    with _ranks(rank, world_size, init_method, compiled=True) as device:
        torch.manual_seed(0)
        attn = Attention(256, 6 * world_size).to(device, torch.bfloat16)
        with _configured("packed", 2, overlap_qkv=True):
            usp_sdma.prepare(SimpleNamespace(attn=attn), ["attn"], cpu_offload=False)
            x = torch.randn(1, 192, 256, device=device, dtype=torch.bfloat16)
            torch.compile(layer, backend=capture, fullgraph=True)(attn, x)
        (graph,) = graphs
        ops = [n for n in graph.graph.nodes if n.op == "call_function" and "sdma_ulysses_" in str(n.target)]
        begins = [n for n in ops if "sdma_ulysses_begin" in str(n.target)]
        finishes = [n for n in ops if "sdma_ulysses_finish" in str(n.target)]
        assert len(begins) == len(finishes) == 2, [str(n.target) for n in ops]
        # Only a data dependency keeps Inductor from opening the second call while the first is open.
        assert finishes[0] in inputs_of(begins[1]), "the second call's begin does not depend on the first's finish"
        dist.barrier()


def test_a_grouped_call_opens_after_the_previous_one_finishes(accelerator_ranks):
    accelerator_ranks(_grouped_call_order_worker, world_size=4, timeout=600)


def _flux3_wrapper(stock, device):
    import torch

    from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3Transformer2DWrapper

    wrapper = xFuserFlux3Transformer2DWrapper.from_config(stock.config)
    wrapper.load_state_dict(stock.state_dict())
    return wrapper.to(device, torch.bfloat16).eval()


def _flux3_inputs(generator, device, text_len=7, grid=(8, 12)):
    import torch

    def ids(height, width):
        mesh = torch.meshgrid(
            torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij"
        )
        return torch.stack(mesh, dim=-1).reshape(-1, 4).float()

    text_ids = torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1)
    return {
        "hidden_states": torch.randn(1, grid[0] * grid[1], 8, generator=generator, device=device).bfloat16(),
        "encoder_hidden_states": torch.randn(1, text_len, 32, generator=generator, device=device).bfloat16(),
        "timestep": torch.rand(1, generator=generator, device=device),
        "img_ids": ids(*grid).to(device),
        "txt_ids": text_ids.to(device),
    }


@contextlib.contextmanager
def _transport_log():
    """Record the transport's sends ("send", with "last" on a call's last) and waits (with their
    channel), as the ops issue them."""
    from xfuser.core.distributed.sdma import transport

    log, send, wait = [], transport.Call.send, transport.Call.wait

    def logged_send(self, route, src, stream, last=False):
        log.append(("send", "last") if last else ("send",))
        return send(self, route, src, stream, last)

    def logged_wait(self, channel, stream, last=False):
        log.append(("wait", channel))
        return wait(self, channel, stream, last)

    transport.Call.send, transport.Call.wait = logged_send, logged_wait
    try:
        yield log
    finally:
        transport.Call.send, transport.Call.wait = send, wait


def _flux3_feed_forward_worker(rank, world_size, init_method, kernel_issue):
    from types import SimpleNamespace
    from unittest import mock

    import torch
    import torch.distributed as dist
    from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

    from xfuser.core.distributed import get_runtime_state
    from xfuser.core.distributed.sdma.ulysses import MAX_HEAD_GROUPS
    from xfuser.model_executor.layers import usp_sdma

    with (
        _ranks(rank, world_size, init_method, compiled=True) as device,
        torch.no_grad(),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        _OPTIONS["kernel_issue"] = kernel_issue
        # Without a pipeline there is no denoising schedule to advance, but the wrapper's forward asks to.
        get_runtime_state().increment_step_counter = lambda: None
        torch.manual_seed(0)  # the same weights on every rank
        stock = Flux3Transformer2DModel(
            in_channels=8,
            cond_in_channels=8,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=128,
            num_attention_heads=16,
            joint_attention_dim=32,
            timestep_channels=32,
            axes_dims_rope=(32, 32, 32, 32),
            flow_map=False,
        )
        # `beside`: as prepared; `after`: the attention grouped alike, the feed-forward after it.
        models = {name: _flux3_wrapper(stock, device) for name in ("beside", "after")}
        _configure("sdma", 2, overlap_qkv=True)
        usp_sdma.prepare(SimpleNamespace(transformer=models["beside"]), ["transformer"], cpu_offload=False)
        with mock.patch.object(usp_sdma, "_BLOCKS", {}):
            usp_sdma.prepare(SimpleNamespace(transformer=models["after"]), ["transformer"], cpu_offload=False)
        blocks = [m for m in models["beside"].modules() if type(m).__name__.startswith("Flux3") and hasattr(m, "ff")]
        assert len(blocks) == 4 and all("forward" in vars(b) for b in blocks), "every block was set up"
        assert not any("forward" in vars(m) for m in models["after"].modules())

        # The blocks whose attention takes the grouped path; the text block's runs whole on every rank.
        log = None
        for block in (*models["beside"].mode_blocks["image"], *models["beside"].single_transformer_blocks):
            block.ff.linear_in.register_forward_hook(lambda *args: None if log is None else log.append(("gate-up",)))
            block.ff.linear_out.register_forward_hook(lambda *args: None if log is None else log.append(("down",)))

        def check_order(events, call):
            # Per such attention: the gate-up GEMM after the call's last send and before the waits
            # for the inputs; the down GEMM after the last output send and before the waits for
            # the peers' outputs.
            for kind, around in (
                ("gate-up", [("send",), ("gate-up",), ("wait", 0)]),
                ("down", [("send", "last"), ("down",), ("wait", MAX_HEAD_GROUPS)]),
            ):
                found = [i for i, e in enumerate(events) if e == (kind,)]
                assert len(found) == 2, f"{call}: {events}"
                assert all(events[i - 1 : i + 2] == around for i in found), f"{call}: {events}"

        def run(inputs, graphs=False):
            nonlocal log
            outputs, events = {}, []
            for name, model in models.items():
                with _transport_log() as transport_events:
                    log = transport_events if name == "beside" else None
                    if graphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    outputs[name] = model(**inputs).sample.clone()
                    log = None
                if name == "beside":
                    events = list(transport_events)
            difference = (outputs["beside"].float() - outputs["after"].float()).abs().max().item()
            return torch.equal(outputs["beside"], outputs["after"]), difference, events

        generator = torch.Generator(device=device).manual_seed(rank)
        # Over the default all-to-all with the same layout: no waits, the same output.
        with _configured("packed", 2, overlap_qkv=True):
            equal, difference, _ = run(_flux3_inputs(generator, device))
            assert equal, f"packed: max difference {difference}"
        options = usp_sdma.compile_kwargs("reduce-overhead", models["beside"])
        graphs = bool((options["options"] or {}).get("triton.cudagraphs"))
        assert graphs == kernel_issue, options
        for compiled in (False, True):
            if compiled:
                # As the runner compiles FLUX.3: block by block.
                for model in models.values():
                    for blocks_list in (
                        model.txt_mode_blocks,
                        model.mode_blocks["image"],
                        model.mode_blocks["image_cond"],
                        model.single_transformer_blocks,
                    ):
                        for index in range(len(blocks_list)):
                            blocks_list[index] = torch.compile(blocks_list[index], **options)
            # Graphs warm up, record, then replay, each call with new data.
            for call in range(4):
                equal, difference, events = run(_flux3_inputs(generator, device), graphs and compiled)
                assert equal, f"compiled {compiled}, call {call}: max difference {difference}"
                # A warm-up run and the capture run the ops' host code; a replay runs none.
                replayed = graphs and compiled and call >= 2
                assert (not events) == replayed, f"compiled {compiled}, call {call}: {events}"
                if not replayed:
                    check_order(events, f"compiled {compiled}, call {call}")
        dist.barrier()


@pytest.mark.parametrize("world_size", [4, 8])
def test_flux3_feed_forward_issued_beside_the_exchange_matches_it_issued_after(
    accelerator_ranks, kernel_issue, world_size
):
    """FLUX.3 blocks set up by `prepare` issue their feed-forward after the attention's last send:
    bit for bit the output of the feed-forward issued after the attention, eager, compiled as the
    runner compiles them and, kernel-issued, replayed from CUDA graphs."""
    accelerator_ranks(_flux3_feed_forward_worker, world_size=world_size, timeout=1500, args=(kernel_issue,))


def _lost_flag_worker(rank, world_size, init_method, first_mode, kernel_issue):
    import time

    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group

    case = (1, 64, 64, 5, 5, 0, 0, True, 1)
    # The mode at the first use of the transport, when the watchdog starts.
    with _on_timeout(first_mode, "2") as transport, _ranks(rank, world_size, init_method):
        exchange_mismatches(get_ulysses_parallel_group(), case, 0, kernel_issue=kernel_issue)
        # A process that used the transport in abort mode, for example a long-lived test rank,
        # can change to raise mode: then a lost flag raises, and does not abort the process.
        transport.set_on_timeout("raise")
        dist.barrier()
        # In rank 0's next call, its output push (the call's second issue) to its first peer,
        # rank 1, loses its flag: rank 1's wait for the outputs gives up, and no one waits on it.
        if rank == 0:
            transport.debug_drop_flag(1, 1, 0)
        exchange_mismatches(get_ulysses_parallel_group(), case, 1, kernel_issue=kernel_issue)
        # The watchdog reads the record each 0.1 s: give it time to see the record and abort.
        time.sleep(0.5)
        try:
            transport.raise_if_waits_gave_up()
            message = ""
        except RuntimeError as error:
            message = str(error)
        every = [None] * world_size
        dist.all_gather_object(every, message)
        assert every[0] == "" and "wait 1, flag words [0] never set" in every[1], every


@pytest.mark.parametrize("first_mode", ["raise", "abort"])
def test_lost_flag_is_reported_by_the_rank_that_waited(accelerator_ranks, first_mode, kernel_issue):
    accelerator_ranks(_lost_flag_worker, world_size=2, timeout=300, args=(first_mode, kernel_issue))


def _held_wait_worker(rank, world_size, init_method, first_mode, kernel_issue):
    import os
    import threading
    from unittest import mock

    import torch
    import torch.distributed as dist
    from xfuser.core.distributed import get_ulysses_parallel_group

    # The watchdog calls os.abort(). Record the call, so that the rank can let its stream go on.
    aborted = threading.Event()
    nbytes = 1 << 20
    # The mode at the first use of the transport, when the watchdog starts.
    with (
        mock.patch.object(os, "abort", aborted.set),
        _on_timeout(first_mode, "2") as transport,
        _ranks(rank, world_size, init_method) as device,
    ):
        stream = torch.cuda.current_stream()
        g = transport.group_for(get_ulysses_parallel_group(), kernel_issue)
        inbox = g.buffer("inbox", nbytes)
        route = g.route("inbox", lambda: [[(0, inbox, 0, nbytes)]], 0)
        src = torch.full((nbytes // 8,), rank, dtype=torch.int64, device=device)
        transport.set_on_timeout("abort")
        # Rank 0's send loses its flag to rank 1: rank 1's wait on channel 0 gives up.
        if rank == 0:
            transport.debug_drop_flag(1, 0, 0)
        call = g.begin()
        call.send(route, src, stream, last=True)
        call.wait(0, stream, last=True)
        # The wait is enqueued in abort mode, so it holds the stream when it gives up. A change
        # to raise mode before that must not stop the abort.
        transport.set_on_timeout("raise")
        message = ""
        if rank == 1:
            aborted.wait(30)
            # Set the lost flag word from a different stream, so that the held wait ends.
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                g._flags.local.view(torch.int32)[0].fill_(1)
            torch.cuda.synchronize()
            try:
                transport.raise_if_waits_gave_up()
            except RuntimeError as error:
                message = str(error)
        torch.cuda.synchronize()
        every = [None] * world_size
        dist.all_gather_object(every, (aborted.is_set(), message))
        assert every[0] == (False, ""), every
        assert every[1][0] and "flag words [0] never set" in every[1][1], every


@pytest.mark.parametrize("first_mode", ["raise", "abort"])
def test_held_wait_aborts_after_a_change_to_raise_mode(accelerator_ranks, first_mode, kernel_issue):
    accelerator_ranks(_held_wait_worker, world_size=2, timeout=300, args=(first_mode, kernel_issue))
