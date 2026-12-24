"""LingBot's RoPE table gather must work on Ascend, where aclnn rejects the two
primitives the stock ``LingBotVideoRotaryEmbedding.forward`` relies on: int32
``Tensor.max`` (aclnnMaxDim 161002) and complex64 advanced indexing
(``freqs_cis[i][ids]`` -> aclnnIndex 161002).

These are CPU-only tests. The official ``lingbot_video`` package and ``torch_npu``
are not imported: a faithful stand-in for ``LingBotVideoRotaryEmbedding`` (the
table math is small and weight-free) plus two per-tensor subclasses drive the
xDiT helpers with Ascend's failure modes:

* ``_NpuComplexTable`` is a complex64 table whose *tensor advanced indexing*
  raises like Ascend's aclnnIndex, so the stock ``freqs_cis[i][ids]`` gather
  trips while the safe real-view gather (float32 indexing +
  ``view_as_complex``) works.
* ``_NpuPositionIds`` is a CPU tensor that reports ``device.type == "npu"``, so
  the device-dispatching forwards really take their NPU branch (and their
  stock/complex branches stay reachable) without importing torch_npu.

Both are scoped to the tensors they wrap, never global monkeypatches, so they
do not leak into the rest of the suite.
"""

import copy
import sys
import types

import pytest
import torch

import xfuser.model_executor.models.transformers.transformer_lingbot_video as _lingbot

# Pre-existing entry point (the compile-path forward). Imported by name so the
# regression below exercises the same symbol in both revisions; the NPU-safe
# helpers added by the fix are reached through ``_lingbot`` so this module still
# collects against the pre-fix source and the regression fails by behaviour.
_rope_forward_no_rebuild = _lingbot._rope_forward_no_rebuild

AXES_DIMS = (8, 6, 4)
AXES_LENS = [16, 12, 8]
THETA = 10000.0


class _FakeNpuDevice:
    """Stands in for ``torch.device("npu")`` so CPU tests reach the NPU branch.

    Only ``.type`` (and equality) are read by the dispatch helpers; a real NPU
    device cannot be constructed without torch_npu, and these tests must stay
    CPU-safe.
    """

    type = "npu"
    index = None

    def __eq__(self, other):
        return isinstance(other, _FakeNpuDevice)

    def __hash__(self):
        return hash("npu")


_NPU_DEVICE = _FakeNpuDevice()


class _NpuComplexTable(torch.Tensor):
    """Complex64 table whose *tensor advanced indexing* raises like Ascend.

    A per-table tensor subclass instead of a global monkeypatch: only a complex64
    table indexed by a tensor trips (``aclnnIndex`` error 161002), so the stock
    ``freqs_cis[i][ids]`` gather fails while the safe real-view gather (float32
    indexing + ``view_as_complex``) succeeds. No global state is touched, so the
    rest of the suite is unaffected.
    """

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    def __getitem__(self, key):
        if self.is_complex() and isinstance(key, torch.Tensor):
            raise RuntimeError(
                "aclnnIndex: complex64 advanced indexing is not supported on Ascend (error code is 161002)"
            )
        return super().__getitem__(key)

    def to(self, *args, **kwargs):
        # A move to the simulated NPU device is a no-op: the table already lives
        # on CPU, and the values are what the gather compares against.
        if args and isinstance(args[0], _FakeNpuDevice):
            return self
        if isinstance(kwargs.get("device"), _FakeNpuDevice):
            return self
        return super().to(*args, **kwargs)


class _NpuPositionIds(torch.Tensor):
    """A CPU tensor that reports ``device.type == "npu"``.

    Lets the device-dispatching forwards take their NPU branch while every op
    still runs on CPU. ``__getitem__`` returns a plain tensor so the value is a
    usable index; ``.to()`` keeps dtype conversion but treats a move to the
    simulated NPU device as a no-op.
    """

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):
        return _NPU_DEVICE

    def to(self, *args, **kwargs):
        if args and isinstance(args[0], _FakeNpuDevice):
            args = (torch.device("cpu"),) + args[1:]
        if isinstance(kwargs.get("device"), _FakeNpuDevice):
            kwargs["device"] = torch.device("cpu")
        return super().to(*args, **kwargs)

    def __getitem__(self, key):
        return torch.Tensor.__getitem__(self, key).as_subclass(torch.Tensor)


def _as_npu_table(rope):
    """Wrap an existing ``rope.freqs_cis`` list in the NPU-rejecting subclass."""
    rope.freqs_cis = [_NpuComplexTable(fc) for fc in rope.freqs_cis]
    return rope


def _npu_precompute(*args, **kwargs):
    """``precompute_freqs_cis`` that returns NPU-rejecting tables, so any residual
    complex advanced indexing in the path under test trips too."""
    return [_NpuComplexTable(fc) for fc in _RopeTable.precompute_freqs_cis(*args, **kwargs)]


class _RopeTable:
    """Faithful, weight-free stand-in for ``LingBotVideoRotaryEmbedding``.

    Copies the official ``precompute_freqs_cis`` / lazy build / grow-and-rebuild
    / device-move / complex gather semantics, so the xDiT helpers are exercised
    against the real contract instead of a shallow mock.
    """

    def __init__(self, axes_dims=AXES_DIMS, axes_lens=AXES_LENS, theta=THETA):
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = list(axes_lens)
        self.theta = theta
        self.freqs_cis = None
        # ``prepare_for_compile`` saves the stock bound method here before
        # installing the no-rebuild forward; mirror that so the fallback path
        # works in the stand-in too.
        self._original_forward = self.forward
        self._stock_forward = self.forward

    @staticmethod
    def precompute_freqs_cis(dim, end, theta):
        freqs_cis = []
        for d, e in zip(dim, end):
            freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
            timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
            freqs = torch.outer(timestep, freqs).float()
            freqs_cis.append(torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64))
        return freqs_cis

    def __call__(self, position_ids):
        return self.forward(position_ids)

    def forward(self, position_ids):
        device = position_ids.device
        max_vals = position_ids.max(dim=0).values.tolist()
        needs_rebuild = self.freqs_cis is None or any(m >= lim for m, lim in zip(max_vals, self.axes_lens))
        if needs_rebuild:
            for i in range(len(self.axes_lens)):
                if max_vals[i] >= self.axes_lens[i]:
                    self.axes_lens[i] = int(max_vals[i] * 1.5) + 1
            self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, tuple(self.axes_lens), theta=self.theta)
            self.freqs_cis = [fc.to(device) for fc in self.freqs_cis]
        elif self.freqs_cis[0].device != device:
            self.freqs_cis = [fc.to(device) for fc in self.freqs_cis]
        return torch.cat(
            [self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))],
            dim=-1,
        )


class _Model:
    def __init__(self, rope_module):
        self.rope = rope_module


def _position_ids(seq_len=12, dtype=torch.int64):
    torch.manual_seed(0)
    return torch.stack([torch.randint(0, length, (seq_len,)) for length in AXES_LENS], dim=-1).to(dtype)


def _prebuilt_reference(rope, position_ids):
    """Complex-gather reference computed with complex advanced indexing allowed."""
    return rope.forward(position_ids)


def test_gather_matches_the_stock_complex_indexing_bit_for_bit():
    """The real-view gather must reproduce the complex table exactly, not approximately."""
    rope = _RopeTable()
    ids = _position_ids()
    rope.forward(ids)  # build the table on the stand-in
    expected = torch.cat([rope.freqs_cis[i][ids[:, i]] for i in range(len(rope.axes_dims))], dim=-1)

    got = _lingbot._gather_freqs_cis_npu(rope.freqs_cis, ids, len(rope.axes_dims))

    assert got.dtype == torch.complex64
    assert got.device == expected.device
    assert torch.equal(got, expected)


def test_no_rebuild_forward_uses_the_safe_gather_on_npu():
    """On an NPU input the no-rebuild forward must take the real-view gather.

    Pre-fix it did ``freqs_cis[i][ids]`` and raised on the NPU table subclass;
    on a real NPU tensor the dispatch also requires ``device.type == "npu"``,
    which ``_NpuPositionIds`` simulates so the safe branch is really entered.
    """
    rope = _RopeTable()
    ids = _position_ids()
    expected = _prebuilt_reference(rope, ids)  # plain table reference first
    _as_npu_table(rope)  # now the stock complex gather must trip

    got = _rope_forward_no_rebuild(rope, _NpuPositionIds(ids))

    assert torch.equal(got, expected)


def test_no_rebuild_forward_keeps_complex_indexing_off_npu():
    """Off NPU the no-rebuild forward must keep the stock complex indexing.

    The safe gather would silently succeed on the NPU-rejecting table; the stock
    complex indexing trips, proving the original execution path is preserved.
    """
    rope = _RopeTable()
    ids = _position_ids()
    rope.forward(ids)
    _as_npu_table(rope)

    with pytest.raises(RuntimeError, match="aclnnIndex"):
        _rope_forward_no_rebuild(rope, ids)


def test_no_rebuild_forward_builds_the_table_first_when_missing():
    """The warmup fallback still delegates to the stock forward when no table exists."""
    rope = _RopeTable()

    got = _rope_forward_no_rebuild(rope, _position_ids())

    assert rope.freqs_cis is not None
    assert got.dtype == torch.complex64


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_safe_npu_forward_first_build_matches_the_stock_forward(ids_dtype):
    """``make_joint_position_ids`` emits int32; the NPU replica must accept it and match."""
    rope = _RopeTable()
    ids = _position_ids(dtype=ids_dtype)
    expected = _RopeTable().forward(ids)  # a clean stand-in builds the same table

    # The safe replica builds the table itself; have it produce NPU tables so
    # any residual complex advanced indexing in that path would trip too.
    rope.precompute_freqs_cis = staticmethod(_npu_precompute)
    got = _lingbot._rope_forward_safe_npu(rope, ids)

    assert torch.equal(got, expected)


def test_safe_npu_forward_rebuilds_after_exceeding_the_initial_axes_lens():
    """A position past the initial table length must grow ``axes_lens`` like the stock forward."""
    rope = _RopeTable()
    ids = torch.stack(
        [torch.arange(0, 30), torch.arange(0, 12).repeat(3)[:30], torch.arange(0, 8).repeat(4)[:30]],
        dim=-1,
    ).to(torch.int32)
    initial_lens = list(rope.axes_lens)

    rope.precompute_freqs_cis = staticmethod(_npu_precompute)
    got = _lingbot._rope_forward_safe_npu(rope, ids)

    expected = _RopeTable().forward(ids)
    assert rope.axes_lens[0] > initial_lens[0]
    assert rope.axes_lens[0] == int(ids[:, 0].max().item() * 1.5) + 1
    assert torch.equal(got, expected)


def test_safe_forward_delegates_to_stock_forward_off_npu():
    """CPU/CUDA/ROCm keep the stock forward; only NPU uses the safe replica."""
    rope = _RopeTable()
    ids = _position_ids()

    got = _lingbot._rope_forward_safe(rope, ids)

    assert torch.equal(got, _RopeTable().forward(ids))


def test_safe_forward_routes_to_the_npu_safe_replica_on_npu():
    """A simulated NPU input must take the safe replica, not the stock forward.

    The stock forward trips on the NPU-rejecting table subclass, so a routing
    regression to the stock path fails by raising — never silently.
    """
    rope = _RopeTable()
    ids = _position_ids()
    expected = _prebuilt_reference(rope, ids)  # build + reference on plain tables
    _as_npu_table(rope)  # the stock complex gather must now trip on the subclass
    install = _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope
    install(_Model(rope))

    got = rope.forward(_NpuPositionIds(ids))

    assert torch.equal(got, expected)


def test_install_npu_safe_rope_is_instance_level_and_idempotent():
    """The install patches one rope instance's forward; the stock bound method is kept."""
    rope = _RopeTable()
    stock = rope.forward
    model = _Model(rope)
    install = _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope
    install(model)
    assert rope._npu_safe_rope_installed is True
    assert isinstance(rope.forward, types.MethodType)
    assert rope.forward.__self__ is rope
    assert rope._stock_forward.__func__ is stock.__func__
    installed = rope.forward
    assert installed is not stock

    install(model)  # second call is a no-op
    assert rope.forward is installed


def test_installed_forward_is_independent_after_a_deepcopy():
    """A deepcopy of the model must route to its own rope, not the original's.

    A lambda with the rope as a default argument is shared by ``copy.deepcopy``
    as-is, so the copy would keep mutating the original rope's table. A bound
    method deep-copies its ``__self__``, so the copy builds and mutates its own
    table and leaves the original untouched.
    """
    rope = _RopeTable()
    install = _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope
    install(_Model(rope))

    copied = copy.deepcopy(rope)

    assert copied is not rope
    assert isinstance(copied.forward, types.MethodType)
    assert copied.forward.__self__ is copied
    assert rope.forward.__self__ is rope

    # The copy's dispatcher builds and mutates the copy's own table.
    ids = _position_ids()
    copied(ids)
    assert copied.freqs_cis is not None
    assert rope.freqs_cis is None  # the original is untouched by the copy's call

    # The original still routes to its own rope once the copy exists.
    rope.forward(ids)
    assert rope.freqs_cis is not None
    assert rope.freqs_cis is not copied.freqs_cis


@torch.no_grad()
def test_compiled_safe_gather_returns_the_same_values():
    """torch.compile (CPU here) must not change the safe gather's values."""
    rope = _RopeTable()
    ids = _position_ids()
    rope.forward(ids)  # build the table
    expected = _lingbot._gather_freqs_cis_npu(rope.freqs_cis, ids, len(rope.axes_dims))

    compiled = torch.compile(lambda table, pos: _lingbot._gather_freqs_cis_npu(table, pos, len(rope.axes_dims)))
    got = compiled(rope.freqs_cis, ids)

    assert torch.equal(got, expected)


def test_prepare_for_compile_is_idempotent(monkeypatch):
    """A second ``prepare_for_compile`` must not capture its own no-rebuild wrapper.

    The rope wiring stored ``rope.forward`` into ``_original_forward``, so a
    second call stashed the no-rebuild forward and the None-table fallback
    recursed forever; the warmup also gathered with the stale table instead of
    growing it for a larger second range. Only the position-id generator and the
    ``lingbot_video`` MoE class are stubbed; ``prepare_for_compile`` is real.
    """
    moe = types.ModuleType("lingbot_video.transformer_lingbot_video")
    moe.LingBotVideoSparseMoeBlock = type("_Moe", (), {})
    monkeypatch.setitem(sys.modules, "lingbot_video", types.ModuleType("lingbot_video"))
    monkeypatch.setitem(sys.modules, "lingbot_video.transformer_lingbot_video", moe)

    def _drive(rope, ids_seq):
        it = iter(ids_seq)
        monkeypatch.setattr(
            _lingbot, "get_lingbot_video_classes", lambda: (None, None, lambda *a, **k: next(it).clone(), None)
        )
        w = types.SimpleNamespace(rope=rope, blocks=[], config=types.SimpleNamespace(patch_size=(2, 2, 2)))
        w._p = torch.nn.Parameter(torch.zeros(1))
        w.parameters = lambda: iter([w._p])
        w._install_npu_safe_rope = _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope.__get__(w)
        w.prepare_for_compile = _lingbot.xFuserLingBotVideoTransformer3DWrapper.prepare_for_compile.__get__(w)
        w._install_npu_safe_rope()  # what from_pretrained already did
        return w

    ids = _position_ids()
    rope = _RopeTable()
    w = _drive(rope, [ids, ids])
    w.prepare_for_compile(64, 64, 8)
    w.prepare_for_compile(64, 64, 8)
    assert rope.forward.__func__ is _lingbot._rope_forward_no_rebuild
    assert rope._original_forward.__func__ is _lingbot._rope_forward_safe

    rope.freqs_cis = None  # fallback dispatches through the safe forward, never recurses
    assert rope(ids).dtype == torch.complex64

    small = torch.stack([torch.arange(0, 32) % 10, torch.arange(0, 32) % 8, torch.arange(0, 32) % 6], -1).to(
        torch.int32
    )
    big = torch.stack([torch.arange(0, 32) % 40, torch.arange(0, 32) % 20, torch.arange(0, 32) % 12], -1).to(
        torch.int32
    )
    rope2 = _RopeTable()
    w2 = _drive(rope2, [small, big])
    w2.prepare_for_compile(64, 64, 8)
    w2.prepare_for_compile(128, 128, 16)
    assert rope2.axes_lens[0] >= int(big[:, 0].max().item()) + 1  # the warmup grew the table
    assert rope2(big).dtype == torch.complex64
