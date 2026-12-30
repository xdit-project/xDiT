"""CPU regression tests for LingBot Video RoPE on Ascend.

The test doubles reject int32 max(dim=0) and complex tensor indexing.
Expected values come from ordinary complex indexing on fixed-size CPU tables.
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


class _NpuComplexTable:
    """CPU-backed table that allows real views but rejects complex indexing."""

    def __init__(self, data):
        self.tensor = data
        self.device = data.device

    def to(self, device):
        self.device = device
        return self

    def __getitem__(self, key):
        if self.tensor.is_complex() and isinstance(key, torch.Tensor):
            raise RuntimeError("aclnnIndex: complex64 advanced indexing is unsupported")
        return self.tensor[key]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.view_as_real:
            return torch.view_as_real(args[0].tensor)
        return NotImplemented


class _NpuPositionIds:
    """Wrap CPU IDs so Dynamo traces real tensors and the dispatch sees an NPU."""

    device = _NPU_DEVICE

    def __init__(self, ids):
        self.ids = ids

    def to(self, dtype):
        return _NpuPositionIds(self.ids.to(dtype))

    def max(self, dim):
        if dim == 0 and self.ids.dtype == torch.int32:
            raise RuntimeError("aclnnMaxDim: int32 reduction is unsupported")
        return self.ids.max(dim=dim)

    def __getitem__(self, key):
        return self.ids[key]


def _as_npu_table(rope):
    rope.freqs_cis = [_NpuComplexTable(fc) for fc in rope.freqs_cis]


def _npu_precompute(*args, **kwargs):
    return [_NpuComplexTable(fc) for fc in _RopeTable.precompute_freqs_cis(*args, **kwargs)]


class _RopeTable:
    """Fixed-size CPU reference. Only the production forward grows the cache."""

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
        if self.freqs_cis is None:
            self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, self.theta)
        return torch.cat([table[position_ids[:, i]] for i, table in enumerate(self.freqs_cis)], dim=-1)


class _Model:
    def __init__(self, rope_module):
        self.rope = rope_module


def _position_ids(seq_len=12, dtype=torch.int64):
    torch.manual_seed(0)
    return torch.stack([torch.randint(0, length, (seq_len,)) for length in AXES_LENS], dim=-1).to(dtype)


def _installed_npu_rope():
    rope = _RopeTable()
    rope.precompute_freqs_cis = _npu_precompute
    _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope(_Model(rope))
    return rope


def test_gather_matches_the_stock_complex_indexing_bit_for_bit():
    """The real-view gather must reproduce the complex table exactly, not approximately."""
    rope = _RopeTable()
    ids = _position_ids()
    expected = rope(ids)

    got = _lingbot._gather_freqs_cis_npu(rope.freqs_cis, ids, len(rope.axes_dims))

    assert got.dtype == torch.complex64
    assert got.device == expected.device
    assert torch.equal(got, expected)


def test_no_rebuild_forward_uses_the_safe_gather_on_npu():
    """Simulated NPU tables reject direct complex indexing."""
    rope = _RopeTable()
    ids = _position_ids()
    expected = rope(ids)  # plain table reference first
    _as_npu_table(rope)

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


def test_installed_forward_widens_int32_before_max():
    ids = torch.tensor([[15, 1, 4], [2, 11, 7]], dtype=torch.int32)
    npu_ids = _NpuPositionIds(ids)
    with pytest.raises(RuntimeError, match="aclnnMaxDim"):
        npu_ids.max(dim=0)
    assert npu_ids.to(torch.int64).max(dim=0).values.tolist() == [15, 11, 7]

    rope = _installed_npu_rope()
    got = rope(npu_ids)
    assert rope.axes_lens == [16, 12, 8]
    assert got.dtype == torch.complex64
    assert torch.equal(got, _RopeTable()(ids))


def test_installed_forward_grows_populated_npu_cache():
    rope = _installed_npu_rope()
    initial = torch.tensor([[15, 11, 7], [0, 1, 2]], dtype=torch.int64)
    assert torch.equal(rope(_NpuPositionIds(initial)), _RopeTable()(initial))
    tables = tuple(rope.freqs_cis)
    assert [table.tensor.size(0) for table in tables] == [16, 12, 8]
    assert all(table.device.type == "npu" for table in tables)
    rope(_NpuPositionIds(initial))
    assert all(current is cached for current, cached in zip(rope.freqs_cis, tables, strict=True))

    # Only axis 0 reaches the first index outside its cached table.
    larger = torch.tensor([[16, 2, 7], [3, 9, 1], [15, 11, 7]], dtype=torch.int32)
    got = rope(_NpuPositionIds(larger))
    assert rope.axes_lens == [25, 12, 8]
    assert [table.tensor.size(0) for table in rope.freqs_cis] == [25, 12, 8]
    assert all(table.device.type == "npu" for table in rope.freqs_cis)
    assert torch.equal(got, _RopeTable(axes_lens=[25, 12, 8])(larger))


def test_safe_forward_delegates_to_stock_forward_off_npu():
    """CPU/CUDA/ROCm keep the stock forward; only NPU uses the safe replica."""
    rope = _RopeTable()
    ids = _position_ids()

    got = _lingbot._rope_forward_safe(rope, ids)

    assert torch.equal(got, _RopeTable().forward(ids))


def test_safe_forward_routes_to_the_npu_safe_replica_on_npu():
    """The dispatcher must move a prebuilt CPU table before the NPU gather."""
    rope = _RopeTable()
    ids = _position_ids()
    expected = rope(ids)
    _as_npu_table(rope)
    _lingbot.xFuserLingBotVideoTransformer3DWrapper._install_npu_safe_rope(_Model(rope))

    got = rope.forward(_NpuPositionIds(ids))

    assert all(table.device.type == "npu" for table in rope.freqs_cis)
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


def _prepare_wrapper(monkeypatch, rope, *warmup_ids):
    moe = types.ModuleType("lingbot_video.transformer_lingbot_video")
    moe.LingBotVideoSparseMoeBlock = type("_Moe", (), {})
    monkeypatch.setitem(sys.modules, "lingbot_video", types.ModuleType("lingbot_video"))
    monkeypatch.setitem(sys.modules, "lingbot_video.transformer_lingbot_video", moe)

    it = iter(warmup_ids)
    monkeypatch.setattr(_lingbot, "get_lingbot_video_classes", lambda: (None, None, lambda *a, **k: next(it), None))
    wrapper = types.SimpleNamespace(rope=rope, blocks=[], config=types.SimpleNamespace(patch_size=(2, 2, 2)))
    wrapper.parameters = lambda: iter([torch.nn.Parameter(torch.zeros(1))])
    cls = _lingbot.xFuserLingBotVideoTransformer3DWrapper
    wrapper._install_npu_safe_rope = cls._install_npu_safe_rope.__get__(wrapper)
    wrapper.prepare_for_compile = cls.prepare_for_compile.__get__(wrapper)
    wrapper._install_npu_safe_rope()
    return wrapper


@torch.no_grad()
@pytest.mark.parametrize("npu", [False, True], ids=["cpu", "npu"])
def test_compile_installed_forward_after_warmup(monkeypatch, npu):
    ids = _position_ids(dtype=torch.int32)
    rope = _installed_npu_rope() if npu else _RopeTable()
    wrapper = _prepare_wrapper(monkeypatch, rope, _NpuPositionIds(ids) if npu else ids)
    wrapper.prepare_for_compile(64, 64, 8)
    assert rope.forward.__func__ is _lingbot._rope_forward_no_rebuild

    compiled = torch.compile(rope.forward, backend="eager", fullgraph=True)
    query = ids.flip(0)
    got = compiled(_NpuPositionIds(query) if npu else query)
    assert got.dtype == torch.complex64
    assert torch.equal(got, _RopeTable()(query))


def test_prepare_for_compile_is_idempotent(monkeypatch):
    """A second warmup must retain the dispatcher for cache misses and growth."""
    ids = _position_ids()
    rope = _RopeTable()
    wrapper = _prepare_wrapper(monkeypatch, rope, ids, ids)
    wrapper.prepare_for_compile(64, 64, 8)
    wrapper.prepare_for_compile(64, 64, 8)
    assert rope.forward.__func__ is _lingbot._rope_forward_no_rebuild
    assert rope._original_forward.__func__ is _lingbot._rope_forward_safe

    rope.freqs_cis = None  # fallback dispatches through the safe forward, never recurses
    assert torch.equal(rope(ids), _RopeTable()(ids))


def test_second_warmup_grows_npu_cache(monkeypatch):
    small = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    big = torch.tensor([[31, 19, 11], [1, 2, 3]], dtype=torch.int32)
    rope = _installed_npu_rope()
    wrapper = _prepare_wrapper(monkeypatch, rope, _NpuPositionIds(small), _NpuPositionIds(big))
    wrapper.prepare_for_compile(64, 64, 8)
    assert rope.axes_lens == [16, 12, 8]
    wrapper.prepare_for_compile(128, 128, 16)
    assert rope.axes_lens == [47, 29, 17]
    assert [table.tensor.size(0) for table in rope.freqs_cis] == [47, 29, 17]
    assert torch.equal(rope(_NpuPositionIds(big)), _RopeTable(axes_lens=[47, 29, 17])(big))
