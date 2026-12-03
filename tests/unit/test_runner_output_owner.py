from types import SimpleNamespace

from xfuser import runner
from xfuser.model_executor.models.runner_models.base_model import DiffusionOutput


def test_output_owner_is_rank_with_payload(monkeypatch):
    monkeypatch.setattr(runner.dist, "is_available", lambda: True)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runner.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(runner.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(runner.dist, "get_backend", lambda: "gloo")

    def all_reduce(candidate, op):
        assert candidate.item() == -1
        assert op == runner.dist.ReduceOp.MAX
        candidate.fill_(0)

    monkeypatch.setattr(runner.dist, "all_reduce", all_reduce)

    assert runner._select_output_owner(DiffusionOutput()) == 0


def test_runner_saves_from_selected_output_owner(monkeypatch):
    model = SimpleNamespace(
        save_output=lambda output: saved.append(("output", output)),
        save_timings=lambda timings: saved.append(("timings", timings)),
    )
    model_runner = object.__new__(runner.xFuserModelRunner)
    model_runner.model = model
    output = DiffusionOutput(images=[object()])
    saved = []

    monkeypatch.setattr(runner.dist, "is_available", lambda: True)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runner.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runner, "_select_output_owner", lambda _output: 0)

    model_runner.save(output=output, timings=[1.0])

    assert saved == [("output", output), ("timings", [1.0])]


def test_output_owner_hccl_builds_npu_candidate(monkeypatch):
    # hccl only all-reduces NPU tensors; the collective candidate must be an
    # npu tensor, mirroring the nccl branch instead of falling back to cpu.
    # The device/tensor factories are mocked so the test runs on any host
    # (NPU-hidden Ascend host CI included); real 2-NPU correctness is covered
    # by the integration repro. The device mock builds the device from the
    # actual constructor inputs, so device.type/device.index reflect exactly
    # what _select_output_owner asked for rather than a canned value.
    class _FakeNpu:
        @staticmethod
        def current_device():
            # Non-zero so the index is exercised, not just the device type.
            return 3

    import xfuser.envs as envs

    captured = {}

    def fake_device(*args, **kwargs):
        # Build from the real inputs: torch.device("npu", idx) ->
        # type="npu", index=idx. A regression that picks "cuda"/"cpu" or a
        # wrong index fails the assertions below.
        device = SimpleNamespace(
            type=args[0] if args else kwargs.get("type"),
            index=args[1] if len(args) > 1 else kwargs.get("index"),
        )
        captured["device"] = device
        return device

    def fake_tensor(data, dtype=None, device=None):
        captured["tensor_device"] = device
        return SimpleNamespace(item=lambda: 0)

    monkeypatch.setattr(runner.torch, "npu", _FakeNpu(), raising=False)
    monkeypatch.setattr(runner.torch, "device", fake_device)
    monkeypatch.setattr(runner.torch, "tensor", fake_tensor)
    monkeypatch.setattr(envs, "_is_npu", lambda: True)
    monkeypatch.setattr(runner.dist, "is_available", lambda: True)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runner.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runner.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(runner.dist, "get_backend", lambda: "hccl")

    def all_reduce(candidate, op):
        assert op == runner.dist.ReduceOp.MAX

    monkeypatch.setattr(runner.dist, "all_reduce", all_reduce)

    owner = runner._select_output_owner(DiffusionOutput(images=[object()]))
    assert captured["device"].type == "npu"
    assert captured["device"].index == 3  # from torch.npu.current_device()
    assert captured["tensor_device"] == captured["device"]
    assert owner == 0


def test_output_owner_hccl_requires_npu(monkeypatch):
    # hccl without an NPU device must fail loudly instead of building a cpu
    # tensor that hccl cannot reduce.
    import pytest

    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: False)
    monkeypatch.setattr(runner.dist, "is_available", lambda: True)
    monkeypatch.setattr(runner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runner.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runner.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(runner.dist, "get_backend", lambda: "hccl")

    with pytest.raises(ValueError, match="hccl backend requires an NPU device"):
        runner._select_output_owner(DiffusionOutput())
