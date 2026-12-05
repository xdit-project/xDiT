"""Spawned two-rank regressions: a load that fails must fail on every rank, not hang."""

import traceback
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gloo


def _layout_mismatch_worker(rank, world_size, init_method, result_queue):
    try:
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.model_executor.models.runner_models.loading.meta_load import (
            _collective_assert_same_layout,
        )

        class Group:
            def __init__(self):
                self.rank_in_group = rank
                self.world_size = world_size

            @staticmethod
            def broadcast_object_list(box, src=0):
                dist.broadcast_object_list(box, src=src)

            @staticmethod
            def all_reduce(tensor):
                dist.all_reduce(tensor)
                return tensor

        layouts = (
            (("parameter", "weight"), ("buffer", "scale")),
            (("buffer", "scale"), ("parameter", "weight")),
        )
        try:
            _collective_assert_same_layout(layouts[rank], Group(), device="cpu")
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            result_queue.put(("returned", rank, "layout mismatch was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _source_error_worker(rank, world_size, init_method, result_queue):
    try:
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.model_executor.models.runner_models.loading.meta_load import (
            _collective_source_call,
        )

        class Group:
            def __init__(self):
                self.rank_in_group = rank
                self.world_size = world_size

            @staticmethod
            def broadcast_object_list(box, src=0):
                dist.broadcast_object_list(box, src=src)

        def source_operation():
            if rank != 0:
                raise AssertionError("peer executed rank0-only operation")
            raise OSError("safetensors read failed")

        try:
            _collective_source_call(
                Group(),
                is_src=rank == 0,
                operation=source_operation,
                context="loading blocks.0.weight",
            )
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            result_queue.put(("returned", rank, "source error was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _build_error_worker(rank, world_size, init_method, result_queue):
    try:
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.model_executor.models.runner_models.loading.meta_load import (
            _collective_build_call,
        )

        class Group:
            def __init__(self):
                self.rank_in_group = rank
                self.world_size = world_size

            @staticmethod
            def broadcast_object_list(box, src=0):
                dist.broadcast_object_list(box, src=src)

        def build():
            if rank == 1:
                raise ValueError("rank-local config failure")
            return "built"

        try:
            _collective_build_call(Group(), build, context="meta transformer")
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            result_queue.put(("returned", rank, "build mismatch was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _quantize_error_worker(rank, world_size, init_method, result_queue):
    try:
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.core.distributed.sharding import _collective_quantize_call

        def quantize():
            if rank == 1:
                raise ValueError("rank-local quantization failed")

        try:
            _collective_quantize_call(
                quantize,
                process_group=dist.group.WORLD,
                context="quantizing block 0",
            )
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            result_queue.put(("returned", rank, "quantization failure was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _te_source_error_worker(rank, world_size, init_method, result_queue):
    try:
        import torch
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.model_executor.models.runner_models.loading import meta_load

        class Group:
            def __init__(self):
                self.rank_in_group = rank
                self.world_size = world_size

            @staticmethod
            def broadcast_object_list(box, src=0):
                dist.broadcast_object_list(box, src=src)

        class Source:
            def state_dict(self):
                raise OSError("text encoder state dict failed")

        meta_load.get_fs_group = lambda: Group()
        loader = object.__new__(meta_load.ModelLoader)
        loader.model = SimpleNamespace(settings=SimpleNamespace(fsdp_strategy={"text_encoder": {"wrap_attrs": []}}))
        loader._load_rank0_source = lambda *args: Source()
        loader._release_rank0_source = lambda *args: None
        try:
            loader._broadcast_load_component(torch.nn.Linear(1, 1), "text_encoder", offload=False)
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            result_queue.put(("returned", rank, "source error was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _run_replicated_te_validation_worker(rank, world_size, init_method, result_queue, *, scenario):
    try:
        import torch
        import torch.distributed as dist

        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        from xfuser.model_executor.models.runner_models.loading import meta_load

        class Group:
            def __init__(self):
                self.rank_in_group = rank
                self.world_size = world_size

            @staticmethod
            def broadcast_object_list(box, src=0):
                dist.broadcast_object_list(box, src=src)

            @staticmethod
            def all_reduce(tensor):
                dist.all_reduce(tensor)
                return tensor

            @staticmethod
            def broadcast(tensor, src=0):
                dist.broadcast(tensor, src=src)

        component = torch.nn.Module()
        if scenario == "persistence_mismatch":
            component.register_buffer(
                "cache",
                torch.ones(2),
                persistent=rank == 0,
            )
        elif scenario == "spec_reconcile" and rank == 0:
            component.register_parameter(
                "weight",
                torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)),
            )
        elif scenario == "spec_reconcile":
            component.register_parameter(
                "weight",
                torch.nn.Parameter(torch.empty(2, dtype=torch.float16, device="meta")),
            )
        else:
            component.left = torch.nn.Module()
            component.right = torch.nn.Module()
            if rank == 0:
                left = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
                right = (
                    left
                    if scenario == "source_tied"
                    else torch.nn.Parameter(torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32))
                )
            else:
                left = torch.nn.Parameter(torch.empty(2, dtype=torch.float16, device="meta"))
                right = (
                    left
                    if scenario == "peer_tied"
                    else torch.nn.Parameter(torch.empty(2, dtype=torch.float16, device="meta"))
                )
            component.left.register_parameter("weight", left)
            component.right.register_parameter("weight", right)

        def set_tensor(module, name, device, *, value, dtype=None):
            parent_name, _, local_name = name.rpartition(".")
            owner = module.get_submodule(parent_name) if parent_name else module
            value = value.to(device=device, dtype=dtype or value.dtype)
            if local_name in owner._parameters:
                owner._parameters[local_name] = torch.nn.Parameter(
                    value,
                    requires_grad=False,
                )
            else:
                owner._buffers[local_name] = value

        loader = object.__new__(meta_load.ModelLoader)
        try:
            loader._fill_te_replicated(
                component,
                "cpu",
                Group(),
                set_tensor,
            )
        except RuntimeError as error:
            result_queue.put(("raised", rank, str(error)))
        else:
            if scenario == "spec_reconcile":
                result_queue.put(
                    (
                        "returned",
                        rank,
                        tuple(component.weight.shape),
                        component.weight.dtype == torch.float32,
                        component.weight.tolist(),
                    )
                )
            elif scenario in {"source_tied", "peer_tied"}:
                result_queue.put(
                    (
                        "returned",
                        rank,
                        component.left.weight is component.right.weight,
                        component.left.weight.tolist(),
                        component.right.weight.tolist(),
                    )
                )
            else:
                result_queue.put(("returned", rank, "persistence mismatch was accepted"))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))


def _replicated_te_reconcile_worker(rank, world_size, init_method, result_queue):
    _run_replicated_te_validation_worker(
        rank,
        world_size,
        init_method,
        result_queue,
        scenario="spec_reconcile",
    )


def _replicated_te_persistence_worker(rank, world_size, init_method, result_queue):
    _run_replicated_te_validation_worker(
        rank,
        world_size,
        init_method,
        result_queue,
        scenario="persistence_mismatch",
    )


def _replicated_te_source_tied_worker(rank, world_size, init_method, result_queue):
    _run_replicated_te_validation_worker(
        rank,
        world_size,
        init_method,
        result_queue,
        scenario="source_tied",
    )


def _replicated_te_peer_tied_worker(rank, world_size, init_method, result_queue):
    _run_replicated_te_validation_worker(
        rank,
        world_size,
        init_method,
        result_queue,
        scenario="peer_tied",
    )


def _require_gloo():
    torch = pytest.importorskip("torch", reason="PyTorch is required for gloo test")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")
    return torch


@pytest.mark.parametrize(
    ("worker", "init_name", "expected"),
    [
        pytest.param(
            _layout_mismatch_worker,
            "gloo-init",
            "ordered parameter/buffer layout mismatch",
            id="transformer_layout_mismatch",
        ),
        pytest.param(
            _quantize_error_worker,
            "quantize-error-init",
            "rank 1: ValueError",
            id="quantize_error",
        ),
    ],
)
def test_two_rank_load_failure_raises_on_every_rank_without_hanging(tmp_path, run_spawned, worker, init_name, expected):
    """Every rank has to leave a failed load by raising. A rank that returns early, or that reports
    the error and then waits, parks its peer in a collective that never completes."""

    _require_gloo()

    results = run_spawned(
        worker,
        f"file://{tmp_path / init_name}",
        world_size=2,
    )

    assert sorted(result[:2] for result in results) == [
        ("raised", 0),
        ("raised", 1),
    ], results
    assert all(expected in result[2] for result in results)


def test_two_rank_replicated_te_reconciles_specs_without_hanging(tmp_path, run_spawned):
    _require_gloo()

    results = run_spawned(
        _replicated_te_reconcile_worker,
        f"file://{tmp_path / 'te-reconcile-init'}",
        world_size=2,
    )

    assert all(result[0] == "returned" for result in results), results
    assert all(result[2:] == ((3,), True, [1.0, 2.0, 3.0]) for result in results)


@pytest.mark.parametrize(
    ("worker", "expected_tied", "expected_right", "init_name"),
    [
        (
            _replicated_te_source_tied_worker,
            True,
            [1.0, 2.0, 3.0],
            "te-source-tied-init",
        ),
        (
            _replicated_te_peer_tied_worker,
            False,
            [4.0, 5.0, 6.0],
            "te-peer-tied-init",
        ),
    ],
)
def test_two_rank_replicated_te_matches_source_aliases_without_hanging(
    tmp_path, run_spawned, worker, expected_tied, expected_right, init_name
):
    _require_gloo()

    results = run_spawned(
        worker,
        f"file://{tmp_path / init_name}",
        world_size=2,
    )

    assert all(result[0] == "returned" for result in results), results
    assert all(result[2] is expected_tied for result in results)
    assert all(result[3] == [1.0, 2.0, 3.0] for result in results)
    assert all(result[4] == expected_right for result in results)
