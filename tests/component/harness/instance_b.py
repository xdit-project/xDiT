"""`InstanceB`: the steps of B at the extension points of the rank program (instance_b_new.md).

The rank imports this module before `process_setup()`, also in A, so it imports no torch and no xfuser at module level
(instance_a_2_3.md: 2.3.3).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import sys
import types
from typing import TYPE_CHECKING, Any

from harness.extension_points import ExtensionPoints
from harness.rank_input import RankInput
from harness.reference_dtype import cast_target, read_reference


if TYPE_CHECKING:
    import torch


# The top-level names of the vendor packages. instance_b_new.md: 2.1 gives the reasons for the list, and for the
# packages that are not in it because xDiT or torch needs them.
_BLOCKED_PACKAGES = (
    "aiter",
    "flash_attn",
    "flash_attn_interface",
    "flex_block_attn",
    "sageattention",
    "sol_attn",
    "transformer_engine",
    "spas_sage_attn",
    "flashinfer",
    "flydsl",
    "mori",
)


class InstanceB(ExtensionPoints):
    """The extension points with the work of B. The base class gives the contract of each method.

    The construction raises `ValueError` if `rank_input.reference` breaks a rule of `read_reference()`.
    """

    def __init__(self, rank_input: RankInput) -> None:
        super().__init__(rank_input)
        self._reference_dtype = read_reference(rank_input.reference)

    def process_setup(self) -> None:
        """Block the vendor packages, import torch, and force full fp32 matrix precision if the reference is fp32.

        Raises `RuntimeError`, and blocks nothing, if a vendor package is already loaded.
        """
        _block_vendor_packages()

        # Not before the block: torch itself can import installed packages (instance_a_2_3.md: 2.3.3.1).
        import torch

        if self._reference_dtype == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

    def after_load(self, runner: Any) -> None:
        """Cast each tensor that `runner.model` holds to the reference dtype, if `cast_target()` says so.

        The cast is in place: all tensors and modules stay the same objects. instance_b_new.md: 5 defines which tensors
        the search finds.

        Raises `RuntimeError` with the path and the dtype of the tensor if a cast fails. The tensors before it are then
        already cast.
        """
        import torch

        reference = getattr(torch, self._reference_dtype)
        # The search ends before the first cast, so that it does not depend on what a cast changes in the tensors.
        nodes = _reachable_objects(runner.model, "runner.model")
        found = [node for node in nodes if isinstance(node.obj, torch.Tensor)]
        for node in found:
            tensor, dtype = node.obj, node.obj.dtype
            try:
                if (target := cast_target(dtype, reference)) is not None:
                    _cast_in_place(tensor, target)
            except Exception as e:
                raise RuntimeError(
                    f"B cannot cast the tensor {node.path()} of the dtype {dtype} to the reference dtype {reference}: "
                    f"{type(e).__name__}: {e}"
                ) from e


def _block_vendor_packages() -> None:
    """Make each import of a package of `_BLOCKED_PACKAGES` fail in this process, as if it were not installed."""
    # A block after an import does not remove the references that other modules already hold. A value of None is a
    # block that exists already.
    if loaded := [name for name in _BLOCKED_PACKAGES if sys.modules.get(name) is not None]:
        raise RuntimeError(
            f"B cannot block the vendor packages {', '.join(loaded)}, because they were imported before process_setup()"
        )
    # The import system raises ModuleNotFoundError for a None entry (_facts/sys-modules-none-block.md).
    sys.modules.update(dict.fromkeys(_BLOCKED_PACKAGES))


# The search does not enter objects of these types, because they lead to objects that do not belong to the model
# (instance_b_new.md: 5.1.3).
_NOT_ENTERED = (type, types.FunctionType, types.MethodType, types.ModuleType)


# `eq=False`: the comparison of two nodes would compare tensors.
@dataclass(frozen=True, slots=True, eq=False)
class _Node:
    """An object that the search reached, and how it reached it.

    A node refers to its parent and does not hold the text of its path. The text of each path would need time and memory
    for each object of the model, and only an error message needs one.
    """

    obj: object
    parent: _Node | None
    # The name of the root, or the name of an attribute, or the index or the key of an item.
    key: object
    is_item: bool = False

    def path(self) -> str:
        """Return the path as a Python expression, for example `runner.model.pipe.tables['a'][0]`."""
        parts = []
        node = self
        while node.parent is not None:
            parts.append(f"[{node.key!r}]" if node.is_item else f".{node.key}")
            node = node.parent
        parts.append(str(node.key))
        return "".join(reversed(parts))


def _reachable_objects(root: object, name: str) -> Iterator[_Node]:
    """Yield a node for `root` and for each object that the search of instance_b_new.md: 5.1 reaches from it, once.

    `name` is the name of `root` in the paths.
    """
    # The nodes keep the visited objects alive, so that no later object gets the id() of one of them
    # (_facts/temporary-id-reuse-memo.md).
    visited: dict[int, _Node] = {}
    # A stack and not a recursion: the depth of the model must not cause a RecursionError.
    pending = [_Node(root, None, name)]
    while pending:
        node = pending.pop()
        obj = node.obj
        # Before the read of `__dict__`: a method gives the `__dict__` of its function.
        if id(obj) in visited or isinstance(obj, _NOT_ENTERED):
            continue
        visited[id(obj)] = node
        yield node

        # Not obj.items(), because a subclass can override it with code that has side effects. For example, items() of
        # the lazy mappings of transformers imports the modules of all models.
        if isinstance(obj, dict):
            pending.extend(_Node(value, node, key, is_item=True) for key, value in dict.items(obj))
        elif isinstance(obj, (list, tuple)):
            pending.extend(_Node(value, node, index, is_item=True) for index, value in enumerate(obj))
        pending.extend(_Node(value, node, key) for key, value in getattr(obj, "__dict__", {}).items())


def _cast_in_place(tensor: torch.Tensor, dtype: torch.dtype) -> None:
    """Cast `tensor` to `dtype`. It stays the same object and keeps its attributes."""
    import torch
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    # A cast of an inference tensor outside inference mode succeeds, but each later forward with the tensor fails
    # (_facts/inference-param-cast-outside.md).
    with torch.inference_mode(tensor.is_inference()):
        if not is_traceable_wrapper_subclass(tensor):
            tensor.data = tensor.data.to(dtype)
            return

        # An assignment to `.data` would leave the inner tensor in the old dtype (_facts/dtensor-data-cast.md).
        # torch.nn.Module.to() casts such parameters in the same way.
        copy = tensor.to(dtype)
        if isinstance(tensor, torch.nn.Parameter):
            copy = torch.nn.Parameter(copy, requires_grad=tensor.requires_grad)
        # swap_tensors() also exchanges the `__dict__`, so without this loop the tensor would lose its attributes.
        for name, value in vars(tensor).items():
            if name not in vars(copy):
                setattr(copy, name, value)
        torch.utils.swap_tensors(tensor, copy)
