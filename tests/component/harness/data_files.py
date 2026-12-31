"""The data files of a call (instance_a_2_3.md: 2.3): the saves, the reads, the comparison of the outputs, the filter
of the tensors and the walks over the data.

`save_inputs()` and `save_outputs()` write the files, and `read_inputs()` and `read_outputs()` read them.
files_new_3.md: 3 gives the names and the content of the files. `compare_outputs()` compares the outputs of a file with
a new result.

`flatten_outputs()` is the walk over the outputs. `input_tensors()` is the walk over the inputs, and `rebuild_inputs()`
copies the inputs with other tensors. The rules of the containers are only in this module: other code that walks or
copies the inputs or the outputs calls these functions.

Benchmarks can use this module, so it uses no rank log, no pytest and no xfuser (instance_a_2_3.md: 2.3.4).
"""

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Mapping
import contextlib
import dataclasses
import json
import os
import struct
from typing import Any, NamedTuple

import numpy
import PIL.Image
import torch

from harness.device import RngStates
from harness.weights_only_env import forced_weights_only_value


INPUTS_CONTENT_ID = "inputs.pt"
OUTPUTS_CONTENT_ID = "outputs.pt"
REPLAY_CONTENT_ID = "replay.pt"

_SUB_BYTE_DTYPES = frozenset(getattr(torch, f"{sign}int{bits}") for sign in ("", "u") for bits in range(1, 8))

# A list of the permitted dtypes, and not of the forbidden ones, so that a new dtype of torch stays rejected until the
# harness defines how B uses it (instance_a_5_3.md: 5.3.3.1).
_INPUT_DTYPES = frozenset(
    {
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    }
)

# torch.save() writes these input dtypes as an untyped storage, which loads with any size. All other input dtypes need a
# storage size that is divisible by the element size (_facts/save-nondivisible-storage.md: facts 3-4).
_ANY_STORAGE_SIZE_DTYPES = frozenset({torch.uint16, torch.uint32, torch.uint64})

# These dtypes pass is_supported_tensor(), but the metrics cannot convert them to float64 (instance_a_5_4.md: 5.4.1.4).
_UNSUPPORTED_OUTPUT_DTYPES = frozenset(
    {torch.float4_e2m1fn_x2, torch.bits8, torch.bits16, torch.bits1x8, torch.bits2x4, torch.bits4x2}
)

_SCALAR_TYPES = (float, int, bool, str, type(None))
_INPUT_LEAF_TYPES = (torch.Tensor, *_SCALAR_TYPES, torch.Generator, PIL.Image.Image)
_OUTPUT_LEAF_TYPES = (torch.Tensor, *_SCALAR_TYPES, PIL.Image.Image)


class UnsupportedData(Exception):
    """The harness cannot save or compare the data of a call. The only argument is the reason, a text for a person.

    The wording of a reason is free. If the problem is in one input or output, the reason starts with `input <name>: `
    or `output <repr of the name>: ` (instance_a_5_5.md: 5.5.1), for example `input kwargs["x"][1]: ` or
    `output '[0]': `. An output has the `repr()` because its name can be empty.
    """


def is_supported_tensor(t: torch.Tensor) -> bool:
    """Return whether the harness can save `t` and compare it bitwise (instance_a_5_4.md: 5.4.1).

    This is not the full rule for an input or an output: each of them has more rules for the dtype.
    """
    return (
        # The exact type: subclasses such as DTensor pass the other checks (_facts/tensor-subclass-compare.md).
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.layout == torch.strided
        # A nested tensor can have the strided layout (_facts/non-strided-tensors-compare.md).
        and not t.is_nested
        and t.device.type in ("cpu", "cuda")
        and not t.is_quantized
        and t.dtype not in _SUB_BYTE_DTYPES
    )


def save_inputs(path: str | os.PathLike[str], args: tuple, kwargs: dict[str, Any], rng_states: RngStates) -> list[str]:
    """Save the inputs of a call and the random-number states before it to the new file `path`.

    Return the warnings about shared memory that the file cannot keep (requirements_FD.md: FD30.5). The check for them
    is not implemented yet, so the list is always empty. The inputs stay unchanged.

    Raises `UnsupportedData`, without a file, for inputs that the harness cannot save (instance_a_5_3.md: 5.3.2). An
    exception of the open or of the write leaves the function. After it, `path` does not exist, except when it existed
    before the call or when the removal of the partial file fails.
    """
    tensors = input_tensors(args, kwargs)
    for name, t in tensors.items():
        place = _Place("input", name)
        if t.is_neg():
            raise place.rejection("the tensor has the neg bit")
        storage_size = t.untyped_storage().nbytes()
        if t.dtype not in _ANY_STORAGE_SIZE_DTYPES and storage_size % t.element_size() != 0:
            raise place.rejection(
                f"the storage has {storage_size} bytes, which is not divisible by the element size of {t.dtype}"
            )
    data_ptrs = {name: t.data_ptr() for name, t in tensors.items()}
    _write_new_file(path, {"args": args, "kwargs": kwargs, "rng_states": rng_states, "data_ptrs": data_ptrs})
    return []


def save_outputs(path: str | os.PathLike[str], result: object) -> None:
    """Save the leaves of `result` under their output names to the new file `path`. `result` stays unchanged.

    Each tensor is in the file as a plain CPU tensor that keeps only the dtype, the sizes and the values
    (FD30.2). Raises `UnsupportedData`, without a file, for an output that the harness cannot save
    or compare (instance_a_5_4.md: 5.4.1). For an exception of the open or of the write, see `save_inputs()`.
    """
    leaves = flatten_outputs(result)
    tensors = {name: leaf for name, leaf in leaves.items() if isinstance(leaf, torch.Tensor)}
    for name, t in tensors.items():
        if not is_supported_tensor(t):
            raise _Place("output", name).rejection(f"the tensor is not supported: {_tensor_properties(t)}")
        if t.dtype in _UNSUPPORTED_OUTPUT_DTYPES:
            raise _Place("output", name).rejection(f"the dtype {t.dtype} is not supported for an output")
    _write_new_file(path, leaves | _compact(tensors))


def _compact(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return plain CPU tensors with the same values that one `torch.save()` can write without unused storage."""
    # detach() also turns a parameter into a plain tensor.
    on_cpu = {name: t.detach().cpu() for name, t in tensors.items()}
    # torch.save() raises for two dtypes at one address of a storage. The addresses of the tensors can differ in this
    # case, because each tensor has its own offset (_facts/save-payload-boundaries.md: fact 1).
    dtypes_at = defaultdict(set)
    for t in on_cpu.values():
        dtypes_at[t.untyped_storage().data_ptr()].add(t.dtype)

    def needs_clone(t: torch.Tensor) -> bool:
        storage = t.untyped_storage()
        return (
            storage.nbytes() > t.numel() * t.element_size()
            # Such a file can fail to load (_facts/save-nondivisible-storage.md).
            or storage.nbytes() % t.element_size() != 0
            or len(dtypes_at[storage.data_ptr()]) > 1
        )

    return {name: t.clone() if needs_clone(t) else t for name, t in on_cpu.items()}


def _write_new_file(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    """Write `payload` with one `torch.save()` call, which keeps the storage sharing, and leave no partial file.

    The mode "xb" protects an existing file: it shows a defect or a parallel session (instance_a_5_3.md: 5.3.8.1).
    """
    file = open(path, "xb")
    try:
        # The close is inside the `try`, because it can also fail to write.
        with file:
            torch.save(payload, file)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


@dataclasses.dataclass
class ReadInputs:
    """The content of an inputs file. The fields have the names of the keys of the file (files_new_3.md: 3.2.1)."""

    args: tuple
    kwargs: dict[str, Any]
    rng_states: RngStates
    data_ptrs: dict[str, int]
    """The data pointers of the input tensors in the run, under the names of `input_tensors()`."""


def read_inputs(path: str | os.PathLike[str]) -> ReadInputs:
    """Read a file of `save_inputs()`. Each tensor gets the device that it had in the run (FD30.1).

    Each call makes new tensors and new objects. The content is not checked, so a damaged file can also give wrong
    values without an exception (instance_a_7_4.md: 7.4.3.1). An exception of `open()` or `torch.load()` leaves the
    function unchanged, except that `RuntimeError` replaces an exception of `torch.load()` while
    `TORCH_FORCE_WEIGHTS_ONLY_LOAD` is in effect.
    """
    return ReadInputs(**_load(path))


def read_outputs(path: str | os.PathLike[str]) -> dict[str, object]:
    """Read a file of `save_outputs()`: the leaves under their output names, with each tensor on the CPU.

    For the checks and the exceptions, see `read_inputs()`.
    """
    return _load(path, map_location="cpu")


def _load(path: str | os.PathLike[str], map_location: str | None = None) -> dict[str, Any]:
    with open(path, "rb") as file:
        try:
            return torch.load(file, map_location=map_location, weights_only=False)
        except Exception as e:
            forced = forced_weights_only_value(os.environ)
            if forced is None:
                raise
            # The error of torch does not name the variable. A note on the exception is not enough, because the
            # records of the rank log have only its type and message (instance_a_7_4.md: 7.4.4.1).
            raise RuntimeError(
                f"torch.load() failed while TORCH_FORCE_WEIGHTS_ONLY_LOAD={forced} forces weights_only=True, which "
                f"rejects some types of the data files: {type(e).__name__}: {e}"
            ) from e


def alignment_warnings(read: ReadInputs, args: tuple, kwargs: dict[str, Any]) -> list[str]:
    """Return the warnings about the alignment of the replay arguments `args` and `kwargs` (FD30.4).

    The check is not implemented yet, so the list is always empty.
    """
    return []


def compare_outputs(expected: Mapping[str, object], result: object) -> list[str]:
    """Compare the outputs of `read_outputs()` with the return value of a replay, bit by bit (instance_a_7_7.md: 7.7).

    Return one text for each output that differs, and an empty list if all outputs are equal. Each text starts with
    `output <repr of the name>: `. If `flatten_outputs()` rejects `result`, the only text is the reason. A tensor of
    `result` that the harness does not support is a difference. `expected` is not checked: `save_outputs()` writes only
    values that this function can compare.

    The layout and the device of a tensor, `requires_grad`, `torch.nn.Parameter` against `torch.Tensor`, and the types
    of the containers do not count (instance_a_7_7.md: 7.7.3).
    """
    try:
        replayed = flatten_outputs(result)
    except UnsupportedData as e:
        return [str(e)]
    differences = []
    for name, leaf in expected.items():
        problem = _leaf_difference(leaf, replayed[name]) if name in replayed else "missing in the replay"
        if problem is not None:
            differences.append(_Place("output", name).describe(problem))
    differences += [_Place("output", name).describe("missing in the run") for name in replayed if name not in expected]
    return differences


def _leaf_difference(run: object, replay: object) -> str | None:
    """Return the first property that differs between two leaves of one output name, or `None` for equal leaves."""
    if isinstance(run, torch.Tensor) and isinstance(replay, torch.Tensor):
        return _tensor_difference(run, replay)
    if type(run) is not type(replay):
        return f"the type differs: {_type_name(run)} in the run, {_type_name(replay)} in the replay"
    bytes_text = ""
    # isinstance() and not the exact type, because numpy.float64 is a float (_facts/save-compare-type-pitfalls.md).
    if isinstance(run, float) and isinstance(replay, float):
        # `==` is not bitwise for NaN and for the sign of zero.
        run_bytes, replay_bytes = struct.pack("<d", run), struct.pack("<d", replay)
        if run_bytes == replay_bytes:
            return None
        if repr(run) == repr(replay):
            bytes_text = f" (little-endian bytes {run_bytes.hex()} and {replay_bytes.hex()})"
    elif run == replay:
        return None
    return f"the value differs: {run!r} in the run, {replay!r} in the replay{bytes_text}"


def _tensor_difference(run: torch.Tensor, replay: torch.Tensor) -> str | None:
    # First, because the byte view of such a tensor can raise or end the process (_facts/quantized-byte-view-crash.md).
    if not is_supported_tensor(replay):
        return f"the tensor in the replay is not supported: {_tensor_properties(replay)}"
    if run.dtype != replay.dtype:
        return f"the dtype differs: {run.dtype} in the run, {replay.dtype} in the replay"
    if run.shape != replay.shape:
        return f"the sizes differ: {tuple(run.shape)} in the run, {tuple(replay.shape)} in the replay"
    # torch.equal() of the tensors is not bitwise (_facts/torch-bitwise-equality.md).
    if not torch.equal(_byte_view(run), _byte_view(replay)):
        return "the bytes differ"
    return None


def _byte_view(t: torch.Tensor) -> torch.Tensor:
    """Return the values of `t` as bytes on the CPU, in the order of the elements."""
    # The copy to the CPU comes first, so that no later copy needs device memory.
    x = t.detach().cpu().resolve_conj().resolve_neg().reshape(-1)
    # contiguous() keeps the stride of a tensor with one element, and view() then raises
    # (_facts/byte-view-one-element-stride.md).
    if x.stride(0) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)


def flatten_outputs(result: object) -> dict[str, object]:
    """Return the leaves of `result` under their output names (requirements_TM.md: TM40), in the order of the walk.

    A NumPy array or a PIL image is in the result as a new tensor with the same values; each other leaf is the object
    of `result`. Raises `UnsupportedData` for a value of another type, a mapping key that is not a `str`, a container
    that contains itself, a dataclass field that cannot be read, and an array or an image that torch cannot represent
    (test_definition_5_2.md: 5.2.2). It does not check the tensors, because `compare_outputs()` makes an unsupported
    tensor a difference of its own name and still compares the others (instance_a_7_7.md: 7.7.2.2).
    """
    leaves = {}
    for place, leaf in _walk(result, _Place("output", ""), _is_output_leaf, _output_children, set()):
        if isinstance(leaf, (numpy.ndarray, PIL.Image.Image)):
            leaf = _to_tensor(leaf, place)
        leaves[place.name] = leaf
    return leaves


def input_tensors(args: tuple, kwargs: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Return each distinct tensor object of the inputs under the name of its first place, in the order of the walk.

    A name is relative to the arguments, for example `args[0]` or `kwargs["x"][1].hidden`. Raises `UnsupportedData`
    for the first value that the inputs must not contain (files_new_3.md: 3.3-3.4; instance_a_5_3.md: 5.3.3, 5.3.7), and
    for a tensor that `is_supported_tensor()` rejects. It checks neither the neg bit nor the size of the storage.
    """
    tensors = {}
    seen = set()
    for root, arguments in (("args", args), ("kwargs", kwargs)):
        for place, leaf in _walk(arguments, _Place("input", root), _is_input_leaf, _input_children, set()):
            if not isinstance(leaf, torch.Tensor) or id(leaf) in seen:
                continue
            if not is_supported_tensor(leaf):
                raise place.rejection(f"the tensor is not supported: {_tensor_properties(leaf)}")
            if leaf.dtype not in _INPUT_DTYPES:
                raise place.rejection(f"the dtype {leaf.dtype} is not permitted for an input")
            seen.add(id(leaf))
            tensors[place.name] = leaf
    return tensors


def rebuild_inputs(
    args: tuple, kwargs: dict[str, Any], replace: Callable[[torch.Tensor], torch.Tensor]
) -> tuple[tuple, dict[str, Any]]:
    """Return a copy of the inputs with `replace(tensor)` in each place of `tensor` (instance_a_5_3.md: 5.3.5.3).

    `replace` gets each distinct tensor object once, and returns its argument for a tensor that stays the same object.
    Each container is new, except for an empty `tuple`. A tensor or a container at several places is one object in the
    copy. The leaves that are not tensors stay the same objects. The arguments do not change.

    After the return or an exception, the function itself keeps no tensor alive.

    `input_tensors()` must accept the arguments. Otherwise, a value of a type that is not permitted raises
    `UnsupportedData`, and a container that contains itself raises `RecursionError`.
    """
    copies: dict[int, tuple[object, Any]] = {}
    new_args = _copy_input(args, _Place("input", "args"), replace, copies)
    return new_args, _copy_input(kwargs, _Place("input", "kwargs"), replace, copies)


def _copy_input(
    value: object,
    place: "_Place",
    replace: Callable[[torch.Tensor], torch.Tensor],
    copies: dict[int, tuple[object, Any]],
) -> Any:
    """Return the copy of `value` for `rebuild_inputs()`, and add it to `copies`: id(original) -> (original, copy).

    The original is in `copies` to keep it alive: a field with a getter can give a temporary object, and Python could
    give its id to a later object.
    """
    # Not a nested function of rebuild_inputs(): a nested function that calls itself is in a reference cycle with its
    # closure, which would keep `copies`, and thus all tensors, alive until the garbage collector runs
    # (_facts/input-lifetime.md).
    is_tensor = isinstance(value, torch.Tensor)
    if _is_input_leaf(value) and not is_tensor:
        return value
    if id(value) not in copies:
        if is_tensor:
            new = replace(value)
        else:
            container = _input_container(value, place)
            new = container.make(
                [_copy_input(child, place.child(step), replace, copies) for step, child in container.children]
            )
        copies[id(value)] = (value, new)
    return copies[id(value)][1]


@dataclasses.dataclass(frozen=True)
class _Place:
    """The place of a value in the inputs or in the outputs.

    Only this class writes the prefix of a reason (`UnsupportedData`) or of a difference (`compare_outputs()`).
    """

    side: str  # "input" or "output"
    name: str

    def child(self, step: str) -> "_Place":
        return _Place(self.side, self.name + step)

    def describe(self, problem: str) -> str:
        name = repr(self.name) if self.side == "output" else self.name
        return f"{self.side} {name}: {problem}"

    def rejection(self, problem: str) -> UnsupportedData:
        return UnsupportedData(self.describe(problem))


_Children = list[tuple[str, object]]
"""The children of a container in their order, each with its step: the part that it adds to the name, such as `[0]`."""


class _InputContainer(NamedTuple):
    children: _Children
    make: Callable[[list[Any]], Any]
    """Make a container of the same kind from new children, which have the order of `children`."""


def _walk(
    value: object,
    place: _Place,
    is_leaf: Callable[[object], bool],
    children_of: Callable[[object, _Place], _Children],
    enclosing: set[int],
) -> Iterator[tuple[_Place, object]]:
    """Yield the leaves in `value` with their places, depth first. `children_of` rejects a value that is no container.

    `enclosing` holds the `id()` of the containers around `value`. Only these count for a cycle, so a container that
    appears several times without a cycle is valid.
    """
    if is_leaf(value):
        yield place, value
        return
    if id(value) in enclosing:
        raise place.rejection("the container contains itself")
    enclosing.add(id(value))
    for step, child in children_of(value, place):
        yield from _walk(child, place.child(step), is_leaf, children_of, enclosing)
    enclosing.remove(id(value))


def _is_output_leaf(value: object) -> bool:
    # The exact type of an array: the conversion of a masked array would lose the mask without an error.
    return isinstance(value, _OUTPUT_LEAF_TYPES) or type(value) is numpy.ndarray


def _is_input_leaf(value: object) -> bool:
    return isinstance(value, _INPUT_LEAF_TYPES)


def _output_children(value: object, place: _Place) -> _Children:
    """Return the children of a container of the outputs (test_definition_5_2.md: 5.2.2.2-5.2.2.5)."""
    if isinstance(value, (tuple, list)):
        return _item_children(value)
    # Before the dataclasses: the output classes of diffusers are both, and TM40 names their items as mapping items.
    if isinstance(value, Mapping):
        return _mapping_children(value, place)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _attribute_children(_field_values(value, place))
    raise _unsupported_type(value, place)


def _input_children(value: object, place: _Place) -> _Children:
    return _input_container(value, place).children


def _input_container(value: Any, place: _Place) -> _InputContainer:
    """Return the children and the copy rule of a container of the inputs.

    files_new_3.md: 3.4 gives the permitted containers, and instance_a_5_3.md: 5.3.5.3 gives the copy rules. The
    built-in types must match exactly, because a copy of a subclass could lose its additional state.
    """
    kind = type(value)
    if kind in (tuple, list):
        return _InputContainer(_item_children(value), kind)
    if isinstance(value, tuple) and hasattr(kind, "_fields"):
        return _InputContainer(_item_children(value), lambda items: kind(*items))
    if kind in (dict, OrderedDict):
        return _InputContainer(_mapping_children(value, place), lambda items: kind(zip(value, items)))
    if kind is defaultdict:
        return _InputContainer(
            _mapping_children(value, place), lambda items: defaultdict(value.default_factory, zip(value, items))
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, (type, tuple, list, set, frozenset, Mapping)):
        # torch.save() also writes the attributes that are not fields, for example a cached property.
        attributes = _field_values(value, place) | getattr(value, "__dict__", {})

        def make(items: list[Any]) -> Any:
            # A call of the class would run __post_init__() again, fail for field(init=False) and lose the attributes
            # that are not fields. object.__setattr__() also works for a frozen dataclass.
            new = object.__new__(kind)
            for name, item in zip(attributes, items):
                object.__setattr__(new, name, item)
            return new

        return _InputContainer(_attribute_children(attributes), make)
    raise _unsupported_type(value, place)


def _item_children(value: tuple | list) -> _Children:
    return [(f"[{index}]", item) for index, item in enumerate(value)]


def _mapping_children(value: Mapping[Any, object], place: _Place) -> _Children:
    children = []
    for key, item in value.items():
        if not isinstance(key, str):
            raise place.rejection(f"the mapping has the key {key!r}, which is not a str")
        children.append((f"[{json.dumps(key)}]", item))
    return children


def _attribute_children(attributes: dict[str, object]) -> _Children:
    return [(f".{name}", item) for name, item in attributes.items()]


def _field_values(value: Any, place: _Place) -> dict[str, object]:
    values = {}
    for field in dataclasses.fields(value):
        try:
            values[field.name] = getattr(value, field.name)
        except AttributeError as e:
            raise place.child(f".{field.name}").rejection(f"the dataclass field cannot be read: {e}") from e
    return values


def _to_tensor(value: "numpy.ndarray | PIL.Image.Image", place: _Place) -> torch.Tensor:
    try:
        # The copy separates the tensor from the array, and torch accepts it for a read-only array and for negative
        # strides (_facts/component-argument-types.md: fact 10).
        return torch.from_numpy(numpy.array(value))
    except (TypeError, ValueError) as e:
        raise place.rejection(f"torch cannot represent the {_type_name(value)}: {e}") from e


def _unsupported_type(value: object, place: _Place) -> UnsupportedData:
    return place.rejection(f"the type {_type_name(value)} is not supported")


def _tensor_properties(t: torch.Tensor) -> str:
    """Return the properties that explain a rejection by `is_supported_tensor()`."""
    return f"type {_type_name(t)}, layout {t.layout}, nested {t.is_nested}, device {t.device}, dtype {t.dtype}"


def _type_name(value: object) -> str:
    kind = type(value)
    return kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
