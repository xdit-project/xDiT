"""Tests of the tensor filter, the walks and the rebuild of `data_files.py` (instance_a_2_3.md: 2.3)."""

from collections import OrderedDict, defaultdict, namedtuple
import dataclasses
import enum
import functools
import re
import types

from diffusers.utils import BaseOutput
import numpy
import PIL.Image
import pytest
import torch

from harness.data_files import UnsupportedData, flatten_outputs, input_tensors, is_supported_tensor, rebuild_inputs
from harness.testing.import_probe import probe_imports


pytestmark = [
    pytest.mark.filterwarnings("ignore:.*quantize.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*nested tensors.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*ComplexHalf.*:UserWarning"),
]

Pair = namedtuple("Pair", ["first", "second"])


@dataclasses.dataclass
class Plain:
    hidden: object
    scale: object = 1.0


@dataclasses.dataclass(frozen=True)
class Frozen:
    hidden: object
    scale: object = 1.0


@dataclasses.dataclass(slots=True)
class Slotted:
    hidden: object
    scale: object = 1.0


@dataclasses.dataclass
class LateField:
    hidden: object
    late: object = dataclasses.field(init=False)


@dataclasses.dataclass
class Cached:
    hidden: torch.Tensor

    @functools.cached_property
    def doubled(self):
        return self.hidden * 2


@dataclasses.dataclass
class CountsPostInit:
    hidden: object
    runs: int = 0

    def __post_init__(self):
        self.runs += 1


@dataclasses.dataclass
class DiffusersOutput(BaseOutput):
    sample: torch.Tensor | None = None


class DictSubclass(dict):
    pass


class PlainEnum(enum.Enum):
    ONE = 1


class IntegerEnum(enum.IntEnum):
    ONE = 1


class TensorSubclass(torch.Tensor):
    pass


class WrapperTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(cls, inner.shape, dtype=inner.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError(f"{func} is not supported")


def cyclic_list():
    value = []
    value.append(value)
    return value


def image(mode="RGB"):
    result = PIL.Image.new(mode, (3, 2))
    result.putpixel((1, 0), (10, 20, 30) if mode == "RGB" else 7)
    return result


def quantized(dtype):
    return torch.quantize_per_tensor(torch.ones(4), 0.1, 0, dtype)


UNSUPPORTED_TENSORS = {
    "sparse": lambda: torch.ones(2).to_sparse(),
    "nested": lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)]),
    "nested_strided": lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)], layout=torch.strided),
    "meta": lambda: torch.ones(2, device="meta"),
    "qint8": lambda: quantized(torch.qint8),
    "quint4x2": lambda: quantized(torch.quint4x2),
    "int1": lambda: torch.empty(2, dtype=torch.int1),
    "int4": lambda: torch.empty(2, dtype=torch.int4),
    "uint7": lambda: torch.empty(2, dtype=torch.uint7),
    "subclass": lambda: torch.ones(2).as_subclass(TensorSubclass),
    "wrapper_subclass": lambda: WrapperTensor(torch.ones(2)),
}


def rejects(prefix, detail=""):
    """Expect `UnsupportedData` with a reason that starts with `prefix` and contains `detail`."""
    return pytest.raises(UnsupportedData, match=f"^{re.escape(prefix)}.*{re.escape(detail)}")


# ---------------------------------------------------------------------------------------------------------------
# The module and the tensor filter


def test_import_loads_no_xfuser_pytest_or_rank_log():
    probe = probe_imports("harness.data_files")

    assert probe.loaded("xfuser", "pytest", "harness.rank_log") == []


@pytest.mark.parametrize("tensor", [torch.ones(2), torch.nn.Parameter(torch.ones(2))], ids=["tensor", "parameter"])
def test_supported_tensor(tensor):
    assert is_supported_tensor(tensor) is True


@pytest.mark.parametrize("make", UNSUPPORTED_TENSORS.values(), ids=UNSUPPORTED_TENSORS.keys())
def test_unsupported_tensor(make):
    assert is_supported_tensor(make()) is False


# ---------------------------------------------------------------------------------------------------------------
# flatten_outputs()


@pytest.mark.parametrize("leaf", [torch.ones(2), 1.5, 3, True, "text", None, numpy.float64(2.5)], ids=repr)
def test_output_that_is_a_leaf_has_the_empty_name(leaf):
    outputs = flatten_outputs(leaf)

    assert list(outputs) == [""]
    assert outputs[""] is leaf


def test_output_names_of_nested_containers_in_walk_order():
    leaves = [torch.full((1,), float(i)) for i in range(7)]
    result = (
        leaves[0],
        [leaves[1], {"b": leaves[2], "a": (leaves[3],)}],
        Pair(leaves[4], Plain(hidden=[leaves[5]], scale=leaves[6])),
    )

    outputs = flatten_outputs(result)

    assert list(outputs) == [
        "[0]",
        "[1][0]",
        '[1][1]["b"]',
        '[1][1]["a"][0]',
        "[2][0]",
        "[2][1].hidden[0]",
        "[2][1].scale",
    ]
    assert all(output is leaf for output, leaf in zip(outputs.values(), leaves, strict=True))


def test_output_dataclass_that_is_a_mapping_has_mapping_names():
    sample = torch.ones(2)

    outputs = flatten_outputs([DiffusersOutput(sample=sample)])

    assert list(outputs) == ['[0]["sample"]']
    assert outputs['[0]["sample"]'] is sample


def test_output_dataclass_has_names_for_its_fields_only():
    value = Plain(1, 2)
    value.extra = 3

    assert flatten_outputs(value) == {".hidden": 1, ".scale": 2}


def test_output_keys_are_written_as_json():
    assert flatten_outputs({'a"b': 1, "é": 2}) == {'["a\\"b"]': 1, '["\\u00e9"]': 2}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(types.MappingProxyType({"a": 1}), {'["a"]': 1}, id="mapping_that_is_no_dict"),
        pytest.param(torch.Size([4, 5]), {"[0]": 4, "[1]": 5}, id="tuple_subclass"),
    ],
)
def test_output_container_of_a_general_type(value, expected):
    assert flatten_outputs(value) == expected


def test_output_container_at_two_places_is_no_cycle():
    shared = [1]

    assert flatten_outputs((shared, shared)) == {"[0][0]": 1, "[1][0]": 1}


@pytest.mark.parametrize("make", UNSUPPORTED_TENSORS.values(), ids=UNSUPPORTED_TENSORS.keys())
def test_unsupported_output_tensor_is_a_leaf(make):
    tensor = make()

    outputs = flatten_outputs((tensor, 1))

    assert list(outputs) == ["[0]", "[1]"]
    assert outputs["[0]"] is tensor


@pytest.mark.parametrize(
    ("value", "prefix", "detail"),
    [
        pytest.param({"x": {1: 2}}, "output '[\"x\"]': ", "1", id="key"),
        pytest.param({1: 2}, "output '': ", "1", id="key_of_the_root"),
        pytest.param([cyclic_list()], "output '[0][0]': ", "", id="cycle"),
        pytest.param([LateField(1)], "output '[0].late': ", "", id="uninitialized_field"),
        pytest.param([1, {2}], "output '[1]': ", "set", id="set"),
        pytest.param([torch.Generator()], "output '[0]': ", "", id="generator"),
        pytest.param(Plain, "output '': ", "", id="dataclass_type"),
        pytest.param([numpy.array([object()])], "output '[0]': ", "", id="array_of_objects"),
        pytest.param(
            [numpy.array([1, 2], dtype=numpy.dtype("i4").newbyteorder())], "output '[0]': ", "", id="byte_order"
        ),
        pytest.param([image("I;16B")], "output '[0]': ", "", id="image_byte_order"),
        pytest.param([numpy.ma.array([1, 2], mask=[0, 1])], "output '[0]': ", "", id="masked_array"),
    ],
)
def test_rejected_output(value, prefix, detail):
    with rejects(prefix, detail):
        flatten_outputs(value)


def read_only_array():
    array = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
    array.flags.writeable = False
    return array


@pytest.mark.parametrize(
    "value",
    [
        numpy.arange(6, dtype=numpy.float32).reshape(2, 3),
        read_only_array(),
        numpy.arange(6)[::-1],
        image("RGB"),
        image("L"),
    ],
    ids=["array", "read_only", "negative_stride", "RGB", "L"],
)
def test_output_array_or_image_becomes_a_tensor_with_its_values(value):
    outputs = flatten_outputs({"bare": value, "list": [value]})

    expected = numpy.asarray(value)
    assert list(outputs) == ['["bare"]', '["list"][0]']
    for tensor in outputs.values():
        assert type(tensor) is torch.Tensor
        assert tensor.numpy().dtype == expected.dtype
        numpy.testing.assert_array_equal(tensor.numpy(), expected)


def test_converted_output_array_has_its_own_memory():
    array = numpy.zeros(3)

    flatten_outputs(array)[""].fill_(1)

    assert array.tolist() == [0, 0, 0]


# ---------------------------------------------------------------------------------------------------------------
# input_tensors()


@pytest.mark.parametrize(
    "dtype",
    [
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
    ],
    ids=str,
)
def test_permitted_input_dtype(dtype):
    tensor = torch.zeros(2, dtype=dtype)

    assert input_tensors((tensor,), {})["args[0]"] is tensor


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.complex32, torch.bits8], ids=str)
def test_rejected_input_dtype(dtype):
    with rejects('input kwargs["x"]: ', str(dtype)):
        input_tensors((), {"x": torch.empty(2, dtype=dtype)})


@pytest.mark.parametrize("make", UNSUPPORTED_TENSORS.values(), ids=UNSUPPORTED_TENSORS.keys())
def test_rejected_input_tensor(make):
    with rejects("input args[1]: "):
        input_tensors((1, make()), {})


@pytest.mark.parametrize(
    "value",
    [
        torch.nn.Linear(1, 1),
        {1},
        set(),
        frozenset(),
        DictSubclass(),
        torch.Size([1]),
        DiffusersOutput(sample=torch.ones(1)),
        PlainEnum.ONE,
        numpy.ones(1),
        torch.float32,
        Plain,
    ],
    ids=lambda value: type(value).__name__,
)
def test_rejected_input_type(value):
    with rejects('input kwargs["x"][0]: '):
        input_tensors((), {"x": [value]})


@pytest.mark.parametrize(
    ("value", "prefix", "detail"),
    [
        pytest.param(cyclic_list(), "input args[0][0]: ", "", id="cycle"),
        pytest.param(LateField(1), "input args[0].late: ", "", id="uninitialized_field"),
        pytest.param({1: 2}, "input args[0]: ", "1", id="key"),
    ],
)
def test_rejected_input_container(value, prefix, detail):
    with rejects(prefix, detail):
        input_tensors((value,), {})


@pytest.mark.parametrize(
    "leaf",
    [1.5, 3, True, "text", None, numpy.float64(2.5), IntegerEnum.ONE, torch.Generator(), image()],
    ids=lambda value: type(value).__name__,
)
def test_permitted_input_leaf_that_is_no_tensor(leaf):
    assert input_tensors((leaf,), {"x": [leaf]}) == {}


def test_input_names_in_walk_order():
    tensors = [torch.ones(1) for _ in range(8)]
    late = LateField(tensors[6])
    late.late = tensors[7]
    args = (tensors[0], [tensors[1]])
    kwargs = {
        "hidden_states": tensors[2],
        "x": (1, Plain(hidden=tensors[3])),
        "ordered": OrderedDict(a=tensors[4]),
        "default": defaultdict(list, a=Pair(None, tensors[5])),
        "late": late,
    }

    result = input_tensors(args, kwargs)

    assert list(result) == [
        "args[0]",
        "args[1][0]",
        'kwargs["hidden_states"]',
        'kwargs["x"][1].hidden',
        'kwargs["ordered"]["a"]',
        'kwargs["default"]["a"][1]',
        'kwargs["late"].hidden',
        'kwargs["late"].late',
    ]
    assert all(found is tensor for found, tensor in zip(result.values(), tensors, strict=True))


def test_input_tensor_at_two_places_has_the_name_of_the_first():
    tensor, view_base = torch.ones(2), torch.ones(4)

    result = input_tensors(([tensor], tensor, view_base[:2]), {"x": tensor, "y": view_base[:2]})

    # Two views of one storage are distinct tensor objects.
    assert list(result) == ["args[0][0]", "args[2]", 'kwargs["y"]']


def test_input_tensor_in_an_attribute_that_is_no_field():
    value = Cached(torch.ones(2))
    doubled = value.doubled

    result = input_tensors((value,), {})

    assert list(result) == ["args[0].hidden", "args[0].doubled"]
    assert result["args[0].doubled"] is doubled


# ---------------------------------------------------------------------------------------------------------------
# rebuild_inputs()


class Replace:
    """A `replace` function that gives a new tensor and records its arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, tensor):
        self.calls.append(tensor)
        return tensor + 1


def plain_with_extra(tensor):
    result = Plain(tensor, 5)
    result.extra = "x"
    return result


@pytest.mark.parametrize(
    ("make", "children"),
    [
        pytest.param(lambda t: (5, t, "x"), enumerate, id="tuple"),
        pytest.param(lambda t: [5, t, "x"], enumerate, id="list"),
        pytest.param(lambda t: {"b": t, "a": 5}, dict.items, id="dict"),
        pytest.param(lambda t: OrderedDict(b=t, a=5), dict.items, id="OrderedDict"),
        pytest.param(lambda t: defaultdict(list, b=t, a=5), dict.items, id="defaultdict"),
        pytest.param(lambda t: Pair(t, 5), lambda c: c._asdict().items(), id="named_tuple"),
        pytest.param(plain_with_extra, lambda c: vars(c).items(), id="dataclass"),
        pytest.param(lambda t: Frozen(t, 5), lambda c: vars(c).items(), id="frozen"),
        pytest.param(lambda t: Slotted(t, 5), lambda c: [("hidden", c.hidden), ("scale", c.scale)], id="slots"),
    ],
)
def test_rebuild_makes_a_container_of_the_same_type_and_content(make, children):
    tensor = torch.zeros(1)
    original = make(tensor)
    before = list(children(original))
    replace = Replace()

    (new,), kwargs = rebuild_inputs((original,), {}, replace)

    assert kwargs == {}
    assert type(new) is type(original)
    assert new is not original
    after = list(children(new))
    assert [name for name, _ in after] == [name for name, _ in before]
    for (_, new_child), (_, child) in zip(after, before, strict=True):
        if child is tensor:
            assert new_child is not tensor and new_child.item() == 1
        else:
            assert new_child is child
    assert all(now is child for (_, now), (_, child) in zip(children(original), before, strict=True))
    assert tensor.item() == 0
    assert len(replace.calls) == 1 and replace.calls[0] is tensor


def test_rebuild_keeps_the_default_factory():
    _, new = rebuild_inputs((), {"d": defaultdict(list, a=1)}, Replace())

    assert new["d"]["missing"] == []


def test_rebuild_of_a_field_without_init():
    original = LateField(1)
    original.late = torch.zeros(1)

    (new,), _ = rebuild_inputs((original,), {}, Replace())

    assert (new.hidden, new.late.item()) == (1, 1)
    assert original.late.item() == 0


def test_rebuild_replaces_an_attribute_that_is_no_field():
    original = Cached(torch.zeros(1))
    doubled = original.doubled

    (new,), _ = rebuild_inputs((original,), {}, Replace())

    # A new computation from the replaced `hidden` would give 2.
    assert vars(new)["doubled"].item() == 1
    assert original.doubled is doubled and doubled.item() == 0


def test_rebuild_does_not_run_post_init():
    original = CountsPostInit(torch.zeros(1))

    (new,), _ = rebuild_inputs((original,), {}, Replace())

    assert new.runs == original.runs == 1


def test_rebuild_keeps_the_identity_of_repeated_objects():
    tensor = torch.zeros(1)
    items, record = [tensor], Plain(tensor)
    replace = Replace()

    args, kwargs = rebuild_inputs((tensor, items, record), {"t": tensor, "items": items, "record": [record]}, replace)

    assert len(replace.calls) == 1
    assert args[0] is args[1][0] is args[2].hidden is kwargs["t"]
    assert args[1] is kwargs["items"]
    assert args[2] is kwargs["record"][0]


def test_rebuild_of_temporary_objects_does_not_mix_them():
    written = []

    class FreshList:
        """A field whose getter makes a new list for each read, so its `id()` can be used again after the read."""

        def __get__(self, instance, owner):
            if instance is None:
                raise AttributeError
            return [instance.number]

        def __set__(self, instance, value):
            written.append(value)

    @dataclasses.dataclass
    class WithGetter:
        number: int
        fresh: list = FreshList()

    args = tuple(WithGetter(number, []) for number in range(20))
    written.clear()

    rebuild_inputs(args, {}, Replace())

    assert written == [[number] for number in range(20)]


def test_rebuild_does_not_change_the_arguments():
    tensor = torch.zeros(1)
    items, mapping, record = [tensor, 1], {"a": tensor}, Plain(tensor, 2)
    args, kwargs = (items, record), {"m": mapping}

    new_args, new_kwargs = rebuild_inputs(args, kwargs, Replace())

    assert new_kwargs is not kwargs
    assert new_args[0] is not items and new_args[1] is not record and new_kwargs["m"] is not mapping
    assert args[0] is items and args[1] is record and list(kwargs) == ["m"] and kwargs["m"] is mapping
    assert len(items) == 2 and items[0] is tensor and items[1] == 1
    assert list(mapping) == ["a"] and mapping["a"] is tensor
    assert vars(record) == {"hidden": tensor, "scale": 2}
    assert tensor.item() == 0


def test_rebuild_keeps_leaves_and_tensors_that_replace_returns():
    leaves = [torch.zeros(1), torch.nn.Parameter(torch.zeros(1)), torch.Generator(), image(), numpy.float64(2.5), None]

    (new,), _ = rebuild_inputs((leaves,), {}, lambda tensor: tensor)

    assert new is not leaves
    assert all(new_leaf is leaf for new_leaf, leaf in zip(new, leaves, strict=True))
