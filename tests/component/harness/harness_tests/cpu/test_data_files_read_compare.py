"""Tests of the reads and of `compare_outputs()` of `data_files.py` (instance_a_7_4.md: 7.4, instance_a_7_7.md: 7.7)."""

import dataclasses
import pickle
import struct

import numpy
import PIL.Image
import pytest
import torch

from harness.data_files import (
    alignment_warnings,
    compare_outputs,
    read_inputs,
    read_outputs,
    save_inputs,
    save_outputs,
)
from harness.testing.unsupported_tensors import UNSUPPORTED_TENSORS


pytestmark = [
    pytest.mark.filterwarnings("ignore:.*quantize.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*nested tensors.*:UserWarning"),
]

RNG_STATES = (torch.get_rng_state(), None)

NAN_BYTES = "010000000000f87f"
OTHER_NAN_BYTES = "020000000000f87f"


@dataclasses.dataclass
class LateField:
    late: object = dataclasses.field(init=False)


def cyclic_list():
    value = []
    value.append(value)
    return value


def float_of(hex_bytes):
    return struct.unpack("<d", bytes.fromhex(hex_bytes))[0]


def float64_tensor(value):
    # From the bytes, so that no conversion can change the payload of a NaN.
    return torch.frombuffer(bytearray(struct.pack("<d", value)), dtype=torch.float64)


def storage_bytes(tensor):
    return bytes(tensor.untyped_storage())


def assert_same_tensor(new, old):
    """Check the properties that a read keeps for an input (requirements_FD.md: FD30.1)."""
    assert new is not old
    assert type(new) is type(old)
    assert new.dtype == old.dtype
    assert new.device == old.device
    assert new.shape == old.shape
    assert new.stride() == old.stride()
    assert new.storage_offset() == old.storage_offset()
    assert new.is_conj() == old.is_conj()
    assert storage_bytes(new) == storage_bytes(old)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data.pt"


@pytest.fixture(autouse=True)
def default_load_mode(monkeypatch):
    # Both: torch rejects each load if a test sets one of them and the caller of pytest set the other.
    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)


# ---------------------------------------------------------------------------------------------------------------
# Round trips


def test_inputs_keep_the_layout_and_the_shared_storage(path):
    base = torch.arange(24.0)
    views = [base, base[5:9], base.reshape(4, 6).t(), base[3:4].expand(5), base.reshape(4, 6).view(-1)]

    save_inputs(path, (views[0], views[1:3]), {"views": tuple(views[3:])}, RNG_STATES)
    read = read_inputs(path)

    assert type(read.args) is tuple and type(read.kwargs) is dict
    restored = [read.args[0], *read.args[1], *read.kwargs["views"]]
    for new, old in zip(restored, views, strict=True):
        assert_same_tensor(new, old)
    assert len({tensor.untyped_storage().data_ptr() for tensor in restored}) == 1
    assert restored[0].untyped_storage().data_ptr() != base.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.tensor([1 + 2j, 3 - 4j]).conj(),
        lambda: torch.nn.Parameter(torch.arange(3.0)),
        lambda: torch.nn.Parameter(torch.arange(3.0), requires_grad=False),
    ],
    ids=["conj", "parameter", "parameter_without_grad"],
)
def test_input_keeps_the_kind_of_the_tensor(path, make):
    tensor = make()

    save_inputs(path, (tensor,), {}, RNG_STATES)
    restored = read_inputs(path).args[0]

    assert_same_tensor(restored, tensor)
    assert restored.requires_grad == tensor.requires_grad
    assert restored.tolist() == tensor.tolist()


def test_input_object_at_two_places_is_one_object(path):
    generator = torch.Generator().manual_seed(7)
    torch.rand(3, generator=generator)
    image = PIL.Image.new("RGB", (3, 2), (10, 20, 30))
    image.putpixel((1, 0), (1, 2, 3))
    objects = {"tensor": torch.arange(3.0), "container": [1, 2], "generator": generator, "image": image}

    save_inputs(path, tuple(objects.values()), objects, RNG_STATES)
    read = read_inputs(path)
    next_numbers = torch.rand(4, generator=generator)

    for new, name in zip(read.args, objects, strict=True):
        assert new is read.kwargs[name]
        assert new is not objects[name]
    tensor, container, new_generator, new_image = read.args
    assert tensor.tolist() == [0, 1, 2]
    assert container == [1, 2]
    assert torch.equal(torch.rand(4, generator=new_generator), next_numbers)
    assert (new_image.mode, new_image.size, new_image.tobytes()) == (image.mode, image.size, image.tobytes())


def test_read_inputs_gives_the_rng_states_and_the_data_pointers_of_the_save(path):
    first, second = torch.ones(2), torch.ones(3)
    rng_states = (torch.arange(5, dtype=torch.uint8), torch.arange(3, dtype=torch.uint8))

    save_inputs(path, (first,), {"x": [second]}, rng_states)
    read = read_inputs(path)

    assert type(read.rng_states) is tuple
    assert [state.tolist() for state in read.rng_states] == [[0, 1, 2, 3, 4], [0, 1, 2]]
    assert read.data_ptrs == {"args[0]": first.data_ptr(), 'kwargs["x"][0]': second.data_ptr()}


def test_each_read_makes_new_objects(path):
    save_inputs(path, (torch.zeros(2),), {}, RNG_STATES)

    read_inputs(path).args[0].fill_(1)

    assert read_inputs(path).args[0].tolist() == [0, 0]


def test_outputs_keep_the_dtype_the_sizes_and_the_values(path):
    values = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    result = (values.t(), {"part": values[1:, ::2], "scale": numpy.float64(2.5)}, [None, "text", 3, True])

    save_outputs(path, result)
    outputs = read_outputs(path)

    assert type(outputs) is dict
    assert list(outputs) == ["[0]", '[1]["part"]', '[1]["scale"]', "[2][0]", "[2][1]", "[2][2]", "[2][3]"]
    for name, tensor in (("[0]", result[0]), ('[1]["part"]', result[1]["part"])):
        assert type(outputs[name]) is torch.Tensor
        assert outputs[name].dtype == tensor.dtype
        assert outputs[name].shape == tensor.shape
        assert outputs[name].tolist() == tensor.tolist()
    leaves = [outputs[name] for name in list(outputs)[2:]]
    assert leaves == [2.5, None, "text", 3, True]
    assert [type(leaf) for leaf in leaves] == [numpy.float64, type(None), str, int, bool]


# ---------------------------------------------------------------------------------------------------------------
# Failures of the reads

READS = pytest.mark.parametrize("read", [read_inputs, read_outputs])


@READS
def test_missing_file(path, read, monkeypatch):
    # Also with the variable: the error of open() does not come from torch.load().
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")

    with pytest.raises(FileNotFoundError):
        read(path)


@READS
def test_error_of_the_load_leaves_the_read_unchanged(path, read, monkeypatch):
    path.write_bytes(b"")
    errors = []
    load = torch.load

    def recording_load(*args, **kwargs):
        try:
            return load(*args, **kwargs)
        except Exception as e:
            errors.append(e)
            raise

    monkeypatch.setattr(torch, "load", recording_load)

    with pytest.raises(Exception) as caught:
        read(path)

    assert [caught.value] == errors
    assert caught.value.__cause__ is None


@pytest.mark.parametrize(
    ("save", "read"),
    [
        pytest.param(lambda path: save_inputs(path, (torch.Generator(),), {}, RNG_STATES), read_inputs, id="inputs"),
        pytest.param(lambda path: save_outputs(path, numpy.float64(2.5)), read_outputs, id="outputs"),
    ],
)
def test_error_of_the_load_names_the_variable_that_forces_weights_only(path, save, read, monkeypatch):
    # Each file is valid, but has a type that the weights-only unpickler rejects.
    save(path)
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "Yes")

    with pytest.raises(RuntimeError) as caught:
        read(path)

    cause = caught.value.__cause__
    assert isinstance(cause, pickle.UnpicklingError)
    assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD=Yes" in str(caught.value)
    assert str(caught.value).endswith(f"UnpicklingError: {cause}")


# ---------------------------------------------------------------------------------------------------------------
# compare_outputs(): equal outputs


@pytest.mark.parametrize("make", [float, numpy.float64, float64_tensor], ids=["float", "numpy", "tensor"])
@pytest.mark.parametrize("hex_bytes", [NAN_BYTES, OTHER_NAN_BYTES, "0000000000000080"], ids=["nan", "nan2", "-0.0"])
def test_same_float_bytes_are_equal(make, hex_bytes):
    expected, result = make(float_of(hex_bytes)), make(float_of(hex_bytes))

    assert compare_outputs({"": expected}, result) == []


@pytest.mark.parametrize(
    ("expected", "result"),
    [
        pytest.param(torch.arange(6.0).reshape(2, 3), torch.tensor([[0.0, 3], [1, 4], [2, 5]]).t(), id="strides"),
        pytest.param(torch.tensor([1 - 2j]), torch.tensor([1 + 2j]).conj(), id="conj"),
        # Stride 1, because the clone for another stride would also resolve the neg bit.
        pytest.param(torch.tensor([-2.0, -3.0]), torch._neg_view(torch.tensor([2.0, 3.0])), id="neg"),
        pytest.param(torch.ones(2), torch.nn.Parameter(torch.ones(2), requires_grad=False), id="parameter"),
        pytest.param(torch.ones(2), torch.ones(2, requires_grad=True), id="requires_grad"),
        pytest.param(torch.tensor(1.0), torch.tensor(1.0), id="scalar_tensor"),
        pytest.param(torch.empty(0, 3), torch.empty(0, 3), id="empty_tensor"),
        pytest.param(torch.tensor([1.0]), torch.tensor(1.0).expand(1), id="one_element_stride_0"),
        pytest.param(torch.tensor([2.0]), torch.arange(10.0).reshape(2, 5)[:1, 2], id="one_element"),
        pytest.param(torch.tensor(1.0).expand(1), torch.tensor([1.0]), id="one_element_stride_0_in_the_run"),
        pytest.param(torch.ones(2, dtype=torch.float8_e4m3fn), torch.ones(2, dtype=torch.float8_e4m3fn), id="float8"),
        *(pytest.param(value, value, id=repr(value)) for value in (3, True, "text", None)),
    ],
)
def test_equal_leaves(expected, result):
    assert compare_outputs({"": expected}, result) == []


@pytest.mark.parametrize(
    "result",
    [[torch.ones(2), {"a": 1}], (torch.ones(2), {"a": 1}, []), (torch.ones(2), {"a": 1, "b": {}})],
    ids=["list_for_tuple", "extra_empty_list", "extra_empty_mapping"],
)
def test_containers_that_change_no_name_are_equal(path, result):
    save_outputs(path, (torch.ones(2), {"a": 1}))

    assert compare_outputs(read_outputs(path), result) == []


def test_array_and_image_are_equal_to_their_saved_tensors(path):
    def make():
        return {"array": numpy.arange(6.0).reshape(2, 3), "image": PIL.Image.new("RGB", (3, 2), (10, 20, 30))}

    save_outputs(path, make())

    assert compare_outputs(read_outputs(path), make()) == []


# ---------------------------------------------------------------------------------------------------------------
# compare_outputs(): differences


def only_difference(expected, result):
    """Return the text after the prefix of the one difference between two outputs that are leaves."""
    differences = compare_outputs({"": expected}, result)
    assert len(differences) == 1
    prefix = "output '': "
    assert differences[0].startswith(prefix)
    return differences[0].removeprefix(prefix)


@pytest.mark.parametrize("make", [float, numpy.float64], ids=["float", "numpy"])
def test_distinct_nan_payloads_differ_with_their_bytes(make):
    text = only_difference(make(float_of(NAN_BYTES)), make(float_of(OTHER_NAN_BYTES)))

    assert NAN_BYTES in text and OTHER_NAN_BYTES in text


@pytest.mark.parametrize("make", [float, numpy.float64], ids=["float", "numpy"])
def test_zeros_with_different_signs_differ(make):
    text = only_difference(make(0.0), make(-0.0))

    assert repr(make(0.0)) in text and repr(make(-0.0)) in text


@pytest.mark.parametrize(
    ("run", "replay"),
    [(float_of(NAN_BYTES), float_of(OTHER_NAN_BYTES)), (0.0, -0.0), (1.0, 2.0)],
    ids=["nan", "zero", "value"],
)
def test_tensors_with_different_bytes_differ(run, replay):
    assert "bytes" in only_difference(float64_tensor(run), float64_tensor(replay))


@pytest.mark.parametrize(
    ("expected", "result", "parts"),
    [
        pytest.param(torch.zeros(2), torch.zeros(2).bfloat16(), ("torch.float32", "torch.bfloat16"), id="dtype"),
        # The dtype comes before the sizes, so only the dtypes are in the text.
        pytest.param(torch.zeros(2), torch.zeros(3).int(), ("torch.float32", "torch.int32"), id="dtype_and_sizes"),
        pytest.param(torch.zeros(1, 16), torch.zeros(1, 8), ("(1, 16)", "(1, 8)"), id="sizes"),
        pytest.param(torch.zeros(2, 3), torch.zeros(3, 2), ("(2, 3)", "(3, 2)"), id="sizes_with_equal_bytes"),
        pytest.param(1, "1", ("int", "str"), id="type"),
        pytest.param(1, True, ("int", "bool"), id="type_of_equal_values"),
        pytest.param(1.0, numpy.float64(1.0), ("float", "numpy.float64"), id="float_type"),
        pytest.param(torch.ones(1), 1.0, ("torch.Tensor", "float"), id="tensor_and_float"),
        pytest.param(None, torch.ones(1), ("NoneType", "torch.Tensor"), id="none_and_tensor"),
        pytest.param(1, 2, ("1", "2"), id="int"),
        pytest.param("a", "b", ("'a'", "'b'"), id="str"),
        pytest.param(1.5, 2.5, ("1.5", "2.5"), id="float"),
    ],
)
def test_difference_names_the_property_of_both_sides(expected, result, parts):
    text = only_difference(expected, result)

    run_part, replay_part = parts
    assert f"{run_part} in the run, {replay_part} in the replay" in text


def test_differences_have_the_order_of_the_run_and_then_of_the_replay():
    expected = {'["b"]': 1, '["a"]': 2, '["same"]': 3, '["c"]': 4}

    differences = compare_outputs(expected, {"y": 0, "c": 5, "same": 3, "x": 0, "b": 6})

    prefixes = [text.split(": ")[0] for text in differences]
    assert prefixes == [f"output '[\"{key}\"]'" for key in ("b", "a", "c", "y", "x")]
    assert "missing in the replay" in differences[1]
    assert all("missing in the run" in text for text in differences[3:])


@pytest.mark.parametrize(
    ("make", "prefix"),
    [
        pytest.param(lambda: {1}, "output '[1]': ", id="type"),
        pytest.param(lambda: {1: 2}, "output '[1]': ", id="key"),
        pytest.param(cyclic_list, "output '[1][0]': ", id="cycle"),
        pytest.param(LateField, "output '[1].late': ", id="uninitialized_field"),
        pytest.param(lambda: numpy.array([object()]), "output '[1]': ", id="array_of_objects"),
    ],
)
def test_result_that_the_walk_rejects_is_one_difference(make, prefix):
    # The first output also differs, but the walk gives no names to compare.
    differences = compare_outputs({"[0]": 1, "[1]": 1}, (2, make()))

    assert len(differences) == 1
    assert differences[0].startswith(prefix)


@pytest.mark.parametrize("make", UNSUPPORTED_TENSORS.values(), ids=UNSUPPORTED_TENSORS.keys())
def test_unsupported_tensor_is_a_difference_of_its_own_name(make):
    tensor = make()
    # The dtype of the tensor, so that only the check of the tensor can find the difference before the byte view. A
    # quantized tensor gets another dtype, so that a missing check fails the test and does not end the process.
    dtype = torch.float32 if tensor.is_quantized else tensor.dtype
    expected = {"[0]": torch.empty(2, dtype=dtype), "[1]": 1, "[2]": 3}

    differences = compare_outputs(expected, (tensor, 2, 3))

    assert [text.split(": ")[0] for text in differences] == ["output '[0]'", "output '[1]'"]
    assert "not supported" in differences[0]


# ---------------------------------------------------------------------------------------------------------------
# alignment_warnings()


def test_read_without_a_change_has_no_alignment_warnings(path):
    save_inputs(path, (torch.ones(2),), {"x": torch.ones(3)}, RNG_STATES)
    read = read_inputs(path)

    assert alignment_warnings(read, read.args, read.kwargs) == []
