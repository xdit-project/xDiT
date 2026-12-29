"""Tests of `save_inputs()` and `save_outputs()` of `data_files.py` (instance_a_5_3.md: 5.3, instance_a_5_4.md: 5.4)."""

import dataclasses
import os
import re

import numpy
import PIL.Image
import pytest
import torch

from harness.data_files import UnsupportedData, save_inputs, save_outputs
from harness.testing.unsupported_tensors import UNSUPPORTED_TENSORS


pytestmark = [
    pytest.mark.filterwarnings("ignore:.*quantize.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*nested tensors.*:UserWarning"),
]

RNG_STATES = (torch.get_rng_state(), None)


@dataclasses.dataclass
class LateField:
    late: object = dataclasses.field(init=False)


def cyclic_list():
    value = []
    value.append(value)
    return value


def view(storage, dtype, offset, size, stride):
    return torch.empty(0, dtype=dtype).set_(storage, offset, size, stride)


def two_elements_on_an_odd_storage(dtype):
    """Return a tensor whose storage has one byte more than its two elements."""
    size = 2 * torch.empty(0, dtype=dtype).element_size() + 1
    return view(torch.zeros(size, dtype=torch.uint8).untyped_storage(), dtype, 0, (2,), (1,))


def load(path):
    return torch.load(path, weights_only=False)


def rejects(prefix):
    return pytest.raises(UnsupportedData, match=f"^{re.escape(prefix)}")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data.pt"


@pytest.fixture(autouse=True)
def default_load_mode(monkeypatch):
    # Both: torch rejects each load if a test sets one of them and the caller of pytest set the other.
    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)


@pytest.fixture
def save_calls(monkeypatch):
    """The payloads of the `torch.save()` calls, which still write their files."""
    calls = []
    save = torch.save

    def recording_save(payload, file):
        calls.append(payload)
        save(payload, file)

    monkeypatch.setattr(torch, "save", recording_save)
    return calls


# ---------------------------------------------------------------------------------------------------------------
# save_inputs()


def test_inputs_file_has_the_inputs_the_rng_states_and_the_data_pointers(path, save_calls):
    base = torch.arange(6.0)
    part = base[2:4]
    args, kwargs = (base, [part, base]), {"scale": 1.5, "x": {"part": part}}

    assert save_inputs(path, args, kwargs, RNG_STATES) == []

    assert len(save_calls) == 1
    data = load(path)
    assert set(data) == {"args", "kwargs", "rng_states", "data_ptrs"}
    assert data["data_ptrs"] == {"args[0]": base.data_ptr(), "args[1][0]": part.data_ptr()}
    assert torch.equal(data["rng_states"][0], RNG_STATES[0]) and data["rng_states"][1] is None
    assert type(data["args"]) is tuple and torch.equal(data["args"][0], base)
    assert data["kwargs"]["scale"] == 1.5 and torch.equal(data["kwargs"]["x"]["part"], part)


def test_save_inputs_does_not_change_the_inputs(path):
    base = torch.arange(6.0)
    part = base[2:4]
    items = [part]
    kwargs = {"items": items}
    pointers = (base.data_ptr(), part.data_ptr())

    save_inputs(path, (base,), kwargs, RNG_STATES)

    assert list(kwargs) == ["items"] and kwargs["items"] is items
    assert len(items) == 1 and items[0] is part
    assert (base.data_ptr(), part.data_ptr()) == pointers
    assert base.tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("make", "prefix"),
    [
        pytest.param(lambda: torch.ones(2, dtype=torch.complex64).conj().imag, 'input kwargs["x"][0]: ', id="neg_bit"),
        pytest.param(UNSUPPORTED_TENSORS["sparse"], 'input kwargs["x"][0]: ', id="unsupported_tensor"),
        pytest.param(lambda: torch.ones(2, dtype=torch.float8_e4m3fn), 'input kwargs["x"][0]: ', id="dtype"),
        pytest.param(lambda: {1}, 'input kwargs["x"][0]: ', id="type"),
        pytest.param(lambda: {1: 2}, 'input kwargs["x"][0]: ', id="key"),
        pytest.param(cyclic_list, 'input kwargs["x"][0][0]: ', id="cycle"),
        pytest.param(LateField, 'input kwargs["x"][0].late: ', id="uninitialized_field"),
    ],
)
def test_rejected_input_leaves_no_file(path, make, prefix):
    with rejects(prefix):
        save_inputs(path, (torch.ones(1),), {"x": [make()]}, RNG_STATES)

    assert not path.exists()


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.complex64,
        torch.complex128,
    ],
    ids=str,
)
def test_input_with_an_indivisible_storage_size_is_rejected(path, dtype):
    with rejects("input args[0]: "):
        save_inputs(path, (two_elements_on_an_odd_storage(dtype),), {}, RNG_STATES)

    assert not path.exists()


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64], ids=str)
def test_input_that_loads_with_an_indivisible_storage_size_is_saved(path, dtype):
    tensor = two_elements_on_an_odd_storage(dtype)

    save_inputs(path, (tensor,), {}, RNG_STATES)

    assert torch.equal(load(path)["args"][0], tensor)


# ---------------------------------------------------------------------------------------------------------------
# save_outputs()


def test_outputs_file_maps_the_output_names_to_the_leaves(path, save_calls):
    tensor = torch.arange(3.0)
    scalar = numpy.float64(2.5)

    save_outputs(path, (scalar, {"b": tensor, "a": [None, "text"]}))

    assert len(save_calls) == 1
    data = load(path)
    assert type(data) is dict
    assert list(data) == ["[0]", '[1]["b"]', '[1]["a"][0]', '[1]["a"][1]']
    assert type(data["[0]"]) is numpy.float64 and data["[0]"] == scalar
    assert torch.equal(data['[1]["b"]'], tensor)
    assert data['[1]["a"][0]'] is None and data['[1]["a"][1]'] == "text"


@pytest.mark.parametrize(
    ("make", "prefix"),
    [
        pytest.param(lambda: {1}, "output '[1]': ", id="type"),
        pytest.param(lambda: {1: 2}, "output '[1]': ", id="key"),
        pytest.param(cyclic_list, "output '[1][0]': ", id="cycle"),
        pytest.param(LateField, "output '[1].late': ", id="uninitialized_field"),
        pytest.param(lambda: numpy.array([object()]), "output '[1]': ", id="array_of_objects"),
        *(pytest.param(make, "output '[1]': ", id=name) for name, make in UNSUPPORTED_TENSORS.items()),
        *(
            pytest.param(lambda dtype=dtype: torch.empty(2, dtype=dtype), "output '[1]': ", id=str(dtype))
            for dtype in (
                torch.float4_e2m1fn_x2,
                torch.bits8,
                torch.bits16,
                torch.bits1x8,
                torch.bits2x4,
                torch.bits4x2,
            )
        ),
    ],
)
def test_rejected_output_leaves_no_file(path, make, prefix):
    with rejects(prefix):
        save_outputs(path, (torch.ones(1), make()))

    assert not path.exists()


def eight_bytes():
    return torch.arange(1, 9, dtype=torch.uint8).untyped_storage()


def two_dtypes_with_equal_offsets():
    storage = eight_bytes()
    return view(storage, torch.float32, 0, (2,), (1,)), view(storage, torch.int32, 0, (2,), (1,))


def two_dtypes_with_different_offsets():
    # Neither storage is oversized, and the data pointers of the tensors differ.
    storage = eight_bytes()
    return view(storage, torch.float32, 0, (2,), (1,)), view(storage, torch.int16, 1, (4,), (0,))


def two_dtypes_without_a_tensor_at_the_start():
    storage = eight_bytes()
    return view(storage, torch.float32, 1, (2,), (0,)), view(storage, torch.int16, 1, (4,), (0,))


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: (torch.arange(100.0)[10:20],), id="slice"),
        pytest.param(lambda: (torch.arange(12.0).reshape(3, 4)[:, ::2],), id="strided_slice"),
        pytest.param(lambda: (two_elements_on_an_odd_storage(torch.float32),), id="indivisible_storage_size"),
        pytest.param(two_dtypes_with_equal_offsets, id="two_dtypes_with_equal_offsets"),
        pytest.param(two_dtypes_with_different_offsets, id="two_dtypes_with_different_offsets"),
        pytest.param(two_dtypes_without_a_tensor_at_the_start, id="two_dtypes_without_a_tensor_at_the_start"),
    ],
)
def test_output_storage_is_compacted(path, make):
    tensors = make()

    save_outputs(path, tensors)

    saved = list(load(path).values())
    assert len(saved) == len(tensors)
    for new, tensor in zip(saved, tensors):
        assert new.dtype == tensor.dtype
        assert new.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        assert new.tolist() == tensor.tolist()


def test_output_with_an_indivisible_storage_that_is_not_oversized_can_be_loaded(path):
    # Four elements need 16 bytes, but the expanded tensor has a storage of 5 bytes.
    storage = torch.zeros(5, dtype=torch.uint8).untyped_storage()
    tensor = view(storage, torch.float32, 0, (4,), (0,))

    save_outputs(path, tensor)

    assert load(path)[""].tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize(
    "make",
    [lambda: torch.nn.Parameter(torch.ones(3)), lambda: torch.ones(3, requires_grad=True) * 2],
    ids=["parameter", "requires_grad"],
)
def test_output_is_a_plain_tensor_in_the_file(path, make):
    tensor = make()
    tensor.note = "an attribute of the tensor"

    save_outputs(path, tensor)

    saved = load(path)[""]
    assert type(saved) is torch.Tensor
    assert not saved.requires_grad
    assert vars(saved) == {}
    assert saved.tolist() == tensor.tolist()
    assert tensor.requires_grad


def test_output_array_and_image_are_tensors_in_the_file(path):
    array = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
    image = PIL.Image.new("RGB", (3, 2), (10, 20, 30))

    save_outputs(path, {"array": array, "image": image})

    for name, value in (('["array"]', array), ('["image"]', numpy.asarray(image))):
        saved = load(path)[name]
        assert type(saved) is torch.Tensor
        assert saved.numpy().dtype == value.dtype
        numpy.testing.assert_array_equal(saved.numpy(), value)


# ---------------------------------------------------------------------------------------------------------------
# The write rule of both functions


SAVES = pytest.mark.parametrize(
    "save",
    [lambda path: save_inputs(path, (torch.ones(2),), {}, RNG_STATES), lambda path: save_outputs(path, torch.ones(2))],
    ids=["inputs", "outputs"],
)


@SAVES
def test_existing_file_stays(path, save):
    path.write_bytes(b"content")

    with pytest.raises(FileExistsError):
        save(path)

    assert path.read_bytes() == b"content"


@pytest.mark.parametrize(
    "save",
    [
        lambda path: save_inputs(path, ({1},), {}, RNG_STATES),
        lambda path: save_inputs(path, (two_elements_on_an_odd_storage(torch.float32),), {}, RNG_STATES),
        lambda path: save_outputs(path, {1}),
        lambda path: save_outputs(path, torch.empty(2, dtype=torch.bits8)),
    ],
    ids=["input_walk", "input_storage", "output_walk", "output_dtype"],
)
def test_data_is_checked_before_the_open(path, save):
    path.write_bytes(b"content")

    # An open before the check would raise FileExistsError.
    with pytest.raises(UnsupportedData):
        save(path)

    assert path.read_bytes() == b"content"


@SAVES
@pytest.mark.parametrize("error", [RuntimeError("no space"), KeyboardInterrupt()], ids=lambda e: type(e).__name__)
def test_failed_write_leaves_no_file(path, save, error, monkeypatch):
    def failing_save(payload, file):
        file.write(b"partial")
        file.flush()
        assert path.exists()
        raise error

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(type(error)) as caught:
        save(path)

    assert caught.value is error
    assert not path.exists()


@SAVES
def test_failed_close_leaves_no_file(path, save, monkeypatch):
    def save_that_breaks_the_close(payload, file):
        file.write(b"partial")
        os.close(file.fileno())  # So the close of the file object cannot write its buffer.

    monkeypatch.setattr(torch, "save", save_that_breaks_the_close)

    with pytest.raises(OSError):
        save(path)

    assert not path.exists()


@SAVES
def test_error_of_the_unlink_does_not_replace_the_error_of_the_write(path, save, monkeypatch):
    error = RuntimeError("no space")

    def failing_save(payload, file):
        path.unlink()  # So the unlink of the function raises FileNotFoundError.
        raise error

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(RuntimeError) as caught:
        save(path)

    assert caught.value is error
