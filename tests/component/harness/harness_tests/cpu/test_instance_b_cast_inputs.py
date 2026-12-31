"""Tests of the cast of the inputs of A (instance_b_new.md: 7)."""

from collections import OrderedDict, defaultdict, namedtuple
import dataclasses

import pytest
import torch

from harness.instance_b import InstanceB
from harness.rank_input import RankInput


BF16, FP16, FP32, FP64 = torch.bfloat16, torch.float16, torch.float32, torch.float64


@pytest.fixture(autouse=True)
def inference_mode():
    """The mode of the rank program (instance_a_2_6.md: 2.6.1.4)."""
    with torch.inference_mode():
        yield


def make_b(reference):
    rank_input = RankInput(
        instance="B",
        config_dir="/config",
        flags=[],
        expected_flags=[],
        expected_fields=[],
        cases=["pipe"],
        reference={"dtype": reference},
    )
    return InstanceB(rank_input)


def cast(*args, reference="float32", **kwargs):
    """Call `cast_inputs_of_a()` of a B with the reference dtype `reference`."""
    return make_b(reference).cast_inputs_of_a(args, kwargs)


def make_base(dtype=BF16):
    """A tensor of 48 different values. Most of them are not exact in bf16 and fp16."""
    return (torch.arange(48, dtype=FP64) / 7 - 3).to(dtype)


def storage_id(tensor):
    return tensor.untyped_storage()._cdata


def storage_elements(tensor):
    return tensor.untyped_storage().nbytes() // tensor.element_size()


def assert_is_cast(new, old, dtype=FP32):
    """Check that `new` is the cast of `old`, with the same layout in elements."""
    assert new is not old
    assert new.dtype == dtype
    assert new.device == old.device
    assert new.size() == old.size()
    assert new.stride() == old.stride()
    assert new.storage_offset() == old.storage_offset()
    assert storage_elements(new) == storage_elements(old)
    assert torch.equal(new, old.to(dtype))


# ---------------------------------------------------------------------------------------------------------------
# The layout

VIEWS = {
    "whole": lambda base: base,
    "slice": lambda base: base.view(6, 8)[1:4, 2:6],
    "transpose": lambda base: base.view(6, 8).t(),
    "expanded": lambda base: base[5:6].expand(4),
    "flat": lambda base: base.view(-1),
    "scalar": lambda base: base[7],
    "empty": lambda base: base[3:3],
}


@pytest.mark.parametrize("view", VIEWS.values(), ids=VIEWS.keys())
def test_cast_keeps_the_layout_of_one_view(view):
    tensor = view(make_base())

    (new,), _ = cast(tensor)

    assert_is_cast(new, tensor)


@pytest.mark.parametrize(
    ("dtype", "reference", "target"), [(BF16, "float32", FP32), (FP16, "float32", FP32), (BF16, "float16", FP16)]
)
def test_views_of_one_storage_share_one_storage_after_the_cast(dtype, reference, target):
    base = make_base(dtype)
    tensors = [view(base) for view in VIEWS.values()]

    args, kwargs = cast(*tensors[:3], reference=reference, x=tensors[3:])

    results = [*args, *kwargs["x"]]
    for new, old in zip(results, tensors, strict=True):
        assert_is_cast(new, old, target)
    assert len({storage_id(new) for new in results}) == 1


def test_different_storages_stay_different():
    tensors = [make_base(), make_base() + 1, torch.empty(0, dtype=BF16), torch.empty(0, dtype=BF16)]

    results, _ = cast(*tensors)

    for new, old in zip(results, tensors, strict=True):
        assert_is_cast(new, old)
    assert len({storage_id(new) for new in results}) == len(tensors)


# ---------------------------------------------------------------------------------------------------------------
# Objects


def test_object_at_several_places_is_one_object():
    tensor = make_base()
    items = [tensor]

    args, kwargs = cast(tensor, items, t=tensor, items=items)

    assert_is_cast(args[0], tensor)
    assert args[0] is args[1][0] is kwargs["t"]
    assert args[1] is kwargs["items"]


@pytest.mark.parametrize("requires_grad", [True, False])
def test_parameter_stays_a_parameter(requires_grad):
    base = make_base()
    parameter = torch.nn.Parameter(base[4:9], requires_grad=requires_grad)

    (new, new_base), _ = cast(parameter, base)

    assert_is_cast(new, parameter)
    assert type(new) is torch.nn.Parameter
    assert new.requires_grad == requires_grad
    assert type(new_base) is torch.Tensor
    assert storage_id(new) == storage_id(new_base)


@pytest.mark.parametrize(
    ("reference", "tensor"),
    [
        *[("float32", torch.ones(3, dtype=dtype)) for dtype in (FP32, FP64, torch.int64, torch.uint8, torch.bool)],
        ("bfloat16", torch.ones(3, dtype=FP32)),
        ("bfloat16", torch.ones(3, dtype=BF16)),
        ("float32", torch.ones(3, dtype=torch.complex64)),
        ("float32", torch.ones(3, dtype=torch.complex128)),
        ("float32", torch.tensor([1 + 2j]).conj()),
        ("float32", torch.nn.Parameter(torch.ones(3))),
    ],
    ids=lambda value: value if isinstance(value, str) else f"{type(value).__name__}-{value.dtype}-{value.is_conj()}",
)
def test_tensor_that_the_rule_does_not_select_stays_the_same_object(reference, tensor):
    args, kwargs = cast(tensor, reference=reference, x=[tensor])

    assert args[0] is kwargs["x"][0] is tensor


# ---------------------------------------------------------------------------------------------------------------
# Containers and the arguments

Pair = namedtuple("Pair", ["first", "second"])


@dataclasses.dataclass
class Plain:
    hidden: object
    scale: object


@dataclasses.dataclass(frozen=True)
class Frozen:
    hidden: object
    scale: object


def plain_with_extra(*items):
    result = Plain(*items[:2])
    result.extra = items[2]
    return result


# For each container of files_new_3.md: 3.4: a function that makes it from three items, and one that gives its items.
CONTAINERS = {
    "tuple": (lambda *items: items, list),
    "list": (lambda *items: list(items), list),
    "dict": (lambda *items: dict(zip("bac", items)), lambda c: list(c.values())),
    "OrderedDict": (lambda *items: OrderedDict(zip("bac", items)), lambda c: list(c.values())),
    "defaultdict": (lambda *items: defaultdict(list, zip("bac", items)), lambda c: list(c.values())),
    "named_tuple": (lambda a, b, c: Pair(a, (b, c)), lambda p: [p.first, *p.second]),
    "dataclass": (plain_with_extra, lambda c: list(vars(c).values())),
    "frozen_dataclass": (lambda a, b, c: Frozen(a, [b, c]), lambda c: [c.hidden, *c.scale]),
}


@pytest.mark.parametrize(("make", "items_of"), CONTAINERS.values(), ids=CONTAINERS.keys())
def test_container_is_copied_and_the_arguments_do_not_change(make, items_of):
    to_cast, kept, leaf = make_base(), torch.ones(2), torch.Generator()
    before = to_cast.clone()
    container = make(to_cast, kept, leaf)
    places = [container]
    args, kwargs = (container,), {"x": places}

    # Not with cast(), which would give the method a copy of `kwargs`.
    new_args, new_kwargs = make_b("float32").cast_inputs_of_a(args, kwargs)

    new = new_args[0]
    assert new is new_kwargs["x"][0]
    assert new is not container
    assert type(new) is type(container)
    new_tensor, new_kept, new_leaf = items_of(new)
    assert_is_cast(new_tensor, to_cast)
    assert new_kept is kept
    assert new_leaf is leaf

    assert args[0] is container
    assert list(kwargs) == ["x"] and kwargs["x"] is places
    assert len(places) == 1 and places[0] is container
    assert all(now is item for now, item in zip(items_of(container), (to_cast, kept, leaf), strict=True))
    assert to_cast.dtype == BF16
    assert torch.equal(to_cast, before)
    assert torch.equal(kept, torch.ones(2))


def test_container_without_a_tensor_of_the_cast_is_a_copy():
    kept = torch.ones(2)
    items = [kept, 5]

    (new, empty), kwargs = cast(items, ())

    assert new is not items
    assert new[0] is kept and new[1] == 5
    assert (empty, kwargs) == ((), {})


# ---------------------------------------------------------------------------------------------------------------
# Errors


def test_exception_of_the_cast_leaves_the_method(monkeypatch):
    error = torch.OutOfMemoryError("no memory for the cast")

    def failing_to(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(torch.Tensor, "to", failing_to)

    with pytest.raises(torch.OutOfMemoryError) as caught:
        cast(torch.ones(2, dtype=BF16))

    assert caught.value is error
