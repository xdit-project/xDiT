"""Tests of the mantissa rule and of the weight cast of B (instance_b_new.md: 4-5)."""

import types

import pytest
import torch
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

from harness.instance_b import InstanceB
from harness.rank_input import RankInput
from harness.reference_dtype import cast_target


BF16, FP16, FP32, FP64 = torch.bfloat16, torch.float16, torch.float32, torch.float64


def cast_model(model, reference="float32"):
    """Call `after_load()` of a B with the reference dtype `reference`, in the mode of the rank program."""
    rank_input = RankInput(
        instance="B",
        config_dir="/config",
        flags=[],
        expected_flags=[],
        expected_fields=[],
        cases=["pipe"],
        reference={"dtype": reference},
    )
    with torch.inference_mode():
        InstanceB(rank_input).after_load(types.SimpleNamespace(model=model))


def make_model(**attributes):
    return types.SimpleNamespace(**attributes)


def make_tensor(dtype):
    """A tensor with the values 1 and 3, which are exact in each dtype of these tests."""
    return torch.tensor([1, 3]).to(dtype)


# ---------------------------------------------------------------------------------------------------------------
# The mantissa rule

FLOAT8_DTYPES = [
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2,
    torch.float8_e5m2fnuz,
    torch.float8_e8m0fnu,
]
NEVER_CAST = [torch.complex128, torch.complex64, torch.complex32, torch.int64, torch.uint8, torch.bool, torch.qint8]

# The table of instance_b_new.md: 4.2.2: the data dtype, and the results for the references fp32, bf16 and fp16.
CAST_TARGETS = [
    (FP64, None, None, None),
    (FP32, None, None, None),
    (FP16, FP32, None, None),
    (BF16, FP32, None, FP16),
    *[(dtype, FP32, BF16, FP16) for dtype in FLOAT8_DTYPES],
    *[(dtype, None, None, None) for dtype in NEVER_CAST],
]


@pytest.mark.parametrize(("dtype", "for_fp32", "for_bf16", "for_fp16"), CAST_TARGETS, ids=lambda value: str(value))
def test_cast_target(dtype, for_fp32, for_bf16, for_fp16):
    results = [cast_target(dtype, reference) for reference in (FP32, BF16, FP16)]

    assert results == [for_fp32, for_bf16, for_fp16]


# ---------------------------------------------------------------------------------------------------------------
# Which tensors the call casts, and their values


class Weights(torch.nn.Module):
    """A module with a parameter and a buffer for each dtype. The values are not exact in bf16 and fp16."""

    def __init__(self, dtypes):
        super().__init__()
        for dtype in dtypes:
            name = str(dtype).removeprefix("torch.")
            values = torch.tensor([0.1, 1.7, -3.3], dtype=FP64)
            self.register_parameter(f"p_{name}", torch.nn.Parameter(values.to(dtype), requires_grad=False))
            self.register_buffer(f"b_{name}", (values + 1).to(dtype))


ALL_DTYPES = [BF16, FP16, FP32, FP64, torch.int64, torch.uint8, torch.bool, torch.complex64, torch.complex32]


@pytest.mark.parametrize(
    ("reference", "cast_dtypes"), [("float32", {BF16, FP16}), ("bfloat16", set()), ("float16", {BF16})]
)
def test_only_less_precise_tensors_are_cast_and_all_objects_stay(reference, cast_dtypes):
    module = Weights(ALL_DTYPES)
    tensors = module.state_dict(keep_vars=True)
    before = {name: tensor.detach().clone() for name, tensor in tensors.items()}

    cast_model(make_model(pipe=make_model(transformer=module)), reference)

    after = module.state_dict(keep_vars=True)
    assert list(after) == list(before)
    for name, tensor in after.items():
        assert tensor is tensors[name], name
        old = before[name]
        expected = old.to(getattr(torch, reference)) if old.dtype in cast_dtypes else old
        assert tensor.dtype == expected.dtype, name
        # Not torch.equal(), which does not support complex32.
        assert tensor.tolist() == expected.tolist(), name


def test_modules_stay_the_same_objects_and_parameters_stay_parameters():
    model = make_model(net=torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=BF16)))
    net, linear, weight = model.net, model.net[0], model.net[0].weight

    cast_model(model)

    assert model.net is net
    assert net[0] is linear
    assert linear.weight is weight
    assert isinstance(weight, torch.nn.Parameter)
    assert weight.requires_grad


def test_shared_modules_and_parameters_stay_shared_and_are_cast():
    shared = torch.nn.Linear(2, 2, bias=False, dtype=BF16)
    tied = torch.nn.Linear(2, 2, bias=False, dtype=BF16)
    tied.weight = shared.weight
    model = make_model(pipe=make_model(encoder=shared, decoder=tied), second_pipe=make_model(encoder=shared))
    expected = shared.weight.detach().to(FP32)

    cast_model(model)

    assert model.pipe.encoder is model.second_pipe.encoder is shared
    assert tied.weight is shared.weight
    assert shared.weight.dtype == FP32
    assert torch.equal(shared.weight, expected)


# ---------------------------------------------------------------------------------------------------------------
# The search


class AttributeDict(dict):
    pass


class Opaque:
    """An object that is not a module."""


def in_attribute(tensor):
    holder = Opaque()
    holder.table = tensor
    return holder


def in_module_attribute(tensor):
    module = torch.nn.Module()
    # Not a parameter or a buffer.
    module.table = tensor
    return module


def in_dict_subclass_attribute(tensor):
    holder = AttributeDict()
    holder.table = tensor
    return holder


def in_tensor_attribute(tensor):
    holder = torch.zeros(1, dtype=torch.int64)
    holder.table = tensor
    return holder


HOLDERS = {
    "attribute": in_attribute,
    "module attribute": in_module_attribute,
    "list": lambda tensor: [None, tensor],
    "tuple": lambda tensor: (None, tensor),
    "dict": lambda tensor: {"key": tensor},
    "dict with other keys": lambda tensor: {("a", 1): tensor},
    "dict subclass": lambda tensor: AttributeDict(key=tensor),
    "attribute of a dict subclass": in_dict_subclass_attribute,
    "attribute of a tensor": in_tensor_attribute,
    "several levels": lambda tensor: in_attribute([{"key": (in_module_attribute({"key": [tensor]}),)}]),
}


@pytest.mark.parametrize("holder", HOLDERS.values(), ids=HOLDERS.keys())
def test_tensor_is_found_in_each_place(holder):
    tensor = make_tensor(BF16)

    cast_model(make_model(pipe=holder(tensor)))

    assert tensor.dtype == FP32
    assert tensor.tolist() == [1, 3]


def test_each_component_is_cast_by_one_call():
    # The third component is three attribute levels deep, as in the legacy pipelines of xDiT.
    linears = [torch.nn.Linear(2, 2, dtype=BF16) for _ in range(3)]
    wrapper = make_model(module=make_model(transformer=linears[2]))
    model = make_model(pipe=make_model(transformer=linears[0], vae=linears[1]), second_pipe=wrapper)

    cast_model(model)

    assert [p.dtype for linear in linears for p in linear.parameters()] == [FP32] * 6


def test_reference_cycle_does_not_stop_the_search():
    model = make_model()
    model.itself = model
    model.items = [model]
    model.items.append(model.items)
    model.items.append(make_tensor(BF16))

    cast_model(model)

    assert model.items[-1].dtype == FP32


def test_depth_of_the_model_gives_no_recursion_error():
    tensor = make_tensor(BF16)
    nested = tensor
    for _ in range(20_000):
        nested = [nested]

    cast_model(make_model(nested=nested))

    assert tensor.dtype == FP32


def test_classes_functions_methods_and_python_modules_are_not_entered():
    outside = [make_tensor(BF16) for _ in range(4)]

    class Holder:
        table = outside[0]

        def method(self):
            pass

    def function():
        pass

    function.table = outside[1]
    Holder.method.table = outside[2]
    python_module = types.ModuleType("python_module")
    python_module.table = outside[3]

    cast_model(make_model(places=[Holder, function, Holder().method, python_module]))

    assert [tensor.dtype for tensor in outside] == [BF16] * 4


def test_overridden_methods_of_a_dict_are_not_called():
    # As the lazy mappings of transformers, whose items() imports the modules of all models.
    class LazyDict(dict):
        def items(self):
            raise AssertionError("the search called items()")

        values = __iter__ = items

    tensor = make_tensor(BF16)

    cast_model(make_model(mapping=LazyDict(key=tensor)))

    assert tensor.dtype == FP32


def test_objects_that_a_getter_makes_for_each_read_are_all_searched():
    # If the search did not keep the lists without a tensor alive, a later list could get the id() of one of them, and
    # the search would skip it.
    class Temporary:
        def __init__(self, item):
            self.item = item

        @property
        def __dict__(self):
            return {"items": [self.item]}

    tensors = [make_tensor(BF16) for _ in range(50)]
    objects = [Temporary(item) for tensor in tensors for item in (None, tensor)]

    cast_model(make_model(objects=objects))

    assert [tensor.dtype for tensor in tensors] == [FP32] * 50


# ---------------------------------------------------------------------------------------------------------------
# A forward after the cast


@pytest.mark.parametrize("made_in_inference_mode", [True, False])
def test_forward_after_the_cast_gives_the_reference_dtype(made_in_inference_mode):
    with torch.inference_mode(made_in_inference_mode):
        net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.LayerNorm(4)).to(BF16)
    net.eval()

    cast_model(make_model(net=net))

    assert all(tensor.is_inference() == made_in_inference_mode for tensor in net.parameters())
    with torch.inference_mode():
        assert net(torch.ones(2, 4)).dtype == FP32


# ---------------------------------------------------------------------------------------------------------------
# Errors


class UncastableTensor(torch.Tensor):
    """A tensor whose cast raises."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.Tensor.to:
            raise ValueError("this tensor has no cast")
        return super().__torch_function__(func, types, args, kwargs or {})


def test_failed_cast_names_the_path_and_the_dtype_of_the_tensor():
    module = torch.nn.Module()
    module.tables = {"a": [None, make_tensor(BF16).as_subclass(UncastableTensor)]}

    with pytest.raises(RuntimeError) as caught:
        cast_model(make_model(pipe=make_model(vae=module)))

    message = str(caught.value)
    assert "runner.model.pipe.vae.tables['a'][1]" in message
    assert "torch.bfloat16" in message
    assert "ValueError: this tensor has no cast" in message
    assert isinstance(caught.value.__cause__, ValueError)


def test_failure_of_the_mantissa_rule_names_the_path_and_the_dtype_of_the_tensor(monkeypatch):
    def failing_cast_target(dtype, reference):
        raise NotImplementedError("no precision")

    monkeypatch.setattr("harness.instance_b.cast_target", failing_cast_target)

    with pytest.raises(RuntimeError) as caught:
        cast_model(make_model(table=make_tensor(BF16)))

    message = str(caught.value)
    assert "runner.model.table" in message
    assert "torch.bfloat16" in message
    assert "NotImplementedError: no precision" in message


# ---------------------------------------------------------------------------------------------------------------
# Split weights


@pytest.fixture(scope="module")
def mesh():
    """A device mesh of this process alone."""
    torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), rank=0, world_size=1)
    yield torch.distributed.init_device_mesh("cpu", (1,))
    torch.distributed.destroy_process_group()


def make_split_linear(mesh, requires_grad=True):
    """A linear layer with split bf16 weights, and the same layer without the split. Made as `initialize()` does."""
    with torch.inference_mode():
        plain = torch.nn.Linear(4, 8, dtype=BF16)
        split = torch.nn.Linear(4, 8, dtype=BF16)
        split.load_state_dict(plain.state_dict())
        split.requires_grad_(requires_grad)
        parallelize_module(split, mesh, ColwiseParallel())
    return split, plain


@pytest.mark.gloo
@pytest.mark.parametrize("requires_grad", [True, False])
def test_split_weight_is_cast_in_place(mesh, requires_grad):
    split, plain = make_split_linear(mesh, requires_grad)
    weight = split.weight
    weight.mark = mark = object()
    # Outside inference mode, the copy would have an autograd graph that refers to the weight and blocks the swap.
    with torch.inference_mode():
        local_before = weight.to_local().clone()

    cast_model(make_model(text_encoder=split))

    assert split.weight is weight
    # isinstance() alone does not show that the copy was a parameter (_facts/dtensor-param-marker.md).
    assert isinstance(weight, torch.nn.Parameter)
    assert weight.requires_grad == requires_grad
    assert weight.mark is mark
    assert weight.dtype == weight.to_local().dtype == FP32
    assert torch.equal(weight.to_local(), local_before.to(FP32))
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    with torch.inference_mode():
        output, expected = split(x), plain.to(FP32)(x)
    assert output.dtype == FP32
    torch.testing.assert_close(output, expected)


@pytest.mark.gloo
def test_failed_swap_of_a_split_weight_names_the_path_and_the_dtype_of_the_weight(mesh, monkeypatch):
    split, _ = make_split_linear(mesh)
    swap_tensors = torch.utils.swap_tensors
    error = ValueError("this tensor has no swap")

    # Only for the weight: the layer also has a split bias, whose swap must succeed.
    def failing_swap_tensors(tensor, copy):
        if tensor is split.weight:
            raise error
        swap_tensors(tensor, copy)

    monkeypatch.setattr(torch.utils, "swap_tensors", failing_swap_tensors)

    with pytest.raises(RuntimeError) as caught:
        cast_model(make_model(text_encoder=split))

    message = str(caught.value)
    assert "runner.model.text_encoder._parameters['weight']" in message
    assert "torch.bfloat16" in message
    assert "ValueError: this tensor has no swap" in message
    assert caught.value.__cause__ is error
