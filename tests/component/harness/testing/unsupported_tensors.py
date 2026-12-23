"""Tensors that `is_supported_tensor()` of `data_files.py` rejects, for the tests of the data files."""

import torch


class TensorSubclass(torch.Tensor):
    pass


class WrapperTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(cls, inner.shape, dtype=inner.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError(f"{func} is not supported")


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
"""A function that makes the tensor, by the name of the reason or of the dtype. Some of them give a `UserWarning`."""
