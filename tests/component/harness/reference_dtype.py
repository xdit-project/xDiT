"""The reference dtype of B: its permitted names, the field `reference` of the rank input, and the mantissa rule
(instance_b_new.md: 3-4).

Everything that depends on the permitted names is here, so that the names and the schema of the field exist once. The
configuration decorator uses the module during collection, and the rank imports it before `process_setup()`, so it
imports no torch and no xfuser at module level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import torch


# The names are strings, because the code that checks them during collection has no torch (test_definition_4.md: 4.1).
REFERENCE_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")


def make_reference(dtype: str) -> dict[str, object]:
    """Return the field `RankInput.reference` of B for `dtype`, one of `REFERENCE_DTYPES`.

    The name is not checked here: the decorator checks the parameter of the user, and the rank checks the field.
    """
    return {"dtype": dtype}


def read_reference(reference: dict[str, object]) -> str:
    """Return the name of the reference dtype from `reference`, the field `RankInput.reference` of B.

    Raises `ValueError`, also for a value of a wrong type, if `reference` has not exactly the key `"dtype"` or if its
    value is not one of `REFERENCE_DTYPES`. The message names the key and the rule.
    """
    if "dtype" not in reference:
        raise ValueError("`reference` has no key 'dtype'")
    if unknown := [key for key in reference if key != "dtype"]:
        raise ValueError(f"`reference` must have only the key 'dtype', but it also has {', '.join(map(repr, unknown))}")
    dtype = reference["dtype"]
    if type(dtype) is not str or dtype not in REFERENCE_DTYPES:
        permitted = ", ".join(map(repr, REFERENCE_DTYPES))
        raise ValueError(f"`dtype` of `reference` must be one of {permitted}, not {dtype!r}")
    return dtype


def cast_target(dtype: torch.dtype, reference: torch.dtype) -> torch.dtype | None:
    """Return `reference` if B casts data of `dtype` to the reference dtype, and `None` if it does not.

    This is the mantissa rule of requirements_IB.md: IB18: B casts data whose dtype has fewer mantissa bits than
    `reference`, which is a dtype of `REFERENCE_DTYPES`. B never casts boolean, integer, quantized and complex dtypes.
    Thus `None` does not mean that `dtype` has enough precision: the result for `complex32` is also `None`.

    Raises `NotImplementedError` for `float4_e2m1fn_x2`, because torch does not give its precision.
    """
    import torch

    if not dtype.is_floating_point:
        return None
    # For these dtypes, a larger eps means fewer mantissa bits (_facts/finfo-low-precision-dtypes.md).
    return reference if torch.finfo(dtype).eps > torch.finfo(reference).eps else None
