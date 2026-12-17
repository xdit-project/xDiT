"""Wire format for arrays in requests and responses.

An encoded array is a JSON object ``{"dtype": ..., "shape": [...], "data": <base64>}``,
where ``data`` holds the array's bytes in C order and little-endian byte order.
"""

import base64
import binascii
import math
from typing import Any

import numpy as np

ENCODED_ARRAY_KEYS = frozenset({"dtype", "shape", "data"})

# Types that a request can carry. Object arrays and byte strings are refused.
ALLOWED_DTYPES = frozenset({"bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64"})


def check_dtype(array: np.ndarray) -> np.ndarray:
    """Return ``array`` if a request can carry its dtype; raise ``ValueError`` if not."""
    if array.dtype.name not in ALLOWED_DTYPES:
        raise ValueError(f"Unsupported array dtype {array.dtype.name}; allowed: {sorted(ALLOWED_DTYPES)}")
    return array


def encode_array(array: Any) -> dict:
    """Encode a NumPy array (or a CPU tensor) as a JSON-safe dictionary."""
    if hasattr(array, "detach"):
        array = (
            array.detach().float().cpu().numpy()
            if str(array.dtype) == "torch.bfloat16"
            else array.detach().cpu().numpy()
        )
    array = np.ascontiguousarray(array)
    if array.dtype.name not in ALLOWED_DTYPES:
        raise ValueError(f"Cannot encode an array of dtype {array.dtype.name}; allowed: {sorted(ALLOWED_DTYPES)}")
    little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return {
        "dtype": array.dtype.name,
        "shape": list(array.shape),
        "data": base64.b64encode(little_endian.tobytes()).decode("ascii"),
    }


def _is_size(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def decode_array(encoded: Any) -> np.ndarray:
    """Decode the dictionary that ``encode_array`` makes; raise ``ValueError`` if it is malformed."""
    if not isinstance(encoded, dict) or set(encoded) != ENCODED_ARRAY_KEYS:
        found = sorted(encoded) if isinstance(encoded, dict) else type(encoded).__name__
        raise ValueError(f"An encoded array has exactly the keys {sorted(ENCODED_ARRAY_KEYS)}, got {found}")
    dtype_name, shape, data = encoded["dtype"], encoded["shape"], encoded["data"]
    if not isinstance(dtype_name, str) or dtype_name not in ALLOWED_DTYPES:
        raise ValueError(f"Unsupported array dtype {dtype_name!r}; allowed: {sorted(ALLOWED_DTYPES)}")
    if not isinstance(shape, (list, tuple)) or not all(_is_size(size) for size in shape):
        raise ValueError(f"An array shape is a list of non-negative integers, got {shape!r}")
    if not isinstance(data, str):
        raise ValueError(f"Array data is a base64 string, got {type(data).__name__}")
    dtype = np.dtype(dtype_name).newbyteorder("<")
    # Python integers do not overflow, so a huge shape cannot match a short data string.
    expected = math.prod(shape) * dtype.itemsize
    try:
        raw = base64.b64decode(data, validate=True)
    except binascii.Error:
        raise ValueError("Array data is not valid base64") from None
    if len(raw) != expected:
        raise ValueError(f"Array data has {len(raw)} bytes, but shape {tuple(shape)} of {dtype_name} needs {expected}")
    try:
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    except (OverflowError, ValueError) as e:
        raise ValueError(f"Cannot make an array of shape {tuple(shape)}: {e}") from None
    return array.astype(dtype.newbyteorder("="))
