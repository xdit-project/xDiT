"""Wire format for arrays in requests and responses.

An encoded array is a JSON object ``{"dtype": ..., "shape": [...], "data": <base64>}``,
where ``data`` holds the array's bytes in C order and little-endian byte order.
"""

import base64
from typing import Any

import numpy as np

ENCODED_ARRAY_KEYS = frozenset({"dtype", "shape", "data"})

# Types that a request can carry. Object arrays and byte strings are refused.
ALLOWED_DTYPES = frozenset({"bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64"})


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


def decode_array(encoded: dict) -> np.ndarray:
    """Decode the dictionary that ``encode_array`` makes."""
    if set(encoded) != ENCODED_ARRAY_KEYS:
        raise ValueError(f"An encoded array has exactly the keys {sorted(ENCODED_ARRAY_KEYS)}, got {sorted(encoded)}")
    dtype_name = encoded["dtype"]
    if dtype_name not in ALLOWED_DTYPES:
        raise ValueError(f"Unsupported array dtype {dtype_name!r}; allowed: {sorted(ALLOWED_DTYPES)}")
    shape = tuple(int(size) for size in encoded["shape"])
    if any(size < 0 for size in shape):
        raise ValueError(f"Array shape {shape} has a negative size")
    raw = base64.b64decode(encoded["data"], validate=True)
    dtype = np.dtype(dtype_name).newbyteorder("<")
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(f"Array data has {len(raw)} bytes, but shape {shape} of {dtype_name} needs {expected}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(dtype.newbyteorder("="))
