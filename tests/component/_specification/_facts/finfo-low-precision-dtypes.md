# `torch.finfo(dtype).eps` gives the mantissa bits of every floating and complex dtype except `float4_e2m1fn_x2`

## Facts

With torch 2.13, `-log2(torch.finfo(dtype).eps)` is the number of the stored mantissa bits:

| dtype | Mantissa bits | Largest value |
|---|---|---|
| `float64`, `complex128` | 52 | 1.8e308 |
| `float32`, `complex64` | 23 | 3.4e38 |
| `float16`, `complex32` | 10 | 65504 |
| `bfloat16` | 7 | 3.4e38 |
| `float8_e4m3fn` | 3 | 448 |
| `float8_e4m3fnuz` | 3 | 240 |
| `float8_e5m2` | 2 | 57344 |
| `float8_e5m2fnuz` | 3 | 57344 |
| `float8_e8m0fnu` | 0 | 1.7e38 |

1. `float8_e5m2fnuz` has 2 mantissa bits by its name, but `finfo` gives an `eps` of 2**-3.
2. `torch.finfo(torch.float4_e2m1fn_x2).eps` raises `NotImplementedError`, and so does `torch.ones()` of this dtype.
3. `dtype.is_floating_point` is `True` for the `float8` and `float4` dtypes, and `False` for the complex and the
   quantized dtypes. `torch.finfo()` accepts a complex dtype and gives the values of its parts.
4. `.to(torch.float32)` works for each floating dtype of the table.
5. `.to(torch.float16)` of a `bfloat16` value above 65504 gives `inf` without an error.

## Consequences

1. A mantissa comparison needs no table of dtypes, but it needs a rule for complex dtypes, because `finfo` does not
   reject them.
2. A cast from `bfloat16` to `float16` gains mantissa bits and can still destroy values.
3. Code that compares mantissa bits raises for `float4_e2m1fn_x2`, which only quantized weights use.

## How the facts were established

Run on 2026-12-30 on the CPU with torch `2.13.0+git3369fa2`: a loop over all attributes of `torch` of the type
`torch.dtype` with `torch.finfo()`, `torch.ones(2, dtype=dtype)` and `.to()`, and
`torch.tensor([1e5, 1., 3e38], dtype=torch.bfloat16).to(torch.float16)`.
