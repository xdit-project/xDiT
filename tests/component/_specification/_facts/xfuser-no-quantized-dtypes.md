# xfuser makes no tensors with the quantized dtypes of torch

## Facts

At xDiT commit `cfaab4d` (the `xfuser/` tree is the same at `914e0559`), `xfuser/` contains no call of
`quantize_per_tensor()`, `quantize_per_channel()`, `int_repr()` or `dequantize()` of torch, and no name of a quantized
dtype of torch (`torch.qint8`, `torch.quint8`, `torch.qint32`, `torch.quint4x2`, `torch.quint2x4`). The only match of
the search is a custom function: `_e8m0_dequantize(...)` at
[sol.py:662](../../../../xfuser/core/attention/sparsity/sol.py#L662-L662).

A missing match proves only that these patterns do not occur. Quantized GEMMs of xDiT use their own formats (for
example `float8`, `float4` or `uint8` data with separate scales), not the quantized dtypes of torch.

## Consequences

1. The rule that makes a call with a quantized output UNSUPPORTED ([instance_a.md](../instance_a.md), section 5.4.1)
   costs no coverage of the current xDiT components.
2. Data with quantized content in plain dtypes (for example MX data packed into `torch.uint8`) passes the dtype checks
   of the harness; it is not detected as quantized.

## How the facts were established

On 2026-12-09, in `/app/xDiT`:

```bash
GIT_OPTIONAL_LOCKS=0 git diff --stat cfaab4d HEAD -- xfuser     # empty: xfuser/ unchanged
grep -rnE 'quantize_per_|torch\.q(u)?int|int_repr\(|dequantize\(' xfuser/
# xfuser/core/attention/sparsity/sol.py:662:            _e8m0_dequantize(k[0], k[1]).to(torch.bfloat16),
```
