# torch starts with full fp32 matmul precision, except for cuDNN; `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` changes the start values

## Facts

With torch 2.13, directly after `import torch`:

| Setting | Default | With `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` |
|---|---|---|
| `torch.backends.cuda.matmul.allow_tf32` | `False` | `True` |
| `torch.backends.cudnn.allow_tf32` | `True` | `True` |
| `torch.get_float32_matmul_precision()` | `"highest"` | `"high"` |

1. After `torch.set_float32_matmul_precision("highest")` and an assignment of `False` to both flags, the three values are
   `False`, `False` and `"highest"` in both cases.
2. The flag of `cuda.matmul` and `set_float32_matmul_precision()` change overlapping state. Values after these calls in a
   new process without the variable, where "mkldnn" is `torch.backends.mkldnn.matmul.fp32_precision` (oneDNN):

   | Calls | `cuda.matmul.allow_tf32` | `get_float32_matmul_precision()` | mkldnn |
   |---|---|---|---|
   | None | `False` | `"highest"` | `"none"` |
   | Flag `= False` | `False` | `"highest"` | `"none"` |
   | `"highest"` | `False` | `"highest"` | `"ieee"` |
   | `"high"` | `True` | `"high"` | `"tf32"` |
   | `"high"`, then flag `= False` | `False` | raises `RuntimeError` | `"tf32"` |
   | `"medium"`, then flag `= False` | `False` | raises `RuntimeError` | `"bf16"` |
   | `"high"`, then flag `= False`, then `"highest"` | `False` | `"highest"` | `"ieee"` |

3. With the variable, the flag `= False` alone gives `False`, `"highest"` and `"none"`, and `"highest"` alone gives `False`,
   `"highest"` and `"ieee"`.

## Consequences

1. Only the cuDNN flag differs from full precision by default. A test that code sets the two matmul settings passes
   without that code, unless the process starts with the environment variable.
2. A process that inherits the variable computes fp32 matmul with TF32 permitted, until code resets the settings.
3. `set_float32_matmul_precision("highest")` is not redundant next to the flag: the flag alone resets only the CUDA matmul
   precision (`torch.backends.cuda.matmul.fp32_precision` goes from `"tf32"` to `"ieee"`). The oneDNN precision keeps an
   earlier lower value.
4. The mkldnn value shows a missing `set_float32_matmul_precision("highest")`. No value of the table shows a missing flag
   assignment next to this call.

## How the facts were established

Runs on 2026-12-30 with torch `2.13.0+git3369fa2`, `CUDA_VISIBLE_DEVICES=""` and `HIP_VISIBLE_DEVICES=""`, one new process
for each row: the calls after the import, then a print of the values. No run had a visible GPU. The header
`ATen/Context.h` of this torch, lines 495-500, has the same start values: `float32_matmul_precision` depends on the
variable, and `allow_tf32_cudnn` is `true`.
