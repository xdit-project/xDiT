# Dtypes of CPU Linear in a replay

## Facts

1. Under `torch.inference_mode()` without autocast, a CPU `torch.nn.Linear(3, 3)` with weight twice the identity and bias 1 returned `torch.bfloat16` for `bfloat16` parameters and input, and `torch.float32` for `float32` parameters and input. The input was a 2 by 3 tensor of ones.
2. Both mixed combinations raised `RuntimeError` with `mat1 and mat2 must have the same dtype`. Weight and bias always had the same dtype.

## Consequences

1. Starting with `bfloat16` inputs and parameters and targeting `float32`, omitting exactly one conversion stops the forward pass.
2. Omitting both conversions does not stop it. Check the output dtype, not just success. This distinguishes the four dtype combinations, not how the tensors got their dtype.

## How the facts were established

[CPU probe](linear-replay-dtypes_code.md) on 2026-12-31 with Python 3.12.3 and torch `2.13.0+git3369fa2`. [linear.py:134](/venv/lib/python3.12/site-packages/torch/nn/modules/linear.py#L134) passes the input, weight and bias to `F.linear`. The probe selected the dtypes directly. It did not run the rank program or use a GPU.
