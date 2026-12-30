# In-place data assignment on a distributed linear weight

## Facts

1. On one CPU rank, a bias-free `Linear` with `ColwiseParallel` and a `bfloat16` weight ran on a `bfloat16` input. The distributed weight, its local tensor and its distribution metadata all reported `bfloat16`.
2. On a second such layer, `w.data = w.data.to(torch.float32)` inside `torch.inference_mode(w.is_inference())` succeeded. The inference tensor `w` reported `float32`, but `w.to_local().dtype` and `w._spec.tensor_meta.dtype` still reported `bfloat16`. A forward with a `float32` input raised `RuntimeError: expected m1 and m2 to have the same dtype, but got: float != c10::BFloat16`.

## Consequences

Matching inference mode is not sufficient for a distributed weight. A check of the outer dtype alone misses the failure. MiniMax-H3 uses this kind of linear partition when the text encoder spans ranks ([minimax_h3.py:616-663](../../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L616-L663)).

## Evidence

[CPU probe](dtensor-data-cast_code.md), Python 3.12.3, torch 2.13.0+git3369fa2. The partition registers distributed parameters in `/venv/lib/python3.12/site-packages/torch/distributed/tensor/parallel/style.py:124-132`. The local tensor and spec are slots in `/venv/lib/python3.12/site-packages/torch/distributed/tensor/_api.py:312-314`. No multiple ranks, GPUs or full model tested.
