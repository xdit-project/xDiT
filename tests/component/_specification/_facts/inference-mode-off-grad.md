# `inference_mode(False)` enables gradients, and the reverse weight cast is harmless in inference mode

## Facts

1. `torch.inference_mode(False)` inside `torch.inference_mode()` or inside `torch.no_grad()` sets the gradient mode to enabled. A `weight.to(torch.float32)` there, of a `bfloat16` leaf with `requires_grad=True`, returned a tensor with a `grad_fn`.
2. A normal `Linear` with `bfloat16` weights was cast inside `torch.inference_mode()` with `p.data = p.data.to(torch.float32)`. The weights became inference tensors. A forward worked inside `inference_mode()` and `no_grad()`. With gradients enabled and an input that needs a gradient, it raised `RuntimeError: Inference tensors cannot be saved for backward`.

## Consequences

1. A cast in `torch.inference_mode(t.is_inference())` can record an autograd graph for a normal tensor. `.data`, `torch.nn.Parameter(copy)` or `torch.no_grad()` prevents a graph on the result.
2. The cast failure of [inference-param-cast-outside.md](inference-param-cast-outside.md) has one direction only: an inference tensor that is cast outside inference mode. A test of the reverse direction under `inference_mode()` must check `is_inference()`, because the forward works.

## Evidence

[CPU probe](inference-mode-off-grad_code.md), Python 3.12.3, torch 2.13.0+git3369fa2. Only `torch.nn.Linear` was tested in the forward.
