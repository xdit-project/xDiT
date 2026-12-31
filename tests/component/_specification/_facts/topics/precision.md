# Cast weights and audit dtypes

## dispatch-mode-harness-ops.md

An active `TorchDispatchMode` also sees the operations of `torch.load()` and of `torch.distributed` collectives, including non-`aten` ones.

1. A dtype audit wraps only the code under test or pauses around harness work.

## xfuser-is-inference-branch.md

In xDiT and its diffusers and DistVAE trees, only the Flux3 per-call cache acts differently for inference tensors and normal tensors.

1. Replay inputs loaded under `inference_mode()` keep the Flux3 cache behavior of the run.
2. Normal-tensor replay inputs can change results only in Flux3 components, through stale-cache detection.

## inference-param-cast-outside.md

A dtype cast of weights made under `inference_mode()`, done outside it, succeeds silently, but every later forward with these weights raises.

1. Weight casts after xDiT `initialize()` run inside `inference_mode()` or follow each tensor's `is_inference()`.
2. The error shows at the first forward, not at the cast, which misleads the diagnosis.

## dispatch-mode-composite-ops.md

Inside `inference_mode()`, a `TorchDispatchMode` gets composite operations such as `linear` or SDPA undecomposed, and the operations inside them stay unseen; outside it, the mode gets the decomposed operations.

1. A dtype audit around xDiT `run()` checks only the inputs and outputs of composite operations.
2. Lower-precision tensors inside composite kernels, and the kernel that composite SDPA selects, stay unseen.
3. Running the C++ composite kernel under the mode exposes inner operations; `decompose()` can replace backend kernels.

## dispatch-mode-thread-local.md

A `TorchDispatchMode` active in one thread does not see the operations that a plain Python thread runs meanwhile.

1. A dispatch-mode dtype audit misses torch work that the code under test runs in its own threads.
2. An audit result is complete only after the code under test is checked for such threads.

## dispatch-mode-exception-type.md

An exception raised in `__torch_dispatch__()` reaches the caller of the torch operation with its type and cause, unless code in between catches it.

1. The exception type can tell an audit defect from a component error.
2. A translation that also covers the operation call mislabels component errors as audit defects.
3. A component that catches `Exception` hides the audit defect from the code around the mode.

## dispatch-mode-exit-pops-top.md

`TorchDispatchMode.__exit__()` pops the top of the mode stack without a check, so a mode that the wrapped code leaves active keeps the outer mode active silently.

1. An end without an exception does not prove that an audit stopped.
2. The audit then also reports later harness operations, and a second entry reports each operation two times.
3. An extra pop in the wrapped code makes the end of the audit raise `RuntimeError`.

## finfo-low-precision-dtypes.md

`torch.finfo(dtype).eps` gives the mantissa bits of each floating and complex dtype, but raises for `float4_e2m1fn_x2`.

1. A mantissa comparison needs no table, but it needs a rule for complex dtypes.
2. A cast from `bfloat16` to `float16` turns values above 65504 into `inf`.
3. `is_floating_point` is `True` for `float8` and `float4`, `False` for complex and quantized dtypes.

## dtensor-data-cast.md

Assigning converted data to a distributed parameter can change its visible dtype without converting its local tensor or distribution metadata.

1. Check local and metadata dtypes as well as the dtype of the distributed weight.
2. A forward can fail after an apparently successful cast even in matching inference mode.

## dtensor-swap-cast.md

A cast copy and `torch.utils.swap_tensors()` convert a distributed parameter in place, with its local tensor and its metadata.

1. References to the weight stay valid, and the next forward works.
2. A weak reference to the weight makes the swap raise.
3. Attributes that were set on the weight are lost unless the copy gets them first.

## tf32-defaults-env-override.md

torch starts with full fp32 matmul precision and with TF32 permitted only for cuDNN, but `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` also permits TF32 for matmul.

1. A test of code that sets full precision needs this variable, or it passes without the code.
2. An inherited variable reduces fp32 matmul precision until code resets the settings.
3. The matmul flag alone resets only CUDA matmul; oneDNN keeps an earlier lower precision.
4. The oneDNN precision shows whether `set_float32_matmul_precision()` ran.
5. `get_float32_matmul_precision()` can raise after a lower precision and then the flag.

## inference-mode-off-grad.md

`torch.inference_mode(False)` enables gradients also inside `inference_mode()` or `no_grad()`, and normal weights cast inside inference mode still run there.

1. A cast in the inference state of each tensor can record an autograd graph for normal tensors.
2. Only an inference tensor cast outside inference mode breaks later forwards that run without gradients.
3. A test of a normal weight cast in inference mode must check `is_inference()`, because its forward works.

## dtensor-param-marker.md

A distributed weight counts as a `Parameter` only through `_is_param` in its `__dict__`, so copying its attributes hides a missing `Parameter` wrap.

1. An `isinstance()` check cannot show that a cast copy was not wrapped.
2. A test needs weights with `requires_grad` true and false to show wrap defects.

## noise-depends-on-dtype.md

From one random-number state, `torch.rand()` and `torch.randn()` on the CPU give other values in another dtype, for some sizes unrelated ones.

1. A comparison of A with B contains noise differences if a component draws in its own dtype.
2. The largest difference can be far above the rounding error of the dtype.
3. A fake component draws in one fixed dtype and then casts the noise.
4. A replay in the same dtype gives the same noise.

## linear-replay-dtypes.md

CPU `Linear(3, 3)` without autocast raises for mixed `bfloat16` and `float32` inputs and parameters, but runs in either matching dtype.

1. Omitting one of the two casts stops the forward pass.
2. Omitting both casts needs an output dtype check to detect it.

## fake-pipe-replay-state.md

A separate CPU generator with A's saved state reproduced the fake pipeline's float32 replay exactly. Using B's state changed the result despite successful fidelity checks and REPLAYED.

1. Check the pipeline with distinct states and a draw in the reference dtype.
2. First-block values can identify the input without identifying the source of the random-number state.
