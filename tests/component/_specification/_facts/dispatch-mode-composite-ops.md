# Under `inference_mode()`, a `TorchDispatchMode` sees composite operations, not the operations inside them

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. Inside `torch.inference_mode()`, an active `TorchDispatchMode` receives each `CompositeImplicitAutograd` operation
   itself, for example `aten.linear`, `aten.layer_norm`, `aten.rms_norm`, `aten.group_norm`, `aten.to.dtype`,
   `aten.matmul` and `aten.scaled_dot_product_attention`. The operations that the kernels of these operations call
   (for example `aten.mm`, `aten.native_layer_norm`, `aten._to_copy` and the selected SDPA kernel operation) do not
   reach the mode. This holds for inference tensors and for normal tensors.
2. Under `torch.no_grad()` or with gradients enabled, the same code reaches the mode as the decomposed operations
   (`aten.t`, `aten.mm`, `aten.native_layer_norm`, `aten._to_copy`, `aten._scaled_dot_product_flash_attention_for_cpu`,
   `aten.bmm`, ...), and the composite operations do not reach it.
3. Mechanism (read in the PyTorch source at commit `3369fa23f83`): the kernels of `CompositeImplicitAutograd` run for
   the backend and autograd dispatch keys only, not for the `Python` key
   ([DispatchKeySet.cpp:45-55](/app/_my_src/pytorch/c10/core/DispatchKeySet.cpp#L45-L55),
   [OperatorEntry.cpp:434-442](/app/_my_src/pytorch/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L434-L442)). The
   autograd keys rank above the `Python` key
   ([DispatchKey.h:229,289,315-318](/app/_my_src/pytorch/c10/core/DispatchKey.h#L229-L318)), so with gradients the
   composite kernel runs first and its inner operations reach the mode. `InferenceMode` excludes the autograd keys
   ([InferenceMode.h:67-69](/app/_my_src/pytorch/c10/core/InferenceMode.h#L67-L69)), so the `Python` key gets the
   composite operation, and the mode handler runs it with the mode popped.
4. A handler can run the composite kernel with the mode active again, so that the mode also sees the inner
   operations. Without `with self:` around the kernel call, no inner operation reaches the mode. Two ways:
   1. `with self: result = func.decompose(*args, **kwargs)`, and `func(*args, **kwargs)` when it returns
      `NotImplemented`. `decompose()` prefers a Python `CompositeImplicitAutograd` kernel of `torch._decomp`, which
      torch registers at import also for operations with their own backend kernels, for example
      `aten.upsample_nearest2d.vec` and `.default`. These then run as `aten._unsafe_index` gathers in place of the
      upsampling kernel.
   2. Only if `torch._C._dispatch_has_kernel_for_dispatch_key(func.name(), DispatchKey.CompositeImplicitAutograd)`:
      `with self: result = func._op_dk(DispatchKey.CompositeImplicitAutograd, *args, **kwargs)`; otherwise
      `func(*args, **kwargs)`. This runs the C++ composite kernel only, and the inner operations then reach their
      usual kernels, for example `aten.upsample_nearest2d.default`.

   On the CPU, both ways gave results bitwise equal to the plain calls for nearest and nearest-exact upsampling,
   `F.linear` and SDPA.
5. Limits: item: facts 1-2, 4 were observed on the CPU only. The dispatch keys of item: fact 3 are functionality keys, which
   do not depend on the device; the CUDA behavior was not observed. That item: fact 4.2 selects the same CUDA kernels as the
   plain call was not checked on a GPU; `_op_dk()` is a private API.

## Consequences

1. A dtype audit with a `TorchDispatchMode` inside `inference_mode()` (for example around the xDiT `run()`, which is
   decorated with `@torch.inference_mode()`) checks the inputs and outputs of composite operations only. A
   lower-precision tensor that exists only inside a composite kernel stays unseen, as do the names of the kernel
   operations, for example which SDPA kernel ran.
2. Operation counts and names of such an audit differ from those of the same code under `no_grad()`.
3. An audit that must see the inner operations runs the C++ composite kernel in its handler as item: fact 4.2 says, not
   `decompose()`, which can replace backend kernels of the code under test (item: fact 4.1).

## How the facts were established

CPU experiments on 2026-12-16 with `python -I` (Python `3.12.3`, torch `2.13.0+git3369fa2`), with the code in
[dispatch-mode-composite-ops_code.md](dispatch-mode-composite-ops_code.md): a recording `TorchDispatchMode` around
`F.linear`, `F.layer_norm`, two `.to()` casts, `F.scaled_dot_product_attention` and `torch.matmul`, under
`no_grad()`, `inference_mode()` and with gradients; then with normal tensors made outside `inference_mode()` and
`F.linear`, `F.rms_norm`, `F.group_norm` inside it; then with `func.decompose()` in the handler, with and without
`with self:`; then both ways of item: fact 4 around `F.interpolate` (nearest, nearest-exact), `F.linear` and SDPA, compared
with `torch.equal()` to the plain calls. item: fact 3 comes from reading `/app/_my_src/pytorch` at commit `3369fa23f83`;
the Python kernels of item: fact 4.1 are in `/venv/lib/python3.12/site-packages/torch/_decomp/decompositions.py` (lines
3578-3600 and 3683-3700).
