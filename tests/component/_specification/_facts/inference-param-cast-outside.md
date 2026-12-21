# A dtype cast of inference-mode parameters outside `inference_mode()` breaks the module

## Facts

1. A parameter or buffer made under `torch.inference_mode()` is an inference tensor without a version counter.
2. If code casts such a tensor outside `inference_mode()` (also under `torch.no_grad()`), with `t.data = t.data.to(dtype)`
   or with `module.to(dtype)`, the cast succeeds without an error or warning. The tensor then has the new dtype, and
   `is_inference()` is `False`, but it still has no version counter.
3. Each later forward that uses the tensor raises `RuntimeError: Inference tensors do not track version counter.`, also
   inside `inference_mode()`. Example: `nn.Linear` makes a view of its weight, and the view needs the version counter.
4. The same cast inside `inference_mode()` keeps an inference tensor, and forwards work inside `inference_mode()`
   and under `no_grad()`. A cast with `torch.inference_mode(t.is_inference())` around each tensor works both for
   inference tensors and for normal tensors.
5. Limit: with gradients enabled, an inference-tensor weight with `requires_grad=True` still fails in operations that
   save it for backward (for example `layer_norm`: `Inference tensors cannot be saved for backward`), cast or not.
   This is the normal behavior of inference tensors, not an effect of the cast.
6. `xFuserModel.initialize()` is decorated with `@torch.inference_mode()`
   ([base_model.py:518-538](../../../../xfuser/model_executor/models/runner_models/base_model.py#L518-L538)): the
   pipeline load and the move to the device
   ([placement.py:69](../../../../xfuser/model_executor/models/runner_models/loading/placement.py#L69-L69)) run in
   inference mode. Thus, unless a loader makes the weights in another thread, the weights of an initialized xDiT
   runner are inference tensors of this kind. This was read in the code, not checked on a real model.

## Consequences

1. A cast of the weights of an initialized xDiT runner (for example the fp32 cast of instance B) runs inside
   `inference_mode()`, or in the inference state of each tensor. Otherwise the first forward after the cast fails.
2. The failure shows at the first use of the weights, not at the cast, so its traceback points into the model code.
3. A record of `is_inference()` of the weights before and after a cast makes this state visible.

## How the facts were established

Experiment on 2026-12-16 on the CPU, Python 3.12.3, torch `2.13.0+git3369fa2`, with
[inference-param-cast-outside_code.md](inference-param-cast-outside_code.md): an `nn.Linear` made and moved to bf16
under `inference_mode()`, cast to fp32 by `.data` assignment, by `module.to(torch.float32)`, and by `.data` assignment
in the inference state of each tensor, each under no mode, under `no_grad()` and under `inference_mode()`; then a
forward inside and outside `inference_mode()`. For item: fact 5, an `nn.LayerNorm` made under `inference_mode()` and not
cast raised in a forward with gradients enabled, and worked under `no_grad()` and `inference_mode()`; a module with
`nn.Linear` and `nn.LayerNorm`, cast in the inference state of each tensor, gave fp32 forwards under
`inference_mode()` and `no_grad()`. item: fact 6 comes from reading the xDiT code at the commit of the work tree
(`35117c0e`).
