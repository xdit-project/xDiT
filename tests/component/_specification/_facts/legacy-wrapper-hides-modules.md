# `_set_eval_mode()` of xDiT finds no module of a legacy pipeline wrapper

## Facts

1. A legacy pipeline (`xFuserPipelineBaseWrapper`) keeps the diffusers pipeline in its attribute `module`
   ([base_wrapper.py:17-22](../../../../xfuser/model_executor/base_wrapper.py#L17-L22),
   [base_pipeline.py:81-125](../../../../xfuser/model_executor/pipelines/base_pipeline.py#L81-L125)). Thus the modules
   are three attribute levels below the runner model object: `model.pipe.module.transformer`. The wrapper forwards
   missing attributes, so `model.pipe.transformer` and `model.pipe.components` also work, but `vars(model.pipe)`
   holds no module.
2. `xFuserModel._set_eval_mode()` walks `vars()` two levels deep
   ([base_model.py:608-640](../../../../xfuser/model_executor/models/runner_models/base_model.py#L608-L640)). For a
   plain pipeline it finds the modules. For a legacy pipeline it finds none, without an error: a transformer in
   training mode stayed in training mode.
3. A walk three levels deep finds the modules of both kinds, and of the fake runner of the harness.
4. The runners of Stable Diffusion 3.5 and Lumina2 always use a legacy pipeline
   ([stable_diffusion.py:106](../../../../xfuser/model_executor/models/runner_models/stable_diffusion.py#L106-L106),
   [lumina2.py:61](../../../../xfuser/model_executor/models/runner_models/lumina2.py#L61-L61)). FLUX.1 and FLUX.2 use
   one only with PipeFusion ([flux.py:113-125](../../../../xfuser/model_executor/models/runner_models/flux.py#L113-L125)).
   The other runners of this commit use plain pipelines or objects that hold their modules as attributes.

## Consequences

1. Code that finds the components with the walk of `_set_eval_mode()` misses every weight of SD3.5 and Lumina2, for
   example a cast of the weights.
2. In xDiT, a module that a legacy pipeline loads in training mode would stay in this mode. `from_pretrained()` gives
   modules in eval mode, so no wrong result is known.

## How the facts were established

Run on 2026-12-30 on the CPU at xDiT commit `e58c9818` and diffusers commit `9f7aee48`, with
[legacy-wrapper-hides-modules_code.md](legacy-wrapper-hides-modules_code.md): a legacy wrapper made without its
constructor around a pipeline with one `nn.Linear`. No real SD3.5 or Lumina2 model was loaded. item: fact 4 comes from
reading each `runner_models/*.py`.
