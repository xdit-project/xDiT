# `setattr` on an xDiT scheduler wrapper writes to the wrapped scheduler

## Facts

1. `xFuserSchedulerBaseWrapper.__setattr__()` ([base_scheduler.py:22-32](../../../../xfuser/model_executor/schedulers/base_scheduler.py#L22-L32)) forwards an assignment to the wrapped scheduler `self.module` if that scheduler has an attribute of this name. The class does not override `__delattr__`. So `setattr(wrapper, "step", f)` writes `f` into `vars(wrapper.module)`, and `vars(wrapper)` does not change.
2. The `step` of the wrapper class is a method of the wrapper, so `wrapper.step` is a bound method whose `__self__` is the wrapper, not the wrapped scheduler. With the PipeFusion and the sequence parallel world sizes 1, `check_to_use_naive_step` makes `step` call `self.module.step(...)` (base_scheduler.py:36-48). With larger world sizes, some classes also call it ([scheduling_ddim.py:22-61](../../../../xfuser/model_executor/schedulers/scheduling_ddim.py#L22-L61)), and others compute the step themselves, for example the wrapper of `FlowMatchEulerDiscreteScheduler`.
3. If `f` is a function that calls the original `wrapper.step`, for example the attribute wrapper of the harness, then after `setattr(wrapper, "step", f)`, where `step` calls `self.module.step` (item: fact 2), a call `wrapper.step(...)` calls `wrapper.module.step`, which is `f`, which calls `wrapper.step` again: `RecursionError`.
4. An undo that compares only `vars(wrapper)` before and after the assignment finds no change and restores nothing, so the state of item: fact 3 stays.
5. `object.__setattr__(wrapper, "step", f)` writes into `vars(wrapper)`, the read `wrapper.step` returns `f`, and `object.__delattr__(wrapper, "step")` restores the state. After that, `wrapper.step(...)` works as before.
6. For a class as the owner, `object.__setattr__()` raises `TypeError`, and `type.__setattr__()` works for a class that is not immutable. `object.__setattr__()` also works for an `nn.Module`, a frozen dataclass object, a module object, a function and a `functools.partial` object. It raises `TypeError` for a `threading.local` object, whose C type has its own `tp_setattro`.
7. `xFuserPipelineBaseWrapper` installs such a scheduler wrapper for each registered scheduler class ([base_pipeline.py:116-117](../../../../xfuser/model_executor/pipelines/base_pipeline.py#L116-L117)), for example `FlowMatchEulerDiscreteScheduler`. The runners of Stable Diffusion 3 ([stable_diffusion.py:106](../../../../xfuser/model_executor/models/runner_models/stable_diffusion.py#L106)) and Lumina2 ([lumina2.py:61](../../../../xfuser/model_executor/models/runner_models/lumina2.py#L61)) always build a pipeline of this kind. The runners of Flux, Flux.2 and Qwen-Image build one only with a PipeFusion degree above 1 ([flux.py:112-125](../../../../xfuser/model_executor/models/runner_models/flux.py#L112-L125)).
8. With the wrapper of `FlowMatchEulerDiscreteScheduler`, the state of item: fact 3 gives `RecursionError` if the PipeFusion and the sequence parallel world sizes are 1. With one of them above 1, `step` does not call the wrapped scheduler, so the function that stays there has no effect on it.
9. For the plain UniPC scheduler, `AutoencoderKL`, a `DiffusionPipeline` subclass and an `nn.Module` subclass, a test wrapper written with `setattr` and with the base setter gives the same result of the test and the same state after the undo.
10. `OptimizedModule` of `torch.compile` also forwards assignments and deletions of names that its class does not have to the original module (`torch/_dynamo/eval_frame.py`, lines 602-620). For `compiled = torch.compile(module)`:
    1. a plain function `fn` in `vars(module)`: with the base setter on `compiled`, the wrapper is in `vars(compiled)`, a call `compiled.fn(x)` reaches it, and the calls `self.fn(x)` in `module.forward` do not, for `module(x)` and for `compiled(x)`. With `setattr(compiled, "fn", wrapper)`, the wrapper is in `vars(module)`, and all these calls reach it;
    2. a method of `module` other than `forward`: `compiled.method.__self__` is `module`, so both setters write into `vars(module)`, and all calls reach the wrapper;
    3. `forward`: both setters write into `vars(compiled)`. The calls `compiled(x)` and `compiled.forward(x)` reach the wrapper, `module(x)` does not.
11. For the class swap, `obj.__class__ = sub` and the base setter give the same result for a plain callable object, an object with `__slots__`, a pipeline, a tokenizer and an attention processor of diffusers. They differ for these callable objects:
    1. a frozen dataclass object, an object whose `__setattr__` raises, and a class whose metaclass has such a `__setattr__`: the assignment raises, the base setter swaps the class and restores it;
    2. an object whose `__setattr__` forwards every assignment to another object: the assignment leaves the class of the object and changes the other object, and the undo can raise; the base setter swaps the class of the object only;
    3. a `unittest.mock.Mock` object: the assignment returns without an error and does not change the type, the base setter raises `AttributeError`;
    4. an object of a `threading.local` subclass: the assignment works, the base setter raises `TypeError`.

Limits: the experiments used `DDIMScheduler` and `FlowMatchEulerDiscreteScheduler` on CPU, with the two world-size functions of `base_scheduler.py` replaced by functions that return fixed numbers. Above 1, `step` of item: fact 8 stopped at the missing runtime state with the same `AssertionError` with and without the wrapper; the absence of the recursion there comes from that run and from code reading. No pipeline ran. The other registered wrapper classes inherit the same `__setattr__` (code reading).

## Consequences

1. A test that assigns an attribute wrapper with `setattr` and restores only `vars(owner)`, as [component_paths_4.md](../component_paths_4.md): 4.2.4.3 describes at commit `bfe83002`, leaves its function on the wrapped scheduler, although it reports only that the attribute rule does not apply. Where `step` calls `self.module.step` (item: fact 2), each later call of `step` through either scheduler object recurses.
2. The installation of an attribute wrapper with `setattr` has the same effect.
3. [requirements_CP.md](../requirements_CP.md): CP85.3 permits a write only into the instance dictionary of the owner object. `setattr` does not guarantee this for a class that overrides `__setattr__`; the base setters of item: facts 5-6 do.
4. A class swap test that sees no exception of `obj.__class__ = sub` can accept an object whose class did not change (item: facts 11.2-11.3). Its calls then do not reach the harness.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, diffusers 0.41.0.dev0. The code is in [scheduler-setattr-forwarding_code.md](scheduler-setattr-forwarding_code.md). item: facts 1, 2, 7 come from code reading.
