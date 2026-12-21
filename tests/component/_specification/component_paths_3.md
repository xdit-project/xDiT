# Component paths

See [component_paths.md](component_paths.md)

## 3. Elements and calls

### 3.1 Elements

1. An element is a name with all its indexes, for example `blocks[0]` ([requirements_CP.md](requirements_CP.md): CP30). The object of an element is the value
   that the rank gets for it ([component_paths_4.md](component_paths_4.md): 4.2).
2. A container that an index selects from is not an element. It has no counter and no call number (CP30). Example:
   in `pipe.transformer.blocks[0]`, the `nn.ModuleList` `blocks` is not an element.
3. An element is callable if `callable(obj)` is true for its object (CP10). The harness uses only this test.
   1. An object whose type has no `__call__` is not callable, also if it has a `forward` attribute. To track the
      method, list a path that ends with `.forward` (CP10).
   2. Every `nn.Module` is callable, also an `nn.ModuleList` and an `nn.ModuleDict`. Such a container has no
      `forward`, so a call of it raises `NotImplementedError`, and working code does not call it. A case whose last
      element is such a container thus usually gets NOT_REACHED ([requirements_RL.md](requirements_RL.md): RL80).
4. A tracked element is a callable element of a listed path ([index.md](index.md): 3.3.3). It has a counter
   ([component_paths_6.md](component_paths_6.md): 6). The rank intercepts the calls of the tracked elements of the paths without a path error (CP85).
5. The last element of a path must be callable, and only a callable element can have a call number (CP50).
   Otherwise the path has a path error (component_paths_4.md: 4.2).

### 3.2 Calls

A call of a tracked element follows one of two rules (CP15):

1. **Object rule.** A call is an invocation `obj(...)` of the object of the element, through any reference. A direct
   call `m.forward(...)` of an `nn.Module` `m` is not a call of `m`.
2. **Attribute rule.** A call is a call that reads the attribute of the element on its owner object, for example
   `self.vae.decode(...)`. A call through a reference that code saved before the interception, or through the class
   (for example `Cls.forward(self, ...)`), is not a call of the element.

The **owner object** of an element under the attribute rule (CP15):

- If the object of the element is a bound method (`isinstance(obj, types.MethodType)`), the owner is `obj.__self__`.
- Otherwise, the owner is the object of the element before it in the path, or the runner model object for the first
  element.

Examples:

1. `pipe.vae.decode` in the configurations of index.md: 2.2.3. In `xFuserModel.initialize()`,
   which the rank calls through `runner.initialize()` before phase=run, xDiT replaces `decode` on the `vae` object with
   the plain function `decode_guard`
   ([base_model.py:519](../../../xfuser/model_executor/models/runner_models/base_model.py#L519-L519),
   [base_model.py:550](../../../xfuser/model_executor/models/runner_models/base_model.py#L550-L550),
   [vae_manager.py:87](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L87-L87),
   [vae_manager.py:350-377](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L350-L377)). The owner
   is thus the `vae` object. Without this wrapper, `decode` is a bound method whose `__self__` is the `vae` object, so
   the owner is the same. The pipeline calls `self.vae.decode(latents, return_dict=False)[0]`
   ([pipeline_wan_i2v.py:272](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L272-L272)), which reads
   the attribute on the `vae` object.
2. `pipe.scheduler.step`. `step` is a bound method, and its `__self__` is the scheduler. The UniPC scheduler of
   diffusers is not callable, so it is not a tracked element.
3. If `pipe` is an xDiT pipeline wrapper, it forwards unknown attributes to the wrapped diffusers pipeline
   ([base_wrapper.py:24-30](../../../xfuser/model_executor/base_wrapper.py#L24-L30)). The owner of a forwarded method
   is then the wrapped pipeline. Thus the calls of the method inside the wrapped pipeline also find the harness
   wrapper.

**Which rule applies.** The rank decides for each tracked element, in this order (CP15, CP85):

1. An `nn.Module`: the object rule, with hooks ([component_paths_5.md](component_paths_5.md): 5.2).
2. Another object whose class the rank can swap (component_paths_5.md: 5.3), for example a pipeline or an attention processor: the
   object rule, with a class swap.
3. Otherwise, if the element ends with a name and not with an index: the attribute rule, with an attribute wrapper
   (component_paths_5.md: 5.4). Plain functions, bound methods, builtin functions and `functools.partial` objects get this rule.
   Python cannot make a subclass of `function`, `method` or `builtin_function_or_method`, and a `functools.partial`
   object refuses the assignment of `__class__`.
4. Otherwise, no rule applies, and the path has a path error (CP15). Example: `funcs[0]`, where `funcs` is a list of
   functions.

The rank tests item: 3.2."Which rule applies".2-3.2."Which rule applies".3 during the path checks with a change that it undoes at once (CP15, component_paths_4.md: 4.2.4).

### 3.3 Identity of an element

1. The identity of an element is its interception point (CP85.4): the object for the object rule, and the pair of the
   owner object and the attribute name for the attribute rule.
2. Paths that reach the same identity reach the same element, with one counter and one interception, and the same
   component (CP120). Examples:
   1. `pipe.transformer.blocks[0]` and `pipe.transformer.blocks[-40]` in a list of 40 blocks;
   2. `pipe.transformer` and `second_pipe.transformer` in the LTX-2.3 runner, which builds both pipelines with the
      same transformer object
      ([ltx.py:126-136](../../../xfuser/model_executor/models/runner_models/ltx.py#L126-L136)).
3. The rank keys its tables by `id()` of the object, or by `id()` of the owner object and the attribute name. Each
   table entry keeps a strong reference to the object or to the owner object, so that Python cannot give the number to
   another object. The rank does not use the object as a key, because a class can override `__hash__` and `__eq__`
   (CP85.4).

### 3.4 Parents and children

1. The parent of a tracked element in a path is the nearest tracked element before it in that path, or none (CP80.5).
   Elements that are not callable do not count. Examples:
   1. in `pipe.vae.decode`, the parent of `decode` is `vae`;
   2. in `pipe.scheduler.step`, the parent of `step` is `pipe`;
   3. the first element has no parent.
2. Each tracked element has one parent for all paths without a path error (CP80.5). component_paths_4.md: 4.3 checks this.
3. The children of an element are the tracked elements whose parent it is, in the paths without a path error (CP80).
   A call of an element sets the counters of its children, of their children, and so on, to 0 (component_paths_6.md: 6.1).
