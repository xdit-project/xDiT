# Component paths

See [component_paths.md](component_paths.md)

## 5. Interception

### 5.1 Installation and lifetime

1. After the rank writes the UNRESOLVABLE_PATH records, it creates `CallTracker(resolution, observer)`. The tracker
   installs one interception for each tracked element of the paths without a path error ([requirements_CP.md](requirements_CP.md): CP85), with the mechanism of
   the rule of the element (item: 5.2-5.4). It also makes the tables of [component_paths_6.md](component_paths_6.md): 6.
   **Order of the attribute wrappers.** If the owner object of an attribute wrapper is itself the original value of another attribute wrapper, for example for `a.f.g`, where `g` is a function that is stored on the function `f`, the tracker installs the wrapper on this owner object first. Reason: the wrapper of `f` gets a copy of the attributes of `f` (item: 5.4.2), and only this order makes the copy hold the wrapper of `g` ([attr-wrapper-accepted-misses.md](_facts/attr-wrapper-accepted-misses.md): fact 2). If functions hold each other, so that no such order exists for them, any order of the wrappers of these functions among themselves is permitted ([known_limitations.md](known_limitations.md): 51.5).
2. The rank intercepts after the loading, because xDiT sets the classes of some pipelines and installs some wrappers
   during the loading (CP85). The `decode` wrappers of [component_paths_3.md](component_paths_3.md): 3.2 are an example: the harness wrapper is installed
   after them, so the xDiT wrappers run inside the captured call.
3. **Counting.** The interceptions update counters and report calls only inside `with tracker.counting():`. The rank
   uses this context around the run of the runner, and nowhere else ([instance_a_5_1.md](instance_a_5_1.md): 5.1.4). Outside the
   context, the hooks return at once, and the class swap and the attribute wrapper only call the original. Thus the
   counters are 0 before the run, and the replays do not count (CP80.1, CP85).
4. The interceptions stay installed until the rank ends. Reason: code can wrap an attribute again after the
   installation, and then the harness wrapper is a part of a chain. A removal could break this chain
   ([future_work/index.md](future_work/index.md): 2.23).
5. If torch raises an exception during the registration of a hook, the rank ends. This is a crash ([requirements_IA.md](requirements_IA.md): IA80), not a path
   error, because CP15 has no test for hooks.
6. **One thread.** The counters have no lock. Assumption (not verified): xDiT calls the components from one thread.
   A search for `threading.Thread`, `ThreadPoolExecutor` and `concurrent.futures` in `xfuser/` finds only a file
   prefetch during the loading
   ([meta_load.py:1640](../../../xfuser/model_executor/models/runner_models/loading/meta_load.py#L1640-L1640)) and a
   watchdog of SDMA ([transport.py:419](../../../xfuser/core/distributed/sdma/transport.py#L419-L419)).
7. **Base setter.** The path checks ([component_paths_4.md](component_paths_4.md): 4.2.4.3) and the tracker write an attribute wrapper with the *base setter*: `object.__setattr__(target, name, value)`, or `type.__setattr__(target, name, value)` if the target is a class. The path checks delete an attribute with the *base deleter*: `object.__delattr__(target, name)`, or `type.__delattr__(target, name)` if the target is a class. Reason: `setattr()` runs a `__setattr__` that the class of the target defines, which can raise or write to another object. The wrapper is then not in the instance dictionary of the owner object (CP85.3), and the undo of the path checks misses it. Example: the scheduler wrappers of xDiT forward an assignment to the wrapped scheduler ([scheduler-setattr-forwarding.md](_facts/scheduler-setattr-forwarding.md)). The base setter raises `TypeError` for an object whose C type has its own setter, for example `threading.local`.
8. **Class setter.** The path checks (component_paths_4.md: 4.2.4.2) and the tracker change the class of an object for a class swap with the *class setter*: `object.__dict__["__class__"].__set__(obj, cls)`, the setter that `object` defines for `__class__`. It also works if `obj` is a class whose metaclass is not `type`. Reason: an assignment `obj.__class__ = cls` runs a `__setattr__` or a `__class__` that the class of `obj` defines, and the base setter (item: 5.1.7) still runs such a `__class__`. This code can raise, change another object, or leave the class of `obj` unchanged without an exception. The calls of `obj` then do not reach the tracker ([own-class-attribute-swap.md](_facts/own-class-attribute-swap.md)). The class setter raises `TypeError` if Python does not permit the change, for example for a `functools.partial` object.

### 5.2 Modules: hooks (CP85.1)

1. The tracker registers on the module:
   1. a forward pre-hook with `prepend=True, with_kwargs=True`;
   2. a forward hook with `with_kwargs=True, always_call=True`.
2. The pre-hook starts the call (item: 5.5). It runs before the pre-hooks that code registered earlier on the
   module, so these pre-hooks cannot change the arguments that it gets. Reason: a pre-hook can replace the arguments,
   and a replay `m(...)` runs the pre-hooks again (CP85.1.1). The tracker thus gets the arguments, the result and the
   exception of a call at its own hooks: the global forward pre-hooks of torch and a pre-hook that code registers later
   with `prepend=True` run before its pre-hook, and a forward hook that code registers later on the module with the
   default order runs after its forward hook. These values can therefore differ from the arguments that the caller
   passed and from the result or the exception that the caller gets. The global forward hooks of torch and a forward
   hook that code registers later with `prepend=True` run before the forward hook of the tracker, so the tracker gets
   their result or their exception.
3. The pre-hook first pushes an entry onto a stack of the module, and then starts the call. The entry holds the
   exception that `sys.exc_info()` returns at that time (usually `None`), and the token of the observer, or a marker of
   the tracker if no case selects the call. The marker is a private object, not `None`, because an observer can return
   `None` as its token (item: 5.5). The forward hook checks if the stack is empty and returns immediately if so
   (guarding against an unmatched invocation when a `_global_forward_pre_hook` or a later `prepend=True` pre-hook raises before
   our pre-hook pushes), and otherwise pops the entry. A call in which such a pre-hook raises has no start: no counter
   counts it, and the counters of its descendants are not reset (CP80.2, [requirements_HL.md](requirements_HL.md): HL70). The forward hook finds its entry also
   when the start of the call raises, because torch then also calls the forward hook (item: 5.2.4). Calls of one module
   are properly nested in one thread, so the stack pairs each forward hook with its pre-hook.
4. torch calls an `always_call` forward hook also when the call raises: inside its `except Exception:` block, with
   the output `None` ([module.py:1791](../../../../../venv/lib/python3.12/site-packages/torch/nn/modules/module.py#L1791-L1791),
   [module.py:1883-1914](../../../../../venv/lib/python3.12/site-packages/torch/nn/modules/module.py#L1883-L1914),
   torch 2.13). The forward hook decides that the call raised only if `sys.exc_info()` returns another exception
   than the one in the entry. Reason: code can call a module while it handles another exception (CP85.1.2).
5. When the call raised, the forward hook must not raise, because torch turns an exception of the hook into a warning
   in that case (CP85.1.3). When the call returned, the forward hook raises again the exception of `call_ended()`, if
   there is one (item: 5.5). torch then gives it to the caller.
6. **Limitation.** If a module raises again the exception that its caller handles, `sys.exc_info()` returns the same
   exception before and after the call. The forward hook then decides that the call returned with the output `None`,
   and the capture records a wrong output. Similarly, if an earlier pre-hook fails during a recursive call of the same
   module (or after a caught non-`Exception` `BaseException` leaked an unpopped entry on the stack), the forward hook
   can pop the wrong call's entry. These are limitations of version 1 (HL70).
7. **Copies of the module.** `copy.copy()` and `copy.deepcopy()` of a module keep its hooks, so a call of a copy runs
   the hooks of the tracker, with the copy as their `module` argument
   ([module-copy-keeps-hooks.md](_facts/module-copy-keeps-hooks.md)). A copy is not the object of the element (CP15),
   and it shares the stack of item: 5.2.3 with the module. Thus both hooks return at once, before they use the
   stack, if their `module` argument is not the module on which the tracker registered them. This also covers a
   shallow copy that code made before the registration: it shares the hook dictionaries, so its hooks also run for the
   module.

### 5.3 Other objects of the object rule: class swap (CP85.2)

1. The tracker sets the class of the object to a subclass of its class with the class setter (item: 5.1.8).
2. The subclass:
   1. is made by a call of the metaclass of the original class, `type(cls)(cls.__name__, (cls,), namespace)`, as a
      `class` statement with the base `cls` makes a class: the subclass gets the metaclass of the original class, for
      example `ABCMeta`, and a `__call__` that the metaclass of that metaclass overrides also runs. Plain
      `type(cls.__name__, (cls,), namespace)` also gives the metaclass of the original class, but it does not run such
      a `__call__`. Unlike a `class` statement, the call does not run `__prepare__` of the metaclass
      ([type-call-uses-base-metaclass.md](_facts/type-call-uses-base-metaclass.md));
   2. has the `__name__`, `__qualname__` and `__module__` of the original class, because code can look up a class by
      its name (CP85.2.2);
   3. defines `__slots__ = ()`, so that its instances keep the memory layout of the original class (CP85.2.2).
      Without this, Python adds a `__dict__` to a subclass of a class with `__slots__`, and the assignment fails with
      "object layout differs";
   4. overrides only `__call__`, so that `inspect.signature` gives the signature of the original `__call__`
      (CP85.2.1). Reason: diffusers passes some keyword arguments only if the signature names them, for example to an
      attention processor or to `scheduler.step`. The *original `__call__`* is the object that the first class in the MRO of `cls` that defines `__call__` holds in its namespace, read as component_paths_4.md: 4.2.4.3.1 reads them: the object that Python uses for a call `obj(...)`. A read of `cls.__call__` is not used, because a metaclass can give another object for it. If its type is `types.FunctionType` (`is`), it is a plain function, and the
      override is a function made with `functools.wraps(<original>)`. `isinstance()` is not used, because it also accepts an object that gives `types.FunctionType` as its `__class__` ([swap-call-lookup.md](_facts/swap-call-lookup.md)). Otherwise, for example for a static method, a
      class method or a callable object without `__get__`, the override is a descriptor. Reason: Python then binds the
      original `__call__` with the `__get__` of its type, which can pass the object or not, or calls it without the
      object if its type has no `__get__`, so an override that always passes the object breaks it
      ([class-swap-call-descriptors.md](_facts/class-swap-call-descriptors.md)). The `__get__` of the override on a class
      gives the original `__call__` bound without an object; as on `cls`, a metaclass can give another object for the read `<class>.__call__`. A read on an object binds the original `__call__` as Python does,
      with `<get>(<original>, obj, cls)`, where `<get>` is the first `__get__` in the MRO of `type(<original>)`, if that exists, and gives a new function that holds the
      object as the identity of the element (item: 5.3.3), also where the bound original is the same for all
      objects. The function has the bound original as its `__wrapped__`, which `inspect.signature` follows. This gives the signature that `obj.__call__` has without the class swap, which diffusers reads for an attention processor. The signature of `obj` is the same, except for the objects of known_limitations.md: 49.3. It
      copies no other attribute of the bound original. Reason: `functools.wraps` would copy names that a function can
      refuse, for example a `__name__` that is not a `str`, and the `__signature__` of the function of a bound method,
      which holds the receiver ([wraps-metadata-pitfalls.md](_facts/wraps-metadata-pitfalls.md));
   5. is made once for each original class (CP85.2.2). The table of the `PathResolution` (component_paths_4.md: 4.1.3.3) maps the
      original class to the subclass. It also notes each class for which the subclass cannot be made;
   6. is used only if it can intercept the calls: it is another class than the original class, the original class is in its MRO, and the first `__call__` in its MRO is the override. The check reads the MRO and the namespaces as component_paths_4.md: 4.2.4.3.1 does. Otherwise the subclass counts as one that cannot be made. Reason: a metaclass can return the original class or another class, and an `__init_subclass__` can replace the override. The class setter then raises nothing, but the calls do not reach the tracker ([swap-missing-override.md](_facts/swap-missing-override.md)).
3. The override calls the original `__call__` as Python calls it without the class swap:
   `<current>(self, *args, **kwargs)` for a plain function, where `<current>` is the original `__call__` that each call finds again in the MRO of `cls`, because code can replace it after the class swap, and otherwise the bound original `__call__` of item: 5.3.2.4. It does only this if counting is off, or if the tracker did not intercept `self`. Example of the second case: `copy.copy()` of an intercepted object
   gives a new object with the subclass.
4. Otherwise, the override starts the call (item: 5.5), calls the original `__call__` inside
   `try: ... except Exception:`, ends the call, and then raises the exception of the call again or returns the result.
5. Modules do not get a class swap. Reason: code that checks the exact class, or that uses the class as a key, could
   then take another branch than in production, in A and in B alike (CP85, rationale).

### 5.4 Attribute rule: attribute wrapper (CP85.3)

1. The original value is the object of the element that stage 1 got (component_paths_4.md: 4.2). For `pipe.vae.decode` in the
   configurations of [index.md](index.md): 2.2.3, this is the xDiT function `decode_guard`.
2. The wrapper is a function made with `functools.wraps(<original value>)`, so that `inspect.signature` gives the
   signature of the original value (CP85.3). It keeps no `__signature__` that `functools.wraps` copies. Reason: for a
   bound method, this is the `__signature__` of its function, which holds `self`, and `inspect.signature` stops at it
   before it follows `__wrapped__` (wraps-metadata-pitfalls.md). The tracker writes the wrapper to the attribute of the owner object with the base setter (item: 5.1.7). If the owner object is a class, and the first definition of the attribute in its MRO is a `staticmethod` object, a `classmethod` object, a `types.ClassMethodDescriptorType` object, for example `dict.fromkeys`, or an object whose type has no `__get__`, for example a builtin function, the tracker writes `staticmethod(<wrapper>)`. Otherwise, for example for a plain function or a `functools.partialmethod` object around a plain function, it writes the wrapper itself. Reason: Python binds a plain function on a class to the object that reads it, so a call through an object of the class passes this object as one more argument. These two need this argument, and the definitions of the first kind do not ([class-owner-wrapper-binding.md](_facts/class-owner-wrapper-binding.md), [class-owner-c-classmethod.md](_facts/class-owner-c-classmethod.md)). The remaining limitations are in known_limitations.md: 51.1-51.4.
3. If counting is off, the wrapper only calls the original value. Otherwise, it works as the override of item: 5.3.4.
4. A call through a reference that code saved before the installation does not count (CP15). Example: the
   initialization of xDiT saves `original_decode = vae.decode`
   ([vae_manager.py:171](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L171-L171)) and calls it
   from its own wrapper. This call runs inside the harness wrapper, but it is not a separate call.

### 5.5 Contract with the observer

The tracker reports the selected calls to an observer, which the rank gives to `CallTracker`. In the harness, the
observer is the capture of the rank ([instance_a_5_2.md](instance_a_5_2.md): 5.2.1). The observer follows this `typing.Protocol`:

```python
class CallObserver(Protocol):
    def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) -> object: ...
    def call_ended(self, token: object, result: object, exception: Exception | None) -> None: ...
```

1. At each call of a tracked element with counting on, the interception first updates the counters (component_paths_6.md: 6.1).
   Then it checks the selection (component_paths_6.md: 6.2). Only for a selected call, it calls `call_started()` with the case
   identifier, the call identifier and the arguments of the call, and keeps the token that it returns.
2. `args` and `kwargs` are the arguments of the call: for a module, the values that the pre-hook gets (item: 5.2.2);
   for the class swap, the arguments of `obj(...)` without `self`; for the attribute wrapper, the arguments of the
   wrapper.
3. The interception calls `call_ended()` exactly once for each `call_started()`: when the call returns, with the
   return value as `result` and `None` as `exception`; when the call raises, with `None` as `result` and the
   exception. For a module, `result` and `exception` are the values at the forward hook of the tracker (item: 5.2.2).
4. `call_started()` must not raise. The capture records its own problems as statuses ([requirements_RL.md](requirements_RL.md): RL60). `call_started()` can end
   the rank (RL65.3).
5. `call_ended()` must not raise when the call raised. When the call returned, an exception of `call_ended()`, for
   example from the device synchronization of RL65.1, becomes the exception of the call: the interception raises it
   to the caller (CP85.1.3, RL60). `call_ended()` can also end the rank (RL65.2).
6. The three mechanisms handle only `Exception`, as torch does for an `always_call` hook. Another exception, for
   example `KeyboardInterrupt`, passes without `call_ended()`. It usually ends the rank. If code catches it, the call
   stays open, and the case cannot pass ([requirements_HLS.md](requirements_HLS.md): HLS17.1).
7. Each tracked element has its own interception. If an exception passes through several open calls of selected
   cases, each of these calls gets its own `call_ended()` with the exception (RL60).

### 5.6 Interception records (CP85.6)

1. `CallTracker.interception_records()` returns one record for each intercepted element, in the order in which the
   elements first appear in the paths without a path error. A record has these fields:
   1. `call_rule`: `object` or `attribute`;
   2. `mechanism`: `hooks`, `class_swap` or `attribute_wrapper`;
   3. `element`: the path up to the element, without call numbers, as the first path without a path error that
      contains the element writes it;
   4. `cases`: the case identifiers of the cases without a path error whose paths contain the element, in the order of
      `components`.
2. The rank writes each record to its rank log, without a `case=` field, because one element can serve several cases
   (CP85.6, HLS30). Rank 0 also prints the records to the console. instance_a_5_1.md: 5.1.3 gives the format of the
   records.
3. Example: the configuration `wan2_2.default.gfx950` of [test_definition_2_1.md](test_definition_2_1.md): 2.1 gets
   these records:
   1. `call_rule=object mechanism=class_swap element=pipe` with all four cases;
   2. `call_rule=object mechanism=hooks element=pipe.transformer` with `pipe.transformer` and
      `pipe.transformer.blocks[0]`;
   3. `call_rule=object mechanism=hooks element=pipe.transformer.blocks[0]` with `pipe.transformer.blocks[0]`;
   4. `call_rule=object mechanism=hooks element=pipe.transformer_2` with `pipe.transformer_2:5`;
   5. `call_rule=object mechanism=hooks element=pipe.vae` with `pipe.vae.decode`;
   6. `call_rule=attribute mechanism=attribute_wrapper element=pipe.vae.decode` with `pipe.vae.decode`.

### 5.7 Replay targets (CP85.5)

`CallTracker.replay_target(case_id)` returns the callable that a replay of the case calls with the saved arguments
(RL100):

1. hooks: the module, so the replay calls `m(*args, **kwargs)`, with all hooks of the module;
2. class swap: the object, so the replay calls `obj(*args, **kwargs)`;
3. attribute wrapper: the original value of item: 5.4, not the attribute. Reason: code can wrap the attribute again
   after the installation, and then the attribute holds another wrapper
   (future_work/index.md: 2.23).

Counting is off during the replays, so the interceptions only call the original (item: 5.1.3).
