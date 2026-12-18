# Component paths

This document describes the component paths: their syntax and the checks during collection, the elements and the
calls, the path checks at the rank, the interception of calls, the counters, the selection and the call identifiers.
[index.md](index.md), section 3.3, defines the terms.

## 1. Scope and code

1. **Components** (HL10, UC5). A component path leads from the runner model object to one of these:
   1. an `nn.Module`, for example a VAE, a transformer, a transformer block, an attention module or a text encoder;
   2. another callable object, for example a pipeline or an attention processor;
   3. a method or a function, for example `pipe.vae.decode` or `pipe.scheduler.step`.

   Section 3 gives the rules. Call numbers select single calls, for example `pipe.transformer:3` (section 6).

   A path can lead to any of these components, but a call whose inputs contain an object that FD30.3 does not permit
   is UNSUPPORTED (RL60). For example, each call of a diffusers attention processor is UNSUPPORTED in version 1,
   because the attention module, an `nn.Module`, passes itself to the processor as its argument `attn`
   ([attention_processor.py:607-613](../../../../external/diffusers/src/diffusers/models/attention_processor.py#L607-L613),
   diffusers 0.41.0.dev0).
2. **Components on all ranks** (HL10). Version 1 supports only components that run on all ranks at the same time.
   The user is responsible for this (RL80). The harness does not check this rule directly. The comparison of the
   replay lists after the run finds the violations that change the dumped calls: if the ranks dump different calls,
   or the same calls in different orders, some of these calls get CASE_CALLS_MISMATCH, and their cases cannot pass.
   A rank on which a case has no call gives the case NOT_REACHED (RL80).
3. **The model of the runner** (HL20, UC9). The rank resolves the paths on the model that the xDiT runner builds,
   after the loading. A path is a string, and the harness hard-codes no component. If xDiT changes the structure of a
   model, a path that no longer resolves gets a path error (section 4). The other paths stay valid, except for the
   effect of section 4.3.8.
4. **Code.** Two modules of the harness package ([test_definition.md](test_definition.md), section 1.3) hold the
   path code:
   1. `harness/component_paths.py`: the syntax and the checks during collection (section 2). It does not import
      torch, because the decorator uses it during collection ([test_definition.md](test_definition.md), sections 1.8
      and 4).
   2. `harness/call_tracking.py`: the path checks at the rank (section 4), the interception (section 5), the
      counters, the selection and the call identifiers (section 6).

   Neither module reads or writes the rank logs or the data files, and neither uses pytest. The rank gives them their
   inputs and writes their results (section 5.5, [instance_a.md](instance_a.md)). Thus benchmark scripts can use them
   later (HL100).

## 2. Syntax and checks during collection

### 2.1 Grammar

A path is a sequence of elements, separated by `.`. Each element is a name, then zero or more texts in brackets,
then an optional call number (CP30, CP50):

```text
path     = element { "." element }
element  = name { "[" text "]" } [ ":" number ]
number   = digit { digit }
digit    = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9"
```

1. **Name** (CP30). A `str` for which `str.isidentifier()` is true and that is in NFKC form
   (`unicodedata.is_normalized("NFKC", name)`). Examples: `pipe`, `transformer_2`, `_legacy_pipe`, `é`.
   1. Reason for the NFKC form: Python converts each identifier in source code to the NFKC form, and `getattr` does
      not convert its argument. A name in another form, for example `ﬁlter` with the ligature `ﬁ`, thus cannot
      reach an attribute that source code defines (CP30).
2. **Text in brackets** (CP30). It is not empty, and each of its characters is `-` or a character `c` for which
   `("_" + c).isidentifier()` is true. Examples: `[0]`, `[-1]`, `[2-1]`, `[q]`. The text has no NFKC rule, because
   the keys of an `nn.ModuleDict` are strings, which Python does not convert. Section 4.2.2 tells how the rank
   uses the text.
3. **Call number** (CP50, CP60). One or more ASCII digits. Leading zeros are permitted: `:03` selects the same calls
   as `:3`. Other digits, for example `٣`, are an error, although `int()` accepts them.
4. The grammar permits no leading dot, no trailing dot, no empty element and no whitespace (CP30).

### 2.2 Parser

1. `parse_component_path(text: str) -> ComponentPath` reads the text from left to right:
   1. A name is the longest run of characters other than `.`, `[`, `]` and `:`.
   2. A text in brackets ends at the first `]`.
   3. A call number is the longest run of characters after `:` up to the next `.` or the end of the text.

   Then the parser checks each part with the rules of section 2.1.
2. `ComponentPath` is a frozen dataclass with these fields:
   1. `text`: the path as the user wrote it;
   2. `elements`: a tuple of `PathElement`.
3. `PathElement` is a frozen dataclass with these fields:
   1. `name: str`;
   2. `indexes: tuple[str, ...]`: the texts in brackets, as written;
   3. `call_number: int | None`.

   Its property `text` gives the name and the indexes as written, without the call number, for example `blocks[0]`.
4. The parser does not change the text. The case identifier is the path as the user wrote it (CP20). The call
   identifiers keep the names and the indexes as written (section 6.3).

### 2.3 Errors during collection

1. The decorator calls `parse_component_path()` for each key of `components`
   ([test_definition.md](test_definition.md), section 1.9.1.6). These are errors during collection (CP140):
   1. a path that does not follow the grammar or the rules of section 2.1 (CP30, CP50);
   2. a call number that is not a sequence of ASCII digits (CP60);
   3. the call number 0 on the last element (CP60). The counter of the last element is at least 1 when the rank
      checks the selection (CP80.2, section 6.1), so such a path never selects a call.
2. The parser raises `ValueError`. The message gives the requirement ID of the rule, the path and a position, counted from 0:
   1. the position of the first wrong character;
   2. for a rule on a whole part, the position where the part starts: an empty path, a name that is not in NFKC form, an empty name, an empty text in brackets, an empty call number, and the call number 0 on the last element. NFKC can merge characters, for example `e` and U+0301 into `é`, so a name that is not in NFKC form has no single wrong character;
   3. for a `[` without a `]`, the position of the `[`.

   For a name that is not in NFKC form, the message also gives the NFKC form, for example `filter` for `ﬁlter`.
3. The decorator raises its own error with the module and the class, chained with `raise ... from`
   ([test_definition.md](test_definition.md), section 1.9.3).
4. All other path errors need the model. The ranks find them (section 4).

## 3. Elements and calls

### 3.1 Elements

1. An element is a name with all its indexes, for example `blocks[0]` (CP30). The object of an element is the value
   that the rank gets for it (section 4.2).
2. A container that an index selects from is not an element. It has no counter and no call number (CP30). Example:
   in `pipe.transformer.blocks[0]`, the `nn.ModuleList` `blocks` is not an element.
3. An element is callable if `callable(obj)` is true for its object (CP10). The harness uses only this test.
   1. An object whose type has no `__call__` is not callable, also if it has a `forward` attribute. To track the
      method, list a path that ends with `.forward` (CP10).
   2. Every `nn.Module` is callable, also an `nn.ModuleList` and an `nn.ModuleDict`. Such a container has no
      `forward`, so a call of it raises `NotImplementedError`, and working code does not call it. A case whose last
      element is such a container thus usually gets NOT_REACHED (RL80).
4. A tracked element is a callable element of a listed path ([index.md](index.md), section 3.3.3). It has a counter
   (section 6). The rank intercepts the calls of the tracked elements of the paths without a path error (CP85).
5. The last element of a path must be callable, and only a callable element can have a call number (CP50).
   Otherwise the path has a path error (section 4.2).

### 3.2 Calls

A call of a tracked element follows one of two rules (CP15):

1. **Object rule.** A call is an invocation `obj(...)` of the object of the element, through any reference. A direct
   call `m.forward(...)` of an `nn.Module` `m` is not a call of `m`.
2. **Attribute rule.** A call is a call that reads the attribute of the element on its owner object, for example
   `self.vae.decode(...)`. A call through a reference that code saved before the interception, or through the class
   (for example `Cls.forward(self, ...)`), is not a call of the element.

The **owner object** of an element under the attribute rule (CP15):

1. If the object of the element is a bound method (`isinstance(obj, types.MethodType)`), the owner is `obj.__self__`.
2. Otherwise, the owner is the object of the element before it in the path, or the runner model object for the first
   element.

Examples:

1. `pipe.vae.decode` in the configurations of [index.md](index.md), section 2.2.3. In `xFuserModel.initialize()`,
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

1. An `nn.Module`: the object rule, with hooks (section 5.2).
2. Another object whose class the rank can swap (section 5.3), for example a pipeline or an attention processor: the
   object rule, with a class swap.
3. Otherwise, if the element ends with a name and not with an index: the attribute rule, with an attribute wrapper
   (section 5.4). Plain functions, bound methods, builtin functions and `functools.partial` objects get this rule.
   Python cannot make a subclass of `function`, `method` or `builtin_function_or_method`, and a `functools.partial`
   object refuses the assignment of `__class__`.
4. Otherwise, no rule applies, and the path has a path error (CP15). Example: `funcs[0]`, where `funcs` is a list of
   functions.

The rank tests items 2 and 3 during the path checks with a change that it undoes at once (CP15, section 4.2.4).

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
2. Each tracked element has one parent for all paths without a path error (CP80.5). Section 4.3 checks this.
3. The children of an element are the tracked elements whose parent it is, in the paths without a path error (CP80).
   A call of an element sets the counters of its children, of their children, and so on, to 0 (section 6.1).

## 4. Path checks at the rank

### 4.1 Input, stages and result

1. At the start of phase=run, before it intercepts calls, the rank calls `resolve_paths(root, case_ids)` of
   `harness/call_tracking.py` (RL60, CP85):
   1. `root` is the runner model object, `runner.model`, set in
      [runner.py:97](../../../xfuser/runner.py#L97-L97) (CP40);
   2. `case_ids` are the case identifiers of the cases that the rank must run (TD110), in the order of `components`
      ([test_definition.md](test_definition.md), section 2.2.4).
2. The function runs three stages. A path with a path error does not go into the later stages:
   1. the rules of the elements (section 4.2; CP15, CP30-CP50, CP140);
   2. the parents (section 4.3; CP80.5);
   3. the overlap (section 4.4; CP120).
3. The result is a `PathResolution`:
   1. `errors`: a mapping from the case identifier to the reason, for each case with a path error. The rank writes
      `status=UNRESOLVABLE_PATH case=<case_id> reason=<reason>` for each of them (CP140, HLS17 row 18). Such a case
      gets no interception and no NOT_REACHED (RL60).
   2. The resolved paths without a path error, with the objects, the rules, the owner objects and the parents of
      their elements. `CallTracker` uses them (section 5).
   3. The subclass table of section 5.3.2.5: a private object of `harness/call_tracking.py` that `resolve_paths()`
      creates. Its keys are `id(cls)` of the original classes, and it keeps a strong reference to each class, so that
      Python cannot give the `id` of a class to another object while the table lives. `CallTracker` takes the table
      from the `PathResolution`. The module keeps no table at module level. Reason: `resolve_paths()` needs the
      subclass for the class swap test (section 4.2.4.2) before the rank creates `CallTracker` (section 5.1.1).
4. The checks see only the selected cases. Thus the result of stages 2 and 3 can depend on the selection: a path can
   be valid when it is the only selected path, and have a path error when an earlier path of `components` is also
   selected. The user is responsible for the selection (HL15).
5. A path must resolve in A and in B (CP140). A and B check their paths separately, so a path can have a path error in
   only one of them. The case then cannot pass (HLS17 row 18, IB10.6).
6. An exception in `resolve_paths()` that is not a path error, for example from an undo of section 4.2.4, ends
   the rank. This is a crash (IA80).

### 4.2 Stage 1: elements

For each path, the rank goes through the elements from left to right. At the start, the previous object is the runner
model object. For each element:

1. **Name.** `obj = getattr(previous, name)`. An exception of `getattr` is a path error. If the first element holds
   `None`, the path has a path error (CP40). Example: `refiner_pipe` of the LingBot-Video runner without
   `--task refine`
   ([lingbot_video.py:192-195](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L192-L195)).
2. **Each text in brackets.**
   1. If `obj` is an `nn.ModuleDict`, `obj = obj[text]`: the text is the key, also when it has only digits. Example:
      the keys `str(i)` in
      [bridge.py:176-190](../../../xfuser/model_executor/models/customized/prism/bridge.py#L176-L190).
   2. Otherwise, the text must match `-?[0-9]+`, and `obj = obj[int(text)]`. This is Python indexing, so a negative
      number counts from the end.
   3. A text that is not an integer on another object, or an exception of the indexing, is a path error. Other
      mappings, for example a `dict` with `str` keys, cannot be indexed with a key: CP30 defines `[key]` only for an
      `nn.ModuleDict`.
3. **Callable.** If the element is the last element, or if it has a call number, `callable(obj)` must be true (CP10,
   CP50). Otherwise the path has a path error.
4. **Rule.** For a callable element, the rank finds the rule (section 3.2):
   1. If `isinstance(obj, torch.nn.Module)` is true: the object rule with hooks. The rank does not test the hooks.
   2. Otherwise, the class swap test: the rank gets the subclass of `type(obj)` (section 5.3.2), sets
      `obj.__class__` to it, and then sets `obj.__class__` back to the original class. If the subclass cannot be made,
      or if the assignment raises an exception, the object rule does not apply (CP85.2.3).
   3. Otherwise, if the element ends with a name, the attribute test (CP15, CP85.3):
      1. The rank finds the owner object (section 3.2). The owner refuses the wrapper, and the test ends, if
         `vars(owner)` raises `TypeError`, or if the first class in `type(owner).__mro__` whose `__dict__` has the key
         `name` holds there an object whose type has `__set__` or `__delete__`, for example a property or a slot.
      2. It notes whether `vars(owner)` has the key `name`, and its value.
      3. It calls `setattr(owner, name, wrapper)` with a test wrapper made as in section 5.4. Then it notes whether
         `vars(owner)` holds the wrapper under the key `name`.
      4. It reads `getattr(previous, name)`: through the path, on the object before the element (CP15).
      5. If `vars(owner)` has another state under the key `name` than noted in item 2, it restores that state: it
         calls `setattr(owner, name, <noted value>)`, or `delattr(owner, name)` if there was no key. It does not
         assign to `vars(owner)`, because `vars()` of a class, for example the owner of a classmethod, is read-only.
         Because item 1 found no such object on the class, both calls change only `vars(owner)`. If `setattr` raised
         before it changed `vars(owner)`, there is nothing to undo.
      6. The attribute rule applies if `setattr` did not raise, `vars(owner)` held the wrapper, and the read returned
         the test wrapper itself (`is`).
   4. Otherwise, no rule applies, and the path has a path error (CP15). The reason gives the result of each test.
5. The object of the element is the previous object for the next element.

**Reason for the read through the path** (CP15). If the read through the path does not return the wrapper, the wrapper
is not where the path leads, and calls that read the attribute as the path names it do not reach the wrapper. A read
on the owner object cannot show this. Probes in Python 3.12 showed two such cases:

1. A bound method whose `__self__` is a class, for example a classmethod: the wrapper goes to the class, and the read
   through the path returns a new bound method.
2. A bound method that code stored on another object than its `__self__`, for example `holder.cb = other.method`:
   the wrapper goes to `other.cb`, which no call reads. A bound method that code stored under another name on its
   `__self__`, for example `holder.cb = holder.method`, passes the read: the wrapper goes to `holder.cb`.

With the read through the path, both cases get a path error with a clear reason.

### 4.3 Stage 2: parents

1. The rank goes through the paths that passed stage 1 in the order of `components` (CP80.5).
2. In each path, it goes through the tracked elements from left to right and computes the parent of each element
   (section 3.4). "None" is also a parent: the first element has the parent none. The rank compares elements by their
   identity (section 3.3).
3. If an earlier path, or an earlier position in the same path, fixed another parent for an element, the path has a
   path error. The reason names the element and the path that fixed the other parent, and says that another
   configuration can test the path (CP80.5). Examples:
   1. In the LTX-2.3 runner, after `pipe.transformer:1`, the path `second_pipe.transformer:2` has this error, because
      the transformer already has the parent `pipe` (CP120).
   2. After `a.f`, the path `pipe.a.f` has this error if `a` is callable and the runner model object and `pipe` hold
      the same object `a`: `a` already has the parent none. Without this error, each call of `pipe` would set the
      counter of `a` to 0, and the call identifiers of `a.f` could repeat (CP80.5, rationale).
   3. `pipe.a.b.a`, where the element `b` is not callable and holds a reference back to `a`, has this error in itself:
      the first `a` has the parent `pipe`, and the second `a` has the parent `a`.
4. Otherwise, the path fixes the parents of its elements that have no fixed parent yet.
5. A path with a path error of this stage fixes no parent (CP80.5). Reason: such a path gets no interception, and the
   children of an element come only from the paths without a path error (CP80). Its parents thus would only block
   later paths.
6. A path that passes this stage keeps the parents that it fixed, also if stage 3 gives it a path error (CP80.5).
7. Thus each tracked element has one parent. When a path fixes the parent of an element, the parent of that parent is
   already fixed, by an earlier path or at an earlier position of the same path. Thus the parents form no cycle, and
   the resets of section 6.1 end.
8. Consequence: a path error of stage 1 in an earlier path can change which later paths are valid, also differently
   in A and in B. This is a limitation of version 1 (CP80.5).

### 4.4 Stage 3: overlap

1. The rank groups the paths that passed stage 2 by the identity of their last element (CP120).
2. After stage 2, the paths of one group have the same tracked elements in the same order, because each tracked
   element has one parent.
3. Two paths of a group are disjoint if one tracked element has a call number in both paths and the two numbers
   differ. Otherwise they overlap (CP120).
4. Each path that overlaps another path of its group has a path error. The reason names all paths that it overlaps
   (CP120).
5. Examples:
   1. Disjoint: `pipe.transformer:1` and `pipe.transformer:2`; `pipe:1.transformer:1` and `pipe:2.transformer:1`;
      `pipe.transformer.blocks[0]:1` and `pipe.transformer.blocks[-40]:2` in a list of 40 blocks.
   2. Overlapping: `pipe.transformer.blocks[0]` and `pipe.transformer.blocks[-40]` in a list of 40 blocks;
      `pipe.transformer.blocks[0]:1` and `pipe.transformer:1.blocks[0]`, because both select the first call of the
      block during the first call of the transformer; `pipe.vae:0.decode` and `pipe.vae.decode`; `pipe.transformer:3`
      and `pipe.transformer:03`.
6. Thus each call of an element matches at most one case (section 6.2).

### 4.5 List of path errors

Each reason starts with the requirement ID and names the element as the path writes it.

| Stage | Path error | Requirement |
|---|---|---|
| 1 | `getattr` raises, for example because the attribute does not exist | CP140 |
| 1 | The first element holds `None` | CP40 |
| 1 | A text in brackets is not an integer, and the object is not an `nn.ModuleDict`; or the indexing raises | CP30, CP140 |
| 1 | The last element is not callable | CP50 |
| 1 | An element with a call number is not callable | CP50 |
| 1 | Neither the object rule nor the attribute rule applies to a tracked element | CP15, CP85.3 |
| 2 | A tracked element has another parent than in an earlier path | CP80.5 |
| 3 | The path overlaps another path of the same component | CP120 |

## 5. Interception

### 5.1 Installation and lifetime

1. After the rank writes the UNRESOLVABLE_PATH records, it creates `CallTracker(resolution, observer)`. The tracker
   installs one interception for each tracked element of the paths without a path error (CP85), with the mechanism of
   the rule of the element (sections 5.2-5.4). It also makes the tables of section 6.
2. The rank intercepts after the loading, because xDiT sets the classes of some pipelines and installs some wrappers
   during the loading (CP85). The `decode` wrappers of section 3.2 are an example: the harness wrapper is installed
   after them, so the xDiT wrappers run inside the captured call.
3. **Counting.** The interceptions update counters and report calls only inside `with tracker.counting():`. The rank
   uses this context around the run of the runner, and nowhere else ([instance_a.md](instance_a.md)). Outside the
   context, the hooks return at once, and the class swap and the attribute wrapper only call the original. Thus the
   counters are 0 before the run, and the replays do not count (CP80.1, CP85).
4. The interceptions stay installed until the rank ends. Reason: code can wrap an attribute again after the
   installation, and then the harness wrapper is a part of a chain. A removal could break this chain
   ([future_work/index.md](future_work/index.md), section 2.23).
5. If torch raises an exception during the registration of a hook, the rank ends. This is a crash (IA80), not a path
   error, because CP15 has no test for hooks.
6. **One thread.** The counters have no lock. Assumption (not verified): xDiT calls the components from one thread.
   A search for `threading.Thread`, `ThreadPoolExecutor` and `concurrent.futures` in `xfuser/` finds only a file
   prefetch during the loading
   ([meta_load.py:1640](../../../xfuser/model_executor/models/runner_models/loading/meta_load.py#L1640-L1640)) and a
   watchdog of SDMA ([transport.py:419](../../../xfuser/core/distributed/sdma/transport.py#L419-L419)).

### 5.2 Modules: hooks (CP85.1)

1. The tracker registers on the module:
   1. a forward pre-hook with `prepend=True, with_kwargs=True`;
   2. a forward hook with `with_kwargs=True, always_call=True`.
2. The pre-hook starts the call (section 5.5). It runs before the pre-hooks that code registered earlier on the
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
   `None` as its token (section 5.5). The forward hook checks if the stack is empty and returns immediately if so
   (guarding against an unmatched invocation when a `_global_forward_pre_hook` or a later `prepend=True` pre-hook raises before
   our pre-hook pushes), and otherwise pops the entry. A call in which such a pre-hook raises has no start: no counter
   counts it, and the counters of its descendants are not reset (CP80.2, HL70). The forward hook finds its entry also
   when the start of the call raises, because torch then also calls the forward hook (item 4). Calls of one module
   are properly nested in one thread, so the stack pairs each forward hook with its pre-hook.
4. torch calls an `always_call` forward hook also when the call raises: inside its `except Exception:` block, with
   the output `None` ([module.py:1791](../../../../../venv/lib/python3.12/site-packages/torch/nn/modules/module.py#L1791-L1791),
   [module.py:1883-1914](../../../../../venv/lib/python3.12/site-packages/torch/nn/modules/module.py#L1883-L1914),
   torch 2.13). The forward hook decides that the call raised only if `sys.exc_info()` returns another exception
   than the one in the entry. Reason: code can call a module while it handles another exception (CP85.1.2).
5. When the call raised, the forward hook must not raise, because torch turns an exception of the hook into a warning
   in that case (CP85.1.3). When the call returned, the forward hook raises again the exception of `call_ended()`, if
   there is one (section 5.5). torch then gives it to the caller.
6. **Limitation.** If a module raises again the exception that its caller handles, `sys.exc_info()` returns the same
   exception before and after the call. The forward hook then decides that the call returned with the output `None`,
   and the capture records a wrong output. Similarly, if an earlier pre-hook fails during a recursive call of the same
   module (or after a caught non-`Exception` `BaseException` leaked an unpopped entry on the stack), the forward hook
   can pop the wrong call's entry. These are limitations of version 1 (HL70).
7. **Copies of the module.** `copy.copy()` and `copy.deepcopy()` of a module keep its hooks, so a call of a copy runs
   the hooks of the tracker, with the copy as their `module` argument
   ([module-copy-keeps-hooks.md](_facts/module-copy-keeps-hooks.md)). A copy is not the object of the element (CP15),
   and it shares the stack of section 5.2.3 with the module. Thus both hooks return at once, before they use the
   stack, if their `module` argument is not the module on which the tracker registered them. This also covers a
   shallow copy that code made before the registration: it shares the hook dictionaries, so its hooks also run for the
   module.

### 5.3 Other objects of the object rule: class swap (CP85.2)

1. The tracker sets the class of the object to a subclass of its class: `obj.__class__ = <subclass>`.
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
      attention processor or to `scheduler.step`. If the first `__call__` in `cls.__mro__` is a plain function, the
      override is a function made with `functools.wraps(cls.__call__)`. Otherwise, for example for a static method, a
      class method or a callable object without `__get__`, the override is a descriptor. Reason: Python then binds the
      original `__call__` with the `__get__` of its type, which can pass the object or not, or calls it without the
      object if its type has no `__get__`, so an override that always passes the object breaks it
      ([class-swap-call-descriptors.md](_facts/class-swap-call-descriptors.md)). A read of the descriptor on a class
      gives what a read of `__call__` on `cls` gives. A read on an object binds the original `__call__` as Python does,
      with `type(<original>).__get__(<original>, obj, cls)` if that exists, and gives a new function that holds the
      object as the identity of the element (section 5.3.3), also where the bound original is the same for all
      objects. The function has the bound original as its `__wrapped__`, which `inspect.signature` follows, and it
      copies no other attribute of the bound original. Reason: `functools.wraps` would copy names that a function can
      refuse, for example a `__name__` that is not a `str`, and the `__signature__` of the function of a bound method,
      which holds the receiver ([wraps-metadata-pitfalls.md](_facts/wraps-metadata-pitfalls.md));
   5. is made once for each original class (CP85.2.2). The table of the `PathResolution` (section 4.1.3.3) maps the
      original class to the subclass. It also notes each class for which the subclass cannot be made.
3. The override calls the original `__call__` as Python calls it without the class swap:
   `cls.__call__(self, *args, **kwargs)` for a plain function, and otherwise the bound original `__call__` of section
   5.3.2.4. It does only this if counting is off, or if the tracker did not intercept `self`. Example of the second case: `copy.copy()` of an intercepted object
   gives a new object with the subclass.
4. Otherwise, the override starts the call (section 5.5), calls the original `__call__` inside
   `try: ... except Exception:`, ends the call, and then raises the exception of the call again or returns the result.
5. Modules do not get a class swap. Reason: code that checks the exact class, or that uses the class as a key, could
   then take another branch than in production, in A and in B alike (CP85, rationale).

### 5.4 Attribute rule: attribute wrapper (CP85.3)

1. The original value is the object of the element that stage 1 got (section 4.2). For `pipe.vae.decode` in the
   configurations of [index.md](index.md), section 2.2.3, this is the xDiT function `decode_guard`.
2. The wrapper is a function made with `functools.wraps(<original value>)`, so that `inspect.signature` gives the
   signature of the original value (CP85.3). It keeps no `__signature__` that `functools.wraps` copies. Reason: for a
   bound method, this is the `__signature__` of its function, which holds `self`, and `inspect.signature` stops at it
   before it follows `__wrapped__` ([wraps-metadata-pitfalls.md](_facts/wraps-metadata-pitfalls.md)). The tracker sets
   the wrapper with `setattr(owner, name, wrapper)`.
3. If counting is off, the wrapper only calls the original value. Otherwise, it works as the override of section 5.3.4.
4. A call through a reference that code saved before the installation does not count (CP15). Example: the
   initialization of xDiT saves `original_decode = vae.decode`
   ([vae_manager.py:171](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L171-L171)) and calls it
   from its own wrapper. This call runs inside the harness wrapper, but it is not a separate call.

### 5.5 Contract with the observer

The tracker reports the selected calls to an observer, which the rank gives to `CallTracker`. In the harness, the
observer is the capture of the rank ([instance_a.md](instance_a.md)). The observer follows this `typing.Protocol`:

```python
class CallObserver(Protocol):
    def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) -> object: ...
    def call_ended(self, token: object, result: object, exception: Exception | None) -> None: ...
```

1. At each call of a tracked element with counting on, the interception first updates the counters (section 6.1).
   Then it checks the selection (section 6.2). Only for a selected call, it calls `call_started()` with the case
   identifier, the call identifier and the arguments of the call, and keeps the token that it returns.
2. `args` and `kwargs` are the arguments of the call: for a module, the values that the pre-hook gets (section 5.2.2);
   for the class swap, the arguments of `obj(...)` without `self`; for the attribute wrapper, the arguments of the
   wrapper.
3. The interception calls `call_ended()` exactly once for each `call_started()`: when the call returns, with the
   return value as `result` and `None` as `exception`; when the call raises, with `None` as `result` and the
   exception. For a module, `result` and `exception` are the values at the forward hook of the tracker (section
   5.2.2).
4. `call_started()` must not raise. The capture records its own problems as statuses (RL60). `call_started()` can end
   the rank (RL65.3).
5. `call_ended()` must not raise when the call raised. When the call returned, an exception of `call_ended()`, for
   example from the device synchronization of RL65.1, becomes the exception of the call: the interception raises it
   to the caller (CP85.1.3, RL60). `call_ended()` can also end the rank (RL65.2).
6. The three mechanisms handle only `Exception`, as torch does for an `always_call` hook. Another exception, for
   example `KeyboardInterrupt`, passes without `call_ended()`. It usually ends the rank. If code catches it, the call
   stays open, and the case cannot pass (HLS17, row 1).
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
   (CP85.6, HLS30). Rank 0 also prints the records to the console. [files.md](files.md) gives the format of the
   records.
3. Example: the configuration `wan2_2.default.gfx950` of [test_definition.md](test_definition.md), section 2.1, gets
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
3. attribute wrapper: the original value of section 5.4, not the attribute. Reason: code can wrap the attribute again
   after the installation, and then the attribute holds another wrapper
   ([future_work/index.md](future_work/index.md), section 2.23).

Counting is off during the replays, so the interceptions only call the original (section 5.1.3).

## 6. Counters, selection and call identifiers

### 6.1 Counters

1. Each tracked element of the paths without a path error has one counter for all paths (CP80). The counter is 0
   before the run. Only the calls with counting on change it (CP80.1).
2. At a call of an element, the interception (CP80.2):
   1. adds 1 to the counter of the element;
   2. sets the counters of its children, of their children, and so on, to 0 (section 3.4);
   3. then checks the selection (section 6.2).
3. Thus the first call has the number 1. The counter of an element is 0 while the element was not called since the
   last call of its parent (CP80.3, CP60).
4. Every call counts, whatever code makes it (CP80.4, CP110, section 7). A call during an open call of the same
   element counts like any other call.

### 6.2 Selection

1. A call of an element E is selected by a case C if both conditions are true (CP90):
   1. E is the last element of the path of C;
   2. for each tracked element of the path of C that has a call number, the counter of that element is equal to the
      call number.

   An element without a call number accepts any value of its counter (CP50).
2. The tracker keeps, for each element, the cases whose last element it is. At most one of them selects a call
   (section 4.4.6). If two cases select one call, the tracker has a defect: it raises an exception. The
   exception passes through the code that calls the element, so it usually ends the rank as a crash (IA80).
3. A path without call numbers selects all calls of its last element. Its case checks every call, and it fails if one
   call fails (CP50).
4. Examples with the configurations of [index.md](index.md), section 2.2.3, where `pipe.transformer` has 4 calls and
   `pipe.transformer_2` has 6 calls ([test_definition.md](test_definition.md), section 3.3):
   1. `pipe.transformer_2:5` selects the fifth call of `transformer_2`;
   2. `pipe.transformer:3.blocks[0]` selects the calls of block 0 during the third call of the transformer;
   3. `pipe.vae:0.decode` selects the calls of `decode` while the counter of `vae` is 0 (CP60, CP130). A search for
      `self.vae(` and `vae(` in the Wan pipelines of xDiT and of diffusers, in `wan.py` and in `vae_manager.py` finds no
      call of `vae` itself, so these are expected to be all calls of `decode`.

### 6.3 Call identifiers

1. The call identifier of a selected call is the path of its case in which each tracked element carries the value of
   its counter at the time of the call, after the update of section 6.1.2 (CP100). Elements that are not
   callable carry no number. The names and the indexes stay as the path writes them. Examples:
   1. `pipe:1.transformer:3.blocks[0]:1`: the first call of block 0 during the third call of the transformer during
      the first call of `pipe`;
   2. `pipe:1.vae:0.decode:1`: the first call of `decode`, when the run never called `vae` itself (CP100, CP130);
   3. `pipe:1.scheduler.step:7`: the seventh call of `step` during the first call of `pipe`. The scheduler is not
      callable, so it carries no number.
2. A call identifier is unique in a run. Along the tracked elements of one path, the tuple of the counters only grows
   in lexicographic order, because a call of an element resets only the counters of the elements after it on the
   same paths (CP80.5, rationale). Two cases on one element with disjoint call numbers give different identifiers.
3. A and B give the same identifiers when they make the same calls in the same order (CP100).
4. A call identifier selects exactly its call when it is used as a path, because each tracked element in it has a call
   number. Thus the user can copy a call identifier from a report into `components`.
5. The call identifier goes into the rank logs as `call=` (RL10), and into the names of the data files, encoded with
   FD40 (TD75).

## 7. Calls from any code

1. A path tells only how to reach the component. It does not describe the call stack, and the harness does not use it
   to find the call stack (CP70). Each path addresses one component: the component that the path reaches without its
   call numbers.
2. The harness does not check which code makes a call (CP110). Calls from another pipeline, from the runner, or from
   any other code count and are tested like all other calls. Examples:
   1. **Several calls of a pipeline.** The distilled LTX-2.5 runner calls `self.pipe(...)` for stage 1
      ([ltx.py:639](../../../xfuser/model_executor/models/runner_models/ltx.py#L639-L639)) and for stage 2
      ([ltx.py:666](../../../xfuser/model_executor/models/runner_models/ltx.py#L666-L666)). The identifiers of the
      calls in stage 2 start with `pipe:2`. In batched mode (`batch_size` is set), the run loop runs the pipeline code
      of the runner once for each batch
      ([base_model.py:1475-1476](../../../xfuser/model_executor/models/runner_models/base_model.py#L1475-L1476),
      [base_model.py:1520](../../../xfuser/model_executor/models/runner_models/base_model.py#L1520-L1520)).
   2. **Direct calls of the runner.** After the pipeline calls, the LTX-2.5 runners call
      `self.pipe.audio_vae.decode(...)`
      ([ltx.py:706](../../../xfuser/model_executor/models/runner_models/ltx.py#L706-L706)). The counter of `pipe` keeps
      the value of the last pipeline call, so in the distilled runner the identifiers of these calls start with
      `pipe:2`, although `pipe` does not make them.
   3. **Shared objects.** The LTX-2.3 runner builds `second_pipe` with the transformer of `pipe`
      ([ltx.py:126-136](../../../xfuser/model_executor/models/runner_models/ltx.py#L126-L136)) and `upsample_pipe`
      with the `vae` of `pipe` ([ltx.py:151](../../../xfuser/model_executor/models/runner_models/ltx.py#L151-L151)).
      With `--task refine`, the LingBot-Video runner gives the `vae` and the `text_encoder` of `pipe` to
      `refiner_pipe`
      ([lingbot_video.py:217-223](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L217-L223)),
      and it calls `vae.encode(...)` on this VAE between the two pipeline calls
      ([lingbot_video.py:410](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L410-L410)). A
      configuration can list a shared object through one parent only (section 4.3), and its counter counts the calls
      of all pipelines.
3. The results stay valid. Each such call is a real call with its real inputs, and B makes the same calls with the
   same identifiers. Only the identifier can mislead.
4. The user must know which code calls a listed object, and must choose the paths and the call numbers to match.
5. If code calls `m.forward(...)` directly, the case on the module `m` does not see the call (section 3.2). A path
   that ends with `.forward` sees it (CP10).
6. Code can remove or replace an interception during the run, for example with an assignment to the attribute that
   holds a component, or to `__class__`. The later calls of the element are then missing, and no record names the
   cause. The case gets NOT_REACHED or misses some calls. If this happens on some ranks only, the calls that only the
   other ranks dump get CASE_CALLS_MISMATCH (RL80). If it happens in B only, the missing calls that A dumped get
   CALL_A_NOT_FOUND in B, unless the case has a case-level status (RL80). If it happens in A only, the calls of the final
   replay list of B that some rank of A did not dump get CALL_A_NOT_APPROPRIATE in B when their fidelity check ends (RL100).
7. [future_work/index.md](future_work/index.md), section 2.15, describes the limitation of items 2-4 and a solution.
   Section 2.23 describes a detection of the lost interceptions of item 6.

## 8. Case identifiers and test case IDs

1. The case identifier is the path as the user wrote it, that is the key of `components` (CP20). Each path is
   exactly one case.
2. The test case ID is `<configuration_name>/<case_part>`, where `<case_part>` is the path encoded with PI50
   (CP150). `tstcase_id()` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) makes it.
   1. A path with only ASCII characters does not change (PI50), so `-k` can select it as the path writes it.
   2. A path with other characters is selected by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`
      (PI50).

   [pytest_integration.md](pytest_integration.md) describes the test case IDs and the selection.
3. In file names, the case identifier and the call identifier are encoded with FD40 (`path_id_to_file_part()` of
   Appendix A). A metrics file name longer than 255 bytes is an error during collection, and a data file name longer
   than 255 bytes makes the call UNSUPPORTED (FD40, RL60). A character that is not ASCII takes 6 to 12 bytes in an
   encoded name.
