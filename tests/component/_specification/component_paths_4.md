# Component paths

See [component_paths.md](component_paths.md)

## 4. Path checks at the rank

### 4.1 Input, stages and result

1. At the start of phase=run, before it intercepts calls, the rank calls `resolve_paths(root, case_ids)` of
   `harness/call_tracking.py` ([requirements_RL.md](requirements_RL.md): RL60, [requirements_CP.md](requirements_CP.md): CP85):
   1. `root` is the runner model object, `runner.model`, set in
      [runner.py:97](../../../xfuser/runner.py#L97-L97) (CP40);
   2. `case_ids` are the case identifiers of the cases that the rank must run ([requirements_TD.md](requirements_TD.md): TD110), in the order of `components`
      ([test_definition_2_2.md](test_definition_2_2.md): 2.2.4).
2. The function runs three stages. A path with a path error does not go into the later stages:
   1. the rules of the elements (item: 4.2; CP15, CP30-CP50, CP140);
   2. the parents (item: 4.3; CP80.5);
   3. the overlap (item: 4.4; CP120).
3. The result is a `PathResolution`:
   1. `errors`: a mapping from the case identifier to the reason, for each case with a path error. The rank writes
      `status=UNRESOLVABLE_PATH case=<case_id> reason=<reason>` for each of them (CP140, [requirements_HLS.md](requirements_HLS.md): HLS17.18). Such a case
      gets no interception and no NOT_REACHED (RL60).
   2. The resolved paths without a path error, with the objects, the rules, the owner objects and the parents of
      their elements. An element that is not callable has only its object. `CallTracker` uses them ([component_paths_5.md](component_paths_5.md): 5).
   3. The subclass table of component_paths_5.md: 5.3.2.5: a private object of `harness/call_tracking.py` that `resolve_paths()`
      creates. Its keys are `id(cls)` of the original classes, and it keeps a strong reference to each class, so that
      Python cannot give the `id` of a class to another object while the table lives. `CallTracker` takes the table
      from the `PathResolution`. The module keeps no table at module level. Reason: `resolve_paths()` needs the
      subclass for the class swap test (item: 4.2.4.2) before the rank creates `CallTracker` (component_paths_5.md: 5.1.1).
4. The checks see only the selected cases. Thus the result of stages 2 and 3 can depend on the selection: a path can
   be valid when it is the only selected path, and have a path error when an earlier path of `components` is also
   selected. The user is responsible for the selection ([requirements_HL.md](requirements_HL.md): HL15).
5. A path must resolve in A and in B (CP140). A and B check their paths separately, so a path can have a path error in
   only one of them. The case then cannot pass (HLS17.18, [requirements_IB.md](requirements_IB.md): IB10.6).
6. An exception in `resolve_paths()` that is not a path error, for example from an undo of item: 4.2.4, ends
   the rank. This is a crash ([requirements_IA.md](requirements_IA.md): IA80).

### 4.2 Stage 1: elements

For each path, the rank goes through the elements from left to right. At the start, the previous object is the runner
model object. For each element:

1. **Name.** `obj = getattr(previous, name)`. An exception of `getattr` is a path error. If the first element holds
   `None`, the path has a path error (CP40). Example: `refiner_pipe` of the LingBot-Video runner without
   `--task refine`
   ([lingbot_video.py:192-195](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L192-L195)).
2. **Each text in brackets.**
   1. If the class of `obj` is a subclass of `nn.ModuleDict` (`issubclass(type(obj), torch.nn.ModuleDict)`), `obj = obj[text]`: the text is the key, also when it has only digits. Example:
      the keys `str(i)` in
      [bridge.py:176-190](../../../xfuser/model_executor/models/customized/prism/bridge.py#L176-L190). `isinstance()` is not used, because it also reads the `__class__` that the object gives, which can name another class or raise ([moduledict-proxy-index.md](_facts/moduledict-proxy-index.md)).
   2. Otherwise, the text must match `-?[0-9]+`, and `obj = obj[int(text)]`. This is Python indexing, so a negative
      number counts from the end.
   3. A text that is not an integer on another object, or an exception of the indexing, is a path error. Other
      mappings, for example a `dict` with `str` keys, cannot be indexed with a key: CP30 defines `[key]` only for an
      `nn.ModuleDict`.
3. **Callable.** If the element is the last element, or if it has a call number, `callable(obj)` must be true (CP10,
   CP50). Otherwise the path has a path error.
4. **Rule.** For a callable element, the rank finds the rule ([component_paths_3.md](component_paths_3.md): 3.2):
   1. If the class of `obj` is a subclass of `torch.nn.Module` (`issubclass(type(obj), torch.nn.Module)`): the object rule with hooks. The rank does not test the hooks. `isinstance()` is not used, because it also accepts an object whose class only gives a module class as its `__class__`, and the hooks then do not get the calls of this object ([module-proxy-misses-hooks.md](_facts/module-proxy-misses-hooks.md)).
   2. Otherwise, the class swap test: the rank gets the subclass of `type(obj)` (component_paths_5.md: 5.3.2), sets the class of `obj` to it with the class setter (component_paths_5.md: 5.1.8), and then sets it back to the original class in the same way. If the subclass cannot be made (component_paths_5.md: 5.3.2.6),
      or if the assignment raises an exception, the object rule does not apply (CP85.2.3).
   3. Otherwise, if the element ends with a name, the attribute test (CP15, CP85.3):
      1. The rank finds the owner object (component_paths_3.md: 3.2) and its *instance dictionary*, the dictionary into which the base setter writes. For a class, this is the namespace of the class. For another object, it is the dictionary that the built-in descriptor `__dict__` gives: the first class in the method resolution order (MRO) of `type(owner)` that defines `__dict__` must define it with an object of the type `types.GetSetDescriptorType` or `types.MemberDescriptorType` whose `__name__` is `__dict__`. The rank compares the type with `is`, because `==` and `in` run an `__eq__` of the metaclass of the type, which can accept a descriptor of Python code ([dict-type-equality.md](_facts/dict-type-equality.md)). The descriptor of a slot has the same type but another name, and a class can define its `__dict__` with it ([dict-slot-alias-hides-writes.md](_facts/dict-slot-alias-hides-writes.md)). The rank reads the MRO and the class namespaces with the descriptors of `type`, and it reads the instance dictionary with the methods of `dict`, so no code of the owner or of its classes runs, unless a key of the dictionary has its own `__eq__` ([known_limitations.md](known_limitations.md): 50.6). `vars(owner)` is not used, because it runs a `__getattribute__` or a `__dict__` of the class and can give another dictionary; the undo then misses the write ([instance-dict-without-vars.md](_facts/instance-dict-without-vars.md), [hidden-dict-owner-writes.md](_facts/hidden-dict-owner-writes.md)).
         The owner refuses the wrapper, and the test ends before a change, if the rank does not find the instance dictionary, or if the first class in the MRO of `type(owner)` that defines `name` holds there an object whose type defines `__set__` or `__delete__` in its MRO, for example a property or a slot. `hasattr()` is not used, because a metaclass can hide these methods from it ([owner-probe-hidden-writes.md](_facts/owner-probe-hidden-writes.md)).
      2. It notes whether the instance dictionary has the key `name`, and its value.
      3. It writes a test wrapper, made as in component_paths_5.md: 5.4, to the attribute `name` of the owner with the base setter. It always writes the wrapper itself, also where the tracker writes `staticmethod(<wrapper>)` (component_paths_5.md: 5.4.2). Reason: for a class method that the path reads through an object, the read of `staticmethod(<wrapper>)` returns the wrapper, so item: 4.2.4.3.6 would accept a path that needs a path error (item: 4.2."Reason for the read through the path"). Then it notes whether
         the instance dictionary holds the wrapper under the key `name`.
      4. It reads `getattr(previous, name)`: through the path, on the object before the element (CP15), also if the instance dictionary does not hold the wrapper.
      5. If the instance dictionary has another state under the key `name` than noted in item: 4.2.4.3.2, it restores that state: it writes the noted value with the base setter, or deletes the attribute with the base deleter if there was no key. It does not
         write into the dictionary itself, because the namespace of a class, for example the owner of a classmethod, is read-only.
         Because item: 4.2.4.3.1 found no such object on the class, and the base setter and the base deleter run no `__setattr__` or `__delattr__` of the class, both calls change only the instance dictionary. If the write raised
         before it changed the instance dictionary, there is nothing to undo. After the restore, the rank compares the state with the noted state by identity (`is`). Another state is an exception of the undo (item: 4.1.6). Exceptions: known_limitations.md: 50.
      6. The attribute rule applies if the write did not raise, the instance dictionary held the wrapper, and the read returned
         the test wrapper itself (`is`). Otherwise the reason names each of these conditions that failed.
   4. Otherwise, no rule applies, and the path has a path error (CP15). The reason gives the result of each test.
5. The object of the element is the previous object for the next element.

A path with a path error in this stage adds no tracked element to the elements that the paths share (component_paths_3.md: 3.3.2). Reason: its element can have the same identity as an element of a valid path, but another original value, for example if a property gives different methods. The valid path would then get this value.

**Reason for the read through the path** (CP15). If the read through the path does not return the wrapper, the wrapper
is not where the path leads, and calls that read the attribute as the path names it do not reach the wrapper. A read
on the owner object cannot show this. Probes in Python 3.12 showed two such cases:

- A bound method whose `__self__` is a class, for example a classmethod: the wrapper goes to the class, and the read
  through the path returns a new bound method.
- A bound method that code stored on another object than its `__self__`, for example `holder.cb = other.method`:
  the wrapper goes to `other.cb`, which no call reads. A bound method that code stored under another name on its
  `__self__`, for example `holder.cb = holder.method`, passes the read: the wrapper goes to `holder.cb`.

With the read through the path, both cases get a path error with a clear reason.

### 4.3 Stage 2: parents

1. The rank goes through the paths that passed stage 1 in the order of `components` (CP80.5).
2. In each path, it goes through the tracked elements from left to right and computes the parent of each element
   (component_paths_3.md: 3.4). "None" is also a parent: the first element has the parent none. The rank compares elements by their
   identity (component_paths_3.md: 3.3).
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
   the resets of [component_paths_6.md](component_paths_6.md): 6.1 end.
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
6. Thus each call of an element matches at most one case (component_paths_6.md: 6.2).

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
