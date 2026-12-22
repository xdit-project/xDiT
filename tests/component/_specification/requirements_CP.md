# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### Components, paths and calls

**CP10.** The harness tests only components mentioned in an explicit list of component path strings. Each path string defines a component to test and is the path from the runner model object to the callable component or a method. Only the listed components are captured. A listed component must run at least once during pipeline run. A callable component/element is a Python object `obj` such that `True == callable(obj)` (the implementation must use this test). Note that an object whose type has no `__call__` but that has a `forward` attribute isn't considered callable even if PyTorch might use it in a forward pass. Use a path that includes `.forward` as the last element to hook the method itself.

**CP15.** **Calls.** A call of a tracked callable element follows one of two rules:
1. *Object rule:* a call is an invocation `obj(...)` of the object of the element, through any reference. For example, for an `nn.Module` `m`, a direct call `m.forward(...)` is not a call of `m`. A path whose last element is `forward` captures such calls (CP10).
2. *Attribute rule:* a call is a call that reads the attribute of the element on its owner object, for example `vae.decode(...)`. The owner object is `obj.__self__` for a bound method `obj`, the runner model object for the first element, and otherwise the object of the element that precedes it in the path. A call through a reference that code saved earlier, or through the class (for example `Cls.forward(self, ...)`), is not a call of the element.

The object rule applies whenever the harness can intercept every invocation of the object (CP85.1 and CP85.2). Otherwise the attribute rule applies, for example to plain functions, bound methods, builtin functions and `functools.partial` objects. The attribute rule needs an attribute read as the last step of the element, so it does not apply to an element that ends with an index, for example `funcs[0]`. It also does not apply if the owner object refuses the assignment of the wrapper (CP85.3), or if a read of the attribute on the object that precedes the element in the path (the runner model object for the first element) then does not return the wrapper. A path that has a tracked callable element to which neither rule applies is a path error (CP140). The rank tests this during the path checks ([requirements_RL.md](requirements_RL.md): RL60): for CP85.2 and CP85.3, it tries the change and undoes it at once, so that only the elements of the paths without a path error get an interception.
*Rationale for the attribute rule:* the harness cannot intercept every invocation of an object of these kinds, because their classes cannot be changed and they have no hook API. It can intercept only the calls that read the object from the attribute.
*Rationale for calls through the class:* to intercept them, the harness would have to patch the function on the class. That changes the behavior of all instances of the class, and the result is generally unpredictable.
*Rationale for the read through the path:* if the read through the path does not return the wrapper, the wrapper is not where the path leads, and calls that read the attribute as the path names it do not reach the wrapper. A read on the owner object cannot show this: for a bound method whose `__self__` is a class, it returns the wrapper that replaced the method on the class; for a bound method that code stored on another object than its `__self__`, it returns the wrapper from an attribute that no call reads.

**CP20.** The list is known before the run. The harness makes the test cases from the list only (without a
model) and list's items (component paths) serve as test case identifiers, so there is an exact 1-to-1 relationship between a component path and a test case.

**CP30.** Component path syntax: dots separate the path elements, and `[i]` indexes a container, for example `pipe.transformer.blocks[0].attn1` and `pipe.transformer.blocks[-1]`. A path has no leading dot. A name is a `str` for which `str.isidentifier()` is true and that is in NFKC form (`unicodedata.is_normalized("NFKC", name)`). The text in brackets is not empty, and each of its characters is `-` or a character `c` for which `("_" + c).isidentifier()` is true, for example `[0]`, `[-1]` and `[2-1]`. `[key]` selects an item of an `nn.ModuleDict`. An element is a name with all its indexes, for example `blocks[0]`. A container that an index selects from is not an element, so it has no counter and no call number.
*Rationale for the NFKC form:* Python converts each identifier in source code to the NFKC form, and `getattr` does not convert its argument, so a name in another form cannot reach an attribute that source code defines. The keys of an `nn.ModuleDict` are strings, which Python does not convert, so the text in brackets has no such rule.

**CP40.** The first element names an attribute of the runner model object, for example `pipe`, `second_pipe` or
`refiner_pipe`. The harness does not check that the attribute holds a pipeline. An attribute that holds `None`
is a path error.

**CP50.** A call number follows the element after a colon, for example `pipe.transformer:3.blocks[0]:3`. A path without a call number selects all calls, and its one case checks every call. The case fails if one call fails, and the message names the failing calls. A path whose last element is non-callable is a path error (CP140). A path that puts a call number on a non-callable element is a path error.

**CP60.** Call numbers are not negative. The call number 0 is valid: the counter of an element is 0 while the element was not called since the last call of its nearest tracked ancestor (CP80.3). For example, `pipe.vae:0.decode` selects the `decode` calls made while the counter of `vae` is 0. A call number 0 on the last element of a path never matches, because the counter is incremented before the check (CP80.2). It is an error during collection.
*Rationale for non-negative call numbers:* then the harness can save the tensors of a call at once.

**CP70.** A path only tells how to reach the component. It does not describe the call stack, and the harness
never uses it to recover the call stack. Each path addresses only one component: the component that the path
reaches with its call numbers stripped. Call numbers only select calls of that component.

**CP80.** Each callable element of each listed path gets one global (i.e. same for different
component paths) call counter and a set of references to counters of direct callable descendants
(i.e. callable components that directly follow the element in any
path without a path error, ignoring non-callable components in between). The harness knows at path resolution which elements
are callable and what their path descendants are.
1. The counter is 0 before the pipeline starts and can only be modified during pipeline run (replays are excluded).
2. The element call handler first increments the counter, then walks over its own direct descendant set and
   invokes "reset_counter()" for each of the descendants. Upon getting a "reset_counter()" request, a counter
   sets own call number to 0 and invokes "reset_counter()" on each of counters of its own descendants, so
   counter resetting propagates to each indirect descendant of the original element that started the reset
   chain. Once all descendant counters reset, i.e. counter reset chain finishes, the element makes all other
   checks, for example whether to save the call.
3. So the first call has the number 1. A counter value of 0 means that the element was never called
   since the last call of its parent in some path that was called chronologically the last.
4. Every call (CP15) of the element counts, whatever code makes it.
5. Each tracked element has one parent: the nearest tracked callable element before it in a path, or none if no element before it in the path is callable, for example for the first element. The rank checks the paths of the cases that it runs (RL60) in the order of the list ([requirements_TM.md](requirements_TM.md): TM50), after the checks of CP15, CP30-CP50 and CP140 and before the check of CP120. The first path that contains an element (CP85.4) fixes its parent, also if CP120 later gives that path a path error. A path with a path error of this check fixes no parent. A later path that contains the element with another parent is a path error (CP140). The reason names the element and the earlier path, and says that another configuration can test the path. A path error of CP15, CP30-CP50 or CP140 of an earlier path can thus change which later path is valid, also differently in A and in B; the affected cases then fail (CP140, [requirements_IB.md](requirements_IB.md): IB10.6). This is a limitation of version 1.
   *Rationale:* with one parent for each element, a call of an element resets only counters that follow it on the same paths. The counters along a path thus only grow in lexicographic order, and each call identifier is unique (CP100). With two parents, a call outside a path could reset a counter of the path, and a later call would repeat a call identifier.

**CP85.** **Interception of calls.** After the path checks at the start of phase=run (RL60), the rank intercepts the calls (CP15) of each tracked element of the paths without a path error. It ignores the calls of the replays (CP80.1).
1. An `nn.Module` object (object rule): a forward pre-hook registered with `prepend=True, with_kwargs=True`, and a forward hook registered with `with_kwargs=True, always_call=True`.
   1. The pre-hook thus runs before the pre-hooks of the module that were registered earlier, and saves the inputs before these pre-hooks change them.
   2. The pre-hook stores the exception that `sys.exc_info()` returns at that time, usually none. When the call raises, torch calls the forward hook without the exception object, inside an `except` block. The forward hook thus decides that the call raised only if `sys.exc_info()` returns another exception than the stored one, because code can also call a module while it handles another exception.
   3. When the call raised, the forward hook must not raise, because torch turns an exception of the hook into a warning. When the call returned, the forward hook raises the exception of the device synchronization again, if there is one (RL60, RL65.1).
2. Another object to which the object rule applies, for example a pipeline or an attention processor: the rank sets the class of this one object to a subclass of its class (the effect of `obj.__class__ = <subclass>` for a class that defines neither `__setattr__` nor `__class__`).
   1. The subclass overrides only `__call__`. The override keeps the signature of the original `__call__` for `inspect.signature`, for example with `functools.wraps`.
   2. The subclass has the `__name__`, `__qualname__` and `__module__` of the original class, defines `__slots__ = ()` so that its instances keep the memory layout of the original class, and is made once for each original class.
   3. If the assignment fails, the object rule does not apply to the object (CP15).
3. An object to which the attribute rule applies: the rank replaces the attribute of the owner object (CP15) with a wrapper that calls the original value. The wrapper keeps the signature of the original value for `inspect.signature`, for example with `functools.wraps`. The rank writes the wrapper only into the instance dictionary of the owner object (`vars(owner)`). The owner object refuses the assignment (CP15) if it has no instance dictionary, if its class defines the attribute with `__set__` or `__delete__`, for example as a property or a slot, or if the write fails, for example for a built-in class.
   *Rationale:* the test of CP15 must undo its change exactly. An assignment to a property or a slot runs code of the class or bypasses the instance dictionary, and the undo can then lose the original value or raise.
4. The identity of an element is its interception point: the object for items 1 and 2, and the pair of the owner object and the attribute name for item 3. Paths that reach the same identity reach the same element, with one counter (CP80), and the same component (CP120). The rank keys its tables by `id()` of the object or of the owner, and keeps a strong reference to that object in the same table entry, so that the number cannot be reused. It does not use the object as a key, because a class can override `__hash__` and `__eq__`.
5. A replay (RL100) calls `m(...)` for item 1, `obj(...)` for item 2, and the original value that the wrapper calls for item 3.
6. For each intercepted element, the rank writes one record to its rank log: `call_rule=<object|attribute> mechanism=<hooks|class_swap|attribute_wrapper> element=<element> cases=<case identifiers>`, where `<element>` is the path up to the element, without call numbers, in the first path without a path error that contains it. The record has no `case=` field ([requirements_HLS.md](requirements_HLS.md): HLS30), because one element can serve several cases. Rank 0 also prints this information to the console.

*Rationale:* item 1 uses the public API of torch and does not change the type of the object. A pre-hook can replace the arguments, and the replay `m(...)` runs the pre-hooks again, so the inputs must be saved before the pre-hooks that were registered earlier (item 1.1). Item 2 is the only way to intercept every invocation of one object that is not a module, because Python looks up `__call__` on the type of the object; torch FSDP2 uses the same mechanism. The signature matters, because diffusers passes some keyword arguments only if `inspect.signature` names them, for example to an attention processor or to `scheduler.step`. The class names stay, because code can look up a class by its name string. Modules do not get item 2: code that checks the exact class, or that uses the class as a key, could then take another branch than in production, in A and in B alike, and the comparison of A with B would not show it. Item 3 is what the attribute rule requires. For item 3, the identity cannot be the object, because a bound method is a new object at each attribute read. The rank intercepts after loading, because xDiT sets the classes of some pipelines and installs some wrappers during loading. Items 2 and 3 are monkey patches; they are accepted.

**CP90.** `:i` refers to the global counter of its element. Example: `a.b:2.c.d[2]:3` selects a call of `d[2]`
when its counter is 3 and the counter of `b` is 2. During the run of pipelines in A or B, the harness
writes the inputs of each selected call, random-number states and the outputs after the call returns
to data files (it doesn't store them in memory). These data files are read later for call replays and
checks.

**CP100.** A call identifier `<call_id>` is a component path in which each tracked callable element carries its counter value at the time of the call, for example `pipe:1.transformer:3.blocks[0]:1`. The first path element, such as `pipe`, `second_pipe` or `refiner_pipe`, is tracked like every other callable element. This identifier is unique within a run (CP80.5), reads with the CP30 rules, and is the same in A and B when their call order is the same. An element that is callable but not called carries 0. For example, if the run never calls `vae`, the first `decode` call has the identifier `pipe:1.vae:0.decode:1`.

**CP110.** The harness does not care who calls a component. It uses only the inputs and the outputs of each
call. Calls from another pipeline, from the runner, or from any other code are tested like all other calls. CP15 defines what a call is.

**CP120.** Two entries of the same component with different call numbers are separate cases, for example
`pipe.transformer:1` and `pipe.transformer:2`. Overlapping entries are a path error: each of the overlapping cases gets UNRESOLVABLE_PATH (CP140), and the reason names the other entry. Two
entries on the same component are disjoint only if one object has a call number in both entries and the
numbers differ. Then `pipe:1.transformer:1` and `pipe:2.transformer:1` are permitted. The check covers only the entries without a path error of CP80.5. For example, in the LTX-2.3 runner, where `pipe` and `second_pipe` hold the same transformer, `second_pipe.transformer:2` after `pipe.transformer:1` is a path error of CP80.5, and `pipe.transformer:1` stays valid.
*Rationale for the error:* it is better not to support such cases than to make the implementation more
complex.

**CP130.** Method calls such as `pipe.vae.decode` must be testable, where `decode` is a method and `vae` is callable (CP10) but never called, or is not callable. A path through a callable element that the run never calls is valid: the counter of such an element stays 0 (CP80.3), so the call identifiers of the path carry `:0` for it (CP100), and the call number `:0` selects these calls (CP60).

**CP140.** A path must resolve in A and in B. If it doesn't, the rank logs `status=UNRESOLVABLE_PATH case=<case_id> reason=<why>` at the start of phase=run (RL60). Path errors that need a built model show only after the initialization of A; this cost is accepted. Path errors that need no model are errors during collection, as CP60 already says for the call number 0 on the last element. These are a path that breaks the syntax of CP30 or the call number syntax of CP50, and a call number that is not a non-negative integer (CP60). Such a path never reaches a rank.

**CP150.** A component path goes into the test case name in the form that [requirements_PI.md](requirements_PI.md): PI50 defines, so every test case can be selected with `-k`.

