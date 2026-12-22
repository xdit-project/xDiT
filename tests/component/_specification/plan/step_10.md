# Step 10: `resolve_paths` stage 1

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement in `harness/call_tracking.py` the function `resolve_paths(root,
   case_ids)` with its result `PathResolution` and with stage 1 of the path checks: the walk over the elements,
   the callable checks, and the test that finds the rule of each callable element. This step also provides the
   fake objects that the tests of Steps 10-12 use.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined, and Q09.1 and Q10.1 are answered. Step 02. Step 06
   (`parse_component_path()`). Step 09 (the subclass factory with its table, and the code that makes the
   attribute wrapper).
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths_1.md](../component_paths_1.md): 1.4.2).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_path_resolution.py` (suggested).
   3. `xDiT/tests/component/harness/testing/path_fakes.py` (suggested), with an empty
      `xDiT/tests/component/harness/testing/__init__.py` (mandated: [harness_tests.md](../harness_tests.md): 2.5): the factories of the fake objects. The tests import them as
      `from harness.testing import path_fakes`.
   4. `xDiT/tests/component/harness/harness_tests/cpu/test_interception.py` (suggested): the test of item: 8.12, which needs the call handler of the tests of Step 09.
4. **Authoritative references.**
   1. Requirements: [requirements_CP.md](../requirements_CP.md): CP10, CP15, CP30, CP40, CP50, CP85.2-CP85.4, CP140,
      [requirements_IA.md](../requirements_IA.md): IA80, [requirements_HL.md](../requirements_HL.md): HL100.
   2. Up-to-date specification: [component_paths_3.md](../component_paths_3.md): 3.1-3.3, [component_paths_4.md](../component_paths_4.md): 4.1-4.2, 4.5, and [component_paths_5.md](../component_paths_5.md): 5.1.7-5.1.8, 5.3.2.6.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 9.2-9.3.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q10.1: the path checks of stage 1 handle `Exception`.
      1. Any `Exception` of the first read of the instance dictionary of the owner (component_paths_4.md: 4.2.4.3.1) means that the owner refuses the wrapper.
      2. An `Exception` of the write with the base setter (component_paths_5.md: 5.1.7) or of `getattr(previous, name)` means that the attribute rule does not apply.
         The reason names the step and gives `<type>: <message>` of the exception.
      3. An exception while the attribute test makes its wrapper (component_paths_5.md: 5.4) means that the attribute rule does not apply, and the reason names the step.
      4. An exception of the check of the instance dictionary after the write means that the attribute rule does not apply,
         and the undo still runs.
      5. Once the write was reached, the undo always runs (`try`/`finally`). An exception of the undo, also of a
         read inside the undo, passes out of `resolve_paths()` (component_paths_4.md: 4.1.6).
      6. The class swap test follows the same rules.
6. **Scope and key invariants.**
   1. **Interface** (component_paths_4.md: 4.1). `resolve_paths(root, case_ids)`
      gets the runner model object and the case identifiers in the order of `components`. It returns a
      `PathResolution` with `errors`, a mapping from the case identifier to the reason for each case with a path
      error, and with the resolved paths without a path error: the objects, the rules, the owner objects and the
      parents of their elements. The sources name only the member `errors`; the implementing agent chooses the
      names and the form of the other members. In this step the function runs stage 1 only. `PathResolution` has
      its complete interface from this step on, so that Step 11 adds stages 2 and 3 without a change of the
      interface (plan.md: 3.4.1). A path with a path error does not go into the later
      stages (component_paths_4.md: 4.1.2).
   2. **Elements.** The function gets the elements of each case identifier from `parse_component_path()` of
      Step 06.
   3. **Walk** (component_paths_4.md: 4.2). For each path, the previous object at the start is `root`. For each element, from
      left to right:
      1. `obj = getattr(previous, name)`. An exception of `getattr` is a path error. If the first element holds
         `None`, the path has a path error (CP40).
      2. For each text in brackets: if `issubclass(type(obj), torch.nn.ModuleDict)` is true, `obj = obj[text]`, also when the text has
         only digits. Otherwise the text must match `-?[0-9]+`, and `obj = obj[int(text)]`. A text that is not an
         integer on another object, or an exception of the indexing, is a path error (component_paths_4.md: 4.2.2).
      3. If the element is the last element, or if it has a call number, `callable(obj)` must be true (CP10,
         CP50). Otherwise the path has a path error.
      4. For a callable element, the function finds the rule (item: 6.4).
      5. The object of the element is the previous object for the next element.
   4. **Rule of a callable element** (component_paths_4.md: 4.2.4; CP15, CP85), in this order:
      1. `issubclass(type(obj), torch.nn.Module)` is true: the object rule with hooks. The function does not test the
         hooks.
      2. Otherwise the class swap test: the function gets the subclass of `type(obj)` from the factory of
         Step 09, sets the class of `obj` to it with the class setter, and then sets it back to the original class in the same way. If the
         subclass cannot be made or cannot intercept the calls (component_paths_5.md: 5.3.2.6), or if the assignment raises an exception, the object rule does not apply
         (CP85.2.3).
      3. Otherwise, if the element ends with a name and not with an index, the attribute test (component_paths_4.md: 4.2.4.3):
         1. The function finds the owner object: `obj.__self__` if `obj` is a bound method
            (`type(obj) is types.MethodType`), otherwise the previous object (component_paths_3.md: 3.2). The owner refuses
            the wrapper, and the test ends before a change, if the function does not find the instance dictionary of the owner, or if the first class in
            the MRO of `type(owner)` that defines `name` holds there an object whose type has
            `__set__` or `__delete__`. component_paths_4.md: 4.2.4.3.1 says how the function reads the instance dictionary, the MRO and the class namespaces; it does not use `vars()` or `hasattr()`.
         2. It notes if the instance dictionary has the key `name`, and its value.
         3. It writes a test wrapper that the code of Step 09 makes to the attribute `name` of the owner with the base setter. Then it
            notes if the instance dictionary holds the wrapper under the key `name`.
         4. It reads `getattr(previous, name)`: through the path, also if the instance dictionary does not hold the wrapper.
         5. If the instance dictionary has another state under the key `name` than item: 6.4.3.2 noted, it restores that state: it writes the noted value with the base setter, or deletes the attribute with the base deleter if item: 6.4.3.2 noted no key. It
            does not write into the dictionary itself. Then it compares the state with the noted state by identity, and raises an exception if they differ.
         6. The attribute rule applies if the write did not raise, the instance dictionary held the wrapper, and the read
            returned the test wrapper itself (`is`). Otherwise the reason names each condition that failed.
      4. Otherwise no rule applies, and the path has a path error (CP15). The reason gives the result of each
         test.
   5. **Identity** (component_paths_3.md: 3.3; CP85.4). The identity of an element is the object for the object rule, and the
      pair of the owner object and the attribute name for the attribute rule. The key of a table is `id()` of the
      object, or `id()` of the owner object together with the attribute name. Each table entry keeps a strong
      reference to the object or to the owner object. The code does not use an object as a key.
      A path with a path error adds no entry to the table (component_paths_4.md: 4.2).
   6. **Reasons** (component_paths_4.md: 4.5). Each reason starts with the requirement ID and names the element as the path
      writes it. Stage 1 has the six path errors of the table of component_paths_4.md: 4.5.
   7. **Other exceptions.** An exception in `resolve_paths()` that is not a path error, for example from an undo
      of item: 6.4, passes to the caller (component_paths_4.md: 4.1.6). Q10.1 gives the exception class that stage 1 handles and
      the rules of the steps of the attribute test that the sources do not cover.
   8. **Fake objects.** `harness/testing/path_fakes.py` gives the tests the factories of fake runner model objects
      with elements of each kind of component_paths_3.md: 3.2: modules in an
      `nn.ModuleList` and in an `nn.ModuleDict`, other callable objects, functions, bound methods, and owners that
      refuse a wrapper.
      The tests of Steps 11 and 12 use the same factories. The tests need no model
      (su_harness_tests_new_file.md: 9).
   9. The module does not read or write rank logs or data files, and it does not use pytest
      (component_paths_1.md: 1.4; HL100).
   10. This step does not implement the parents (stage 2) and the overlap (stage 3) (Step 11), and it does not
       install an interception (Step 12).
7. **Estimated production code lines.** About 110-125.
8. **Required tests.**
   1. Each path error of stage 1 in the table of component_paths_4.md: 4.5. Each
      reason starts with the requirement ID and names the element as the path writes it; the reason for "no rule
      applies" gives the result of each test.
   2. Indexes: an `nn.ModuleDict` with keys that have only digits; a list and a tuple with a positive and a
      negative index; a `dict` with `str` keys (path error); a text that is not an integer on an object that is
      not an `nn.ModuleDict` (path error); an index out of range (path error).
   3. Rules: a module gets the object rule with hooks; another callable object gets the object rule with the
      class swap; a plain function, a bound method and a `functools.partial` object get the attribute rule; an
      element that ends with an index and holds a function, for example `funcs[0]`, has a path error.
   4. The attribute test with an owner that has `__slots__` and with a property that has a setter (path errors), and with an owner whose `__setattr__` raises and an owner whose `__setattr__` forwards the assignment to another object (the attribute rule applies). After each test, the owner and the other object have the state that they had before.
   5. The read through the path: a classmethod, and a bound method that code stored on another object than its
      `__self__` (`holder.cb = other.method`), have a path error (component_paths_4.md: 4.2."Reason for the read through the path"). After the test, the class and `other` have the state
      that they had before. A bound method that code stored under another name on its `__self__`
      (`holder.cb = holder.method`) gets the attribute rule, and after the test `vars(holder)` holds the same bound
      method object under the key `cb` as before.
   6. A method that a wrapper object with `__getattr__` forwards: the owner is the wrapped object, and the
      attribute rule applies (component_paths_3.md: 3.2."Examples".3).
   7. The undo of each test (su_harness_tests_new_file.md: 9.3): after
      the class swap test, the object has its original class; after the attribute test, the instance dictionary of the owner has no key
      that it did not have, and it has the same value object under a key that it had; after the class swap test of a callable object that forwards assignments, or whose class defines its own `__class__`, this object and the other object have their original classes and attributes. The attribute test also keeps the keys, the values and the calls of an owner that hides the write: with a `__getattribute__`, a `__dict__` (also one whose descriptor type is equal to each type) or a metaclass of its own, or with an instance dictionary of a `dict` subclass. The tests read the state without the overridden code.
   8. An exception of an undo passes out of `resolve_paths()` (component_paths_4.md: 4.1.6).
   9. Identity: two paths that reach the same object, for example with the indexes `[0]` and `[-N]`, give the
      same identity; an object whose class overrides `__hash__` and `__eq__` gives no call of these methods.
   10. The rules of Q10.1: an `Exception` of each step of the attribute test and of the class swap test, with
       its reason, and the undo after an exception of the check after the write and after a write that raises when it already changed the attribute.
   11. A path with a path error does not change the result of a valid path with the same identity, in both orders.
   12. An object whose subclass cannot intercept the calls (component_paths_5.md: 5.3.2.6): after the installation of the mechanism that the function chose, a call reaches the call handler.
   13. A class whose metaclass raises on the read of its name gives a path error of its own path only.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_path_resolution.py cpu/test_interception.py` (harness_tests.md: 3.3).
   2. Checklist:
      1. the order of the checks and of the rule tests agrees with component_paths_4.md: 4.2;
      2. the descriptor check reads only the first class in the MRO of `type(owner)` that defines the name,
         and the type of the object there, and no code of the owner or of its classes can hide a definition;
      3. each test undoes its change, and the restore uses the class setter, the base setter or the base deleter, not a write into the dictionary itself;
      4. each table entry keeps a strong reference, and no user object is a key;
      5. `PathResolution` needs no change of its interface for Step 11;
      6. no rank log code, no data file code and no pytest.
