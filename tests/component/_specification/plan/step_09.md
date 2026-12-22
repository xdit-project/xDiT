# Step 09: Call interception mechanisms

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement in `harness/call_tracking.py` the three mechanisms that intercept the
   calls of a tracked element: hooks on an `nn.Module`, the class swap, and the attribute wrapper, with the
   subclass factory and its table. The mechanisms reach the tracker only through one internal interface, so the
   tests of this step need no tracker.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined, and Q09.1 and Q09.2 are answered. Step 02.
   This step does not need Steps 06, 10, 11 and 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths_1.md](../component_paths_1.md): 1.4.2).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_interception.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements_CP.md](../requirements_CP.md): CP15, CP80.1, CP85.1-CP85.3, [requirements_HL.md](../requirements_HL.md): HL70, HL100.
   2. Up-to-date specification: component_paths_1.md: 1.4, [component_paths_3.md](../component_paths_3.md): 3.2, and [component_paths_5.md](../component_paths_5.md): 5.1-5.5.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 9.3.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q09.1: the subclass table is a private object of `call_tracking.py`. `resolve_paths()` creates it and keeps
      it in the `PathResolution`, and `CallTracker` takes it from there. Its keys are `id(cls)`, with a strong
      reference to each class. The module keeps no table at module level
      ([component_paths_4.md](../component_paths_4.md): 4.1.3.3 and component_paths_5.md: 5.3.2.5).
   2. Q09.2: yes, the token of the observer can be `None`. The stack entry holds a private marker of the tracker,
      not `None`, for a call that no case selects (component_paths_5.md: 5.2.3).
6. **Scope and key invariants.**
   1. **The three mechanisms.** Each mechanism is code that installs one interception: on one module (component_paths_5.md: 5.2), on one other object (component_paths_5.md: 5.3), or on one attribute of an owner object (component_paths_5.md: 5.4). `CallTracker` (Step 12) calls this code for each tracked
      element (component_paths_5.md: 5.1.1).
   2. **Call handler (internal seam).** component_paths_5.md: 5.1.3, 5.3.3, 5.5, make each mechanism depend on four operations of the tracker:
      1. tell if counting is on (component_paths_5.md: 5.1.3);
      2. tell if the tracker intercepted an object (component_paths_5.md: 5.3.3);
      3. start a call: update the counters, check the selection, and call `call_started()` for a selected call
         (component_paths_5.md: 5.5.1);
      4. end a call: call `call_ended()` (component_paths_5.md: 5.5.3).

      This step defines one internal interface with these four operations, the call handler. The mechanisms use
      the tracker only through it. The sources do not define this interface: it is private to
      `harness/call_tracking.py`, and the implementing agent chooses its form. Rationale: the tests of this step
      give the mechanisms a stub call handler, so they need no counters, no selection and no `CallTracker`.
      Step 12 makes `CallTracker` provide the call handler and does not change this interface
      (plan.md: 3.4.1).
   3. **Start and end of a call.** The start of a call gets what identifies the element, and `args` and `kwargs`
      of the call: for a module, the values that the pre-hook gets; for the class swap, the
      arguments of `obj(...)` without `self`; for the attribute wrapper, the arguments of the wrapper (component_paths_5.md: 5.5.2). It tells the mechanism if a case selects the call. For a selected call, the mechanism ends the call
      exactly once: when the call returns, with the return value and `None`; when the call raises, with `None`
      and the exception (component_paths_5.md: 5.5.3). For a call that no case selects, the mechanism does not end the call
      (component_paths_5.md: 5.5.1, 5.5.3). The mechanism knows that a case selected the call by the private marker of the
      tracker, not by `None`, because the token can be `None` (Q09.2).
   4. **Counting off.** With counting off, the hooks return at once, and the class swap and the attribute wrapper
      only call the original (component_paths_5.md: 5.1.3; CP80.1).
   5. **Hooks** (component_paths_5.md: 5.2; CP85.1).
      1. The code registers a forward pre-hook with `prepend=True, with_kwargs=True` and a forward hook with
         `with_kwargs=True, always_call=True` (component_paths_5.md: 5.2.1).
      2. The pre-hook first pushes an entry onto a stack of the module, and then starts the call. The entry holds
         the exception that `sys.exc_info()` returns at that time, and the token of the observer, or the private
         marker of the tracker if no case selects the call. Thus the entry is on the stack also when the start of
         the call raises (component_paths_5.md: 5.2.3).
      3. The forward hook returns immediately if the stack is empty. Otherwise it pops the entry (component_paths_5.md: 5.2.3).
      4. The forward hook decides that the call raised only if `sys.exc_info()` returns another exception than
         the one in the entry (component_paths_5.md: 5.2.4; CP85.1.2).
      5. When the call raised, the forward hook does not raise. When the call returned, the forward hook raises
         again the exception of the end of the call, if there is one (component_paths_5.md: 5.2.5; CP85.1.3).
      6. The limitations of component_paths_5.md: 5.2.6 are accepted (HL70). The code does not work around them.
      7. Both hooks return at once, before they use the stack, if their `module` argument is not the module on which
         the code registered them, for example for a copy of the module (component_paths_5.md: 5.2.7).
   6. **Subclass factory and table** (component_paths_5.md: 5.3.2; CP85.2). The subclass:
      1. is made with the metaclass of the original class: `type(cls)(cls.__name__, (cls,), namespace)`;
      2. has the `__name__`, `__qualname__` and `__module__` of the original class;
      3. defines `__slots__ = ()`;
      4. overrides only `__call__`: with a function made with `functools.wraps(<original>)` if the original
         `__call__` is a plain function, and otherwise with a descriptor that binds the original
         `__call__` as Python does (component_paths_5.md: 5.3.2.4);
      5. is made once for each original class. A table maps the original class to the subclass, and it notes each
         class for which the subclass cannot be made. The table is the object of Q09.1; the factory keeps no table
         of its own.

      Step 10 uses this factory for the class swap test
      (component_paths_4.md: 4.2.4.2), which runs before the rank makes
      `CallTracker` (component_paths_5.md: 5.1.1). Implementation need, which the sources do not state: by Q09.1, a subclass
      exists before a `CallTracker` exists, so the override finds the call handler of an object when the object is
      called, not when the subclass is made. Rationale: no call handler exists when the subclass is made.
   7. **Class swap** (component_paths_5.md: 5.3). The code sets the class of the object to the subclass with the class setter (component_paths_5.md: 5.1.8). The override only calls the
      original `__call__` as component_paths_5.md: 5.3.3 says if counting is off, or if the tracker did not intercept `self`, for
      example after `copy.copy()` of an intercepted object (component_paths_5.md: 5.3.3). Otherwise it starts the call, calls the original `__call__` inside `try: ... except Exception:`, ends the call, and then
      raises the exception of the call again or returns the result (component_paths_5.md: 5.3.4). Modules get no class swap
      (component_paths_5.md: 5.3.5).
   8. **Attribute wrapper** (component_paths_5.md: 5.4; CP85.3). The wrapper is a function made with
      `functools.wraps(<original value>)`, without the `__signature__` that `functools.wraps` copies, and the code
      writes it with the base setter (component_paths_5.md: 5.1.7, 5.4.2). If counting is off, the wrapper only calls the original value. Otherwise it works as the override
      of item: 6.7 (component_paths_5.md: 5.4.3). Step 10 uses the code that makes the wrapper for the attribute test.
   9. **Exceptions.** The mechanisms handle only `Exception`. Another exception, for example
      `KeyboardInterrupt`, passes without an end of the call (component_paths_5.md: 5.5.6). The exception of a call reaches the
      caller. When the call returned, an exception of the end of the call becomes the exception of the call
      (component_paths_5.md: 5.5.5).
   10. **Lifetime.** The code has no removal of an interception: the interceptions stay installed until the rank
       ends (component_paths_5.md: 5.1.4). An exception of torch during the registration of a hook passes to the caller of the
       installation (component_paths_5.md: 5.1.5).
   11. The module does not read or write rank logs or data files, and it does not use pytest
       (component_paths_1.md: 1.4; HL100).
   12. This step does not implement the counters, the selection, the call identifiers, `counting()`,
       `interception_records()` and `replay_target()` (Step 12), and it does not implement the path checks
       (Steps 10 and 11).
7. **Estimated production code lines.** About 135-150.
8. **Required tests.** The tests use fake objects and a stub call handler. A test can set the stub to: counting
   off; object not intercepted; call not selected; the start raises; the end raises. The stub records its calls.
   1. Hooks: nested calls of one module (each forward hook gets the entry of its pre-hook); a module that raises
      (the end gets the exception, the hook does not raise, the caller gets the exception of the module); a call
      of a module while the caller handles another exception (CP85.1.2); an exception of the end after a normal
      return reaches the caller; a global forward pre-hook and a `prepend=True` pre-hook registered later that raise
      before the pre-hook of the harness pushes (the guard for the empty stack): the caller gets the same exception
      object, no warning occurs, each end has the token of a start, and the next call works, and the test does not
      require that the failed call has no start ([known_limitations.md](../known_limitations.md): 48); a start that raises, alone and inside a nested call
      of the same module (the outer call still gets its own entry); the handler gets the arguments of the caller
      when a pre-hook that is registered earlier replaces the arguments (CP85.1.1); other hooks of the module
      (component_paths_5.md: 5.2.2): with a global forward pre-hook, a `prepend=True` pre-hook registered later and a forward
      hook registered later that only observe, with a global forward hook and a forward hook registered later with
      `prepend=True` that replace the result or raise, and with a module that raises while a later forward hook
      with `always_call=True` observes, the handler gets the arguments of the caller and the result or the same
      exception object that the caller gets; with a global forward pre-hook or a later `prepend=True` pre-hook that
      replaces the arguments, and with a forward hook registered later with the default order that replaces the
      result or raises, the test checks only that the caller gets the result or the exception that it gets without the
      harness, that each selected start gets exactly one end and that the next call works, and not which values
      the handler gets (known_limitations.md: 48); in each of these tests, the
      other hook records its runs and runs once, as without the harness; copies of the module
      (component_paths_5.md: 5.2.7): a call of a `copy.copy()` or a `copy.deepcopy()` made after the installation does not reach
      the handler, and a module and its `copy.copy()` made before the installation, each with its own
      installation, give one start and one end for each call; counting off (no call of start or end, no entry on
      the stack); a call that no case selects (no end); the two situations of
      component_paths_5.md: 5.2.6, with assertions only of the behavior that stays
      true after any valid fix: the caller gets its result or its exception, no warning occurs, each selected start
      gets exactly one end, and the stack is empty afterwards.
   2. Subclass factory and class swap: a plain callable object; an object of a class with `__slots__`; an object
      of a class with the metaclass `ABCMeta`; `inspect.signature` gives the signature of the original
      `__call__`; a static method, a class method, a class method of a base class, a callable object without
      `__get__`, a callable object whose `__name__` is not a `str`, and a class method whose function has an
      explicit `__signature__` as the `__call__` of the class, a class whose metaclass gives another function for a read of `__call__`, and a callable object that gives `types.FunctionType` as its `__class__`, also a `__call__` without parameters, with a
      keyword-only parameter, with a keyword argument named `self`, and one that raises (component_paths_5.md: 5.3.2.4), in each
      mode (the call counts, counting off, `copy.copy()` of an intercepted object, no handler): first the result or
      the same exception object, the signatures of the object, of `obj.__call__` and of `__call__` on the subclass,
      as without the class swap; then the events: a
      start with the arguments without the class swap and its end for a call that counts, and no start in the other
      modes; two objects of one class share the subclass, and each reaches the handler as its own element;
      the subclass has the `__name__`, `__qualname__` and `__module__` of the original class; two
      objects of one class get the same subclass; a class for which the subclass cannot be made is noted, for
      example `function`; code replaces the `__call__` on the class or on its base class after the class swap, also with another kind of object, for example a class method: the object calls the new one, as an object without the class swap does; `copy.copy()` of an intercepted object only calls the original; counting off only
      calls the original; an exception of the call reaches the end of the call and then the caller; a
      `BaseException` that is not an `Exception` passes without an end of the call.
   3. Attribute wrapper: a bound method, a plain function and a `functools.partial` object as the original
      value; `inspect.signature` gives the signature of the original value; a bound method whose function has an
      explicit `__signature__`: the signature without `self`, `bind()` of the arguments, a call, and a custom
      attribute of the function that stays readable on the wrapper (component_paths_5.md: 5.4.2); a reference that code saved before
      the installation does not reach the handler (CP15); a method that a wrapper object with `__getattr__`
      forwards, with the harness wrapper on the wrapped object: the calls through the wrapper object and the
      calls inside the wrapped object reach the handler (component_paths_3.md: 3.2."Examples".3); counting off only calls the original value.
   4. The contract of component_paths_5.md: 5.5, for each mechanism: `args` and
      `kwargs` as the caller passed them, in tests without other hooks that change these values outside the hooks
      of the harness (for a module with such hooks, item: 8.1 and component_paths_5.md: 5.2.2 apply); exactly one end for each selected start; an exception that passes
      through open selected calls of two elements gives each call its own end with the exception (component_paths_5.md: 5.5.7).
   5. The behavior of Q09.1 and Q09.2: one subclass for each class in one table, and no table at module level; an
      observer that returns `None` as its token gets its `call_ended()` call.
   6. The base setter and the class setter (component_paths_5.md: 5.1.7-5.1.8): for a callable object and for an owner object whose class forwards assignments to another object, and for a callable object whose class defines its own `__class__`, the installation changes only the callable object or the owner object, and the calls reach the handler.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_interception.py` ([harness_tests.md](../harness_tests.md): 3.3).
   2. Checklist:
      1. the pre-hook pushes its entry before it starts the call;
      2. the guard for the empty stack and the comparison of `sys.exc_info()` agree with
         component_paths_5.md: 5.2.3-5.2.4;
      3. the mechanisms use the tracker only through the call handler, and no test needs Step 12;
      4. with counting off, each mechanism only passes the call through;
      5. the subclass and the wrapper keep the signature, and the subclass keeps the names and the layout;
      6. no rank log code, no data file code and no pytest.
