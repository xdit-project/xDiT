# Step 12: `CallObserver`, `CallTracker`, counters, and `<call_id>`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Complete `harness/call_tracking.py` with `CallObserver` and `CallTracker`: the
   installation of the interceptions, the counters and their resets, the selection, the call identifiers,
   `counting()`, `interception_records()` and `replay_target()`.
2. **Prerequisites.** Step 01: E01.1 and E01.2 are defined, and Q09.1 is answered. Step 09 (the mechanisms and the
   call handler).
   Steps 10 and 11 (`resolve_paths()` and `PathResolution`).
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths_1.md](../component_paths_1.md): 1.4.2).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_call_tracker.py` (suggested).
4. **Authoritative references.**
   1. Requirements: CP50 ([requirements_CP.md](../requirements_CP.md)), CP60, CP70, CP80, CP85, CP90, CP100, CP110,
      CP130, IA80 ([requirements_IA.md](../requirements_IA.md)), HL100 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [component_paths_3.md](../component_paths_3.md): 3.4, [component_paths_5.md](../component_paths_5.md): 5.1, 5.4.2, 5.5-5.7, [component_paths_6.md](../component_paths_6.md): 6, and [component_paths_7.md](../component_paths_7.md): 7.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 9.3-9.4.
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **`CallObserver`** (component_paths_5.md: 5.5) is this `typing.Protocol`:

      ```python
      class CallObserver(Protocol):
          def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) -> object: ...
          def call_ended(self, token: object, result: object, exception: Exception | None) -> None: ...
      ```

   2. **`CallTracker(resolution, observer)`** installs one interception for each tracked element of the paths
      without a path error, with the mechanism of the rule of the element, and it makes the tables of the
      counters (component_paths_5.md: 5.1.1). It uses the mechanisms of Step 09 and provides their call
      handler. An exception of torch during the registration of a hook passes to the caller (component_paths_5.md: 5.1.5).
      The tracker installs the attribute wrappers in the order of component_paths_5.md: 5.1.1, and if the owner object is a class, it writes the wrapper itself or `staticmethod(<wrapper>)` as component_paths_5.md: 5.4.2 says. The code of Step 09 that writes the wrapper gets this second rule in this step.
   3. **Counting** (component_paths_5.md: 5.1.3). The interceptions update the counters and report calls only inside `with
      tracker.counting():`. Outside this context, the counters do not change, and the observer gets no call.
      Counting changes only when a context starts or ends, and each call of a tracked element ends with the
      counting state with which it started. Use `counting()` only around the run of the runner: then each call that
      starts inside the context also ends inside it, also when it raises an `Exception`, because torch calls the
      `always_call` forward hook inside its `except` block, before the exception leaves the `with` block. Another
      exception, for example `KeyboardInterrupt`, passes without the end of the call
      (component_paths_5.md: 5.5.6). The mechanisms of Step 09
      depend on this invariant: the hooks check counting at the start and at the end of a call, and the class swap
      and the attribute wrapper check it only at the start. A call that ends with another counting state than it
      started with therefore gives undefined results, for example a started call without its `call_ended()`, or the
      end of another open call of the same module with a wrong result (hooks), or an end reported with counting off
      (class swap and attribute wrapper). A future context that excludes nested calls from counting
      must turn counting on again before the open outer call ends. A change of this design needs the user's
      decision.
   4. **Counters** (component_paths_6.md: 6.1; CP80). Each tracked element of the paths without a path error has one counter
      for all paths. The counter is 0 before the run. At a call of an element, the tracker adds 1 to the counter
      of the element, then sets the counters of its children, of their children, and so on, to 0 (component_paths_3.md: 3.4.3),
      and then checks the selection. Every call counts, whatever code makes it (CP80.4, CP110), also a call
      during an open call of the same element. The counters have no lock (component_paths_5.md: 5.1.6).
   5. **Selection** (component_paths_6.md: 6.2; CP90). A call of an element is selected by a case if the element is the last
      element of the path of the case, and if, for each tracked element of that path that has a call number, the
      counter of that element is equal to the call number. An element without a call number accepts any value
      (CP50). If two cases select one call, the tracker raises an exception, which passes through the code that
      calls the element (component_paths_6.md: 6.2.2).
   6. **Call identifier** (component_paths_6.md: 6.3; CP100). The call identifier of a selected call is the path of its case in
      which each tracked element carries the value of its counter at the time of the call, after the update of
      item: 6.4. Elements that are not callable carry no number. The names and the indexes stay as the path writes
      them.
   7. **Reports to the observer** (component_paths_5.md: 5.5). Only for a selected call, the tracker calls `call_started()`
      with the case identifier, the call identifier and the arguments of the call, and keeps the token. It calls
      `call_ended()` exactly once for each `call_started()` that returns, when the call returns or raises an
      `Exception` (component_paths_5.md: 5.5.6).
   8. **`interception_records()`** (component_paths_5.md: 5.6; CP85.6) returns one record for each intercepted element, in the
      order in which the elements first appear in the paths without a path error. A record has the fields
      `call_rule` (`object` or `attribute`), `mechanism` (`hooks`, `class_swap` or `attribute_wrapper`),
      `element` (the path up to the element, without call numbers, as the first path without a path error that
      contains the element writes it) and `cases` (the case identifiers of the cases without a path error whose
      paths contain the element, in the order of `components`).
   9. **`replay_target(case_id)`** (component_paths_5.md: 5.7; CP85.5) returns the module for hooks, the object for the class
      swap, and the original value of component_paths_5.md: 5.4.1, for the
      attribute wrapper, not the attribute.
   10. The module does not read or write rank logs or data files, and it does not use pytest
       (component_paths_1.md: 1.4; HL100).
   11. This step does not write the records of `interception_records()` to the rank log and to the console, and
       it does not implement the observer of the harness (Step 25). It does not call the replay targets
       (Step 27).
7. **Estimated production code lines.** About 135-150.
8. **Required tests.** The tests use the fake objects of Step 10, real `resolve_paths()` results, and a test
   observer that records its calls.
   1. Counters and selection (su_harness_tests_new_file.md: 9.4): the
      resets of the children over several levels; `:0` on an element that the run never calls
      (`pipe.vae:0.decode`); calls from outside the call of the parent; a call during an open call of the same
      element; several cases that share elements; a path without call numbers selects every call of its last
      element; a call that no case selects gives no call of the observer.
   2. Call identifiers: the exact text, also with an element that is not callable (`pipe:1.scheduler.step:7` in
      component_paths_6.md: 6.3.1.3), with a name that is not ASCII, and with
      indexes as written (`[-1]`, a string key); each identifier of a run is unique; a call identifier that is
      used as a path selects exactly its call (component_paths_6.md: 6.3.4).
   3. `counting()`: before the context and after it, a call changes no counter and gives no call of the observer;
      a call of `replay_target(case_id)` outside the context does not count (CP80.1;
      su_harness_tests_new_file.md: 9.3); after an `Exception` leaves
      `with tracker.counting():` through an open selected call, the call has its `call_ended()` with the exception,
      and a later call changes no counter and gives no call of the observer.
   4. The observer contract with the real tracker: `args` and `kwargs` as the caller passed them for each
      mechanism, in tests without other hooks that change these values outside the hooks of the tracker (for a
      module with such hooks, component_paths_5.md: 5.2.2, 5.2.6, 5.5.6, apply); one `call_ended()` for each `call_started()` of a call that returns or raises an `Exception`
      (component_paths_5.md: 5.5.6); an exception that passes through open calls of two
      selected cases gives each call its own `call_ended()` (component_paths_5.md: 5.5.7); the exception of `call_ended()`
      after a normal return reaches the caller (component_paths_5.md: 5.5.5).
   5. `interception_records()`: the order and the fields for a fake model with the paths of the example of
      component_paths_5.md: 5.6.3; a case with a path error is in no record.
   6. `replay_target()`: the module, the object, and the original value of the attribute, also after other code
      wraps the attribute again after the installation (component_paths_5.md: 5.7.3).
   7. Two cases that select one call (a defect that the test builds on purpose): the tracker raises, and the
      exception reaches the caller of the element.
   8. A method that a wrapper object with `__getattr__` forwards, through `resolve_paths()` and `CallTracker`:
      the calls inside the wrapped object reach the observer (component_paths_3.md: 3.2."Examples".3).
   9. A bound method that code stored under another name on its `__self__`, `holder.cb = holder.method`, with only
      the path to `holder.cb` listed: the calls through `holder.cb` reach the observer, and the calls through
      `holder.method` do not (CP15; [component_paths_4.md](../component_paths_4.md): 4.2."Reason for the read through the path").
   10. The order of the attribute wrappers: for the paths `a.f` and `a.f.g`, where `g` is a function that is stored on the function `f`, in both orders of the paths, the calls of `a.f` and of `a.f.g` reach the observer (component_paths_5.md: 5.1.1).
   11. The owner object is the class `C`: for a static method, a class method, a class method of a C type (`fromkeys` of a `dict` subclass), a plain function, a `functools.partialmethod` object around a plain function, a builtin function, a `functools.partial` object and a nested class, a call through `C`, through an object of `C` and through an object of a subclass returns what it returns without the installation (component_paths_5.md: 5.4.2), and the call through `C` reaches the observer (CP15.2). The tests do not specify whether the other calls reach the observer, and not the result of a class method called through a subclass ([known_limitations.md](../known_limitations.md): 51.1-51.2).
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_call_tracker.py cpu/test_interception.py cpu/test_path_resolution.py`
      ([harness_tests.md](../harness_tests.md): 3.3).
   2. Checklist:
      1. the update of the counter and the reset of all descendants come before the selection;
      2. `CallObserver` is the Protocol of component_paths_5.md: 5.5;
      3. `interception_records()` and `replay_target()` agree with component_paths_5.md: 5.6-5.7;
      4. the interface of the call handler of Step 09 has no change;
      5. the tables use `id()` keys with strong references;
      6. no rank log code, no data file code and no pytest.
