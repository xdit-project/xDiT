# Phase 03: Component paths and call tracking

Master index: [plan.md](../plan.md). All three steps build `harness/call_tracking.py` from the up-to-date
[component_paths.md](../component_paths.md) with no open questions. The module uses `torch.nn` but neither rank logs
nor `pytest` (HL100).

## Step 08: Path resolution Stages 1–3 (`resolve_paths`)

1. **Goal.** Implement `resolve_paths(root, case_ids)` and `PathResolution` in `harness/call_tracking.py` covering
   Stage 1 (element traversal and rule testing), Stage 2 (single-parent checks), and Stage 3 (overlap checks).
2. **Prerequisites.** Step 03.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated by
      [component_paths.md](../component_paths.md) section 1.4.2).
   2. `xDiT/tests/component/harness_tests/test_path_resolution.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP10, CP15, CP30, CP40, CP50, CP80.5, CP85.2–CP85.4,
      CP120, CP140).
   2. Up-to-date specification: [component_paths.md](../component_paths.md) sections 3 and 4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 9.2).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Stage 1 ([component_paths.md](../component_paths.md) section 4.2): walk elements left to right using
      `getattr()`, reject `None` on first element (CP40), index `nn.ModuleDict` by raw string key and other containers
      by `-?[0-9]+` integer index (CP30), require `callable(obj)` on last element and any element with a call number
      (CP10, CP50).
   2. Rule selection and undo probes ([component_paths.md](../component_paths.md) section 4.2.4):
      1. `isinstance(obj, torch.nn.Module)` -> object rule with `hooks`.
      2. Else class-swap probe: build metaclass-safe subclass with `__slots__ = ()`, assign `obj.__class__`, undo at
         once; failure falls through.
      3. Else if element ends with a name (no trailing index): attribute probe using owner (`obj.__self__` for bound
         `types.MethodType`, else previous object), rejecting missing `vars(owner)` or data descriptor (`__set__` or
         `__delete__` on MRO), testing `setattr(owner, name, test_wrapper)` + `vars(owner)` check +
         `getattr(previous, name) is test_wrapper`, and restoring `vars(owner)` via `setattr`/`delattr` before
         continuing.
      4. Else Stage 1 path error naming each test result.
   3. Element identity ([component_paths.md](../component_paths.md) section 3.3): `(id(obj),)` for object rule,
      `(id(owner), name)` for attribute rule, keeping strong references so `id()` cannot be reused.
   4. Stage 2 ([component_paths.md](../component_paths.md) section 4.3): iterate Stage-1-passing paths in `case_ids`
      order; fix one parent per tracked element (including `None` for root-level tracked elements and self-cycles like
      `pipe.a.b.a`); a failing path fixes no parent; a passing path keeps its fixed parents even if Stage 3 rejects it.
   5. Stage 3 ([component_paths.md](../component_paths.md) section 4.4): group by last element's identity; two paths
      are disjoint only if some tracked element has differing call numbers in both; mark all overlapping paths with a
      reason naming every overlapping peer.
   6. Every error reason starts with its requirement ID and names the element as written
      ([component_paths.md](../component_paths.md) section 4.5). Unexpected undo exceptions propagate as crashes.
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. All eight error rows of [component_paths.md](../component_paths.md) section 4.5.
   2. `nn.ModuleDict` with digit-only string keys vs list/tuple positive and negative indexing vs plain `dict` rejection.
   3. Attribute probe: `__slots__` owner, `@property` with setter, custom `__setattr__` raising, `@classmethod` owner,
      rebound method (`holder.cb = other.method`), wrapper with `__getattr__` forwarding, verifying exact undo leaving
      no residue on `owner`.
   4. Stage 2 order sensitivity, failing path fixing no parent, root `None` parent conflict (`a.f` then `pipe.a.f`),
      self-cycle (`pipe.a.b.a`), Stage-2 parent preserved after Stage-3 overlap error.
   5. Stage 3 disjoint (`blocks[0]:1` vs `blocks[-40]:2`, `pipe:1.t:1` vs `pipe:2.t:1`) and overlapping (`blocks[0]`
      vs `blocks[-40]`, `t:3` vs `t:03`, `vae:0.decode` vs `vae.decode`).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_path_resolution.py`.
   2. Checklist: strong references kept for all `id()` keys; no `__hash__`/`__eq__` calls on user objects; exact Stage
      1/2/3 order and undo semantics; no rank-log or `pytest` imports.

## Step 09: Call interception mechanisms

1. **Goal.** Implement the three call interception mechanisms in `harness/call_tracking.py`: `nn.Module` hooks,
   metaclass-safe class swap, and attribute wrapper, plus shared subclass caching.
2. **Prerequisites.** Step 08.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_interception.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP15, CP80.1, CP85.1–CP85.3, CP85.5).
   2. Up-to-date specification: [component_paths.md](../component_paths.md) sections 5.1–5.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 9.3).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. **Module hooks** ([component_paths.md](../component_paths.md) section 5.2): register forward pre-hook
      (`prepend=True, with_kwargs=True`) and forward hook (`with_kwargs=True, always_call=True`). Pre-hook pushes
      `(sys.exc_info()[1], token)` onto a per-module stack; forward hook checks empty stack and returns immediately if
      empty, else pops entry, determines if call raised by comparing current `sys.exc_info()[1]` against stored
      exception (`is not` and not `None`), never raises when the call raised, and re-raises any exception from
      `call_ended()` when the call returned normally.
   2. **Class swap** ([component_paths.md](../component_paths.md) section 5.3): build subclass once per original class
      via `type(cls)(cls.__name__, (cls,), namespace)` preserving `__name__`, `__qualname__`, `__module__`,
      `__slots__ = ()`, and `functools.wraps(cls.__call__)` on `__call__`; cache both created subclasses and classes
      that cannot be subclassed (reused by Step 08's probe). Bypass interception when counting is off or `self` is not
      an intercepted instance (for example after `copy.copy()`).
   3. **Attribute wrapper** ([component_paths.md](../component_paths.md) section 5.4): wrap Stage-1 original value
      with `functools.wraps(original)` and assign via `setattr(owner, name, wrapper)`; bypass when counting is off.
   4. All three mechanisms catch only `Exception` (non-`Exception` `BaseException` propagates without `call_ended()`),
      propagate original call exceptions, and stay installed for the life of the rank.
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. Module hooks: nested calls of the same module, exception inside module, calling module while handling an outer
      exception (CP85.1.2), `call_ended()` raising after normal return (propagates to caller), earlier pre-hook
      raising before our pre-hook (empty-stack guard), `prepend=True` seeing original args before other pre-hooks.
   2. Class swap: regular callable, `__slots__` class, `ABCMeta` metaclass, `inspect.signature` preservation, class
      name/qualname/module preservation, `copy.copy()` object bypassed, counting off bypassed.
   3. Attribute wrapper: bound method, plain function, `functools.partial`, `inspect.signature` preservation,
      re-wrapped attribute after installation still invoking original via replay target, pre-saved reference bypassed.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_interception.py`.
   2. Checklist: all `inspect.signature` and `ABCMeta`/`__slots__` invariants hold; empty-stack guard and
      `sys.exc_info()` comparison exact; counting-off path is pure passthrough; no rank-log or `pytest` imports.

## Step 10: `CallObserver`, `CallTracker`, counters, and `<call_id>`

1. **Goal.** Complete `harness/call_tracking.py` with `CallObserver`, `CallTracker`, counter updates and descendant
   resets, call selection, call identifier formatting, `counting()`, `interception_records()`, and `replay_target()`.
2. **Prerequisites.** Steps 08, 09.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_call_tracker.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP50, CP60, CP70, CP80, CP85.4–CP85.6, CP90, CP100, CP110,
      CP130).
   2. Up-to-date specification: [component_paths.md](../component_paths.md) sections 5.1, 5.5–5.7, 6, 7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 9.4).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `CallObserver(Protocol)` with `call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) ->
      object` and `call_ended(self, token: object, result: object, exception: Exception | None) -> None`.
   2. `CallTracker(resolution, observer)` installs one interception per tracked element of valid paths, builds the
      parent->children descendant graph (CP80), and starts with all counters at `0` and counting disabled.
   3. On every intercepted call while inside `with tracker.counting():` ([component_paths.md](../component_paths.md)
      section 6.1–6.3):
      1. Increment element counter by 1, recursively reset all descendant counters to 0, then check selection.
      2. Select case where element is last element and all specified `:N` call numbers match current counters; raise an
         internal defect exception if more than one case matches (Stage 3 guarantees at most one).
      3. Format `<call_id>` from the case's written element names/indexes inserting `:<counter>` on every tracked
         callable element (including `:0` for never-called ancestors, omitting numbers on non-callable elements).
      4. Call `observer.call_started()` and pair with exactly one `observer.call_ended()`.
   4. `interception_records()` returns one record per intercepted element in first-appearance order across valid paths
      with `call_rule`, `mechanism`, `element` (first path prefix without call numbers), and `cases` (in `components`
      order; CP85.6).
   5. `replay_target(case_id)` returns the module for `hooks`, the object for `class_swap`, and the original Stage-1
      value for `attribute_wrapper` (CP85.5).
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. Counter increments, recursive multi-level descendant resets, `:0` selection on uncalled ancestor (`pipe.vae:0.decode`),
      direct calls from outside parent, recursive/nested calls of same element, multiple cases sharing prefix elements,
      nested selected cases when an exception unwinds through both.
   2. `<call_id>` uniqueness and exact formatting (non-callable intermediate element omitted, non-ASCII element names
      and written negative/string indexes preserved).
   3. `counting()` context off before run and during `replay_target()` calls (counters unchanged, observer not called).
   4. `interception_records()` exact order and fields (matching the Wan2.2 example in
      [component_paths.md](../component_paths.md) section 5.6.3).
   5. `replay_target()` returning original attribute value even after external code re-wraps the attribute.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_call_tracker.py`.
   2. Checklist: counter increment + full descendant reset runs before selection; `CallObserver` contract matches
      [component_paths.md](../component_paths.md) section 5.5; `interception_records()` and `replay_target()` match
      sections 5.6–5.7; no rank-log or `pytest` imports.
