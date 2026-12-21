# A module and its earlier shallow copy share the hooks of the harness

## Facts

1. Let `c = copy.copy(m)` of an `nn.Module` `m` be made before the installation of the hooks. `c` and `m` share their
   hook dictionaries ([module-copy-keeps-hooks.md](module-copy-keeps-hooks.md): fact 1), so the hooks that the
   harness registers on `m` also run for calls of `c`, and the hooks that it registers on `c` also run for calls of
   `m`.
2. If both `m` and `c` are tracked elements (two paths reach them, with the elements `M` and `C`), one call `m(x)` runs
   the pre-hook of each installation. Each pre-hook gets `m` as its `module` argument, so hooks that find the element
   with `handler.element_of(m)` get `M` in both, and the handler gets two `start_call()` calls of `M` and two
   `end_call()` calls for one call.
3. If only one of the two modules is tracked, the calls of the other one run the hooks with a `module` argument that
   the handler did not intercept, and both hooks skip them ([component_paths_5.md](../component_paths_5.md): 5.2.7).
4. A check `mod is module` in both hooks, where `module` is the module of the installation, removes the double start:
   one call of `m` then gives one start and one end, and the 49 tests of `test_interception.py` still pass.
   `_install_hooks(module, element, handler)` of [call_tracking.py](../../harness/call_tracking.py) uses this check
   and takes the element from its installation.

## Consequences

1. Hooks that find their element by `handler.element_of(mod)` alone, instead of the identity check of
   component_paths_5.md: 5.2.7, count each call of a tracked module twice and can report it twice (CP80), if a
   shallow copy of the module made before the installation is also tracked.
2. A hook that compares its `module` argument with the module of its installation is free of this effect and also
   skips the copies of component_paths_5.md: 5.2.7.
3. Not checked: whether xDiT or diffusers makes such a shallow copy of a module; a search of `xfuser/` for `copy.copy(`
   found only a copy of the input arguments
   ([base_model.py:1893](../../../../xfuser/model_executor/models/runner_models/base_model.py#L1893-L1893)).

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with the form `_install_hooks(module, handler)` that
[call_tracking.py](../../harness/call_tracking.py) had at that time, and the `StubHandler` of
[test_interception.py](../../harness/harness_tests/cpu/test_interception.py): `m = torch.nn.Linear(2, 2)`,
`c = copy.copy(m)`, the handler intercepts `m` as `M` and `c` as `C`, then `_install_hooks(m, h)` and
`_install_hooks(c, h)`, and one call `m(torch.ones(2))`. Result: `c._forward_pre_hooks is m._forward_pre_hooks` was
true, the starts were `['M', 'M']` and the ends `['M#2', 'M#1']`. item: fact 4: the same script with a copy of
`call_tracking.py` in `/tmp` whose hooks also check `mod is module` gave the starts `['M']` and the ends `['M#1']`.
