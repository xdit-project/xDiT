# A copy of an `nn.Module` runs the forward hooks of the original

## Facts

1. `copy.copy(m)` of an `nn.Module` `m` gives a module whose `_forward_pre_hooks` is the same dictionary object as that of `m` (`c._forward_pre_hooks is m._forward_pre_hooks` is true). A call of the copy runs the hooks of `m`, and a hook that is registered on `m` after the copy also runs for the copy. The reason: `copy.copy()` copies the instance dictionary shallowly, and torch keeps the hooks in dictionaries in the instance dictionary.
2. `copy.deepcopy(m)` gives a module with new hook dictionaries that hold the same hook functions, because `copy.deepcopy()` returns a function object itself. A call of the deep copy runs these hooks; hooks registered on `m` after the copy do not run for it.
3. In both cases, the first argument of the hook is the copy, not `m`, so a hook can tell the calls of a copy from the calls of `m` with `module is m`.

## Consequences

1. Hooks that intercept the calls of one module object ([component_paths_5.md](../component_paths_5.md): 5.2) also see the calls of every copy of that module made after the registration, unless the hook checks the identity of its `module` argument.
2. Without such a check, the calls of a copy change the counters of the original element and can be captured as its calls.

## How the facts were established

Experiment on 2026-12-18, torch 2.13.0+git3369fa2, Python 3.12.3. The script registers on `m = torch.nn.Linear(2, 2)` a pre-hook with `prepend=True, with_kwargs=True` that records `mod is m`, makes `c = copy.copy(m)` and `d = copy.deepcopy(m)`, and calls `c` and `d`. Both calls ran the hook with `mod is m` false, and `c._forward_pre_hooks is m._forward_pre_hooks` was true. item: fact 1 about hooks registered after the copy follows from the shared dictionary; item: fact 2 about hooks registered after the deep copy follows from the new dictionaries; neither was run separately.
