# A `None` entry in `sys.modules` blocks imports, but not `find_spec()` of submodules or package metadata

## Facts

With `sys.modules["pkg"] = None` (an installed package `pkg`):

1. `import pkg` and `from pkg import x` raise `ModuleNotFoundError: import of pkg halted; None in sys.modules`.
2. `import pkg.sub` raises `ModuleNotFoundError: No module named 'pkg.sub'; 'pkg' is not a package`.
3. `importlib.util.find_spec("pkg")` returns `None`, but `importlib.util.find_spec("pkg.sub")` raises
   `ModuleNotFoundError`, because it imports the parent first.
4. `importlib.metadata` (for example `version()` and `distributions()`) still finds the installed distribution.
5. diffusers detects optional packages with `importlib.util.find_spec(<top-level name>) is not None`
   ([import_utils.py:61-63](/app/external/diffusers/src/diffusers/utils/import_utils.py)), so it sees a blocked
   package as not installed. xDiT detects its vendor packages with `import` statements in `try` blocks
   ([envs.py:222-345](../../../../xfuser/envs.py#L222-L345)).

## Consequences

1. Code that tests a dotted name with `find_spec()`, or that reads package metadata, can still see a blocked package
   as available or can raise; only imports and top-level `find_spec()` see the block.
2. A block must cover the top-level name: each submodule import then fails too.

## How the facts were established

Experiment on 2026-12-16 with `python -I` (Python 3.12.3) and the installed package `aiter`: `sys.modules["aiter"] =
None`, then `import aiter`, `import aiter.ops`, `from aiter import x`, `find_spec("aiter")`, `find_spec("aiter.ops")`,
each in a `try` block that prints the exception. For item: fact 4, with the block set, `packages_distributions()` mapped
`aiter` to `amd-aiter`, and `version("amd-aiter")` returned its version. item: fact 5 comes from reading the diffusers tree in `/app/external/diffusers` and the xDiT work tree
(commit `35117c0e`).
