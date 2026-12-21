# Resolve packages in parents and workers

## pythonpath-child-processes.md

torchrun workers and pytester subprocess sessions keep the `PYTHONPATH` entries of their parent, and an empty entry adds the child's working directory to `sys.path`.

1. Code that prepends to `PYTHONPATH` never writes an empty entry.
2. A package directory that the pytest or launcher process puts into `PYTHONPATH` reaches ranks and pytester sessions.

## pythonpath-order-and-isolated.md

A child imports a package from the first `PYTHONPATH` entry that has it, and `python -I` keeps `PYTHONPATH` in its environment for its children.

1. A `PYTHONPATH` helper puts its directory first, or children can import another copy of the package.
2. A supervisor started with `-I` still passes `PYTHONPATH` to the launcher that it starts.

## sys-modules-none-block.md

A `None` entry in `sys.modules` makes imports of a package and its submodules fail, but dotted `find_spec()` raises and package metadata still finds it.

1. Vendor-package blocks cover top-level names; diffusers and xDiT detection then see the package as missing.
2. Code that checks package metadata or dotted `find_spec()` names can bypass the block or raise.

## symlinked-cwd-import-paths.md

Under a working directory reached through a symbolic link, relative paths resolve the link, while absolute paths and `PYTHONPATH` entries through the link keep it in module paths.

1. Commands that name paths relative to the working directory see resolved package paths; link resolution changes nothing.
2. Resolving a `PYTHONPATH` root changes only the path strings of children, not the imported files.
3. Cross-process path checks use `os.path.samefile()` to stay independent of link resolution.
