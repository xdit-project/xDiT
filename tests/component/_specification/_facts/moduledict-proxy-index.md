# Container type checks during path resolution

## Facts

1. A `dict` subclass that declares `__class__ = torch.nn.ModuleDict` passes `isinstance(obj, torch.nn.ModuleDict)`. Its actual class is unrelated. Indexing with `0` and with `"0"` selects different entries.
2. A `list` subclass with a raising `__class__` property supports `obj[0]`, but the same `isinstance` check propagates the property's `RuntimeError`. In both cases `issubclass(type(obj), torch.nn.ModuleDict)` returned false.

Limits. The experiment used synthetic containers and scalar values, with no model or harness code. [module-proxy-misses-hooks.md](module-proxy-misses-hooks.md) covers a different decision about module hooks.

## Consequences

1. `9625f9ed:tests/component/harness/call_tracking.py#L473-L484` chooses the key type with this check. It can select the wrong callable or allow a named key on an ordinary mapping contrary to [component_paths_4.md](../component_paths_4.md): 4.2.2.
2. There, the type check runs outside the indexing exception handler. An exception there escapes the path checks and can end the rank.

## Evidence

On 2026-12-22 with CPython 3.12.3 and torch 2.13.0+git3369fa2, the [CPU experiment](moduledict-proxy-index_code.md) printed `Keys False integer`, `True string tag`, `Container False integer` and `RuntimeError no class read` after the torch version.
