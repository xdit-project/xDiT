# Class construction and the effective call override

## Facts

1. A metaclass that reuses the base when the requested name matches can return that base for the same-name subclass request. Assigning the result with the class setter succeeded and left the original class in place.
2. A base class can replace `__call__` in `__init_subclass__`. The resulting subclass was distinct and assignable, but its instances invoked the original method.
3. Both examples satisfied `type(obj) is candidate` after the write. Neither candidate held the supplied override.

Limits. The isolated experiment uses synthetic Python classes. It tests class creation and assignment, without a model or the harness. [type-call-uses-base-metaclass.md](type-call-uses-base-metaclass.md) covers which metaclass runs.

## Consequences

`9625f9ed:tests/component/harness/call_tracking.py#L242-L266` returns the metaclass result directly. Its table (`9625f9ed:tests/component/harness/call_tracking.py#L185-L194`) shares that result for the original class. The path check (`9625f9ed:tests/component/harness/call_tracking.py#L385-L398`) can accept the swap even though calls bypass the handler. Verifying the candidate requires checking both the class relationship and the effective override before caching success.

## Evidence

On 2026-12-22, CPython 3.12.3 printed `Cached True True False original` and `Rewritten False True False original` for the [experiment](swap-missing-override_code.md).
