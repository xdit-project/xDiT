# `traceback.format_exception()` survives most broken exceptions

## Facts

With Python `3.12.3`:

1. `str(e)` and `f"{e}"` raise when `__str__()` of the exception raises.
2. `traceback.format_exception(e)` does not raise for such an exception. It writes `<exception str() failed>` in place of the message.
3. It also does not raise when `__notes__` is a property that raises (it writes `Ignored error getting __notes__: ...`), or when `str()` of a note raises (it writes `<note str() failed>`).
4. It raises when the read of `__cause__` raises, for example for an exception class whose `__cause__` is a property that raises.
5. It also raises when the read of `__context__`, `__suppress_context__` or `__traceback__` raises, and for a `SyntaxError` with a `text` that is not a `str`. `chain=False` does not help in any of these cases.
6. `traceback.format_tb(e.__traceback__)` still returns the stack in each of these cases, except when the class overrides `__traceback__`. `traceback.format_tb(BaseException.__traceback__.__get__(e))` returns it also then.
7. For an `ExceptionGroup`, one member that cannot be formatted makes the format of the whole group raise, so the messages and the stacks of the other members are lost too. The stack of the group itself is still available as in item: facts 6.
8. A failure for lack of memory or stack depth was not tested.

## Consequences

1. A text `<type>: <message>` needs a fallback for `str(e)`. The formatted traceback needs one only for rare failures, and the fallback can keep the stack: `format_tb()` with the descriptor of the base class.
2. A test of the fallback of the traceback can use an exception class whose `__cause__` property raises, without a replacement of `traceback.format_exception()`.

## How the facts were established

[CPU probe](format-exception-failures_code.md) on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3). item: facts 5-7: the second probe of the appendix, on 2026-12-29, with the same interpreter.
