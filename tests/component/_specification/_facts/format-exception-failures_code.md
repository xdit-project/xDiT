# Probe for format-exception-failures.md

```python
import traceback
class BadStr(Exception):
    def __str__(self): raise RuntimeError("no str")
class BadNotes(Exception):
    @property
    def __notes__(self): raise RuntimeError("no notes")
class BadNote(Exception):
    __notes__ = [BadStr()]
class BadCause(Exception):
    @property
    def __cause__(self): raise RuntimeError("no cause")
for cls in (BadStr, BadNotes, BadNote, BadCause):
    try: raise cls("m")
    except Exception as e:
        try: print(cls.__name__, "formatted", repr("".join(traceback.format_exception(e)).splitlines()[-1]))
        except Exception as e2: print(cls.__name__, "raises", type(e2).__name__)
        try: f"{e}"
        except Exception as e2: print("  str() raises", type(e2).__name__)
```

Output: `BadStr formatted 'BadStr: <exception str() failed>'`; `  str() raises RuntimeError`; `BadNotes formatted "Ignored error getting __notes__: RuntimeError('no notes')"`; `BadNote formatted '<note str() failed>'`; `BadCause raises RuntimeError`.

Second probe (item: facts 5-7 of the description):

```python
import traceback
def failing(name):
    def get(self): raise RuntimeError(name)
    return type("Bad" + name, (Exception,), {name: property(get)})("m")
bad_text = SyntaxError("m")
bad_text.filename, bad_text.lineno, bad_text.offset, bad_text.text = "f", 1, 1, 5
names = ("__cause__", "__context__", "__suppress_context__", "__traceback__")
def f(e): raise e
group = ExceptionGroup("g", [ValueError("good"), failing("__cause__")])
for error in (*map(failing, names), bad_text, group):
    try: f(error)
    except Exception as e:
        for name, call in (
            ("format_exception", lambda: traceback.format_exception(e)),
            ("chain=False", lambda: traceback.format_exception(e, chain=False)),
            ("format_tb", lambda: traceback.format_tb(e.__traceback__)),
            ("format_tb, base", lambda: traceback.format_tb(BaseException.__traceback__.__get__(e))),
        ):
            try: print(type(e).__name__, name, "in f" in "".join(call()))
            except Exception as e2: print(type(e).__name__, name, "raises", type(e2).__name__)
```

Output: `format_exception` and `chain=False` raise for all six exceptions (`AttributeError` for the `SyntaxError`, otherwise `RuntimeError`). `format_tb` prints `True`, but raises for `Bad__traceback__`. `format_tb, base` prints `True` for all six.
