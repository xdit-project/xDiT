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
