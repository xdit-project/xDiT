# Probe for finally-exit-recursion-limit.md

The arguments are `python` (the clause calls a Python function) or `c` (the clause calls `os._exit()`), and the number of free frames.

```python
import os, sys

def end(code):
    try:
        pass
    finally:
        os._exit(code)

def python_function():
    try:
        raise ValueError
    except Exception:
        pass
    finally:
        end(7)

def c_function():
    try:
        raise ValueError
    except Exception:
        pass
    finally:
        os._exit(7)

def recurse(action, free):
    """Call `action` with `free` more frames available below the limit."""
    if free_frames() > free:
        return recurse(action, free)
    try:
        action()
    except RecursionError:
        print("RecursionError left the finally clause")

def free_frames():
    frame, depth = sys._getframe(1), 0
    while frame:
        frame, depth = frame.f_back, depth + 1
    return sys.getrecursionlimit() - depth

recurse({"python": python_function, "c": c_function}[sys.argv[1]], int(sys.argv[2]))
```

Output: `python 1` prints `RecursionError left the finally clause` and has the exit code 0; `python 2`, `python 3`, `c 1`, `c 2` and `c 3` have the exit code 7.
