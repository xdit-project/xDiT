# Probe for open-int-path-is-fd.md

```python
import os, warnings
for value, fd in ((True, 1), (1, 1), (False, 0)):
    r, w = os.pipe()
    saved = os.dup(fd)
    os.dup2(r if fd == 0 else w, fd)  # protect the real descriptor
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = open(value)
        name, closefd = f.name, f.buffer.raw.closefd
        f.close()
    try:
        os.fstat(fd); closed = False
    except OSError:
        closed = True
    os.dup2(saved, fd); os.close(saved); os.close(r); os.close(w)
    print(f"open({value!r}): name {name!r}, closefd {closefd}, fd {fd} closed by close(): {closed}, "
          f"warnings {[str(x.message) for x in caught]}")
for value in (True, 1):
    try:
        os.fspath(value)
    except TypeError as e:
        print(f"os.fspath({value!r}): TypeError: {e}; isinstance PathLike: {isinstance(value, os.PathLike)}")
```

Output: `open(True)`, `open(1)`: `closefd True, fd 1 closed by close(): True, warnings []`; `open(False)`: the same
for fd 0; `os.fspath()`: `TypeError: expected str, bytes or os.PathLike object, not bool` (and `not int`),
`isinstance PathLike: False`.
