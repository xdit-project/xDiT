# Code of [save-error-hides-oserror.md](save-error-hides-oserror.md)

## 1. A file object that is full

```python
import io, errno, traceback
import torch


class FullDisk(io.BytesIO):
    """Raise ENOSPC for each write beyond `limit` bytes."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def write(self, data):
        if self.tell() + len(data) > self.limit:
            raise OSError(errno.ENOSPC, "No space left on device")
        return super().write(data)


for limit in (0, 100, 10_000, 4_000_600):
    try:
        torch.save({"a": torch.zeros(1_000_000)}, FullDisk(limit))
    except Exception as e:
        chain = []
        while e is not None:
            chain.append(f"{type(e).__name__}: {str(e).splitlines()[0]}")
            text = "".join(traceback.format_exception(e)) if len(chain) == 1 else text
            e = e.__context__
        print(limit, chain, "in traceback:", "No space left on device" in text)
try:
    torch.save(lambda: 0, io.BytesIO())
except Exception as e:
    print("pickle error:", type(e).__name__, type(e.__context__).__name__)
```

Output for the limits (first line of each exception, then of its `__context__`):

```text
0        OSError: [Errno 28] No space left on device <- OSError: [Errno 28] No space left on device
100      RuntimeError: ... unexpected pos 64 vs 0 <- OSError: [Errno 28] No space left on device
10000    RuntimeError: ... unexpected pos 704 vs 598 <- OSError: [Errno 28] No space left on device
4000600  RuntimeError: ... unexpected pos 704 vs 598 <- OSError: [Errno 28] No space left on device
```

## 2. A real file with a size limit

```python
import os, resource, tempfile
import torch

resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, resource.RLIM_INFINITY))
for numel in (24_000, 26_000, 1_000_000):  # The first one fits.
    directory = tempfile.mkdtemp()
    path = os.path.join(directory, "x.pt")
    try:
        with open(path, "xb") as file:
            torch.save({"a": torch.zeros(numel)}, file)
    except Exception as e:
        os.unlink(path)
        print(numel, type(e), type(e.__context__), os.listdir(directory))  # RuntimeError, OSError, []
print("alive")
```

## 3. The exception of the close

```python
import os, resource, tempfile
import torch


def chain(e):
    names = []
    while e is not None:
        names.append(type(e).__name__)
        e = e.__context__
    return names


with tempfile.TemporaryDirectory() as directory:
    for limit, numel in ((500, 1), (500, 100), (500, 1000), (500, 24_000), (100_000, 40_000)):
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
        path = os.path.join(directory, "x.pt")
        try:
            with open(path, "xb") as file:
                try:
                    torch.save({"a": torch.zeros(numel)}, file)
                except Exception as e:
                    inner = chain(e)
                    raise
        except Exception as e:
            print(limit, numel, "torch.save():", inner, "with:", chain(e))
        os.unlink(path)
```

Output: the size limit, the number of elements, and each exception followed by its `__context__`:

```text
500 1 torch.save(): ['OSError'] with: ['OSError', 'OSError']
500 100 torch.save(): ['OSError'] with: ['OSError', 'OSError']
500 1000 torch.save(): ['RuntimeError', 'OSError'] with: ['OSError', 'RuntimeError', 'OSError']
500 24000 torch.save(): ['RuntimeError', 'OSError'] with: ['OSError', 'RuntimeError', 'OSError']
100000 40000 torch.save(): ['RuntimeError', 'OSError'] with: ['RuntimeError', 'OSError']
```
