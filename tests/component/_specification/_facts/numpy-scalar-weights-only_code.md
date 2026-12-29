# Probe of a NumPy scalar in an outputs file

See [numpy-scalar-weights-only.md](numpy-scalar-weights-only.md). Run from `tests/component/` with `PYTHONPATH=.` on CPU.

```python
import os, tempfile, numpy, torch
from harness.data_files import read_outputs, save_outputs
with tempfile.TemporaryDirectory() as d:
    for value in (numpy.float64(2.5), 2.5):
        path = f"{d}/{type(value).__name__}"
        save_outputs(path, value)
        for forced in ("0", "1"):
            os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = forced
            try: print(type(value).__name__, forced, read_outputs(path))
            except RuntimeError as e: print(type(value).__name__, forced, type(e.__cause__).__name__, "multiarray.scalar" in str(e))
```
