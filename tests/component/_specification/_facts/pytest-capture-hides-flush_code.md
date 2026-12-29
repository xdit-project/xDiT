# Probe of `pytest-capture-hides-flush.md`

The parent reads the pipe before it creates the file that lets the producer end. `sys.path` of the child contains the root of the package `harness`.

```python
import os, select, subprocess, sys, tempfile, time

CALL = "import sys; from harness.testing.instance_runs import run_torchrun; run_torchrun(sys.argv[1:], 20.0)"
PRODUCER = "import os,sys,time\nos.write(1,b'first\\n')\nwhile not os.path.exists(sys.argv[1]): time.sleep(.02)"

with tempfile.TemporaryDirectory() as directory:
    go = os.path.join(directory, "go")
    process = subprocess.Popen(
        [sys.executable, "-c", CALL, sys.executable, "-c", PRODUCER, go], stdout=subprocess.PIPE
    )
    live = b""
    end = time.time() + 4
    while time.time() < end and b"first\n" not in live:
        if select.select([process.stdout], [], [], 0.1)[0]:
            live += os.read(process.stdout.fileno(), 65536)
    open(go, "x").close()
    rest = process.stdout.read()
    process.wait()
# Original: `live` is the printed command and then "first". Without flush=True: `live` is only "first", and `rest` is the
# command. Without the flush of the buffer: `live` is only the command, and `rest` is "first".
```
