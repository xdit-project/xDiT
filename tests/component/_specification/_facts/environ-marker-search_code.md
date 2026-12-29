# Probes of `/proc/<pid>/environ`

New process (fact 1):

```python
import os, subprocess
env = {**os.environ, "MARK_X": "1"}
empty = 0
for _ in range(3000):
    process = subprocess.Popen(["sleep", "5"], env=env)
    empty += open(f"/proc/{process.pid}/environ", "rb").read() == b""
    process.kill()
    process.wait()
print(empty)
```

Main thread ended (fact 3):

```python
import glob, os, subprocess, sys, time
program = (
    "import ctypes, threading, time; threading.Thread(target=time.sleep, args=(4,)).start(); "
    "ctypes.CDLL(None).syscall(60, 0)"  # The system call `exit` (x86-64) ends only this thread.
)
process = subprocess.Popen([sys.executable, "-c", program], env={**os.environ, "MARK_X": "1"})
time.sleep(1.5)
for path in [f"/proc/{process.pid}/environ", *glob.glob(f"/proc/{process.pid}/task/*/environ")]:
    try:
        print(path, b"MARK_X=1" in open(path, "rb").read().split(b"\0"))
    except OSError as error:
        print(path, repr(error))
process.wait()
```
