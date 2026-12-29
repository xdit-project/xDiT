# Probe of a process whose main thread ended

Run from the facts directory. Remove the line with `dup2` for the case that holds the terminal open.

```python
import os, runpy, sys, time
run = runpy.run_path("../../_prototypes/pytest_integration/terminal.py")["run_in_pty"]
pid_file = "/tmp/zombie_leader.pid"
grandchild = f"""
import ctypes, os, threading, time
null = os.open("/dev/null", 2); os.dup2(null, 1); os.dup2(null, 2)
threading.Thread(target=time.sleep, args=(20,)).start()
open({pid_file!r}, "w").write(str(os.getpid()))
ctypes.PyDLL(None).syscall(60, 0)  # The system call `exit` ends only this thread.
"""
program = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {grandchild!r}]); time.sleep(1)"
print(run([sys.executable, "-c", program], print, grace_period=1))
pid = open(pid_file).read()
for path in [f"/proc/{pid}/stat", *(f"/proc/{pid}/task/{t}/stat" for t in os.listdir(f"/proc/{pid}/task"))]:
    print(path, open(path).read().split(") ")[1][0])
os.kill(int(pid), 9)
```
