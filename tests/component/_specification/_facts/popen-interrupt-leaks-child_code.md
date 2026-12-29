# Probe of a signal during the start of the supervisor

Run from the facts directory.

```python
import collections, os, random, runpy, signal, traceback
run = runpy.run_path("../../_prototypes/pytest_integration/terminal.py")["run_in_pty"]

class Stop(KeyboardInterrupt): pass
def handler(*args): raise Stop

def live_children():
    found = []
    for name in filter(str.isdigit, os.listdir("/proc")):
        try: state, ppid = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()[:2]
        except OSError: continue
        if int(ppid) == os.getpid() and state != "Z": found.append(int(name))
    return found

signal.signal(signal.SIGALRM, handler)
count = collections.Counter()
for _ in range(1500):
    try:
        signal.setitimer(signal.ITIMER_REAL, random.uniform(0.00005, 0.004))
        run(["sleep", "30"], lambda chunk: None, grace_period=0.2)
    except Stop as error:
        frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith(("subprocess.py", "terminal.py"))]
        left = live_children()
        count[frames[-1].name, frames[-1].lineno, bool(left)] += 1
        for pid in left:  # SIGTERM makes the supervisor stop its tree.
            os.kill(pid, signal.SIGTERM); os.waitpid(pid, 0)
print(count)
```
