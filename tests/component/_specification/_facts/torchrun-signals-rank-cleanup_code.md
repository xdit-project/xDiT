# Probe for torchrun-signals-rank-cleanup.md

All files were in `/tmp/arech_s23`. The GPU visibility variables were empty strings.

`rank.py`, for one signal (facts 3-4, 6). `ignore` makes the rank ignore SIGTERM and SIGINT, `child` starts a child process:

```python
import os, signal, subprocess, sys, time
mode = sys.argv[1]
child = subprocess.Popen(["sleep", "300"]) if "child" in mode else None
if "ignore" in mode:
    signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
print(f"rank={os.environ['RANK']} pid={os.getpid()} ppid={os.getppid()} pgid={os.getpgrp()} sid={os.getsid(0)} child={child.pid if child else None}", flush=True)
time.sleep(300)
```

`exp.py`, called with the arguments `plain,child SIGTERM process`, `plain,child SIGINT process`, `plain,child SIGKILL process`,
`plain,child SIGKILL group` and `ignore,child SIGTERM process`:

```python
"""Start torchrun with 2 sleeping CPU ranks, send one signal, report which processes are left."""
import os, re, signal, subprocess, sys, time, threading
mode, sig, target = sys.argv[1], getattr(signal, sys.argv[2]), sys.argv[3]
extra = sys.argv[4:]
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
p = subprocess.Popen(["torchrun", "--nnodes=1", "--nproc_per_node=2", "--master_port=0", *extra, "/tmp/arech_s23/rank.py", mode],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
lines = []
t = threading.Thread(target=lambda: [lines.append(x.rstrip()) for x in p.stdout], daemon=True); t.start()
end = time.monotonic() + 90
while sum(x.startswith("rank=") for x in lines) < 2 and time.monotonic() < end: time.sleep(.1)
time.sleep(1)
print("torchrun pid", p.pid, "pgid", os.getpgid(p.pid), "sid", os.getsid(p.pid))
ranks = [x for x in lines if x.startswith("rank=")]; print(*ranks, sep="\n")
pids = [int(m) for x in ranks for m in re.findall(r" pid=(\d+)", x)]
kids = [int(m) for x in ranks for m in re.findall(r"child=(\d+)", x)]
def alive(q):
    try: return open(f"/proc/{q}/stat").read().rsplit(")",1)[1].split()[0] not in "ZX"
    except OSError: return False
t0 = time.monotonic()
(os.kill if target == "process" else os.killpg)(p.pid, sig)
try: code = p.wait(80)
except subprocess.TimeoutExpired: code = "still running after 80 s"
print(f"{sys.argv[1:]}: torchrun returncode={code} after {time.monotonic()-t0:.1f} s; ranks alive={[q for q in pids if alive(q)]}; rank children alive={[q for q in kids if alive(q)]}")
time.sleep(2)
print("  after 2 s more: ranks alive", [q for q in pids if alive(q)], "children alive", [q for q in kids if alive(q)])
for q in pids + kids:
    if alive(q): os.kill(q, signal.SIGKILL)
if p.poll() is None: p.kill()
```

`rank2.py`, for the parents (facts 4-7):

```python
import os, signal, subprocess, sys, time
mode = sys.argv[1]
if "childignore" in mode:
    child = subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"]); time.sleep(1)
if "rankignore" in mode:
    signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
with open(f"/tmp/arech_s23/pids.{sys.argv[2]}", "a") as f:
    f.write(f"{os.getpid()} {child.pid if 'childignore' in mode else ''}\n")
time.sleep(300)
```

`driver.py`, the parent. `run` is `subprocess.run(timeout=...)`, `term` sends one SIGTERM, `twice` and `thrice` send more,
and `newsession` starts torchrun in a new session:

```python
import subprocess, sys, time
how, mode, tag, limit = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
cmd = ["torchrun", "--nnodes=1", "--nproc_per_node=2", "--master_port=0", "/tmp/arech_s23/rank2.py", mode, tag]
t = time.monotonic()
if how == "run":
    try: subprocess.run(cmd, timeout=limit)
    except subprocess.TimeoutExpired: print(tag, "subprocess.run raised TimeoutExpired", round(time.monotonic()-t,1), flush=True)
else:
    with subprocess.Popen(cmd, start_new_session=(how == "newsession")) as p:
        try: p.wait(limit)
        except BaseException as e:
            if how == "twice":
                p.terminate(); time.sleep(3); print(tag, "second SIGTERM", flush=True)
            if how == "thrice":
                p.terminate(); time.sleep(3); p.terminate(); time.sleep(3); print(tag, "third SIGTERM", flush=True)
            p.terminate(); p.wait()
            print(tag, type(e).__name__, "torchrun code", p.returncode, round(time.monotonic()-t,1), flush=True)
```

`left.sh <tag> <seconds> [keep]` shows which ranks are alive after a wait, and kills them without `keep`:

```bash
sleep "${2:-1}"; for q in $(cat /tmp/arech_s23/pids.$1); do s=$(sed 's/.*) //' /proc/$q/stat 2>/dev/null | cut -c1); case "$s" in ""|Z|X) echo "$1: $q gone";; *) echo "$1: $q ALIVE"; [ "$3" = keep ] || kill -9 $q;; esac; done
```

The cases, all at the same time:

```bash
(python driver.py run plain a_run 15; bash left.sh a_run 1) &
(python driver.py term plain b_term 15; bash left.sh b_term 1) &
(python driver.py twice rankignore c_twice 15; bash left.sh c_twice 1) &
(python driver.py thrice rankignore d_thrice 15; bash left.sh d_thrice 1) &
(python driver.py term childignore e_child 15; bash left.sh e_child 1) &
(timeout 15 python driver.py term plain f_outer 200; bash left.sh f_outer 5) &
(timeout 15 python driver.py newsession plain g_outernew 200; bash left.sh g_outernew 5) &
(timeout 15 python driver.py term rankignore h_outerign 200; bash left.sh h_outerign 5 keep; bash left.sh h_outerign 32) &
```

Alive at the end: the ranks of `a_run`, `d_thrice` and `g_outernew`, and the child processes of `e_child`.

## Facts 8-9

The files were in `/tmp/s23x`. `rank.py`:

```python
import subprocess, sys, time
# The child has a session of its own, so the signal that torchrun sends to the process group of the rank misses it.
subprocess.Popen(["sleep", "77.25"], start_new_session=True)
time.sleep(300)
```

`probe.py`, called with `direct <port>` (left: 2 processes, status 1) and `helper <port>` (left: 0, status 124):

```python
import os, subprocess, sys, time
sys.path.insert(0, "/app/xDiT/tests/component/_prototypes/pytest_integration")
from terminal import run_in_pty
def alive():
    out = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                c = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
                s = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0]
            except OSError: continue
            if s != "Z" and (b"77.25" in c or b"/tmp/s23x/rank.py" in c): out.append(int(p))
    return out
port = sys.argv[2]
cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--nnodes=1", "--node_rank=0", "--master_addr=localhost", f"--master_port={port}", "/tmp/s23x/rank.py"]
t = time.time()
if sys.argv[1] == "direct":
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(15); before = len(alive()); p.terminate(); r = p.wait()
else:
    seen = []
    r = run_in_pty(["timeout", "--kill-after=45", "15", *cmd], lambda b: seen.append(len(alive())), grace_period=45); before = max(seen, default="-")
left = alive()
print(sys.argv[1], "status", r, "alive before", before, "left", len(left), "seconds", round(time.time() - t, 1))
```

The cases of fact 9 with processes or ranks that ignore SIGTERM used the same start, with `signal.signal(signal.SIGTERM, signal.SIG_IGN)` in these processes.

## Fact 10

The files were in `/tmp/s23sig`. `rank.py`:

```python
import signal, time, os, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
open(f"{sys.argv[1]}.rank{os.environ['LOCAL_RANK']}", "w").write(str(os.getpid()))
time.sleep(300)
```

`caller.py`:

```python
import sys, os
sys.path.insert(0, "/app/xDiT/tests/component/_prototypes/pytest_integration")
sys.dont_write_bytecode = True
from terminal import run_in_pty
tag, prefix = sys.argv[1], sys.argv[2].split()
out = open(tag + ".out", "wb", buffering=0)
r = run_in_pty([*prefix, sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "rank.py", tag], out.write, grace_period=45)
open(tag + ".status", "w").write(str(r))
```

`one.py` starts the caller, sends it one signal, and prints when each process ended:

```python
import sys, os, time, subprocess, signal
name, prefix, how = sys.argv[1:4]
def alive(p):
    try: return open(f"/proc/{p}/stat").read().rsplit(")",1)[1].split()[0] != "Z"
    except OSError: return False
def ppid(p): return int(open(f"/proc/{p}/stat").read().rsplit(")",1)[1].split()[1])
c = subprocess.Popen([sys.executable, "caller.py", name, prefix], start_new_session=True)
f = [f"{name}.rank{i}" for i in (0,1)]
while not all(os.path.exists(x) and open(x).read() for x in f): time.sleep(.05)
ranks = [int(open(x).read()) for x in f]; tr = ppid(ranks[0]); time.sleep(1)
t0 = time.monotonic(); os.kill(c.pid, getattr(signal, how))
procs = {"torchrun": tr, "rank0": ranks[0], "rank1": ranks[1], "caller": c.pid}; end = {}
start = time.monotonic()
while len(end) < 4 and time.monotonic() - start < 110:
    c.poll()
    for k, p in procs.items():
        if k not in end and not alive(p): end[k] = time.monotonic()
    time.sleep(.05)
base = t0
print(name, {k: round(v-base,1) for k,v in end.items()}, "left", [k for k in procs if k not in end], "status", open(name+".status").read() if os.path.exists(name+".status") else None, flush=True)
```

The cases, three runs each, all at the same time:

```bash
python one.py sup_timeout_$i "timeout --kill-after=45 300" SIGTERM &
python one.py sup_fg_$i "timeout --foreground --kill-after=45 300" SIGTERM &
python one.py sup_plain_$i "env" SIGTERM &
python one.py int_timeout_$i "timeout --kill-after=45 300" SIGINT &
```

## Fact 11

`rank.py`:

```python
import signal,time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
import os; os.write(1,b"up\n"); time.sleep(200)
```

`m.py`, in the same directory. The first set of cases also had the values 3 and 5, and 4 together with 9:

```python
import os,signal,subprocess,sys,time,threading
def one(v,var,i):
    env={k:x for k,x in os.environ.items() if "SHUTDOWN_TIMEOUT" not in k}
    env.update({k:str(x) for k,x in var.items()}); env["OMP_NUM_THREADS"]="1"
    p=subprocess.Popen([sys.executable,"-m","torch.distributed.run","--nproc_per_node=4","--master_port=%d"%(29610+i),"rank.py"],env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    n=0
    while n<4: n+= "up" in p.stdout.readline()
    t=time.monotonic(); p.send_signal(signal.SIGTERM); p.wait()
    d=time.monotonic()-t
    print(var,"stop %.2f s"%d,"1.3*v=%.1f"%(1.3*v),"OK" if d<1.3*v else "TOO LATE",flush=True)
P="PET_SHUTDOWN_TIMEOUT";T="TORCH_ELASTIC_SHUTDOWN_TIMEOUT"
c=[(1,{P:1}),(1,{T:1}),(1,{P:1}),(0,{T:0}),(2,{T:2}),(2,{P:2})]
ts=[threading.Thread(target=one,args=(v,x,i)) for i,(v,x) in enumerate(c)]
[t.start() for t in ts];[t.join() for t in ts]
```
