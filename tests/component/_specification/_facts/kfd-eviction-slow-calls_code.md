# Code of kfd-eviction-slow-calls.md

The sampler of the queue evictions and the kernel counters. It needs no GPU and runs next to the job.

```python
"""usage: kfd_sampler.py <out>. Every 0.1 s, one JSON line: wall time, evicted_ms of each KFD process and GPU (host pids), dirty/writeback pages, PSI totals."""
import glob, json, sys, time
def rd(p):
    try: return open(p).read()
    except OSError as e: return f"ERR {e.errno}"
with open(sys.argv[1], "w") as f:
    while True:
        ev = {}
        for p in glob.glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms"):
            q = p.split("/"); ev[f"{q[-3]}/{q[-2][6:]}"] = rd(p).strip()
        vm = dict(l.split() for l in rd("/proc/vmstat").splitlines())
        psi = {k: [int(l.rsplit("total=")[1]) for l in rd(f"/proc/pressure/{k}").splitlines() if "total=" in l] for k in ("cpu", "io", "memory")}
        f.write(json.dumps({"t": time.time(), "ev": ev, "vm": {k: int(vm.get(k, 0)) for k in ("nr_dirty", "nr_writeback", "allocstall_normal", "allocstall_movable", "compact_stall", "compact_daemon_migrate_scanned", "compact_daemon_wake", "thp_collapse_alloc", "pgmigrate_success", "thp_split_page")}, "psi": psi}) + "\n")
        f.flush(); time.sleep(0.1)
```

The probes. `install(runner)` runs after `points.after_load(runner)` in the rank program. The run without the harness work calls `runner.run(input_args)` repeatedly in place of `run_phase()` and the later phases.

```python
"""Probes for slow transformer calls. install(runner) hooks both transformers, their blocks and the block sublayers.

One JSON line per transformer call goes to $PROBE_DIR/probe_rank<r>.jsonl: host and GPU time of each marker in seconds since
the call start, garbage collections, and allocator counters. A call longer than $PROBE_STALL_S gets stack dumps.
"""
import ctypes, faulthandler, gc, json, os, subprocess, threading, time
import torch

DIR, STALL = os.environ["PROBE_DIR"], float(os.environ.get("PROBE_STALL_S", "3"))
RANK = int(os.environ["LOCAL_RANK"])
os.makedirs(DIR, exist_ok=True)
_out = open(f"{DIR}/probe_rank{RANK}.jsonl", "a")
_stacks = open(f"{DIR}/pystack_rank{RANK}.txt", "a")
_call = None
_count = 0
_gc_start = 0
KEYS = ("num_alloc_retries", "num_device_alloc", "num_device_free", "reserved_bytes.all.current", "allocated_bytes.all.current")


def _mem():
    s = torch.cuda.memory_stats()
    return {k: s.get(k, 0) for k in KEYS}


def _gc_cb(phase, info):
    global _gc_start
    if phase == "start":
        _gc_start = time.monotonic_ns()
    elif _call is not None:
        _call["gc"].append([info["generation"], (time.monotonic_ns() - _gc_start) / 1e9])


def _native_dump(n):
    if os.environ.get("PROBE_NATIVE", "0") != "1":
        return
    for i in range(3):
        with open(f"{DIR}/native_rank{RANK}_call{n}_{i}.txt", "w") as f:
            subprocess.run(["py-spy", "dump", "--native", "--pid", str(os.getpid())], stdout=f, stderr=f, timeout=60)
        time.sleep(1)


def _mark(tag):
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    _call["marks"].append((tag, time.monotonic_ns(), e))


def _begin(name):
    def hook(m, args):
        global _call, _count
        torch.cuda.synchronize()
        _count += 1
        _call = {"n": _count, "name": name, "t0": time.monotonic_ns(), "wall": time.time(), "marks": [], "gc": [], "mem0": _mem()}
        _mark("start")
        faulthandler.dump_traceback_later(STALL, repeat=False, file=_stacks)
        _call["timer"] = threading.Timer(STALL + 0.5, _native_dump, (_count,))
        _call["timer"].daemon = True
        _call["timer"].start()
    return hook


def _end(m, args, out):
    global _call
    _mark("end")
    host_end = time.monotonic_ns()
    torch.cuda.synchronize()
    c, _call = _call, None
    faulthandler.cancel_dump_traceback_later()
    c["timer"].cancel()
    t0, first = c["t0"], c["marks"][0][2]
    marks = [[tag, (h - t0) / 1e9, first.elapsed_time(e) / 1e3] for tag, h, e in c["marks"]]
    _out.write(json.dumps({"rank": RANK, "n": c["n"], "name": c["name"], "wall": c["wall"], "host_end": (host_end - t0) / 1e9,
                           "sync_end": (time.monotonic_ns() - t0) / 1e9, "gc": c["gc"], "mem0": c["mem0"], "mem1": _mem(), "marks": marks}) + "\n")
    _out.flush()


def install(runner):
    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1 & (2**64 - 1)), 0, 0, 0)  # PR_SET_PTRACER_ANY, for py-spy
    gc.callbacks.append(_gc_cb)
    for name in ("transformer", "transformer_2"):
        t = getattr(runner.model.pipe, name)
        t.register_forward_pre_hook(_begin(name))
        for i, b in enumerate(t.blocks):
            for part in ("", "attn1", "attn2", "ffn"):
                m = getattr(b, part) if part else b
                tag = f"{i}.{part or 'block'}"
                # `if _call`: a replay of a block alone runs outside of a transformer call.
                m.register_forward_pre_hook(lambda m, a, tag=tag: _call and _mark(tag + "<"))
                m.register_forward_hook(lambda m, a, o, tag=tag: _call and _mark(tag + ">"))
        t.register_forward_hook(_end)
```
