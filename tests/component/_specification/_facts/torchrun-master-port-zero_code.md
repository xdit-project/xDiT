# Probe for torchrun-master-port-zero.md

The CPU probe ran with the GPU visibility variables set to empty strings. A repeat does not need this, because `gloo` uses no GPU, so the script below does not set them. `rank.py`:

```python
import os, sys, time, datetime, torch, torch.distributed as d
try:
    d.init_process_group("gloo", timeout=datetime.timedelta(seconds=20)); d.barrier()
    print(f"rank {os.environ['RANK']}/{d.get_world_size()} MASTER_PORT={os.environ['MASTER_PORT']} AGENT_STORE={os.environ.get('TORCHELASTIC_USE_AGENT_STORE')} backend={d.get_backend()} ok", flush=True)
    time.sleep(float(os.environ.get("HOLD","0"))); d.barrier(); d.destroy_process_group()
except Exception as e: print("rank FAIL", os.environ.get("MASTER_PORT"), type(e).__name__, str(e)[:160], flush=True); sys.exit(1)
```

`port_probe.py`, started in the directory of `rank.py`:

```python
import os, subprocess, sys, socket
E={k:v for k,v in os.environ.items() if k not in("RANK","WORLD_SIZE","MASTER_ADDR","MASTER_PORT","LOCAL_RANK","LOCAL_WORLD_SIZE")}
E.update(HOLD="4")
R="rank.py"
def show(n,p,t=70):
    try: o,_=p.communicate(timeout=t)
    except subprocess.TimeoutExpired: p.kill(); o,_=p.communicate(); o+="\n(TIMEOUT)"
    L=[l for l in o.splitlines() if l.startswith("rank") or "Error" in l or "TIMEOUT" in l or "EADDR" in l]
    print(f"[{n}] exit={p.returncode}"); [print("    ",l[:210]) for l in L[:5]]
def P(cmd,env=E): return subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
one=dict(E,RANK="0",LOCAL_RANK="0",WORLD_SIZE="1",LOCAL_WORLD_SIZE="1",MASTER_ADDR="localhost",MASTER_PORT="0")
a,b=P([sys.executable,R],one),P([sys.executable,R],one); show("single rank, port 0, first of two at once",a); show("single rank, port 0, second",b)
T=[sys.executable,"-m","torch.distributed.run","--nproc_per_node=2","--nnodes=1","--node_rank=0","--master_addr=localhost"]
show("torchrun --master_port=0",P(T+["--master_port=0",R]))
a,b=P(T+[R]),P(T+[R]); show("torchrun without --master_port, first of two",a); show("torchrun without --master_port, second",b)
def fp():
    with socket.socket() as s: s.bind(("localhost",0)); return s.getsockname()[1]
a,b=P(T+[f"--master_port={fp()}",R]),P(T+[f"--master_port={fp()}",R]); show("free ports, first",a); show("free ports, second",b)
p=fp(); a,b=P(T+[f"--master_port={p}",R]),P(T+[f"--master_port={p}",R]); show("same port, first",a); show("same port, second",b)
```
