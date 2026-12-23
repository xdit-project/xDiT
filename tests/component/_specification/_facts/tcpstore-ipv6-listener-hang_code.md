# CPU probes for tcpstore-ipv6-listener-hang.md

`port2.py`, started as `timeout 20 python port2.py <4|6|none> <address> <IPV6_V6ONLY or ->`, for item: facts 1, 3-4:

```python
import socket,datetime,sys,signal
from torch.distributed import TCPStore
fam,addr,v6=sys.argv[1],sys.argv[2],sys.argv[3]
def probe(p):
    s=socket.socket()
    try: s.bind(("",p)); return "free"
    except OSError as e: return "busy"
    finally: s.close()
if fam=="none":
    t=TCPStore("localhost",0,1,True,datetime.timedelta(seconds=4)); p=t.port; print("probe while store runs:",probe(p),flush=True)
    for f in("/proc/net/tcp","/proc/net/tcp6"): print(f,[l.split()[1] for l in open(f).readlines()[1:] if l.split()[1].endswith(":%04X"%p) and l.split()[3]=="0A"],flush=True)
    import os; os._exit(0)
l=socket.socket(socket.AF_INET6 if fam=="6" else socket.AF_INET)
if v6!="-": l.setsockopt(socket.IPPROTO_IPV6,socket.IPV6_V6ONLY,int(v6))
l.bind((addr,0)); l.listen(); p=l.getsockname()[1]
print(fam,addr,v6,"probe:",probe(p),flush=True)
try: TCPStore("localhost",p,1,True,datetime.timedelta(seconds=4)); print("  store ok",flush=True)
except Exception as e: print("  store FAIL",type(e).__name__,str(e)[:100].replace("\n"," "),flush=True)
import os; os._exit(0)
```

`rank.py` and `tr.py`, for item: fact 2:

```python
import torch.distributed as d,datetime
d.init_process_group("gloo",timeout=datetime.timedelta(seconds=20)); d.barrier(); print("rank ok",flush=True); d.destroy_process_group()
```

```python
import socket,subprocess,sys,time,os,signal
def probe(p):
    s=socket.socket()
    try: s.bind(("",p)); return "free"
    except OSError: return "busy"
    finally: s.close()
def run(name,p,lim=60):
    t=time.time(); q=subprocess.Popen([sys.executable,"-m","torch.distributed.run","--nproc_per_node=2","--nnodes=1","--node_rank=0","--master_addr=localhost",f"--master_port={p}","rank.py"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    try: o,_=q.communicate(timeout=lim); r=f"exit {q.returncode}"
    except subprocess.TimeoutExpired: os.killpg(q.pid,signal.SIGKILL); o,_=q.communicate(); r=f"still running after {lim}s"
    print(name,"|",r,"| %.0fs"%(time.time()-t),"| ranks ok:",o.count("rank ok"),"| EADDRINUSE" if "EADDRINUSE" in o else "",flush=True)
s=socket.socket(); s.bind(("",0)); p=s.getsockname()[1]; s.close(); run("control, free port",p)
l=socket.socket(socket.AF_INET6); l.bind(("::1",0)); l.listen(); p=l.getsockname()[1]
print("probe IPv4 wildcard:",probe(p)); run("listener on ::1",p)
```
