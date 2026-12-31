# Check of the rank logs and of the replay files of M2

Appendix of [wan22-m2-harness-run.md](wan22-m2-harness-run.md). Started in `xDiT/tests/component/` with that directory in `PYTHONPATH` and the configuration directory as the argument.

```python
import collections, os, sys
from datetime import datetime
from pathlib import Path
from harness.rank_log_reader import read_records
from harness.rank_log import record_time
from harness.data_files import read_outputs, flatten_outputs
import torch, hashlib
D=Path(sys.argv[1])
SEQ=("ABOUT_TO_START","DUMPED","PRE_FIDELITY","FIDELITY_PASSED","PRE_REPLAY","REPLAYED")
A=[read_records(str(D/f"A_rank_{r}.jsonl")) for r in range(8)]
allcaps=[];orders=set();hashes=collections.defaultdict(list)
for r in range(8):
    R=list(read_records(str(D/f"B_rank_{r}.jsonl")))
    a=list(A[r])
    seq=collections.defaultdict(list);t=collections.defaultdict(dict);case={}
    for x in R:
        if "status" in x:
            if "call" not in x: print("NO CALL",x); continue
            seq[x["call"]].append(x["status"]);t[x["call"]][x["status"]]=record_time(x);case[x["call"]]=x["case"]
    acalls={x["call"] for x in a if x.get("status")=="DUMPED"}
    ok=all(tuple(s)==SEQ for s in seq.values())
    odd=[x for x in R if {"exception","warnings","audit_issues","reason","traceback","runner_factory"}&x.keys()]
    d=[f for x in R if x.get("status")=="DUMPED" for g in x["files"] for f in g]
    pre={x["call"]:x["file"] for x in R if x.get("status")=="PRE_REPLAY"}
    rep={x["call"]:x["file"] for x in R if x.get("status")=="REPLAYED"}
    ph=[(x["phase"],record_time(x)) for x in R if "phase" in x]+[("end",record_time(R[-1]))]
    dur={ph[i][0]:(ph[i+1][1]-ph[i][1]).total_seconds() for i in range(len(ph)-1)}
    ex=[x["duration_excluded"] for x in R if "duration_excluded" in x][-1]
    print(r,"started",R[0].get("started"),R[0].get("world_size"),"last",R[-1].get("finished"),"calls",len(seq),dict(collections.Counter(case.values())),"same calls as A",set(seq)==acalls,"seq ok",ok,"odd",odd)
    print("  dumped files",len(d),"still exist",sum((D/f).exists() for f in d),"file= equal",pre==rep,"replay files exist",all((D/f).exists() for f in rep.values()),"dur",dur,"excl",round(ex,2),"init total",(ph[0][1]-record_time(R[0])).total_seconds())
    m=lambda s,e:sorted((((v[e]-v[s]).total_seconds(),c) for c,v in t.items()),reverse=True)[:2]
    print("  cap",m(*SEQ[:2]),"fid",m(*SEQ[2:4]),"rep",m(*SEQ[4:]))
    gaps=[(record_time(y)-record_time(x)).total_seconds() for x,y in zip(R,R[1:])]
    print("  longest gap",max(gaps))
    orders.add(tuple(x["call"] for x in R if x.get("status")=="PRE_REPLAY"))
    for c,f in rep.items():
        b=flatten_outputs(read_outputs(str(D/f))); o=flatten_outputs(read_outputs(str(D/f.replace("B_","A_",1).replace("replay.pt","outputs.pt"))))
        bi=b.items() if isinstance(b,dict) else enumerate(b)
        od=dict(o.items() if isinstance(o,dict) else enumerate(o))
        for k,v in bi:
            if not isinstance(v,torch.Tensor): print("  nontensor",c,k,type(v));continue
            v=v.cpu();w=od[k].cpu()
            assert v.shape==w.shape
            x,y=v.double().flatten(),w.double().flatten()
            hashes[c].append((hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:8],str(v.dtype),str(w.dtype),bool(v.isfinite().all()),bool(v.min()!=v.max()),float((x-y).norm()/y.norm()),float((x-y).abs().max()),float(torch.dot(x,y)/x.norm()/y.norm())))
print("same order",len(orders)==1)
for c,h in hashes.items(): print(c,"distinct",len({x[0] for x in h}),{x[1:5] for x in h},"relL2 max",max(x[5] for x in h),"maxabs",max(x[6] for x in h),"cos min",min(x[7] for x in h))
print("B files", len(list(D.glob("B_*"))), "A pt",len(list(D.glob("A_*.pt"))))
for g in ("B_*_replay.pt","A_*.pt"): print(g,len(list(D.glob(g))),sum(p.stat().st_size for p in D.glob(g))/1e9)
```
