# Probe for killed-write-page-boundary.md

It ran once for each size and each way of the stop, with 1500 trials.

```python
"""usage: k.py <record size> <signal|abort_thread|exit_thread> <trials>. A child writes records as RankLogWriter does and is stopped at a random time."""
import os,sys,signal,random,json,time,threading,ctypes
size,how,n=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); rnd=random.Random(size)
p=f'/tmp/{size}_{how}.jsonl'; libc=ctypes.CDLL(None)
cut=nonl=0; ex=[]
for _ in range(n):
    if os.path.exists(p): os.remove(p)
    d=rnd.uniform(.002,.012); pid=os.fork()
    if pid==0:
        import resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if how=='abort_thread': threading.Thread(target=lambda:(time.sleep(d),libc.abort()),daemon=True).start()
        if how=='exit_thread': threading.Thread(target=lambda:(time.sleep(d),libc._exit(1)),daemon=True).start()
        f=open(p,'x',encoding='utf-8'); i=0; pad='x'*(size-40)
        while True: i+=1; f.write(json.dumps({'i':i,'pad':pad})+'\n'); f.flush()
    if how.startswith('SIG'): time.sleep(d); os.kill(pid,getattr(signal,how))
    os.waitpid(pid,0)
    b=open(p,'rb').read() if os.path.exists(p) else b''
    last=b.rsplit(b'\n',1)[-1]
    if last:
        try: json.loads(last); nonl+=1
        except ValueError: cut+=1; ex.append(len(b)%4096)
os.path.exists(p) and os.remove(p)
print(f'{size:>7} B {how:<12} trials {n}: truncated {cut}, only newline missing {nonl}, file length % 4096: {sorted(set(ex))[:6]}')
```
