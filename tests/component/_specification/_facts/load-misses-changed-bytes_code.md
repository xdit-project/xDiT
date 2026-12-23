# Probe for load-misses-changed-bytes.md

```python
import io, torch
s=torch.get_rng_state(); b=io.BytesIO(); torch.save({"rng":s,"t":torch.arange(1000.)},b); raw=bytearray(b.getvalue())
i=raw.find(bytes(torch.arange(1000.).numpy().tobytes()[400:440])); raw[i]^=0xFF
try: r=torch.load(io.BytesIO(bytes(raw)),weights_only=False); print("flipped byte in a storage: loads; equal:",torch.equal(r["t"],torch.arange(1000.)))
except Exception as e: print("flipped:",type(e).__name__,str(e)[:120])
raw=b.getvalue()
for n,c in (("truncated half",raw[:len(raw)//2]),("empty",b""),("text",b"hello")):
    try: torch.load(io.BytesIO(c),weights_only=False); print(n,"loads")
    except Exception as e: print(n,type(e).__name__,str(e)[:120])
```
