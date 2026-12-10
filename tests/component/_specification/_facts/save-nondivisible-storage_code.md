# Code of the experiments of [save-nondivisible-storage.md](save-nondivisible-storage.md)

## 1. Probe of 2026-12-09

```python
u8 = torch.arange(10, dtype=torch.uint8); f32 = u8[:8].view(torch.float32); torch.save(f32, buf)  # succeeds
torch.load(buf, weights_only=False)  # RuntimeError: record size (10 bytes) does not match expected size ...
```

## 2. Probe of 2026-12-10

```python
import io, torch
from torch.storage import _new_dtypes, _dtype_to_storage_type_map
Q = {torch.qint8, torch.qint32, torch.quint8, torch.quint4x2, torch.quint2x4}
legacy = [d for d in _dtype_to_storage_type_map() if d not in Q]
for group, dts in (('new', sorted(_new_dtypes(), key=str)), ('legacy', sorted(legacy, key=str))):
    for dt in dts:
        e = torch.empty(0, dtype=dt).element_size()
        if e == 1:
            print(group, dt, 'element_size 1: skipped'); continue
        u8 = torch.arange(2 * e + 1, dtype=torch.uint8)  # storage nbytes 2e+1: not a multiple of e
        t = u8[: 2 * e].view(dt)                         # 2 elements on that storage
        b = io.BytesIO()
        try: torch.save(t, b)
        except Exception as ex: print(group, dt, 'save FAIL', type(ex).__name__); continue
        b.seek(0)
        try: r = torch.load(b, weights_only=False)
        except Exception as ex: print(group, dt, 'save ok; load FAIL', type(ex).__name__, str(ex)[:110]); continue
        same = r.dtype == t.dtype and r.shape == t.shape and torch.equal(r.view(torch.uint8), t.view(torch.uint8))
        print(group, dt, 'save ok; load ok; equal bytes:', same, '; loaded nbytes', r.untyped_storage().nbytes())
```

Output (the lines for dtypes with the element size 1 are left out):

```text
new torch.bits16 save ok; load ok; equal bytes: True ; loaded nbytes 5
new torch.complex32 save ok; load ok; equal bytes: True ; loaded nbytes 9
new torch.uint16 save ok; load ok; equal bytes: True ; loaded nbytes 5
new torch.uint32 save ok; load ok; equal bytes: True ; loaded nbytes 9
new torch.uint64 save ok; load ok; equal bytes: True ; loaded nbytes 17
legacy torch.bfloat16 save ok; load FAIL RuntimeError record size (5 bytes) does not match expected size (4 bytes = 4 elements * 1 bytes/element) for dtype Byte
legacy torch.complex128 save ok; load FAIL RuntimeError record size (33 bytes) does not match expected size (32 bytes = 32 elements * 1 bytes/element) for dtype Byte
legacy torch.complex64 save ok; load FAIL RuntimeError record size (17 bytes) does not match expected size (16 bytes = 16 elements * 1 bytes/element) for dtype Byte
legacy torch.float16 save ok; load FAIL RuntimeError record size (5 bytes) does not match expected size (4 bytes = 4 elements * 1 bytes/element) for dtype Byte
legacy torch.float32 save ok; load FAIL RuntimeError record size (9 bytes) does not match expected size (8 bytes = 8 elements * 1 bytes/element) for dtype Byte
legacy torch.float64 save ok; load FAIL RuntimeError record size (17 bytes) does not match expected size (16 bytes = 16 elements * 1 bytes/element) for dtype Byte
legacy torch.int16 save ok; load FAIL RuntimeError record size (5 bytes) does not match expected size (4 bytes = 4 elements * 1 bytes/element) for dtype Byte
legacy torch.int32 save ok; load FAIL RuntimeError record size (9 bytes) does not match expected size (8 bytes = 8 elements * 1 bytes/element) for dtype Byte
legacy torch.int64 save ok; load FAIL RuntimeError record size (17 bytes) does not match expected size (16 bytes = 16 elements * 1 bytes/element) for dtype Byte
```
