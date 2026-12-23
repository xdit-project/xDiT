# CPU probe for tcpstore-bind-scope.md

```python
import datetime
import socket
import torch

with socket.socket() as other:
    other.bind(('127.0.0.2', 0))
    other.listen()
    port = other.getsockname()[1]
    with socket.socket() as probe:
        probe.bind(('localhost', port))
        print('localhost bind OK', probe.getsockname())
    try:
        store = torch.distributed.TCPStore('localhost', port, 1, True, datetime.timedelta(seconds=2), multi_tenant=True)
    except Exception as exc:
        print(type(exc).__name__, str(exc)[:300])
```
