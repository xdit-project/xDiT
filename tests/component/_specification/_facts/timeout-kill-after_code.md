# Probe of GNU timeout and Python exit status

```python
import subprocess as s, time, sys
for g in ('0', '0.08', '-1.3'):
    t = time.monotonic()
    p = s.run(['timeout', '--kill-after=' + g, '0.1', 'sh', '-c', "trap '' TERM; sleep 0.5; printf ended"], capture_output=True)
    print(g, p.returncode, round(time.monotonic() - t, 3), p.stdout, p.stderr)
print('sys.exit(-9)', s.run([sys.executable, '-I', '-c', 'import sys; sys.exit(-9)']).returncode)
```
