# Delayed status probe

Run from the facts directory. The shell starts a child that ignores SIGTERM before it restores the default disposition for itself.

```python
import runpy, time
run = runpy.run_path("../../_prototypes/pytest_integration/terminal.py")["run_in_pty"]
for end in ["exit 124", "kill -KILL $$", "sleep 3"]:
    # A child inherits SIG_IGN. The parent reports its next action.
    program = "trap '' TERM; sleep 5 & trap - TERM; printf 'ready\\n'; " + end
    args = ["timeout", "--kill-after=1.5", "1", "sh", "-c", program]
    t = time.monotonic()
    chunks = []
    status = run(args, lambda b: chunks.append((b, time.monotonic()-t)), grace_period=1.5)
    print(end, status, time.monotonic()-t, chunks)
```
