# Experiment code of nanosecond-time-values.md

```python
import json, random
from datetime import datetime, timedelta, timezone

random.seed(1)
for limit in (3600 * 10**9, 86400 * 10**9, 2**51, 2**52, 2**53):  # fact 2
    values = [random.randrange(limit) for _ in range(300000)]
    print(limit, sum(round(json.loads(json.dumps(d / 1e9)) * 1e9) != d for d in values))

for days in (1, 10, 60, 120, 400):  # fact 1
    base = days * 86400 * 10**9
    starts = [base + random.randrange(10**15 if days > 20 else 10**12) for _ in range(100000)]
    steps = [(n + 1) / 1e9 - n / 1e9 for n in starts]
    print(days, steps.count(0.0), max(steps))

epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
for s in (1e300, 1e15, 3e11):  # fact 3
    for add in (lambda s: epoch + timedelta(seconds=s), lambda s: datetime.fromtimestamp(s, timezone.utc)):
        try:
            print(s, add(s))
        except Exception as e:
            print(s, type(e).__name__, e)

for text in (  # fact 4
    "2026-12-31T10:00:00.123456789Z", "2026-12-31 10:00:00.123456789Z", "20261231T100000.123456789Z",
    "2026-12-31T10:00:00,123456789Z", "2026-12-31T10:00:00.123456789+00:00", "2026-12-31T10:00:00.12Z",
    "2026-12-31T10:00:00.1234567890123Z",
):
    print(text, datetime.fromisoformat(text))
try:
    datetime.strptime("2026-12-31T10:00:00.123456789Z", "%Y-%m-%dT%H:%M:%S.%fZ")
except ValueError as e:
    print(e)
```
