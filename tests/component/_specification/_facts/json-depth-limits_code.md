# Probe for json-depth-limits.md

```python
import json, sys
def max_depth(f, high=200000):
    low = 1
    while high - low > 1:
        middle = (low + high) // 2
        try: f(middle); low = middle
        except RecursionError: high = middle
    return low
def nest(depth):
    value = []
    for _ in range(depth - 1): value = [value]
    return value
def walk(value):
    for item in value: walk(item)
print("loads list", max_depth(lambda d: json.loads("[" * d + "]" * d)))
print("loads dict", max_depth(lambda d: json.loads('{"a":' * d + "1" + "}" * d)))
print("loads hook", max_depth(lambda d: json.loads("[" * d + "]" * d, object_pairs_hook=dict)))
print("dumps", max_depth(lambda d: json.dumps(nest(d))), "repr", max_depth(lambda d: repr(nest(d))))
print("walk", max_depth(lambda d: walk(nest(d))))
sys.setrecursionlimit(3000)
print("limit 3000: loads", max_depth(lambda d: json.loads("[" * d + "]" * d)), "walk", max_depth(lambda d: walk(nest(d))))
for digits in (4300, 4301):
    for f in (lambda: json.dumps(10 ** (digits - 1)), lambda: json.loads("1" * digits)):
        try: f(); print(digits, "ok")
        except Exception as e: print(digits, type(e).__name__)
```

Output: `loads list 9997`, `loads dict 9997`, `loads hook 9997`, `dumps 9997 repr 9997`, `walk 997`, `limit 3000: loads 9997 walk 2997`, then `ok` two times for 4300 digits and `ValueError` two times for 4301 digits.
