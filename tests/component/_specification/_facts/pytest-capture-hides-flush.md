# pytest capture hides a missing flush of stdout

## Facts

1. With `capfd` and `capfdbinary`, `sys.stdout` of the test process is an `EncodedFile` with `write_through=True` over a `TemporaryFile(buffering=0)` ([capture.py:492-498](/venv/lib/python3.12/site-packages/_pytest/capture.py#L492-L498)). Thus text from `print()` and bytes from `sys.stdout.buffer.write()` reach the file descriptor without a flush.
2. A function printed a line, ran a child process, and wrote the output of the child to `sys.stdout.buffer`. Two variants were tested, each with one flush removed: the `flush=True` of `print()`, or the `sys.stdout.buffer.flush()` after each write. A `capfdbinary` test of the exact output passed for both variants.
3. In a Python process whose stdout is a pipe, the same variants behaved differently from the original. Without `flush=True`, the printed line came after the output of the child. Without the flush of the buffer, the reader got the output only after the child ended.

## Consequences

1. A `capfd` or `capfdbinary` test does not show that code flushes stdout, in the order of the lines or in the time of the output.
2. A test of a flush runs the code in a child interpreter with a pipe as stdout. To show live output, the test reads the output before it lets the producer end.

## How the facts were established

item: fact 1: source of pytest 9.0.3. item: facts 2-3: one CPU run for each variant on 2026-12-29, Python 3.12.3, with `run_torchrun()` of `harness/testing/instance_runs.py` ([probe](pytest-capture-hides-flush_code.md)).
