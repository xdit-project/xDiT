# A kill during `write()` can leave a part of a line, cut at a page boundary

## Facts

A process wrote JSON lines in a loop with `write()` of a line and `flush()` on a text file. It was stopped at a random time, and the end of the file was examined. 1500 trials for each combination:

| Size of a line | SIGKILL | SIGTERM (default action) | `abort()` in another thread | `_exit()` in another thread |
|---|---|---|---|---|
| 300 bytes | 3 | 2 | 1 | 0 |
| 3000 bytes | 31 | 32 | 10 | 0 |
| 30000 bytes | 228 | 227 | 0 | 0 |
| 1000000 bytes | 263 | 257 | 1407 | 1431 |

1. The numbers are the trials after which the last line was incomplete.
2. In each of these trials, the length of the file was a multiple of 4096. Thus only a line that crosses a 4096-byte boundary of the file was cut.
3. No trial left a complete line without its `\n`.

Limits: the process did nothing but write, so the numbers are much higher than for a process that writes rarely. Only the root file system of the development container was tested (`overlay`).

## Consequences

1. One `write()` call for each line and a `flush()` do not make the line atomic when the process is killed, also with SIGTERM.
2. A short line is rarely cut. A long line, for example with a traceback, crosses a boundary more often.
3. A reader of a log of a process that can be killed needs a rule for an incomplete last line.

## How the facts were established

[CPU probe](killed-write-page-boundary_code.md) on 2026-12-30 with Python 3.12.3 and Linux 6.8.0.
