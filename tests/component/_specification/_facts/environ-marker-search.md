# A search for processes by an environment variable can miss live processes

## Facts

1. **New process.** Directly after `subprocess.Popen()` returns, `/proc/<pid>/environ` of the child can be empty, and the read raises nothing. This occurred in 413 and 1533 of 3000 starts of `sleep` in two runs. The time until the variable was visible had a median of 20 microseconds and a maximum of 240 microseconds in 1500 starts. With a wait of 10 ms before the read, 0 of 1000 reads missed the variable.
2. **The size of `/proc` hides fact 1.** A search that first lists `/proc/[0-9]*/task/[0-9]*/environ` and then reads the files found a control process, started directly before it, in 800 of 800 searches with about 760 threads on the machine. The list took 4 ms. Limited to the calling process and its child, as an approximation of a small container, the same search missed the control process in 8 of 3000 searches.
3. **Main thread ended.** For a process whose main thread ended while another thread runs, `/proc/<pid>/environ` and `/proc/<pid>/task/<pid>/environ` raise `ProcessLookupError`. `/proc/<pid>/task/<tid>/environ` of the live thread has the environment.

## Consequences

1. A test that uses a control process to show that its search works starts the control process a sufficient time before the search, or waits until its environment is visible. Otherwise the test can fail seldom, mostly on a machine or in a container with few processes.
2. A search that ignores `OSError` and reads only `/proc/<pid>/environ` misses the processes of fact 3 ([zombie-leader-live-threads.md](zombie-leader-live-threads.md)). It must read the files of all threads.
3. An empty `environ` does not show that a process has no such variable.

## How the facts were established

Linux CPU runs on 2026-12-29 with Python 3.12.3 and Linux 6.8.0 ([probes](environ-marker-search_code.md)). The searches of fact 2 used `find_marked_pids()` of [test_rank_program_a.py](../../harness/harness_tests/cpu/test_rank_program_a.py). 300 of the 800 searches ran on 4 CPUs with 32 busy processes. Assumption, not verified in the kernel source: `Popen()` returns when `exec` closes the error pipe of Python, and the kernel sets the environment range of the new program after that.
