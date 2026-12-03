"""Run isolated ranks and require both their results and clean process exits."""

import multiprocessing
import queue
import time
import traceback

import pytest


def _worker_entry(worker, rank, world_size, init_method, result_queue, args):
    try:
        worker(rank, world_size, init_method, result_queue, *args)
    except BaseException:
        # Include failures in worker cleanup, after it has already sent a result.
        result_queue.put(("error", rank, traceback.format_exc()))
        raise


def _stop(processes):
    """Reap all started workers, including workers that ignore SIGTERM."""
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    return [process.pid for process in processes if process.is_alive()]


def run_spawned(worker, init_method, *, world_size, timeout=600, args=()):
    """Return one result per rank only after every worker exits successfully.

    Workers accept ``(rank, world_size, init_method, result_queue, *args)`` and
    send one ``(status, rank, *payload)`` tuple. The status ``error`` reports an
    unexpected failure; other statuses belong to the caller's assertions.

    The shared timeout includes startup, imports, and cleanup. Cold imports took
    388 seconds on a slow filesystem (#817). After a failure, allow five seconds
    for peer diagnostics before stopping the remaining workers.
    """
    if world_size < 1 or timeout <= 0:
        raise ValueError("world_size and timeout must be positive")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    processes = []
    results = []
    deadline = time.monotonic() + timeout
    failure_seen = False
    try:
        for rank in range(world_size):
            process = context.Process(
                target=_worker_entry,
                args=(worker, rank, world_size, init_method, result_queue, args),
            )
            process.start()
            processes.append(process)

        while any(process.is_alive() for process in processes):
            failed = any(result[0] == "error" for result in results) or any(
                process.exitcode not in (None, 0) for process in processes
            )
            if failed and not failure_seen:
                failure_seen = True
                deadline = min(deadline, time.monotonic() + 5)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Drain while ranks run: joining first can block a queue feeder with
            # a large result and prevent an otherwise successful rank from exiting.
            try:
                results.append(result_queue.get(timeout=min(0.1, remaining)))
            except queue.Empty:
                pass

        hung = [rank for rank, process in enumerate(processes) if process.is_alive()]
        if not hung:
            # Normal process exit flushes the queue feeder. Do not read after
            # terminating a writer, which can leave a partial queue message.
            while True:
                try:
                    results.append(result_queue.get_nowait())
                except queue.Empty:
                    break
        exitcodes = [process.exitcode for process in processes]
    finally:
        survivors = _stop(processes)
        result_queue.close()
        result_queue.join_thread()
        for process in processes:
            if not process.is_alive():
                process.close()

    errors = [str(result[2]) for result in results if result[0] == "error"]
    ranks = [result[1] for result in results]
    problems = []
    if hung:
        reason = "after a worker failure" if failure_seen else "at the timeout"
        problems.append(f"workers still running {reason}: ranks {hung}")
    if survivors:
        problems.append(f"workers survived SIGKILL: pids {survivors}")
    if exitcodes != [0] * world_size:
        problems.append(f"worker exit codes: {exitcodes}")
    if sorted(ranks) != list(range(world_size)):
        problems.append(f"expected one result per rank, received ranks {ranks}")
    problems.extend(errors)
    if problems:
        pytest.fail("\n".join(problems), pytrace=False)
    return results
