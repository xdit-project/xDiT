"""Replay a request file against `xdit serve` and report per-call latency.

    python -m xfuser.engine.client --url http://127.0.0.1:8000 --model <name> --request <file> [--repeat N]

The client reads the request file as `xdit run` does, sends every request with its data
inline, and runs each session episode as open, steps, close. It prints the latency of
each call measured by the client (HTTP and encoding included) and by the server (model
call only), and writes them to ``--timings`` when given.
"""

import argparse
import http.client
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

from xfuser.engine.engine import CloseSession, Infer, OpenSession, Step
from xfuser.engine.plan import fresh_session_ids, load_plan


def _post(url: str, body: Optional[dict], method: str = "POST") -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url}: {e.code} {e.read().decode(errors='replace')}") from None


def wait_ready(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10) as response:
                if json.loads(response.read()).get("status") == "ready":
                    return
        except (OSError, http.client.HTTPException, ValueError):
            pass  # Not up yet (urllib errors are OSErrors), or an answer that is not the health JSON.
        if time.monotonic() > deadline:
            raise TimeoutError(f"{url} is not ready after {timeout_s}s")
        time.sleep(2)


def _close_quietly(url: str, session_id: str) -> None:
    """Close a session after an error; a failure here must not hide that error."""
    try:
        _post(f"{url}/v1/sessions/{session_id}", None, method="DELETE")
    except (OSError, RuntimeError) as e:
        print(f"Cannot close session {session_id}: {e}")


def _stats(name: str, values: List[float]) -> str:
    array = np.asarray(values)
    return (
        f"{name}: n={len(array)} mean {array.mean():.4f}s stdev {array.std():.4f}s "
        f"p50 {np.percentile(array, 50):.4f}s p90 {np.percentile(array, 90):.4f}s "
        f"p99 {np.percentile(array, 99):.4f}s max {array.max():.4f}s"
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m xfuser.engine.client")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Registered model name, to read the request file.")
    parser.add_argument("--request", required=True)
    parser.add_argument("--repeat", type=int, default=1, help="Passes over the request file.")
    parser.add_argument("--wait", type=float, default=0, help="Wait up to this many seconds for /health.")
    parser.add_argument("--timings", help="Write the per-call latencies to this JSON file.")
    parser.add_argument("--save", help="Write each response of the last pass to <dir>/<call index>.json.")
    args = parser.parse_args(argv)

    import xfuser.model_executor.models.runner_models.base_model  # noqa: F401  (registers the models)
    from xfuser.engine.engine import resolve_model_class

    interface = resolve_model_class(args.model).interface
    plan = load_plan(args.request, interface)
    url = args.url.rstrip("/")
    if args.wait:
        wait_ready(url, args.wait)

    client_times: List[float] = []
    server_times: List[float] = []
    statuses: dict = {}
    for repeat in range(args.repeat):
        save = args.save if repeat == args.repeat - 1 else None
        call_index = 0
        for entry in fresh_session_ids(plan).entries:
            # The server's id of the episode's session while it is open.
            session_id = None
            try:
                for command in entry if isinstance(entry, list) else [entry]:
                    if isinstance(command, OpenSession):
                        opened = _post(f"{url}/v1/sessions", command.options.model_dump(mode="json"))
                        session_id = opened["session_id"]
                        continue
                    if isinstance(command, CloseSession):
                        closing, session_id = session_id, None
                        _post(f"{url}/v1/sessions/{closing}", None, method="DELETE")
                        continue
                    body = command.request.model_dump(mode="json", exclude_none=True)
                    if isinstance(command, Infer):
                        target = f"{url}/v1/infer"
                    else:
                        assert isinstance(command, Step)
                        target = f"{url}/v1/sessions/{session_id}/step"
                    start = time.perf_counter()
                    payload = _post(target, body)
                    elapsed = time.perf_counter() - start
                    if save:
                        Path(save).mkdir(parents=True, exist_ok=True)
                        (Path(save) / f"{call_index:03d}.json").write_text(json.dumps(payload))
                    call_index += 1
                    metadata = payload.get("metadata", {})
                    status = metadata.get("status", "ok")
                    statuses[status] = statuses.get(status, 0) + 1
                    # A call that returns no outputs does not run the model; keep it out of the numbers.
                    if payload.get("outputs"):
                        client_times.append(elapsed)
                        server_times.append(metadata.get("time_s", float("nan")))
                    model_s = metadata.get("time_s", 0)
                    print(f"{target.rsplit('/', 1)[-1]} {status}: client {elapsed:.4f}s, model {model_s:.4f}s")
            finally:
                if session_id is not None:
                    _close_quietly(url, session_id)

    print(f"Calls by status: {statuses}")
    if client_times:
        print(_stats("client latency", client_times))
        print(_stats("model time", server_times))
    if args.timings:
        Path(args.timings).write_text(json.dumps({"client_s": client_times, "model_s": server_times}, indent=2) + "\n")


if __name__ == "__main__":
    main()
