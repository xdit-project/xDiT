"""Drive a live, steered stream through xdit serve's HTTP API, as the viewer page does.

    python tests/e2e/stream_session.py --url http://127.0.0.1:8000 --options '{"prompt": "..."}' \\
        [--steer "new prompt" --steer-after 2] --record out.mp4

Opens a session, sets it live, sends the new prompt once the given number of chunks
(default 1) is in the stream, waits for the end, checks the viewer page, records the HLS
stream with ffmpeg (as a player reads it), and closes the session.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def call(url: str, method: str = "GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        text = response.read().decode()
        return json.loads(text) if text and text[0] in "{[" else text


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--options", required=True, help="Session options as JSON.")
    parser.add_argument("--steer-after", type=int, default=1, help="Chunks in the stream before steering.")
    parser.add_argument("--steer", default=None, help="Prompt to steer to.")
    parser.add_argument("--record", required=True, help="Write the recorded HLS stream to this MP4 file.")
    parser.add_argument("--wait", type=float, default=2400, help="Seconds to wait for the server and the stream.")
    parser.add_argument("--server-pid", type=int, default=None, help="Stop waiting when this process exits.")
    args = parser.parse_args()
    if args.steer_after < 0:
        parser.error("--steer-after is a number of chunks, 0 or more")
    url = args.url.rstrip("/")

    deadline = time.monotonic() + args.wait
    while True:
        try:
            if call(f"{url}/health").get("status") == "ready":
                break
        except Exception:
            pass
        if time.monotonic() > deadline:
            sys.exit("the server is not ready")
        if args.server_pid is not None and not _alive(args.server_pid):
            sys.exit("the server exited before it was ready")
        time.sleep(2)

    assert "xDiT stream viewer" in call(f"{url}/"), "the viewer page did not load"
    start = time.monotonic()
    session_id = call(f"{url}/v1/sessions", "POST", json.loads(args.options))["session_id"]
    try:
        call(f"{url}/v1/sessions/{session_id}/live", "POST", {"live": True})
        steered = args.steer is None
        seen = 0
        while True:
            status = call(f"{url}/v1/sessions/{session_id}")
            if status["chunks"] > seen:
                seen = status["chunks"]
                print(f"{time.monotonic() - start:7.1f}s  chunk {seen} ready  prompt: {status['prompt']}", flush=True)
            if not steered and status["chunks"] >= args.steer_after:
                call(f"{url}/v1/sessions/{session_id}/prompt", "POST", {"prompt": args.steer})
                print(f"{time.monotonic() - start:7.1f}s  steering to: {args.steer}", flush=True)
                steered = True
            if status["error"]:
                sys.exit(f"the stream failed: {status['error']}")
            if status["done"]:
                break
            if time.monotonic() > deadline:
                sys.exit(f"the stream did not finish: {status}")
            time.sleep(0.5)

        playlist = f"{url}/v1/sessions/{session_id}/stream.m3u8"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", playlist, "-c", "copy", args.record], check=True)
        print(f"Recorded {seen} chunks from {playlist} to {args.record}")
    finally:
        try:
            call(f"{url}/v1/sessions/{session_id}", "DELETE")
        except OSError as e:
            print(f"Cannot close session {session_id}: {e}")


if __name__ == "__main__":
    main()
