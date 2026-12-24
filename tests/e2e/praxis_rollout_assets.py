"""Run Praxis-1 rollouts of the praxis-1-oss autoregressive eval and compare them with its frames.

``prepare`` reads the eval set of praxis-1-oss (it needs the praxis package) and writes,
for each rollout id, the first-frame canvas and a session of ``--chunks`` steps with the
prompt and seed of the rollout, plus a v2 config:

    python tests/e2e/praxis_rollout_assets.py prepare <dir> --set-dir <eval set> --ids ID ... \
        [--option checkpoint=/path/to/checkpoint ...]
    xdit run --config <dir>/config.yaml --request <dir>/requests.json
    python tests/e2e/praxis_rollout_assets.py compare <dir> --reference <frames dir>

The reference directory holds ``<id>.npy``: the frames ``roll.video()`` of the praxis-1-oss
eval loop (scripts/run_autoregressive_eval.py) for the same rollout and settings. ``compare``
checks each chunk bitwise, by the SHA-256 of its frames that the model returns, and reports
the PSNR of the H.264 video of each chunk against the reference frames.

With a server, replay the requests with ``python -m xfuser.engine.client ... --save
<dir>/served`` and compare the responses with ``compare <dir> --reference ... --served``.
"""

import argparse
import base64
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

MODEL = "runwayml/praxis-1-base"
FIRST_CHUNK_FRAMES = 21
CHUNK_FRAMES = 24


def _option(text: str):
    key, _, value = text.partition("=")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def prepare(directory: Path, set_dir: Path, set_name: str, ids, chunks: int, options: dict) -> None:
    from PIL import Image
    from praxis.eval.autoregressive import sets

    eval_set = sets.load_set(set_name, set_dir)
    directory.mkdir(parents=True, exist_ok=True)
    episodes = []
    for index, rollout_id in enumerate(ids):
        rollout = eval_set.rollout(rollout_id)
        frame = directory / f"first_frame_{index:03d}.png"
        Image.fromarray(sets.praxis_canvas(eval_set, rollout["scene"])).save(frame)
        session = {
            "first_frame": frame.name,
            "prompt": rollout["prompt"],
            "seed": int(rollout["seed"]),
            "chunks": chunks,
        }
        episodes.append({"session": session, "steps": [{}] * chunks})
    (directory / "requests.json").write_text(json.dumps(episodes, indent=2) + "\n")
    (directory / "manifest.json").write_text(json.dumps({"ids": list(ids), "chunks": chunks}, indent=2) + "\n")
    config = {
        "version": 2,
        "model": MODEL,
        "model_options": options,
        "run": {"output_directory": str(directory / "outputs")},
    }
    (directory / "config.yaml").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {len(episodes)} sessions to {directory / 'requests.json'} and {directory / 'config.yaml'}")


def _read_video(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _step(outputs: Path, served: bool, episode: int, step: int, call: int, scratch: Path):
    """The metadata of a step and the path of its video."""
    if served:
        payload = json.loads((outputs / f"{call:03d}.json").read_text())
        video = scratch / f"{call:03d}.mp4"
        video.write_bytes(base64.b64decode(payload["outputs"]["video"]["data"]))
        return payload["metadata"], video
    stem = f"praxis_{episode:03d}_step{step:04d}"
    index = json.loads((outputs / f"{stem}.json").read_text())
    return index["metadata"], outputs / index["files"]["video"][0]


def compare(directory: Path, reference: Path, served: bool = False) -> int:
    from xfuser.model_executor.models.runner_models.praxis import frames_digest

    manifest = json.loads((directory / "manifest.json").read_text())
    chunks = manifest["chunks"]
    outputs = directory / ("served" if served else "outputs")
    mismatches = 0
    with tempfile.TemporaryDirectory() as scratch:
        for episode, rollout_id in enumerate(manifest["ids"]):
            frames = np.load(reference / f"{rollout_id}.npy")
            start, equal, psnr, times = 0, 0, [], []
            for step in range(chunks):
                end = start + (FIRST_CHUNK_FRAMES if step == 0 else CHUNK_FRAMES)
                expected = frames[start:end]
                metadata, video = _step(outputs, served, episode, step, episode * chunks + step, Path(scratch))
                equal += metadata["sha256_16"] == frames_digest(expected)
                psnr.append(min(_psnr(a, b) for a, b in zip(_read_video(video), expected)))
                times.append(metadata.get("time_s", float("nan")))
                start = end
            mismatches += chunks - equal
            print(
                f"{rollout_id}: {equal}/{chunks} chunks bitwise equal, H.264 PSNR min {min(psnr):.2f} dB, "
                f"model time per chunk {np.round(times, 2).tolist()} s"
            )
    print("all chunks bitwise equal" if mismatches == 0 else f"{mismatches} chunks differ")
    return 1 if mismatches else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--set-dir", type=Path, help="prepare: directory of the praxis-1-oss eval set.")
    parser.add_argument("--set", default="droid", help="prepare: name of the eval set.")
    parser.add_argument("--ids", nargs="+", help="prepare: rollout ids of the eval set.")
    parser.add_argument("--chunks", type=int, default=8, help="prepare: chunks per rollout.")
    parser.add_argument("--option", action="append", default=[], help="prepare: model option key=value.")
    parser.add_argument("--reference", type=Path, help="compare: directory of the reference <id>.npy frames.")
    parser.add_argument("--served", action="store_true", help="compare: the responses that the client saved.")
    args = parser.parse_args()
    if args.command == "prepare":
        if not (args.set_dir and args.ids):
            parser.error("prepare needs --set-dir and --ids")
        prepare(args.directory, args.set_dir, args.set, args.ids, args.chunks, dict(map(_option, args.option)))
    else:
        if not args.reference:
            parser.error("compare needs --reference")
        sys.exit(compare(args.directory, args.reference, args.served))


if __name__ == "__main__":
    main()
