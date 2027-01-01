"""Run Cosmos3 action tasks on the example assets of the checkpoint and compare with its outputs.

The checkpoint nvidia/Cosmos3-Super ships action examples with outputs that NVIDIA made
with the settings below (README, "Action generation"):

- inverse dynamics, AV: two 61-frame videos -> 60 x 9 actions;
- forward dynamics, AgiBotWorld: a first frame and a 16 x 29 action chunk -> 16 frames
  (the reference video stitches four chunks; chunk 0 is its first 16 frames).

    python tests/e2e/cosmos3_action_assets.py prepare <dir>
    xdit run --config <dir>/config.yaml --request <dir>/requests.json
    python tests/e2e/cosmos3_action_assets.py compare <dir>

With a server, replay the requests with ``python -m xfuser.engine.client ... --save
<dir>/served`` and compare the responses with ``compare <dir> --served``.

``compare`` reports the action MSE against the reference (NVIDIA's cosmos-framework tests
accept up to 0.05) next to the MSE of all-zero actions, and the PSNR of the video against
the reference (those tests accept 14 dB and above).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = "nvidia/Cosmos3-Super"
SAMPLER = {"num_inference_steps": 30, "guidance_scale": 1.0, "seed": 0}


def _asset(name: str) -> Path:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(REPO, f"assets/{name}")
    if not isinstance(path, str):
        sys.exit(f"{REPO} assets/{name} is not in the Hugging Face cache")
    return Path(path)


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    requests = []
    for index in (0, 1):
        requests.append(
            {
                "task": "inverse_dynamics",
                "prompt": "You are an autonomous vehicle planning system.",
                "embodiment": "av",
                "chunk_size": 60,
                "fps": 10,
                "resolution_tier": 480,
                "view_point": "ego_view",
                "video": str(_asset(f"example_action_id_av_{index}_input.mp4")),
                **SAMPLER,
            }
        )
    spec = json.loads(_asset("example_action_fd_agibotworld_action_chunks.json").read_text())
    requests.append(
        {
            "task": "forward_dynamics",
            "prompt": spec["prompt"],
            "embodiment": spec["domain_name"],
            "chunk_size": spec["action_chunk_size"],
            "fps": spec["fps"],
            "resolution_tier": spec["image_size"],
            "view_point": spec["view_point"],
            "image": str(_asset("example_action_fd_agibotworld_first_frame.png")),
            "actions": spec["action_chunks"][0],
            **SAMPLER,
        }
    )
    (directory / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
    config = {"version": 2, "model": REPO, "run": {"output_directory": str(directory / "outputs")}}
    (directory / "config.yaml").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {directory / 'requests.json'} and {directory / 'config.yaml'}")


def _read_video(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _served_actions(path: Path) -> np.ndarray:
    from xfuser.interface.arrays import decode_array

    return decode_array(json.loads(path.read_text())["outputs"]["actions"]["actions"]).astype(np.float64)


def _served_video(path: Path, directory: Path) -> Path:
    import base64

    video = directory / f"{path.stem}_video.mp4"
    video.write_bytes(base64.b64decode(json.loads(path.read_text())["outputs"]["video"]["data"]))
    return video


def compare(directory: Path, served: bool = False) -> None:
    outputs = directory / ("served" if served else "outputs")
    stem = "cosmos3_super"
    for index in (0, 1):
        if served:
            predicted = _served_actions(outputs / f"{index:03d}.json")
        else:
            predicted = np.asarray(json.loads((outputs / f"{stem}_{index:03d}_actions.json").read_text())["actions"])
        reference = json.loads(_asset(f"example_action_id_av_{index}_output.json").read_text())
        reference = np.asarray(reference["data"], dtype=np.float64).reshape(reference["shape"])
        mse = float(np.mean((predicted - reference) ** 2))
        zeros = float(np.mean(reference**2))
        per_dim = np.mean((predicted - reference) ** 2, axis=0)
        print(f"inverse_dynamics av_{index}: shape {predicted.shape}, MSE {mse:.5f} (all-zero actions: {zeros:.5f})")
        print(f"  per-dim MSE: {np.round(per_dim, 5).tolist()}")

    video_path = _served_video(outputs / "002.json", outputs) if served else outputs / f"{stem}_002_video.mp4"
    ours = _read_video(video_path)
    reference = _read_video(_asset("example_action_fd_agibotworld_4chunk_output.mp4"))
    generated = ours[1:]  # the first frame is the conditioning frame
    reference = reference[: len(generated)]
    if generated.shape[1:3] != reference.shape[1:3]:
        from PIL import Image

        height, width = reference.shape[1:3]
        generated = np.stack([np.asarray(Image.fromarray(f).resize((width, height))) for f in generated])
    psnr = [_psnr(a, b) for a, b in zip(generated, reference)]
    print(
        f"forward_dynamics agibotworld chunk 0: {len(generated)} frames {ours.shape[1:3]} vs reference "
        f"{reference.shape[1:3]}, PSNR mean {np.mean(psnr):.2f} dB, min {np.min(psnr):.2f} dB"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--served", action="store_true", help="Compare the responses that the client saved.")
    args = parser.parse_args()
    prepare(args.directory) if args.command == "prepare" else compare(args.directory, args.served)


if __name__ == "__main__":
    main()
