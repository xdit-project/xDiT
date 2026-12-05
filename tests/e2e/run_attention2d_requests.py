"""Measure normal Wan runner requests and retain their unmodified VAE inputs."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.runner import setup_logging, xFuserModelRunner


MODELS = {
    "wan21": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "wan22": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
}
PROMPT = (
    "A red fox with a white-tipped tail walks from left to right across a snowy clearing. "
    "Its paws leave tracks in the fresh snow. A fixed camera frames the full animal in daylight."
)


def source_revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def stamp():
    torch.cuda.synchronize()
    dist.barrier()
    return time.perf_counter()


def media_info(path, input_args, fps):
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)]
    )
    streams = json.loads(raw)["streams"]
    (video,) = [s for s in streams if s["codec_type"] == "video"]
    actual = video["width"], video["height"], int(video["nb_read_frames"]), Fraction(video["avg_frame_rate"])
    expected = input_args["width"], input_args["height"], input_args["num_frames"], Fraction(str(fps))
    if actual != expected:
        raise ValueError(f"Unexpected MP4 dimensions or frame rate: {actual} versus {expected}")
    if abs(float(video["duration"]) - input_args["num_frames"] / fps) > 0.1:
        raise ValueError("The decoded video duration differs from its declared frame count")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=True,
    )
    return dict(
        width=actual[0],
        height=actual[1],
        frames=actual[2],
        fps=float(actual[3]),
        video_s=float(video["duration"]),
        audio_streams=sum(s["codec_type"] == "audio" for s in streams),
    )


class StageObserver:
    """Record CUDA-event durations without changing model inputs or outputs."""

    def __init__(self, pipe):
        self.events = {"dit": [], "vae_decode": []}
        self.pending = []
        self.latent = None
        self.handles = []
        for name in ("transformer", "transformer_2"):
            module = getattr(pipe, name, None)
            if module is not None:
                self.handles.append(module.register_forward_pre_hook(self.before_dit))
                self.handles.append(module.register_forward_hook(self.after_dit))
        self.vae = pipe.vae
        self.original_decode = self.vae.decode

        def decode(*args, **kwargs):
            # This reference is exported after the timed request. No device-to-host
            # transfer, clone or latent substitution occurs during generation.
            self.latent = args[0] if args else kwargs["z"]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = self.original_decode(*args, **kwargs)
            end.record()
            self.events["vae_decode"].append((start, end))
            return result

        self.vae.decode = decode

    def before_dit(self, module, args):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.pending.append(start)

    def after_dit(self, module, args, output):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.events["dit"].append((self.pending.pop(), end))

    def reset(self):
        self.events = {"dit": [], "vae_decode": []}
        self.latent = None

    def elapsed(self):
        return [
            sum(start.elapsed_time(end) for start, end in self.events[name]) / 1000 for name in ("dit", "vae_decode")
        ]

    def close(self):
        self.vae.decode = self.original_decode
        for handle in self.handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--download-dir", type=Path, default=os.environ.get("HF_HUB_CACHE"), required="HF_HUB_CACHE" not in os.environ
    )
    parser.add_argument("--source-revision", help="Source commit, detected from the checkout when omitted")
    parser.add_argument("--checkpoint-revision", required=True)
    parser.add_argument("--ulysses", type=int, required=True)
    parser.add_argument("--ring", type=int, default=1)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--columns", type=int, default=1)
    parser.add_argument("--backend", default="SDPA_FLASH", choices=["SDPA_FLASH", "CUDNN"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--save-latents", action="store_true")
    parser.add_argument("--wait-file", type=Path)
    args = parser.parse_args()
    setup_logging()
    cache_root = Path(args.download_dir) / ("models--" + MODELS[args.model].replace("/", "--"))
    if (cache_root / "refs/main").read_text().strip() != args.checkpoint_revision:
        raise ValueError("The offline cache does not point to the requested checkpoint revision")
    flags = [
        "--model",
        MODELS[args.model],
        "--ulysses_degree",
        str(args.ulysses),
        "--ring_degree",
        str(args.ring),
        "--attn2d_row_degree",
        str(args.rows),
        "--attn2d_col_degree",
        str(args.columns),
        "--attention_backend",
        args.backend,
        "--warmup_calls",
        "0",
        "--num_iterations",
        "1",
        "--num_inference_steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--prompt",
        args.prompt,
        "--enable_tiling",
        "--output_directory",
        str(args.output),
    ]
    if args.model == "wan22":
        flags += ["--task", "t2v"]
    for name, value in (("--height", args.height), ("--width", args.width), ("--num_frames", args.frames)):
        if value is not None:
            flags += [name, str(value)]
    config_args = vars(xFuserArgs.add_runner_args(FlexibleArgumentParser()).parse_args(flags))
    runner = xFuserModelRunner(config_args)
    inp = runner.preprocess_args(config_args)
    runner.initialize(inp)
    rank = dist.get_rank()
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        description = dict(
            model=MODELS[args.model],
            checkpoint_revision=args.checkpoint_revision,
            xdit_revision=args.source_revision or source_revision(),
            flags=flags,
            input={k: v for k, v in inp.items() if isinstance(v, (str, int, float, bool, type(None)))},
            fps=runner.model.settings.fps,
            warmup_steps=args.warmup_steps,
            timed_repeats=args.repeat,
            dtype="bfloat16",
            enable_tiling=True,
            note="CUDA-event observers are enabled for all compared configurations.",
        )
        (args.output / "configuration.json").write_text(json.dumps(description, indent=2) + "\n")
    observer = StageObserver(runner.model.pipe)
    cases = [("warmup", args.warmup_steps)] if args.warmup_steps else []
    cases += [(f"run{n}", args.steps) for n in range(1, args.repeat + 1)]
    try:
        for label, steps in cases:
            dest = args.output / label
            dest.mkdir(parents=True, exist_ok=True)
            runner.model.config.output_directory = str(dest)
            observer.reset()
            torch.cuda.reset_peak_memory_stats()
            actual = dict(inp, num_inference_steps=steps)
            if label == "run1" and args.wait_file:
                if rank == 0:
                    (args.output / "ready-for-timing").touch()
                while not args.wait_file.exists():
                    time.sleep(0.2)
                dist.barrier()
            begin = stamp()
            output, runner_timings = runner.run(actual)
            generated = stamp()
            runner.save(output)
            finished = stamp()
            local_metrics = torch.tensor(observer.elapsed(), device="cuda", dtype=torch.float64)
            dist.all_reduce(local_metrics, op=dist.ReduceOp.MAX)
            stage_times = local_metrics.cpu().tolist()
            latent_owner = torch.tensor(rank if observer.latent is not None else dist.get_world_size(), device="cuda")
            dist.all_reduce(latent_owner, op=dist.ReduceOp.MIN)
            if args.save_latents and rank == int(latent_owner):
                latent = observer.latent.detach().cpu()
                if not torch.isfinite(latent).all():
                    raise ValueError("The VAE input latent contains nonfinite values")
                torch.save(latent, dest / "vae-input-latent.pt")
            frame_owner = torch.tensor(rank if output.videos else dist.get_world_size(), device="cuda")
            dist.all_reduce(frame_owner, op=dist.ReduceOp.MIN)
            if label == "run1" and rank == int(frame_owner):
                frames = output.videos[0]
                if isinstance(frames, torch.Tensor):
                    frames = frames.detach().cpu().numpy()
                frames = np.asarray(frames)
                if frames.shape != (inp["num_frames"], inp["height"], inp["width"], 3):
                    raise ValueError(f"Unexpected raw frame shape {frames.shape}")
                if not np.isfinite(frames).all():
                    raise ValueError("The pre-encoding frames contain nonfinite values")
                np.save(dest / "frames.npy", frames, allow_pickle=False)
                raw_info = dict(
                    shape=list(frames.shape),
                    dtype=str(frames.dtype),
                    minimum=float(frames.min()),
                    maximum=float(frames.max()),
                )
                (dest / "frames.json").write_text(json.dumps(raw_info) + "\n")
            dist.barrier()
            if rank == 0:
                files = list(dest.glob("*.mp4"))
                if len(files) != 1 or not files[0].stat().st_size:
                    raise ValueError("The normal runner did not write exactly one nonempty MP4")
                metadata = media_info(files[0], inp, runner.model.settings.fps)
                record = dict(
                    case=label,
                    steps=steps,
                    seconds=finished - begin,
                    generate_s=generated - begin,
                    mux_write_s=finished - generated,
                    dit_cuda_max_rank_s=stage_times[0],
                    vae_decode_cuda_max_rank_s=stage_times[1],
                    runner_cuda_s=runner_timings,
                    video=files[0].name,
                    media=metadata,
                    vae_input_latent_saved=args.save_latents and int(latent_owner) < dist.get_world_size(),
                    raw_frames_saved=label == "run1" and int(frame_owner) < dist.get_world_size(),
                )
                with (args.output / "timing.jsonl").open("a") as f:
                    print(json.dumps(record), file=f)
                print("RESULT", json.dumps(record), flush=True)
            del output
        observer.close()
        runner.cleanup()
    except BaseException:
        observer.close()
        raise


if __name__ == "__main__":
    with torch.inference_mode():
        main()
