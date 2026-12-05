"""Compare pre-encoding RGB frames and optional normal-path VAE input latents."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    a = np.load(args.baseline / "frames.npy", mmap_mode="r", allow_pickle=False)
    b = np.load(args.candidate / "frames.npy", mmap_mode="r", allow_pickle=False)
    if a.shape != b.shape or a.dtype != b.dtype or a.ndim != 4 or a.shape[-1] != 3:
        raise ValueError("The raw videos must have matching THWC shapes")
    peak = 255.0 if a.dtype == np.uint8 else 1.0
    total_abs = total_sq = dot = norm_a = norm_b = 0.0
    max_abs = 0.0
    for fa, fb in zip(a, b):
        fa, fb = fa.astype(np.float64), fb.astype(np.float64)
        if not np.isfinite(fa).all() or not np.isfinite(fb).all():
            raise ValueError("The raw videos contain nonfinite values")
        difference = fa - fb
        total_abs += np.abs(difference).sum()
        total_sq += np.square(difference).sum()
        max_abs = max(max_abs, float(np.abs(difference).max()))
        dot += np.sum(fa * fb)
        norm_a += np.sum(fa * fa)
        norm_b += np.sum(fb * fb)
    mae, mse = total_abs / a.size, total_sq / a.size
    result = dict(
        raw_video_shape=list(a.shape),
        data_range=peak,
        rgb_mae=mae,
        rgb_max_abs=max_abs,
        rgb_mse=mse,
        rgb_psnr_db=(-10 * math.log10(mse / peak**2)) if mse else None,
        rgb_cosine=dot / math.sqrt(norm_a * norm_b),
        exactly_equal=bool(total_sq == 0),
    )
    latents = [folder / "vae-input-latent.pt" for folder in (args.baseline, args.candidate)]
    if all(p.is_file() for p in latents):
        x, y = [torch.load(p, map_location="cpu", weights_only=True).double() for p in latents]
        if x.shape != y.shape:
            raise ValueError("The final VAE input latent shapes differ")
        d = x - y
        result["vae_input_latent"] = dict(
            shape=list(x.shape),
            max_abs=float(d.abs().max()),
            rms_error=float(d.square().mean().sqrt()),
            relative_l2=float(d.norm() / x.norm().clamp_min(1e-30)),
            cosine=float(torch.dot(x.flatten(), y.flatten()) / (x.norm() * y.norm()).clamp_min(1e-30)),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    width = 352
    height = round(width * a.shape[1] / a.shape[2])
    canvas = Image.new("RGB", (4 * width, 4 * (height + 22)), "#111820")
    draw = ImageDraw.Draw(canvas)
    points = np.linspace(0, len(a) - 1, 8).round().astype(int)
    for group, (name, frames) in enumerate((("USP", a), ("Attention2D", b))):
        for i, frame in enumerate(points):
            value = np.asarray(frames[frame])
            if value.dtype != np.uint8:
                value = (value.clip(0, 1) * 255).round().astype(np.uint8)
            image = Image.fromarray(value).resize((width, height), Image.Resampling.LANCZOS)
            x, y = i % 4 * width, (group * 2 + i // 4) * (height + 22)
            canvas.paste(image, (x, y))
            draw.text((x + 8, y + height + 4), f"{name}  frame {frame}", fill="white")
    canvas.save(args.output / "comparison.jpg", quality=90)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
