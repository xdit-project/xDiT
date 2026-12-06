"""Generate a ten-second MAGI-2 Preview video with xDiT unified sequence parallelism.

Use the MAGI-2 Preview inference environment and install xDiT into it. Add the
upstream checkout to PYTHONPATH and point MAGI2_CKPT_ROOT at the checkpoint
root containing preview, text_encoder, vae, turbo_vae and stable-audio-open-1.0.

    PYTHONPATH=/path/to/MAGI-2-preview MAGI2_CKPT_ROOT=/path/to/weights \
        torchrun --standalone --nproc-per-node=4 examples/magi2_preview_usp.py \
        --ulysses-degree 2 --ring-degree 2 --prompt "A red fox crosses a snowy field" \
        --output output/fox

The upstream loader shards experts over all participating ranks. Pipeline
dimensions and step count default to the official 540p Preview preset. The
output includes the generated audio. For image-to-video add --image PATH.
"""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ulysses-degree", type=int, default=1)
    parser.add_argument("--ring-degree", type=int, default=1)
    parser.add_argument("--resolution", choices=("272p", "540p"), default="540p")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--output", type=Path, required=True, help="Output path prefix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if min(args.ulysses_degree, args.ring_degree) < 1 or args.ulysses_degree * args.ring_degree != world_size:
        parser.error("ulysses-degree times ring-degree must match the torchrun world size")
    if 24 % args.ulysses_degree or 48 % world_size:
        parser.error("ulysses-degree must divide the 24 attention heads and world size must divide 48")
    if args.num_inference_steps is not None and args.num_inference_steps <= 0:
        parser.error("num-inference-steps must be positive")

    from inference.pipeline.entry import RESOLUTION_PRESETS

    from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
    from xfuser.model_executor.models.customized.magi2 import load_preview_pipeline

    preset = RESOLUTION_PRESETS[args.resolution]
    init_distributed_environment(backend="nccl")
    initialize_model_parallel(ulysses_degree=args.ulysses_degree, ring_degree=args.ring_degree)
    pipeline = load_preview_pipeline(world_size, resolution=args.resolution)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pipeline.run_offline(
        prompt=args.prompt,
        image_path=args.image,
        save_path_prefix=str(args.output),
        seconds=10.0,
        preview_width=preset["pw"],
        preview_height=preset["ph"],
        num_inference_steps=args.num_inference_steps,
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
