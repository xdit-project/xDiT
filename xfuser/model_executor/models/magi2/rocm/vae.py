"""Turbo VAE decode across the context-parallel group (--use_parallel_vae).

TurboVAED decodes the latent video in overlapping temporal windows (a first chunk, then windows of
`step` latent frames with one frame of context on each side), each decoded on its own with no state
carried between windows. So the windows are spread round-robin over the ranks and rank 0 gathers
the decoded frames: the same windows and trims as `TurboVAED._sliding_window_decode`, so the
result is identical to the single-GPU decode.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().parallel_vae


def _windows(num_frames: int, first: int, step: int) -> List[Tuple[int, int, bool, int, int]]:
    """(left, right, is_first_chunk, trim_front, trim_back) per window, in output order, in latent
    frames for the slice and in "context frames" (x temporal ratio) for the trims."""
    if num_frames == first:
        return [(0, num_frames, True, 0, 0)]
    out = [(0, first + 1, True, 0, 1)]
    for i in range(first, num_frames, step):
        last = i + step == num_frames
        out.append((i - 1, i + step if last else i + step + 1, False, 1, 0 if last else 1))
    return out


def sliding_window_decode(vae, z: torch.Tensor, group: dist.ProcessGroup) -> Optional[torch.Tensor]:
    """Parallel `vae._sliding_window_decode(z)`; the full output on the group's first rank, None elsewhere."""
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    src = dist.get_global_rank(group, 0)
    z = z.contiguous()
    dist.broadcast(z, src=src, group=group)

    z_dtype = z.dtype
    scale = vae.scale
    z = (z / scale[1].view(1, vae.z_dim, 1, 1, 1) + scale[0].view(1, vae.z_dim, 1, 1, 1)).to(z_dtype)
    first, step = vae.first_chunk_size, vae.step_size
    ratio = vae.temporal_compression_ratio
    num_frames = z.shape[2]
    pad = 0
    if num_frames < first:
        pad = first - num_frames
    elif (num_frames - first) % step != 0:
        pad = step - (num_frames - first) % step
    if pad > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        num_frames += pad

    windows = _windows(num_frames, first, step)
    # With the refiner, the last rank holds the text encoder and has no room for a 1080p window: the
    # others decode.
    from xfuser.model_executor.models.magi2.rocm import options

    decoders = list(range(world))
    if options.get().refiner_size is not None and world > 1:
        decoders = decoders[:-1]

    def owner_of(w):
        return decoders[w % len(decoders)]

    mine = {}
    for w, (left, right, is_first, front, back) in enumerate(windows):
        if owner_of(w) != rank:
            continue
        out = vae.decoder(z[:, :, left:right], is_first_chunk=is_first)
        t = out.shape[2]
        mine[w] = out[:, :, front * ratio : t - back * ratio].float().contiguous()

    # Gather to the first rank, window by window: the shape first, then the frames.
    chunks = []
    for w in range(len(windows)):
        owner = owner_of(w)
        if owner == rank and rank == 0:
            chunks.append(mine[w])
        elif owner == rank:
            shape = torch.tensor(mine[w].shape, device=z.device, dtype=torch.int64)
            dist.send(shape, dst=src, group=group)
            dist.send(mine[w], dst=src, group=group)
        elif rank == 0:
            shape = torch.empty(5, device=z.device, dtype=torch.int64)
            peer = dist.get_global_rank(group, owner)
            dist.recv(shape, src=peer, group=group)
            buf = torch.empty(tuple(shape.tolist()), device=z.device, dtype=torch.float32)
            dist.recv(buf, src=peer, group=group)
            chunks.append(buf)
    if rank != 0:
        return None
    out = torch.cat(chunks, dim=2)
    if pad > 0:
        out = out[:, :, : -pad * ratio]
    return out


def decode_video(engine, latent: torch.Tensor, group: dist.ProcessGroup):
    """`Magi2InferenceEngine.decode_video` with the turbo VAE decode spread over `group`."""
    z = latent.squeeze(0).to(engine.dtype)
    if z.dim() == 4:
        z = z.unsqueeze(0)
    with torch.no_grad():
        decoded = sliding_window_decode(engine.turbo_vae, z, group)
    if decoded is None:
        return None
    video = decoded.float().mul(0.5).add(0.5).clamp(0, 1)
    return list(video.cpu().permute(0, 2, 3, 4, 1).mul(255).numpy().astype(np.uint8))
