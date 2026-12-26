"""Sequence parallelism for the packed Kandinsky S2V visual stream.

Diffusers concatenates [FramePack memory, reference, noisy frames]. Shard the
clean prefix and the noisy tail separately so each rank sees whole frames.
Their order across ranks changes, but self-attention is non-causal and each
token keeps its original rotary position and timestep. Text and speech stay
replicated. Only the denoised tail needs gathering before the output head.
"""

import torch
from diffusers.models.transformers.transformer_kandinsky_s2v import apply_rotary

from xfuser.core.distributed import get_sequence_parallel_rank, get_sequence_parallel_world_size, get_sp_group
from xfuser.model_executor.layers.usp import USP


class xFuserKandinskyS2VAttnProcessor:
    """Visual self-attention. Keep the model's FP32 norms and rotary math."""

    def __call__(self, attn, hidden_states, rotary_emb):
        shape = (hidden_states.shape[0], attn.num_heads, -1)
        query = attn.to_query(hidden_states).reshape(shape)
        key = attn.to_key(hidden_states).reshape(shape)
        value = attn.to_value(hidden_states).reshape(shape)
        query = apply_rotary(attn.query_norm(query.float()).type_as(query), rotary_emb).type_as(query)
        key = apply_rotary(attn.key_norm(key.float()).type_as(key), rotary_emb).type_as(key)

        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (query, key, value))
        out = USP(q, k, v, attn_layer=attn)
        return attn.out_layer(out.squeeze(0).transpose(0, 1).flatten(1).type_as(query))


def _shard_visual_inputs(block, args):
    visual, text, audio, time, rope, time_ids, noisy, audio_index, audio_mask = args
    size, rank = get_sequence_parallel_world_size(), get_sequence_parallel_rank()
    clean = time_ids.shape[0] - noisy
    if clean % size or audio_index.shape[0] % size:
        raise ValueError(
            f"Kandinsky S2V sequence parallel degree {size} must divide both the {clean} clean tokens "
            f"and the {audio_index.shape[0]} latent frames."
        )

    def shard(tensor):
        prefix, frames = tensor.split((clean, noisy))
        return torch.cat((prefix.chunk(size)[rank], frames.chunk(size)[rank]))

    # Diffusers passes the original metadata again to each block. The hidden
    # states, on the other hand, are already local after the first block.
    if visual.shape[0] == time_ids.shape[0]:
        visual = shard(visual)
    return (
        visual,
        text,
        audio,
        time,
        shard(rope),
        shard(time_ids),
        noisy // size,
        audio_index.chunk(size)[rank],
        audio_mask.chunk(size)[rank],
    )


def _gather_noisy_frames(block, args, output):
    local_noisy = args[6]
    return get_sp_group().all_gather(output[-local_noisy:].contiguous(), dim=0)


def parallelize_kandinsky_s2v(transformer, *, shard: bool):
    """Preserve the native chunk loop, FramePack, speech masking and PiFlow heads."""
    blocks = transformer.visual_transformer_blocks
    for block in blocks:
        block.self_attention.set_processor(xFuserKandinskyS2VAttnProcessor())
        if shard:
            block.register_forward_pre_hook(_shard_visual_inputs)
    if shard:
        blocks[-1].register_forward_hook(_gather_noisy_frames)
