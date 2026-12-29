"""Sequence parallelism for the packed Kandinsky S2V visual stream.

Diffusers concatenates [FramePack memory, reference, noisy frames]. Shard the
clean prefix and the noisy tail separately so each rank sees whole frames.
Their order across ranks changes, but self-attention is non-causal and each
token keeps its original rotary position and timestep. Text and speech stay
replicated. Only the denoised tail needs gathering before the output head.
"""

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_kandinsky_s2v import (
    KandinskyS2VTransformer3DModel,
    apply_rotary,
    audio_group_index,
)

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


class xFuserKandinskyS2VTransformer3DWrapper(KandinskyS2VTransformer3DModel):
    """Shard once per denoiser call, outside the compiled visual blocks."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        timestep: torch.Tensor,
        pooled_projections: torch.Tensor,
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        text_rope_pos: torch.Tensor,
        audio_rope_pos: torch.Tensor,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        return_dict: bool = True,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        if hidden_states.shape[0] != 1:
            raise ValueError("Kandinsky S2V requires batch size 1.")
        size, rank = get_sequence_parallel_world_size(), get_sequence_parallel_rank()
        device = hidden_states.device
        duration = hidden_states.shape[1]
        if duration % size:
            raise ValueError(f"Kandinsky S2V sequence parallel degree {size} must divide {duration} latent frames.")

        pooled = self.pooled_text_embeddings(pooled_projections)
        time = self.time_embeddings(timestep) + pooled
        clean_time = self.time_embeddings(torch.zeros_like(timestep)) + pooled
        text = self.text_embeddings(encoder_hidden_states.squeeze(0))
        text_rope = self.text_rope_embeddings(text_rope_pos)
        text_ids = torch.zeros(text.shape[0], dtype=torch.int32, device=device)
        for block in self.text_transformer_blocks:
            text = block(text, time, text_rope, text_ids)

        audio = self.audio_embeddings(audio_hidden_states.squeeze(0))
        audio_rope = self.audio_rope_embeddings(audio_rope_pos)
        for block in self.audio_transformer_blocks:
            audio = block(audio, audio_rope)
        # Keep global indices into the replicated speech sequence.
        audio_index, audio_mask = audio_group_index(audio.shape[0], duration, device)

        def rope(embed, positions):
            return self.visual_rope_embeddings(embed.shape[:-1], positions, scale_factor).flatten(0, 2)

        # Pack FramePack memory and the reference in Diffusers order. Only
        # their combined length must divide evenly across the ranks.
        parts = []
        if self.enable_framepack:
            parts.extend(
                [
                    (self.visual_embeddings_proj4x(memory_hidden_states[0].squeeze(0)), memory_rope_pos[0]),
                    (self.visual_embeddings_proj2x(memory_hidden_states[1].squeeze(0)), memory_rope_pos[1]),
                ]
            )
        parts.append((self.visual_embeddings_proj1x(memory_hidden_states[2].squeeze(0)), memory_rope_pos[2]))
        ref = self.visual_embeddings(reference_hidden_states.squeeze(0))
        visual = self.visual_embeddings(hidden_states.squeeze(0))
        shape = visual.shape[:-1]
        clean = sum(embed.flatten(0, 2).shape[0] for embed, _ in parts) + ref.flatten(0, 2).shape[0]
        if clean % size:
            raise ValueError(f"Kandinsky S2V sequence parallel degree {size} must divide {clean} clean tokens.")

        clean_rope = torch.cat([rope(embed, pos) for embed, pos in parts] + [rope(ref, reference_rope_pos)])
        rotary = torch.cat((clean_rope.chunk(size)[rank], rope(visual, visual_rope_pos).chunk(size)[rank]))
        frames = visual.chunk(size)[rank].flatten(0, 2)
        noisy = frames.shape[0]
        visual_mask, ref_mask, memory_mask = self.mask_embeddings(torch.arange(3, device=device)).unbind()
        prefix = torch.cat([embed.flatten(0, 2) + memory_mask for embed, _ in parts] + [ref.flatten(0, 2) + ref_mask])
        states = torch.cat((prefix.chunk(size)[rank], frames + visual_mask))
        time_ids = torch.cat(
            (
                torch.zeros(clean // size, dtype=torch.int32, device=device),
                torch.ones(noisy, dtype=torch.int32, device=device),
            )
        )
        metadata = dict(
            text_embed=text,
            audio_embed=audio,
            time_embed=torch.cat((clean_time, time)),
            rope=rotary,
            time_embed_idx=time_ids,
            num_visual_tokens=noisy,
            audio_index=audio_index.chunk(size)[rank],
            audio_mask=audio_mask.chunk(size)[rank],
        )
        for block in self.visual_transformer_blocks:
            states = block(states, **metadata)

        frames = get_sp_group().all_gather(states[-noisy:].contiguous(), dim=0)
        frame_ids = torch.zeros(shape[0], dtype=torch.int32, device=device)
        out = self.out_layer(frames.reshape(*shape, self.model_dim), time, frame_ids).unsqueeze(0)
        return Transformer2DModelOutput(sample=out) if return_dict else (out,)
