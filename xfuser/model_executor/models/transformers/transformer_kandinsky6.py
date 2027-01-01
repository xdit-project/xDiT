"""Sequence-parallel Kandinsky 6 TI2VA transformer.

The video stream is padded at its end to a multiple of the sequence-parallel degree and sharded;
the audio stream and both text branches stay whole on every rank. Per fused block:

- video self-attention: ``USP`` (Ulysses/ring) over the sharded video, dropping the pad keys;
- video queries against text or audio keys: local attention, the keys are whole on every rank;
- audio self-attention and audio queries against text keys: local attention;
- audio queries against video keys: the video keys and values are gathered after projection,
  RoPE and normalization, and the pad rows sliced off before a local attention.

The video output is gathered and its padding trimmed before unpatchifying.
"""

from typing import Any

import torch
from diffusers.models.transformers.transformer_kandinsky6 import (
    Kandinsky6Transformer3DModel,
    Kandinsky6TransformerOutput,
    apply_rotary,
    apply_scale_shift,
)

from xfuser.core.distributed import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
)
from xfuser.model_executor.layers.attention_mask import (
    AttentionMaskWithMeta,
    MaskMetaCache,
    make_attn_mask_with_meta,
)
from xfuser.model_executor.layers.usp import USP, attention, masked_attention_backend
from xfuser.model_executor.models.transformers.transformers_utils import (
    chunk_and_pad_sequence,
    gather_and_unpad,
    local_sp_pad_rows,
    zero_sp_pad_rows_hook,
)

# How a processor treats the sequence dimension of its inputs.
LOCAL = "local"  # Keys whole on every rank (or no sequence parallelism).
USP_SHARDED = "usp"  # Queries and keys both sharded: Ulysses/ring attention.
GATHER_KV = "gather_kv"  # Queries whole, keys sharded: gather the keys and values.


def _mask_kwargs(attn_mask) -> dict | None:
    if attn_mask is None:
        return None
    if isinstance(attn_mask, AttentionMaskWithMeta):
        return {
            "attn_mask": attn_mask.attn_mask,
            "indices_k": attn_mask.indices_k,
            "cu_seqlens_k": attn_mask.cu_seqlens_k,
            "max_seqlen_k": attn_mask.max_seqlen_k,
        }
    if attn_mask.ndim == 2:
        attn_mask = attn_mask[:, None, None, :]
    return {"attn_mask": attn_mask.to(torch.bool)}


class xFuserKandinsky6AttnProcessor:
    """``Kandinsky6AttnProcessor`` routed through xDiT's attention.

    ``sp_state["valid_kv_len"]`` is the real video length when the video was padded for
    sequence parallelism, else ``None``.
    """

    def __init__(self, mode: str = LOCAL, sp_state: dict | None = None):
        if mode not in (LOCAL, USP_SHARDED, GATHER_KV):
            raise ValueError(f"Unknown Kandinsky 6 attention mode {mode!r}.")
        self.mode = mode
        self.sp_state = sp_state if sp_state is not None else {"valid_kv_len": None}

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        rotary_emb_kv: torch.Tensor | None = None,
        attn_mask=None,
    ) -> torch.Tensor:
        kv_states = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = attn.to_query(hidden_states)
        key = attn.to_key(kv_states)
        value = attn.to_value(kv_states)

        query = query.reshape(*query.shape[:-1], attn.num_heads, -1)
        key = key.reshape(*key.shape[:-1], attn.num_heads, -1)
        value = value.reshape(*value.shape[:-1], attn.num_heads, -1)
        query = attn.query_norm(query)
        key = attn.key_norm(key)
        if rotary_emb is not None:
            query = apply_rotary(query, rotary_emb).to(dtype=query.dtype)
        if rotary_emb_kv is not None:
            key = apply_rotary(key, rotary_emb_kv).to(dtype=key.dtype)

        # [B, S, H, D] -> [B, H, S, D]
        query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        attn_kw = _mask_kwargs(attn_mask)
        # Read only where it applies: a compiled local block would otherwise guard on it.
        valid_kv_len = self.sp_state.get("valid_kv_len") if self.mode != LOCAL else None

        if self.mode == GATHER_KV and get_sequence_parallel_world_size() > 1:
            group = get_sp_group()
            key = group.all_gather(key.contiguous(), dim=2)
            value = group.all_gather(value.contiguous(), dim=2)
            if valid_kv_len is not None:
                key, value = key[:, :, :valid_kv_len], value[:, :, :valid_kv_len]

        if self.mode == USP_SHARDED:
            if valid_kv_len is not None:
                attn_kw = {**(attn_kw or {}), "valid_kv_len": valid_kv_len}
            out = USP(
                query,
                key,
                value,
                dropout_p=0.0,
                is_causal=False,
                attention_kwargs=attn_kw,
                backend=masked_attention_backend(query, key, value, attn_kw),
                attn_layer=attn,
            )
        else:
            out = attention(
                query,
                key,
                value,
                dropout_p=0.0,
                is_causal=False,
                attention_kwargs=attn_kw,
                backend=masked_attention_backend(query, key, value, attn_kw),
            )
        out = out.transpose(1, 2).flatten(-2, -1).to(query.dtype)
        return attn.out_layer(out)


class xFuserKandinsky6Transformer3DWrapper(Kandinsky6Transformer3DModel):
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        in_text_dim: int = 3584,
        in_text_dim2: int = 768,
        time_dim: int = 1024,
        patch_size: tuple = (1, 2, 2),
        model_dim: int = 4096,
        ff_dim: int = 16384,
        num_text_blocks: int = 4,
        num_visual_blocks: int = 60,
        axes_dims: tuple = (32, 48, 48),
        visual_cond: bool = True,
        in_audio_dim: int = 20,
        out_audio_dim: int = 20,
        model_dim_a: int | None = None,
        time_dim_a: int | None = None,
        ff_dim_a: int | None = None,
        axes_dims_a: tuple | None = None,
        audio_freqs_scaling: float = 1.0,
        scale_factor: tuple | list[float] = (1.0, 2.0, 2.0),
        text_token_padding: bool = False,
        ca_rope: bool = False,
        cross_gates: bool = False,
        fix_modulation: bool = False,
        visual_token_type_num_embeddings: int = 0,
    ) -> None:
        super().__init__(
            in_visual_dim=in_visual_dim,
            out_visual_dim=out_visual_dim,
            in_text_dim=in_text_dim,
            in_text_dim2=in_text_dim2,
            time_dim=time_dim,
            patch_size=patch_size,
            model_dim=model_dim,
            ff_dim=ff_dim,
            num_text_blocks=num_text_blocks,
            num_visual_blocks=num_visual_blocks,
            axes_dims=axes_dims,
            visual_cond=visual_cond,
            in_audio_dim=in_audio_dim,
            out_audio_dim=out_audio_dim,
            model_dim_a=model_dim_a,
            time_dim_a=time_dim_a,
            ff_dim_a=ff_dim_a,
            axes_dims_a=axes_dims_a,
            audio_freqs_scaling=audio_freqs_scaling,
            scale_factor=scale_factor,
            text_token_padding=text_token_padding,
            ca_rope=ca_rope,
            cross_gates=cross_gates,
            fix_modulation=fix_modulation,
            visual_token_type_num_embeddings=visual_token_type_num_embeddings,
        )
        self._enc_mask_cache = MaskMetaCache()
        self._sp_state = {"valid_kv_len": None}
        self._sp_pad = {"local_rows": 0}

        def local():
            return xFuserKandinsky6AttnProcessor(LOCAL, self._sp_state)

        for block in (*self.video_text_transformer_blocks, *self.audio_text_transformer_blocks):
            block.attn.processor = local()
        for block in self.visual_transformer_blocks:
            block.video_dec_block.self_attention.processor = xFuserKandinsky6AttnProcessor(USP_SHARDED, self._sp_state)
            block.video_dec_block.cross_attention.processor = local()
            block.audio_dec_block.self_attention.processor = local()
            block.audio_dec_block.cross_attention.processor = local()
            block.va_cross_attention.processor = local()
            block.av_cross_attention.processor = xFuserKandinsky6AttnProcessor(GATHER_KV, self._sp_state)
            # Output 0 is the sharded video stream; the audio stream is whole and never padded.
            block.register_forward_hook(zero_sp_pad_rows_hook(self._sp_pad, index=0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        audio_hidden_states: torch.Tensor | None = None,
        visual_rope_pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        visual_token_type_ids: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> Kandinsky6TransformerOutput | tuple[torch.Tensor, ...]:
        if visual_token_type_ids is not None and self.visual_token_type_num_embeddings == 0:
            raise ValueError("`visual_token_type_ids` requires `visual_token_type_num_embeddings > 0`")
        device = hidden_states.device
        attn_mask = (
            self._enc_mask_cache.get(encoder_attention_mask, make_attn_mask_with_meta)
            if encoder_attention_mask is not None
            else None
        )

        # 1-2. Text branches, whole on every rank
        text_pos = torch.arange(encoder_hidden_states.shape[1], device=device)
        video_text_rope = self.video_text_rope_embeddings(text_pos)
        audio_text_rope = self.audio_text_rope_embeddings(text_pos)

        video_text_embed = self.video_text_embeddings(encoder_hidden_states)
        video_temb = self.video_time_embeddings(timestep) + self.video_pooled_text_embeddings(pooled_projections)
        for block in self.video_text_transformer_blocks:
            video_text_embed = block(video_text_embed, video_temb, video_text_rope, attn_mask)

        audio_text_embed = self.audio_text_embeddings(encoder_hidden_states)
        audio_temb = self.audio_time_embeddings(timestep) + self.audio_pooled_text_embeddings(pooled_projections)
        for block in self.audio_text_transformer_blocks:
            audio_text_embed = block(audio_text_embed, audio_temb, audio_text_rope, attn_mask)

        # 3. Video tokens and their RoPE, padded and sharded along the flattened sequence
        visual_embed = self.visual_embeddings(hidden_states)
        if visual_token_type_ids is not None:
            token_types = self.visual_token_type_embeddings(visual_token_type_ids)
            visual_embed = visual_embed + token_types[:, :, None, None, :]
        visual_shape = visual_embed.shape[1:4]
        if visual_rope_pos is None:
            visual_rope_pos = tuple(torch.arange(size, device=device) for size in visual_shape)
        visual_rope = self.visual_rope_embeddings(visual_rope_pos, self.scale_factor)
        visual_embed = visual_embed.flatten(1, 3)
        visual_rope = visual_rope.flatten(0, 2)

        sp_rank = get_sequence_parallel_rank()
        sp_size = get_sequence_parallel_world_size()
        seq_len = visual_embed.shape[1]
        pad_amount = (sp_size - seq_len % sp_size) % sp_size
        self._sp_state["valid_kv_len"] = seq_len if pad_amount else None
        visual_embed = chunk_and_pad_sequence(visual_embed, sp_rank, sp_size, pad_amount, dim=1)
        visual_rope = chunk_and_pad_sequence(visual_rope, sp_rank, sp_size, pad_amount, dim=0)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, visual_embed.shape[1], sp_rank)

        # 4. Audio tokens, whole on every rank
        audio_embed = audio_rope = None
        if audio_hidden_states is not None:
            audio_embed = self.audio_embeddings(audio_hidden_states)
            audio_rope = self.audio_rope_embeddings(torch.arange(audio_hidden_states.shape[1], device=device))

        # 5. Fused video/audio blocks
        for block in self.visual_transformer_blocks:
            visual_embed, audio_embed = block(
                visual_embed,
                audio_embed,
                video_text_embed,
                audio_text_embed,
                (video_temb, audio_temb),
                visual_rope,
                audio_rope,
                attn_mask,
            )

        # 6. Video head per token on the shard, then gather, trim and unpatchify
        out_layer = self.out_layer
        shift, scale = torch.chunk(out_layer.modulation(video_temb), 2, dim=-1)
        x = apply_scale_shift(out_layer.norm(visual_embed.float()), visual_embed, scale, shift)
        x = out_layer.out_layer(x)
        x = gather_and_unpad(x, pad_amount, dim=1)
        batch = x.shape[0]
        duration, height, width = visual_shape
        p_t, p_h, p_w = out_layer.patch_size
        video_out = (
            x.view(batch, duration, height, width, -1, p_t, p_h, p_w)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(1, 2)
            .flatten(2, 3)
            .flatten(3, 4)
        )
        audio_out = self.audio_out_layer(audio_embed, audio_temb) if audio_embed is not None else None

        if not return_dict:
            return (video_out,) if audio_out is None else (video_out, audio_out)
        return Kandinsky6TransformerOutput(sample=video_out, audio_sample=audio_out)
