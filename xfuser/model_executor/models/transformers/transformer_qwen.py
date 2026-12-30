import torch
from math import prod
import numpy as np
from typing import Optional, Dict, Any, Union, Tuple, List
from diffusers.models.transformers.transformer_2d import Transformer2DModelOutput
from diffusers.models.transformers.transformer_qwenimage import (
    QwenDoubleStreamAttnProcessor2_0,
    QwenImageTransformer2DModel,
    apply_rotary_emb_qwen,
    compute_text_seq_len_from_mask,
)
from diffusers.utils import (
    USE_PEFT_BACKEND,
    scale_lora_layers,
    unscale_lora_layers,
)
from xfuser.model_executor.layers.ulysses_layout import to_send_layout
from xfuser.model_executor.layers.usp import USP, USP_bshd, masked_attention_backend, plain_ulysses_exchange
from xfuser.model_executor.layers.sharded_modulation import shard_modulation
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.core.distributed import (
    get_runtime_state,
    is_pipeline_first_stage,
    is_pipeline_last_stage,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_ulysses_parallel_world_size,
    get_ring_parallel_world_size,
    runtime_state_is_initialized,
)
from xfuser.model_executor.models.transformers.transformers_utils import (
    chunk_and_pad_sequence,
    fuse_plain_qkv_projections,
    gather_and_unpad,
    local_sp_pad_rows,
    sp_pad_spans_ranks,
    zero_sp_pad_rows_hook,
)
from xfuser.core.distributed.parallel_state import _SP
from xfuser.core.cache_manager.cache_manager import get_cache_manager
from xfuser.model_executor.layers.attention_processor import (
    xFuserAttentionProcessorRegister,
)
from xfuser.model_executor.models.transformers.base_transformer import (
    xFuserTransformerBaseWrapper,
)
from xfuser.model_executor.models.transformers.register import (
    xFuserTransformerWrappersRegister,
)

from xfuser.model_executor.layers.fused_qk_rope_flydsl import (
    flydsl_fused_qk_norm_rope,
    has_flydsl,
)


def _qwen_cos_sin(freqs: torch.Tensor):
    """Real ``(cos, sin)`` tables equivalent to the complex Qwen ``freqs_cis``.

    ``apply_rotary_emb_qwen(x, freqs, use_real=False)`` treats each interleaved
    channel pair ``(2k, 2k+1)`` of ``x`` as a complex number and multiplies by
    ``freqs`` -- the interleaved (GPT-J) rotation the fused kernel implements
    with ``cos = repeat_interleave(Re(freqs), 2)`` and
    ``sin = repeat_interleave(Im(freqs), 2)``.
    """
    fr = torch.view_as_real(freqs.contiguous())  # [S, D/2, 2] fp32
    cos = fr[..., 0].repeat_interleave(2, dim=-1)
    sin = fr[..., 1].repeat_interleave(2, dim=-1)
    return cos, sin


def per_sample_key_packing(
    text_lens: List[int], text_seq_len: int, image_seq_len: int, sp_size: int, device=None
) -> Optional[Dict[str, Any]]:
    """Varlen key packing for a batch whose prompts are zero-padded to ``text_seq_len``.

    Row ``b`` of the batch has ``text_lens[b]`` real prompt tokens. The packing selects, from
    the keys Ulysses gathers, each row's real prompt and image tokens, so no row attends over
    another row's prompt padding or over sequence-parallel padding. Built from Python ints,
    once per call, so it adds no device sync and nothing data-dependent to a compiled graph.

    Returns None for the replicated-prompt layout, which keeps the prompt out of the gathered
    keys and so cannot carry per-row prompt lengths.
    """
    if sp_pad_spans_ranks(image_seq_len, sp_size) or sp_pad_spans_ranks(text_seq_len, sp_size):
        return None
    image_pad = (-image_seq_len) % sp_size
    text_pad = (-text_seq_len) % sp_size
    local_image = (image_seq_len + image_pad) // sp_size
    local_text = (text_seq_len + text_pad) // sp_size
    sharded_padding = bool(image_pad or text_pad)
    # Global token position of every gathered key, in the order USP attends over them, with
    # -1 for SP pad. Text positions are offset past the image so one range test covers both.
    order = []
    for rank in range(sp_size):
        image = range(rank * local_image, (rank + 1) * local_image)
        text = range(rank * local_text, (rank + 1) * local_text)
        image_real = [p for p in image if p < image_seq_len]
        text_real = [image_seq_len + p for p in text if p < text_seq_len]
        if sharded_padding:
            image_pad_rows = [-1] * (local_image - len(image_real))
            text_pad_rows = [-1] * (local_text - len(text_real))
            order += image_real + text_real + image_pad_rows + text_pad_rows
        else:
            order += text_real + image_real
    gathered = len(order)
    indices, cu_seqlens, max_len = [], [0], 0
    for row, text_len in enumerate(text_lens):
        keep = [
            row * gathered + i
            for i, p in enumerate(order)
            if 0 <= p < image_seq_len or image_seq_len <= p < image_seq_len + text_len
        ]
        indices += keep
        cu_seqlens.append(cu_seqlens[-1] + len(keep))
        max_len = max(max_len, len(keep))
    return {
        "indices_k": torch.tensor(indices, dtype=torch.long, device=device),
        "cu_seqlens_k": torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
        "max_seqlen_k": max_len,
    }


def _joint_key_mask(text_mask: torch.Tensor, image_seq_len: int, sp_size: int, replicated_text: bool) -> torch.Tensor:
    """Mask in the rank-major key order produced by Qwen's Ulysses exchange."""
    batch = text_mask.shape[0]
    text_seq_len = text_mask.shape[1]
    image_mask = torch.ones((batch, image_seq_len), dtype=torch.bool, device=text_mask.device)
    image_pad = (-image_seq_len) % sp_size
    if replicated_text:
        return torch.cat([text_mask, torch.nn.functional.pad(image_mask, (0, image_pad))], dim=1)[:, None, None, :]
    text_pad = (-text_seq_len) % sp_size
    parts = []
    for rank in range(sp_size):
        image = chunk_and_pad_sequence(image_mask, rank, sp_size, image_pad, dim=1)
        text = chunk_and_pad_sequence(text_mask, rank, sp_size, text_pad, dim=1)
        if image_pad or text_pad:
            image_real = image.shape[1] - local_sp_pad_rows(image_seq_len, image.shape[1], rank)
            text_real = text.shape[1] - local_sp_pad_rows(text_seq_len, text.shape[1], rank)
            parts.extend([image[:, :image_real], text[:, :text_real], image[:, image_real:], text[:, text_real:]])
        else:
            parts.extend([text, image])
    return torch.cat(parts, dim=1)[:, None, None, :]


@xFuserAttentionProcessorRegister.register(QwenDoubleStreamAttnProcessor2_0)
class xFuserQwenDoubleStreamAttnProcessor(QwenDoubleStreamAttnProcessor2_0):
    def __init__(self, attention_kwargs=None):
        super().__init__()
        self.attention_kwargs = attention_kwargs if attention_kwargs is not None else {}
        self.use_long_ctx_attn_kvcache = _SP and get_sequence_parallel_world_size() > 1

    def _joint_attention(self, attn, query, key, value, attention_kwargs=None) -> torch.Tensor:
        """Ulysses attention of the joint ``[B, S/P, H, D]`` Q/K/V; returns ``[B, S/P, H, D]``."""
        attention_kwargs = self.attention_kwargs if attention_kwargs is None else attention_kwargs
        # Per-row masks and packing must retain the batch dimension rather than fold it into heads.
        if (
            attention_kwargs.get("attn_mask") is None
            and attention_kwargs.get("indices_k") is None
            and plain_ulysses_exchange(attn)
        ):
            world = get_ulysses_parallel_world_size()
            send = (to_send_layout(x, world) for x in (query, key, value))
            out = USP_bshd(*send, self.attention_kwargs, batch=query.shape[0], heads=attn.heads)
            return out.unflatten(-1, (attn.heads, -1))
        out = USP(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
            attn_layer=attn,
            backend=masked_attention_backend(query, key, value, attention_kwargs),
            attention_kwargs=attention_kwargs,
        )
        return out.transpose(1, 2)

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,  # Image stream
        encoder_hidden_states: torch.FloatTensor = None,  # Text stream
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        latte_temporal_attention: bool = False,
    ) -> torch.FloatTensor:
        del latte_temporal_attention
        seq_txt = encoder_hidden_states.shape[1]
        seq_img = hidden_states.shape[1]

        if getattr(attn, "fused_projections", False):
            # One GEMM per stream; Q, K and V are row-strided views of its output.
            img_query, img_key, img_value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            txt_query, txt_key, txt_value = attn.to_added_qkv(encoder_hidden_states).chunk(3, dim=-1)
        else:
            img_query = attn.to_q(hidden_states)
            img_key = attn.to_k(hidden_states)
            img_value = attn.to_v(hidden_states)
            txt_query = attn.add_q_proj(encoder_hidden_states)
            txt_key = attn.add_k_proj(encoder_hidden_states)
            txt_value = attn.add_v_proj(encoder_hidden_states)

        # Reshape for multi-head attention
        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))

        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        # Fuse QK-RMSNorm and RoPE into one kernel per stream when AITER/FlyDSL
        # is present. RoPE is per-token, so fusing it per stream before the
        # joint concat is identical to the unfused norm-then-rope path below.
        # Qwen's rotary emb is a complex freqs pair, so convert it to the real
        # (cos, sin) tables the kernel expects.
        if has_flydsl() and image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query, img_key = flydsl_fused_qk_norm_rope(
                img_query, img_key, attn.norm_q, attn.norm_k, _qwen_cos_sin(img_freqs)
            )
            txt_query, txt_key = flydsl_fused_qk_norm_rope(
                txt_query, txt_key, attn.norm_added_q, attn.norm_added_k, _qwen_cos_sin(txt_freqs)
            )
        else:
            # Apply QK normalization
            if attn.norm_q is not None:
                img_query = attn.norm_q(img_query)
            if attn.norm_k is not None:
                img_key = attn.norm_k(img_key)
            if attn.norm_added_q is not None:
                txt_query = attn.norm_added_q(txt_query)
            if attn.norm_added_k is not None:
                txt_key = attn.norm_added_k(txt_key)

            # Apply RoPE
            if image_rotary_emb is not None:
                img_freqs, txt_freqs = image_rotary_emb
                img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
                img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
                txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
                txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)

        uses_pipefusion = runtime_state_is_initialized() and get_runtime_state().num_pipeline_patch > 1
        reordered_padding = False
        attention_kwargs = self.attention_kwargs
        if not uses_pipefusion and (attention_mask is not None or encoder_hidden_states_mask is not None):
            if get_ring_parallel_world_size() > 1:
                raise NotImplementedError("Qwen prompt masks require ring_degree=1; Ring rotates the key shards.")
            if self.attention_kwargs.get("indices_k") is not None:
                raise NotImplementedError("Qwen prompt masks cannot be combined with per-row key packing.")
            if attention_mask is None:
                if get_sequence_parallel_world_size() != 1:
                    raise NotImplementedError("Sharded Qwen prompt masks must use the transformer's global key mask.")
                attention_mask = _joint_key_mask(encoder_hidden_states_mask.to(torch.bool), seq_img, 1, False)
            if attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, None, :]
            # The mask covers both arbitrary prompt holes and every SP pad row. Do not trim K/V
            # while leaving a full-length mask behind, or pass packing to a backend that ignores it.
            attention_kwargs = {**self.attention_kwargs, "attn_mask": attention_mask, "valid_kv_len": None}
        if uses_pipefusion:
            if self.use_long_ctx_attn_kvcache:
                raise RuntimeError("Qwen Image PipeFusion does not support sequence parallel attention.")
            img_key, img_value = get_cache_manager().update_and_get_kv_cache(
                new_kv=[img_key, img_value],
                layer=attn,
                slice_dim=1,
                layer_type="attn",
            )
            if attention_mask is None and encoder_hidden_states_mask is not None:
                image_mask = torch.ones(
                    (hidden_states.shape[0], img_key.shape[1]),
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
                attention_mask = torch.cat([encoder_hidden_states_mask, image_mask], dim=1)
            if attention_mask is not None and attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, None, :]

            # Text QKV is always recomputed; only image K/V participates in
            # PipeFusion's patch cache.
            joint_query = torch.cat([txt_query, img_query], dim=1)
            joint_key = torch.cat([txt_key, img_key], dim=1)
            joint_value = torch.cat([txt_value, img_value], dim=1)
            query, key, value = (tensor.transpose(1, 2) for tensor in (joint_query, joint_key, joint_value))
            attention_kwargs = {"attn_mask": attention_mask} if attention_mask is not None else None
            joint_hidden_states = USP(
                query,
                key,
                value,
                dropout_p=0.0,
                is_causal=False,
                backend=masked_attention_backend(query, key, value, attention_kwargs),
                attention_kwargs=attention_kwargs,
                attn_layer=None,
                head_balance_layer=attn,
            ).transpose(1, 2)
            joint_dtype = img_query.dtype
        elif self.attention_kwargs.get("replicated_prompt_tokens"):
            # Tiny sequences can have padding on several ranks. Keep their prompt
            # as joint tokens so the image padding remains globally trailing.
            joint_hidden_states = USP(
                img_query.transpose(1, 2),
                img_key.transpose(1, 2),
                img_value.transpose(1, 2),
                dropout_p=0.0,
                is_causal=False,
                joint_query=txt_query.transpose(1, 2),
                joint_key=txt_key.transpose(1, 2),
                joint_value=txt_value.transpose(1, 2),
                joint_strategy="front",
                attn_layer=attn,
                backend=masked_attention_backend(img_query, img_key, img_value, attention_kwargs),
                attention_kwargs=attention_kwargs,
            ).transpose(1, 2)
            joint_dtype = img_query.dtype
        elif self.attention_kwargs.get("sharded_padding"):
            # Keep both streams sharded and move only their local pad rows behind
            # their real rows. Since ordinary SP padding lives on the last rank,
            # the gathered order is [... real image, real text, image pad, text
            # pad], so USP can trim all padding while Q/K/V retain equal shapes.
            image_pad_rows = self.attention_kwargs["local_image_pad_rows"]
            text_pad_rows = self.attention_kwargs["local_text_pad_rows"]

            def real_and_pad(tensor, pad_rows):
                if not pad_rows:
                    return tensor, tensor[:, :0]
                return tensor[:, :-pad_rows], tensor[:, -pad_rows:]

            img_q_real, img_q_pad = real_and_pad(img_query, image_pad_rows)
            img_k_real, img_k_pad = real_and_pad(img_key, image_pad_rows)
            img_v_real, img_v_pad = real_and_pad(img_value, image_pad_rows)
            txt_q_real, txt_q_pad = real_and_pad(txt_query, text_pad_rows)
            txt_k_real, txt_k_pad = real_and_pad(txt_key, text_pad_rows)
            txt_v_real, txt_v_pad = real_and_pad(txt_value, text_pad_rows)
            joint_query = torch.cat([img_q_real, txt_q_real, img_q_pad, txt_q_pad], dim=1)
            joint_key = torch.cat([img_k_real, txt_k_real, img_k_pad, txt_k_pad], dim=1)
            joint_value = torch.cat([img_v_real, txt_v_real, img_v_pad, txt_v_pad], dim=1)
            joint_hidden_states = self._joint_attention(attn, joint_query, joint_key, joint_value, attention_kwargs)
            joint_dtype = joint_query.dtype
            reordered_padding = True
        else:
            # Concatenate for joint attention
            # Order: [text, image]. Each rank holds [text shard, image shard], and
            # only the last rank's image shard ends with padding, so the gathered
            # keys end with it too.
            joint_query = torch.cat([txt_query, img_query], dim=1)
            joint_key = torch.cat([txt_key, img_key], dim=1)
            joint_value = torch.cat([txt_value, img_value], dim=1)

            joint_hidden_states = self._joint_attention(attn, joint_query, joint_key, joint_value, attention_kwargs)
            joint_dtype = joint_query.dtype

        # Reshape back
        joint_hidden_states = joint_hidden_states.flatten(2, 3)
        joint_hidden_states = joint_hidden_states.to(joint_dtype)

        # Split attention outputs back
        if reordered_padding:
            real_img = seq_img - image_pad_rows
            real_txt = seq_txt - text_pad_rows
            img_attn_output = torch.cat(
                [
                    joint_hidden_states[:, :real_img],
                    joint_hidden_states[:, real_img + real_txt : real_img + real_txt + image_pad_rows],
                ],
                dim=1,
            )
            txt_attn_output = torch.cat(
                [
                    joint_hidden_states[:, real_img : real_img + real_txt],
                    joint_hidden_states[:, real_img + real_txt + image_pad_rows :],
                ],
                dim=1,
            )
        else:
            txt_attn_output = joint_hidden_states[:, :seq_txt, :]  # Text part
            img_attn_output = joint_hidden_states[:, seq_txt:, :]  # Image part

        # Apply output projections
        img_attn_output = attn.to_out[0](img_attn_output.contiguous())
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)  # dropout

        txt_attn_output = attn.to_add_out(txt_attn_output.contiguous())

        return img_attn_output, txt_attn_output


class xFuserQwenImageTransformerWrapper(QwenImageTransformer2DModel):
    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 64,
        out_channels: Optional[int] = 16,
        num_layers: int = 60,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 3584,
        guidance_embeds: bool = False,  # TODO: this should probably be removed
        axes_dims_rope: Tuple[int, int, int] = (16, 56, 56),
        zero_cond_t: bool = False,
        use_additional_t_cond: bool = False,
        use_layer3d_rope: bool = False,
    ):
        super().__init__(
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=joint_attention_dim,
            guidance_embeds=guidance_embeds,
            axes_dims_rope=axes_dims_rope,
            zero_cond_t=zero_cond_t,
            use_additional_t_cond=use_additional_t_cond,
            use_layer3d_rope=use_layer3d_rope,
        )

        self._self_attn_kwargs = {
            "valid_kv_len": None,
            "replicated_prompt_tokens": 0,
            "sharded_padding": False,
            "local_image_pad_rows": 0,
            "local_text_pad_rows": 0,
            "indices_k": None,
            "cu_seqlens_k": None,
            "max_seqlen_k": None,
        }
        self._sp_pad = {"local_rows": 0}
        self._text_sp_pad = {"local_rows": 0}
        self._key_packing = (None, None)
        for block in self.transformer_blocks:
            block.attn.processor = xFuserQwenDoubleStreamAttnProcessor(self._self_attn_kwargs)
            # Qwen returns (encoder, image); each stream tracks its own SP pad.
            block.register_forward_hook(zero_sp_pad_rows_hook(self._sp_pad, index=1))
            block.register_forward_hook(zero_sp_pad_rows_hook(self._text_sp_pad, index=0))
        register_fp8_comms_eligible_modules(self, qwen_attn_modules(self))

    def padded_prompt_key_packing(
        self, text_lens: List[int], image_seq_len: int, device=None
    ) -> Optional[Dict[str, Any]]:
        """``attention_kwargs`` for a batch whose prompts are zero-padded to the longest of ``text_lens``.

        None where the layout cannot carry per-row prompt lengths (see per_sample_key_packing).
        Built outside ``forward``, so a compiled forward takes the packing as inputs, and the
        last one is kept because a denoising loop asks for the same packing every step.
        """
        key = (tuple(text_lens), image_seq_len, get_sequence_parallel_world_size(), device)
        if self._key_packing[0] != key:
            packing = per_sample_key_packing(text_lens, max(text_lens), image_seq_len, key[2], device)
            self._key_packing = (key, packing)
        return self._key_packing[1]

    def fuse_projections_for_inference(self) -> dict[str, int]:
        """Compute Q, K and V of each stream of every attention layer with one GEMM, where they are plain linears.

        The separate projections become views of the fused weights, so this costs no memory.
        Returns the number of layers fused.
        """
        from diffusers.models.attention_processor import Attention

        return {"qkv": fuse_plain_qkv_projections(self, attention_types=(Attention,))}

    def shard_modulation(self) -> int:
        """Share the blocks' timestep modulation out over the sequence-parallel ranks.

        Every rank holds the same timestep embedding, so each projects a share of the blocks'
        modulation and the ranks gather it (`ShardedModulation`), in place of every rank
        projecting all of it. Returns the number of linears shared out.
        """
        return shard_modulation(self, qwen_modulation_linears(self), self.time_text_embed)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_shapes: Optional[List[Tuple[int, int, int]]] = None,
        txt_seq_lens: Optional[List[int]] = None,
        guidance: torch.Tensor = None,  # TODO: this should probably be removed
        attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        additional_t_cond=None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        sp_world_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()

        image_seq_len = hidden_states.shape[1]
        full_text_seq_len = encoder_hidden_states.shape[1]
        pad_amount = (sp_world_size - (image_seq_len % sp_world_size)) % sp_world_size
        local_image_len = (image_seq_len + pad_amount) // sp_world_size
        text_pad_amount = (sp_world_size - (full_text_seq_len % sp_world_size)) % sp_world_size
        # Local reordering makes both streams' ordinary last-rank padding
        # globally trailing. Replicate the prompt only for tiny sequences whose
        # padding occupies more than one rank.
        replicated_text = sp_pad_spans_ranks(image_seq_len, sp_world_size) or sp_pad_spans_ranks(
            full_text_seq_len, sp_world_size
        )
        if replicated_text and get_runtime_state().fp8_comms is not None:
            # The replicated prompt joins attention as joint tokens, which FP8
            # communication does not handle: it would silently fall back to bf16.
            if full_text_seq_len % sp_world_size != 0:
                reason = (
                    f"the prompt length ({full_text_seq_len} tokens) to be divisible by "
                    f"the sequence parallel degree ({sp_world_size}). Change the prompt, "
                    "--max_sequence_length or the parallel degrees"
                )
            else:
                reason = (
                    f"an image whose padding fits in one shard (got {image_seq_len} tokens at "
                    f"sequence parallel degree {sp_world_size}). Use a larger image or smaller parallel degrees"
                )
            raise ValueError(f"--use_fp8_comms needs {reason}, or drop --use_fp8_comms.")

        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            attention_kwargs = {}
            lora_scale = 1.0
        # Per-row prompt lengths of a batch padded to one prompt length (see per_sample_key_packing).
        key_packing = {name: attention_kwargs.pop(name, None) for name in ("indices_k", "cu_seqlens_k", "max_seqlen_k")}
        if key_packing["indices_k"] is not None and replicated_text:
            raise ValueError("per-row prompt lengths need a sharded prompt, not the replicated-prompt layout")

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)

        hidden_states = self.img_in(hidden_states)

        timestep = timestep.to(hidden_states.dtype)

        if self.zero_cond_t:
            timestep = torch.cat([timestep, timestep * 0], dim=0)
            modulate_index = torch.tensor(
                [[0] * prod(sample[0]) + [1] * sum([prod(s) for s in sample[1:]]) for sample in img_shapes],
                device=timestep.device,
                dtype=torch.int,
            )
        else:
            modulate_index = None

        encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        # Use the encoder_hidden_states sequence length for RoPE computation and normalize mask
        text_seq_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(
            encoder_hidden_states, encoder_hidden_states_mask
        )

        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000

        temb = (
            self.time_text_embed(timestep, hidden_states, additional_t_cond)
            if guidance is None
            else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
        )

        image_rotary_emb = self.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hidden_states.device)

        hidden_states = chunk_and_pad_sequence(hidden_states, sp_world_rank, sp_world_size, pad_amount, dim=1)
        valid_kv_len = image_seq_len if replicated_text else image_seq_len + full_text_seq_len
        self._self_attn_kwargs["valid_kv_len"] = valid_kv_len if pad_amount or text_pad_amount else None
        self._self_attn_kwargs["replicated_prompt_tokens"] = full_text_seq_len if replicated_text else 0
        self._self_attn_kwargs["sharded_padding"] = not replicated_text and bool(pad_amount or text_pad_amount)
        self._sp_pad["local_rows"] = local_sp_pad_rows(image_seq_len, local_image_len, sp_world_rank)
        local_text_len = (full_text_seq_len + text_pad_amount) // sp_world_size
        self._text_sp_pad["local_rows"] = (
            local_sp_pad_rows(full_text_seq_len, local_text_len, sp_world_rank) if not replicated_text else 0
        )
        self._self_attn_kwargs["local_image_pad_rows"] = self._sp_pad["local_rows"]
        self._self_attn_kwargs["local_text_pad_rows"] = self._text_sp_pad["local_rows"]
        self._self_attn_kwargs.update(key_packing)
        if key_packing["indices_k"] is not None:
            # The packing already leaves out the SP pad, row by row.
            self._self_attn_kwargs["valid_kv_len"] = None
        txt_freqs = image_rotary_emb[1]
        if not replicated_text:
            encoder_hidden_states = chunk_and_pad_sequence(
                encoder_hidden_states,
                sp_world_rank,
                sp_world_size,
                text_pad_amount,
                dim=1,
            )
            txt_freqs = chunk_and_pad_sequence(
                txt_freqs,
                sp_world_rank,
                sp_world_size,
                text_pad_amount,
                dim=0,
            )

        image_rotary_emb = [
            chunk_and_pad_sequence(image_rotary_emb[0], sp_world_rank, sp_world_size, pad_amount, dim=0),
            txt_freqs,
        ]

        # Construct joint attention mask once to avoid reconstructing in every block
        # This eliminates 60 GPU syncs during training while maintaining torch.compile compatibility
        block_attention_kwargs = attention_kwargs.copy()
        if block_attention_kwargs.get("attention_mask") is not None and sp_world_size > 1:
            raise NotImplementedError("Use encoder_hidden_states_mask for Qwen sequence-parallel prompt masks.")
        if encoder_hidden_states_mask is not None:
            block_attention_kwargs["attention_mask"] = _joint_key_mask(
                encoder_hidden_states_mask, image_seq_len, sp_world_size, replicated_text
            )

        for index_block, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    None,  # Don't pass encoder_hidden_states_mask (using attention_mask instead)
                    temb,
                    image_rotary_emb,
                    block_attention_kwargs,
                    modulate_index,
                )

            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=None,  # Don't pass (using attention_mask instead)
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=block_attention_kwargs,
                    modulate_index=modulate_index,
                )

            # controlnet residual
            if controlnet_block_samples is not None:
                interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                interval_control = int(np.ceil(interval_control))
                hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]
                # The pad-row hook ran before this residual was added, and the controlnet
                # output is not zero on the pad rows: clear them again.
                local_pad_rows = self._sp_pad["local_rows"]
                if local_pad_rows:
                    hidden_states[:, -local_pad_rows:] = 0

        if self.zero_cond_t:
            temb = temb.chunk(2, dim=0)[0]
        # Use only the image part (hidden_states) from the dual-stream blocks
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        output = gather_and_unpad(output, pad_amount, dim=1)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


def qwen_modulation_linears(transformer) -> list[torch.nn.Module]:
    """The linears that project the timestep embedding to each Qwen-Image block's modulation.

    Each sits behind a SiLU in the block's `img_mod` / `txt_mod`. With `zero_cond_t` the
    prompt stream's are handed only the first half of the embedding's samples.
    """
    blocks = transformer.transformer_blocks
    return [*(block.img_mod[1] for block in blocks), *(block.txt_mod[1] for block in blocks)]


def qwen_attn_modules(transformer) -> list[torch.nn.Module]:
    return [block.attn for block in transformer.transformer_blocks]


@xFuserTransformerWrappersRegister.register(QwenImageTransformer2DModel)
class xFuserQwenImageTransformer2DWrapper(xFuserTransformerBaseWrapper):
    """Stage-local Qwen Image backbone for generic PipeFusion schedules."""

    def __init__(self, transformer: QwenImageTransformer2DModel):
        super().__init__(
            transformer=transformer,
            submodule_name_to_wrap=["attn"],
            transformer_blocks_name=["transformer_blocks"],
        )
        register_fp8_comms_eligible_modules(self, qwen_attn_modules(self))

    def pipefusion_compile_capture_forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        *args,
        return_dict=True,
        **kwargs,
    ):
        if is_pipeline_first_stage():
            hidden_states = hidden_states.new_zeros((*hidden_states.shape[:-1], self.img_in.out_features))
            encoder_hidden_states = encoder_hidden_states.new_zeros(
                (*encoder_hidden_states.shape[:-1], self.txt_in.out_features)
            )
        if is_pipeline_last_stage():
            hidden_states = hidden_states.new_zeros((*hidden_states.shape[:-1], self.proj_out.out_features))
            output = (hidden_states, None)
        else:
            output = (hidden_states, encoder_hidden_states)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_shapes: Optional[List[Tuple[int, int, int]]] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        txt_seq_lens: Optional[List[int]] = None,
        guidance: torch.Tensor = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        additional_t_cond=None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        del txt_seq_lens
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)

        if is_pipeline_first_stage():
            hidden_states = self.img_in(hidden_states)
            encoder_hidden_states = self.txt_in(self.txt_norm(encoder_hidden_states))

        timestep = timestep.to(hidden_states.dtype)
        if self.zero_cond_t:
            timestep = torch.cat([timestep, timestep * 0], dim=0)
            modulate_index = torch.tensor(
                [[0] * prod(sample[0]) + [1] * sum(prod(shape) for shape in sample[1:]) for sample in img_shapes],
                device=timestep.device,
                dtype=torch.int,
            )
        else:
            modulate_index = None

        text_seq_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(
            encoder_hidden_states, encoder_hidden_states_mask
        )
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = (
            self.time_text_embed(timestep, hidden_states, additional_t_cond)
            if guidance is None
            else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
        )
        if image_rotary_emb is None:
            image_rotary_emb = self.pos_embed(
                img_shapes,
                max_txt_seq_len=text_seq_len,
                device=hidden_states.device,
            )

        block_attention_kwargs = attention_kwargs.copy() if attention_kwargs is not None else {}
        if encoder_hidden_states_mask is not None:
            sample_shapes = img_shapes if isinstance(img_shapes[0], tuple) else img_shapes[0]
            image_seq_len = sum(prod(shape) for shape in sample_shapes)
            image_mask = torch.ones(
                (hidden_states.shape[0], image_seq_len),
                dtype=torch.bool,
                device=hidden_states.device,
            )
            block_attention_kwargs["attention_mask"] = torch.cat(
                (encoder_hidden_states_mask, image_mask),
                dim=1,
            )

        for index_block, block in enumerate(self.transformer_blocks):
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=block_attention_kwargs,
                modulate_index=modulate_index,
            )
            if controlnet_block_samples is not None:
                total_blocks = self.config.num_layers
                interval_control = int(np.ceil(total_blocks / len(controlnet_block_samples)))
                global_index = getattr(block, "_xfuser_checkpoint_block_index", index_block)
                hidden_states = hidden_states + controlnet_block_samples[global_index // interval_control]

        if self.zero_cond_t:
            temb = temb.chunk(2, dim=0)[0]

        if is_pipeline_last_stage():
            hidden_states = self.norm_out(hidden_states, temb)
            output = (self.proj_out(hidden_states), None)
        else:
            output = (hidden_states, encoder_hidden_states)

        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
