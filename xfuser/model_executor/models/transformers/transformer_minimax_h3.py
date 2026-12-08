from __future__ import annotations

import inspect
import math
from typing import Any

import torch

from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3AttnProcessor,
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerOutput,
    _apply_rotary_emb,
)
from diffusers.utils import apply_lora_scale

from xfuser.core.distributed import (
    get_runtime_state,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
    get_ulysses_parallel_world_size,
    get_ulysses_parallel_group,
    is_attention2d_enabled,
)
from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, AttentionBackendType, Sparsity
from xfuser.core.attention.backends.vsa_h3.attention import build_h3_vsa_metadata
from xfuser.core.sparge_attention.sparge import get_gilbert_perm
from xfuser.logger import init_logger, warn_once
from xfuser.model_executor.layers.fused_qk_rope_flydsl import (
    has_flydsl,
    flydsl_fused_qk_norm_rope,
    prepare_neox_rope_tables,
)
from xfuser.model_executor.layers import usp_attention2d, usp_sdma
from xfuser.model_executor.layers.usp import (
    ULYSSES_EXTRA_INPUTS_KEY,
    USP,
    attention,
)

# Both VSA-H3 backends declare the same sparsity strategy, so the set follows
# from the specs rather than being listed here.
VSA_H3_BACKENDS = attention_registry.types_where(sparsity=Sparsity.H3)
SOL_BACKENDS = attention_registry.types_where(sparsity=Sparsity.SOL)
# The token refiner's backend under a Sol run; the runner selects it before compiling.
REFINER_DENSE_BACKEND = AttentionBackendType.AITER

logger = init_logger(__name__)


MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT = 64


def pad_packed_rows(
    hidden_states: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    position_ids: torch.Tensor,
    alignment: int = MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Append rows to a packed MiniMax-H3 sequence up to the next multiple of `alignment`
    (default 64).

    The pad rows are tagged -1, so callers can tell them apart from real rows.
    """
    sequence_length = position_ids.shape[0]
    padded_length = (sequence_length + alignment - 1) // alignment * alignment
    pad_amount = padded_length - sequence_length
    if pad_amount == 0:
        return hidden_states, timestep_indices, token_tags, position_ids, 0

    hidden_states = torch.cat(
        (
            hidden_states,
            hidden_states.new_zeros(
                hidden_states.shape[0],
                pad_amount,
                hidden_states.shape[-1],
            ),
        ),
        dim=1,
    )
    timestep_indices = torch.cat(
        (
            timestep_indices,
            timestep_indices.new_zeros(pad_amount),
        )
    )
    token_tags = torch.cat(
        (
            token_tags,
            token_tags.new_full((pad_amount,), -1),
        )
    )
    position_ids = torch.cat(
        (
            position_ids,
            position_ids.new_zeros(pad_amount, position_ids.shape[-1]),
        ),
        dim=0,
    )
    return hidden_states, timestep_indices, token_tags, position_ids, pad_amount


def curve_ordered_video_rows(
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Place a packed sequence's video tokens along a Gilbert curve over their (t, h, w) grid.

    Returns ``(row_order, video_indices)``: the rows the per-row inputs are gathered from, and
    where each video token now sits. Text, audio and every other non-video row keep their
    places, and the video tokens take the same set of rows. Returns None when the video rows
    do not fill a whole grid.

    Every op in a block but attention is per token, so the order changes only which tokens share
    an attention block. In raster order a block holds a few whole frame rows; along the curve it
    holds a compact patch, which a backend that pools and selects KV blocks needs.
    """
    video_positions = position_ids.index_select(0, video_indices)
    grid, coordinates = [], []
    for axis in range(video_positions.shape[-1]):
        values, coordinate = torch.unique(video_positions[:, axis], return_inverse=True)
        grid.append(values.numel())
        coordinates.append(coordinate)
    frames, height, width = grid
    cells = (coordinates[0] * height + coordinates[1]) * width + coordinates[2]
    if math.prod(grid) != video_indices.numel() or torch.unique(cells).numel() != cells.numel():
        return None
    # get_gilbert_perm returns (cell of each curve step, curve step of each cell).
    _, curve_step = get_gilbert_perm((frames, height, width), position_ids.device)
    video_rows = video_indices.sort().values
    curve_video_indices = video_rows.index_select(0, curve_step.index_select(0, cells))
    row_order = torch.arange(position_ids.shape[0], device=position_ids.device)
    row_order[curve_video_indices] = video_indices
    return row_order, curve_video_indices


class xFuserMiniMaxH3AttnProcessor(MiniMaxH3AttnProcessor):
    def __init__(
        self,
        use_ulysses_parallel_attention: bool,
        attention_kwargs: dict[str, Any] | None = None,
        backend=None,
        use_fasth3_vsa: bool = False,
        dense_for_sol: bool = False,
    ) -> None:
        super().__init__()
        self.use_ulysses_parallel_attention = use_ulysses_parallel_attention
        self.attention_kwargs = attention_kwargs
        self.backend = backend
        self.use_vsa_h3 = use_fasth3_vsa and backend in VSA_H3_BACKENDS
        # For the token refiner, which attends a few hundred text tokens: too few KV blocks for
        # Sol-Attn's routing threshold to mean anything. Resolved per call, since None defers to
        # the runtime's backend, which a hybrid schedule changes between steps.
        self.dense_for_sol = dense_for_sol

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise ValueError(
                "MiniMax-H3 xDiT attention expects padding to be represented by "
                "the varlen metadata prepared by the transformer wrapper."
            )

        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query, key = self._norm_rope(attn, query, key, rotary_emb)

        use_vsa_h3 = self.use_vsa_h3
        if use_vsa_h3:
            if self.attention_kwargs is None:
                raise RuntimeError("FastH3 VSA metadata was not configured.")
            if self.attention_kwargs.get("vsa_h3_metadata") is None:
                raise RuntimeError("FastH3 VSA metadata was not prepared.")
            self.attention_kwargs["vsa_h3_gate"] = (
                attn.to_gate_compress(hidden_states).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
            )
            # The gate is per-head like QKV, so it has to follow them through
            # the Ulysses exchange before the VSA-H3 backend consumes it.
            self.attention_kwargs[ULYSSES_EXTRA_INPUTS_KEY] = ("vsa_h3_gate",)

        backend = self.backend
        if self.dense_for_sol and (backend or get_runtime_state().attention_backend) in SOL_BACKENDS:
            backend = REFINER_DENSE_BACKEND

        use_ulysses = self.use_ulysses_parallel_attention and get_sequence_parallel_world_size() > 1
        attention_function = USP if use_ulysses else attention
        attention_args = {
            "dropout_p": 0.0,
            "is_causal": False,
            "attention_kwargs": self.attention_kwargs,
            "head_balance_layer": attn,
            "backend": backend,
        }
        if use_ulysses:
            attention_args["combine_qkv_a2a"] = True
        hidden_states = attention_function(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            **attention_args,
        ).transpose(1, 2)
        if use_vsa_h3 and self.attention_kwargs is not None:
            self.attention_kwargs["vsa_h3_gate"] = None
            self.attention_kwargs[ULYSSES_EXTRA_INPUTS_KEY] = None

        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    def _norm_rope(self, attn, query, key, rotary_emb):
        """QK RMSNorm and RoPE of [b, s, heads, d] projections, for any subset of heads."""
        # Fuse norm_q -> norm_k -> rope(q) -> rope(k) into one FlyDSL kernel.
        # Unfused, inductor cannot fold the RoPE into the norm (the RMS
        # reduction sits between them) and emits a bandwidth-bound chain of
        # conversion kernels per layer -- 0.318 s/request at 50 layers x 49
        # steps in the MiniMax-H3 profile.  The wrapper falls back to the exact
        # unfused path for anything out of envelope.  In envelope it is not
        # bit-exact: the rotate runs in fp32 and rounds once where eager
        # diffusers rounds three times in bf16, so q/k differ by at most 1 bf16
        # ULP -- in the kernel's favour, it is the more accurate of the two.
        #
        # ``rotary_emb`` is a 4-tuple (cos, sin, cos_pad, sin_fold) when the
        # transformer prepared the folded tables, else the plain 2-tuple.
        if has_flydsl() and rotary_emb is not None and len(rotary_emb) == 4:
            query, key = flydsl_fused_qk_norm_rope(
                query,
                key,
                attn.norm_q,
                attn.norm_k,
                rotary_emb[:2],
                rope_style="neox",
                rotary_dim=rotary_emb[0].shape[-1],
                neox_tables=(rotary_emb[2], rotary_emb[3]),
            )
        else:
            query = attn.norm_q(query)
            key = attn.norm_k(key)

            if rotary_emb is not None:
                query = _apply_rotary_emb(query, rotary_emb[0], rotary_emb[1])
                key = _apply_rotary_emb(key, rotary_emb[0], rotary_emb[1])

        return query, key


@usp_sdma.sdma_processor(xFuserMiniMaxH3AttnProcessor)
class xFuserMiniMaxH3SdmaAttnProcessor(xFuserMiniMaxH3AttnProcessor):
    """xFuserMiniMaxH3AttnProcessor under --ulysses_a2a sdma --ulysses_sdma_overlap_qkv.

    The QK norm and RoPE act per head, so Ulysses self-attention projects Q/K/V one head
    group at a time and each group's exchange overlaps the next group's projection
    (usp_sdma.grouped_qkv_attention). VSA-H3 attention and calls that path does not cover
    take the base path.
    """

    @property
    def sdma_grouped_qkv(self) -> bool:
        return self.use_ulysses_parallel_attention and not self.use_vsa_h3

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.sdma_grouped_qkv and attention_mask is None and get_ulysses_parallel_world_size() > 1:
            grouped = usp_sdma.grouped_qkv_attention(
                attn,
                hidden_states,
                lambda q, k, v: (*self._norm_rope(attn, q, k, rotary_emb), v),
                backend=self.backend,
                attention_kwargs=self.attention_kwargs,
                group=get_ulysses_parallel_group(),
            )
            if grouped is not None:
                hidden_states = grouped.transpose(1, 2).flatten(2, 3).type_as(hidden_states)
                hidden_states = attn.to_out[0](hidden_states)
                return attn.to_out[1](hidden_states)
        return super().__call__(attn, hidden_states, rotary_emb, attention_mask)


class xFuserMiniMaxH3Transformer3DWrapper(MiniMaxH3Transformer3DModel):
    # When True, blocks receive the RoPE table for the full padded sequence instead
    # of this rank's slice; the attention processor must apply RoPE after its
    # sequence-gathering all-to-all.
    _rope_full_sequence = False

    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        attention_backend=None,
        enable_fasth3_vsa: bool = False,
    ) -> None:
        super().__init__(
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_refiner_layers=num_refiner_layers,
            ffn_dim=ffn_dim,
            in_channels=in_channels,
            audio_in_channels=audio_in_channels,
            patch_size=patch_size,
            text_dim=text_dim,
            freq_dim=freq_dim,
            time_embed_hidden_dim=time_embed_hidden_dim,
            time_embed_dim=time_embed_dim,
            rope_freq_dim=rope_freq_dim,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
        )
        # Keys are always present, carrying None when unused. torch.compile
        # guards on this dict's key set, so adding or removing entries between
        # forwards forces a recompile.
        self._usp_attention_kwargs: dict[str, Any] = {
            "indices_k": None,
            "cu_seqlens_k": None,
            "max_seqlen_k": None,
            # The pad rows are a trailing block, so backends without a
            # key-padding mask can slice K/V here instead of packing.
            "valid_kv_len": None,
            # The same count on the query side, for Sol-Attn: it routes one
            # selection per query tile, and pad rows would vote on it.
            "valid_q_len": None,
            EXACT_KV_TOKENS_KEY: None,
            "vsa_h3_metadata": None,
            "vsa_h3_gate": None,
            ULYSSES_EXTRA_INPUTS_KEY: None,
        }
        self.enable_fasth3_vsa = enable_fasth3_vsa
        if attention_backend is None:
            try:
                attention_backend = get_runtime_state().attention_backend
            except AssertionError:
                attention_backend = None
        self.attention_backend = attention_backend
        self.use_vsa_h3 = enable_fasth3_vsa and attention_backend in VSA_H3_BACKENDS
        # VSA-H3 tile geometry is fixed for a run but can only be recovered from
        # position_ids, which costs device syncs and is untraceable. Derive it
        # once and cache it, so the recovery branch folds away at trace time on
        # every later forward.
        self._vsa_h3_metadata_key: tuple | None = None
        self._vsa_h3_metadata = None

        if enable_fasth3_vsa:
            for block in self.transformer_blocks:
                attn = block.attn
                # FastH3 VSA checkpoints carry one learned compression gate
                # per transformer block. Defining the module here makes those
                # checkpoint keys loadable; the VSA-H3 processor will consume
                # its output once that backend is enabled.
                attn.to_gate_compress = torch.nn.Linear(
                    attn.to_q.in_features,
                    attn.to_q.out_features,
                    bias=False,
                )

        for block in self.token_refiner.refiner_blocks:
            block.attn.set_processor(
                xFuserMiniMaxH3AttnProcessor(
                    use_ulysses_parallel_attention=False,
                    backend=self.attention_backend,
                    dense_for_sol=True,
                )
            )

        for block in self.transformer_blocks:
            block.attn.set_processor(
                xFuserMiniMaxH3AttnProcessor(
                    use_ulysses_parallel_attention=True,
                    attention_kwargs=self._usp_attention_kwargs,
                    backend=self.attention_backend,
                    use_fasth3_vsa=enable_fasth3_vsa,
                )
            )

        self.register_forward_pre_hook(lambda module, args: get_runtime_state().increment_step_counter())
        # The runner sets this when a selected backend prefers a local token order.
        self.curve_order_video = False
        self._curve_order = None
        self._forward_signature = inspect.signature(type(self).forward)
        self.register_forward_pre_hook(self._order_video_along_curve, with_kwargs=True)

    _pad_rows = staticmethod(pad_packed_rows)

    def _order_video_along_curve(self, module, args, kwargs):
        """Hand the forward its video rows in curve order (see curve_ordered_video_rows).

        A pre-hook, so it runs before the runner's compiled forward: the grid is read from
        position_ids values, which cannot be traced. Only the per-row inputs and video_indices
        change, and the outputs still come back in the caller's order through video_indices.
        VSA-H3 builds its tiles from the packed order, so it keeps that order.
        """
        if not self.curve_order_video or self.use_vsa_h3:
            return None
        bound = self._forward_signature.bind(self, *args, **kwargs)
        arguments = bound.arguments
        position_ids, video_indices = arguments["position_ids"], arguments["video_indices"]
        # The pipeline builds its layout once per request and passes the same tensors at every
        # step, so they are the cache key: no device read per forward. The cache holds them, so
        # their identities cannot be reused by other tensors.
        cached = self._curve_order
        if cached is None or cached[0] is not position_ids or cached[1] is not video_indices:
            order = curve_ordered_video_rows(position_ids, video_indices)
            if order is None:
                warn_once(logger, "MiniMax-H3 video rows do not fill a (t, h, w) grid; they keep the packed order.")
            self._curve_order = cached = (position_ids, video_indices, order)
        order = cached[2]
        if order is None:
            return None
        row_order, arguments["video_indices"] = order
        for name in ("position_ids", "timestep_indices", "token_tags"):
            arguments[name] = arguments[name].index_select(0, row_order)
        return bound.args[1:], bound.kwargs

    def prepare_vsa_h3_metadata(
        self,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> None:
        """Recover and cache FastH3's VSA-H3 tile geometry.

        Validating the packed order and recovering the video grid both read
        tensor *values*, which costs device syncs and cannot be traced. Neither
        changes while the geometry holds, so the result is cached and the full
        recovery runs once per geometry.

        Sizes alone do not identify a geometry: a 768x1344 render and a 1344x768
        one pack the same token count, so the key carries the last video token's
        coordinates as well. For a complete grid those are ``(T-1, H-1, W-1)``,
        which pins the grid exactly. Reading them is a three-element device
        copy, and unlike the rest of the recovery it runs on every eager call,
        not once per geometry -- one sync per denoise step, against the six a
        full recovery runs.

        Under ``torch.compile`` this does nothing: the runner's wrapper primes
        the cache outside the compiled region, so no device read enters the
        graph. Callers that compile ``forward`` must use that wrapper.
        """
        if torch.compiler.is_compiling():
            # Sequence length is a shape, so it is free to check while tracing.
            # A cached geometry from some earlier eager forward would otherwise
            # satisfy a presence test and trace against the wrong tile map.
            #
            # Shape-only, and only evaluated while tracing, so it is a backstop
            # against a stale length and nothing more: two grids that pack the
            # same token count pass it. What keeps those apart under compile is
            # the wrapper, which primes on every call against the full key.
            if self._vsa_h3_metadata is None or self._vsa_h3_metadata.total_seq_length != position_ids.shape[0]:
                raise RuntimeError(
                    "VSA-H3 tile geometry was not primed for the sequence being "
                    "traced. Compiling MiniMax-H3's forward requires the "
                    "runner's _wrap_compiled_forward wrapper, which "
                    "recovers the geometry outside the compiled region."
                )
            return

        sequence_length = position_ids.shape[0]
        text_count = text_indices.numel()
        audio_count = audio_indices.numel()
        last_video_position = tuple(position_ids[-1].tolist())
        key = (text_count, audio_count, sequence_length, last_video_position)
        if self._vsa_h3_metadata_key == key:
            return

        expected_text = torch.arange(text_count, device=text_indices.device)
        expected_audio = torch.arange(
            text_count,
            text_count + audio_count,
            device=audio_indices.device,
        )
        expected_video = torch.arange(
            text_count + audio_count,
            sequence_length,
            device=video_indices.device,
        )
        if not (
            torch.equal(text_indices, expected_text)
            and torch.equal(audio_indices, expected_audio)
            and torch.equal(video_indices, expected_video)
        ):
            raise ValueError("FastH3 Preview v1 VSA requires the T2VA packed order [text | audio | generated video].")
        video_positions = position_ids.index_select(0, video_indices)
        video_shape = tuple(int(torch.unique(video_positions[:, axis]).numel()) for axis in range(3))
        if math.prod(video_shape) != video_indices.numel():
            raise ValueError(
                "Could not recover FastH3's generated-video grid from "
                f"position_ids: shape={video_shape}, rows={video_indices.numel()}."
            )
        self._vsa_h3_metadata = build_h3_vsa_metadata((text_count, audio_count), video_shape, position_ids.device)
        self._vsa_h3_metadata_key = key

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "`token_tags` and `timestep_indices` must both be `(seq_len,)` "
                f"tensors matching `position_ids`, got {list(token_tags.shape)} "
                f"and {list(timestep_indices.shape)} for seq_len={sequence_length}."
            )

        if self.use_vsa_h3:
            self.prepare_vsa_h3_metadata(position_ids, video_indices, audio_indices, text_indices)
            self._usp_attention_kwargs["vsa_h3_metadata"] = self._vsa_h3_metadata
        else:
            self._usp_attention_kwargs["vsa_h3_metadata"] = None

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)

        packed_hidden_states = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed_hidden_states = packed_hidden_states.index_copy(1, text_indices, text_embeds)
        packed_hidden_states = packed_hidden_states.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed_hidden_states = packed_hidden_states.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))

        (
            packed_hidden_states,
            padded_timestep_indices,
            padded_token_tags,
            padded_position_ids,
            pad_amount,
        ) = self._pad_rows(
            packed_hidden_states,
            timestep_indices,
            token_tags,
            position_ids,
            alignment=math.lcm(
                MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
                usp_attention2d.pad_multiple(get_sequence_parallel_world_size()),
            ),
        )

        padded_length = padded_position_ids.shape[0]
        sp_world_size = get_sequence_parallel_world_size()
        sp_rank = get_sequence_parallel_rank()
        if padded_length % sp_world_size:
            raise ValueError(
                f"MiniMax-H3 padded sequence length {padded_length} must be "
                f"divisible by the sequence-parallel degree {sp_world_size}."
            )

        local_sequence_length = padded_length // sp_world_size
        local_start = sp_rank * local_sequence_length
        local_stop = local_start + local_sequence_length

        rotary_emb = self.rope(padded_position_ids)
        if not self._rope_full_sequence:
            rotary_emb = (
                rotary_emb[0][local_start:local_stop],
                rotary_emb[1][local_start:local_stop],
            )
            if has_flydsl():
                # Build the folded width-D rope tables ONCE per forward and
                # carry them alongside the originals.  The fused kernel needs
                # them; the unfused fallback needs the originals, so both travel
                # together as a 4-tuple down the existing block argument.  A
                # tuple rather than shared mutable state because this model runs
                # under mode="reduce-overhead": per-call Python is not replayed,
                # so a mutated box would bake a stale tensor into every
                # CUDA-Graph replay.
                #
                # Per-forward, not per-layer: this is a cat over [S_local, D]
                # and rebuilding it in each of the 50 blocks would cost more
                # bandwidth than the fusion saves.
                #
                # Only on the sliced path.  A full-sequence table goes to a
                # processor that rotates after its own sequence-gathering
                # all-to-all and splats the tuple into a three-argument rotate,
                # so it must stay a plain (cos, sin) pair.
                rotary_emb = rotary_emb + prepare_neox_rope_tables(
                    rotary_emb[0], rotary_emb[1], self.config.attention_head_dim
                )

        packed_hidden_states = packed_hidden_states[:, local_start:local_stop]
        local_timestep_indices = padded_timestep_indices[local_start:local_stop]
        local_token_tags = padded_token_tags[local_start:local_stop]
        adaln_indices = local_timestep_indices * MINIMAX_H3_MODALITY_NUM + local_token_tags.clamp(min=0)

        valid_len = sequence_length if pad_amount else None
        # With K/V split across ranks (Attention2D) the pad lies in the last rank's chunk, which
        # the length alone describes; packed-key indices would address the whole sequence.
        if pad_amount and not is_attention2d_enabled():
            indices_k = torch.arange(
                sequence_length,
                dtype=torch.long,
                device=packed_hidden_states.device,
            )
            cu_seqlens_k = torch.tensor(
                [0, sequence_length],
                dtype=torch.int32,
                device=packed_hidden_states.device,
            )
            max_seqlen_k = sequence_length
        else:
            indices_k = None
            cu_seqlens_k = None
            max_seqlen_k = None

        # Text and audio are a few percent and a fraction of a percent of this
        # sequence. Sol-Attn thresholds every KV block against statistics the
        # video blocks set, so their queries would lose the text and audio
        # blocks they need most. Forcing those blocks exact costs one exact
        # block per block they occupy. Every other backend ignores the mask.
        exact_tokens = torch.zeros(padded_length, dtype=torch.bool, device=packed_hidden_states.device)
        exact_tokens[text_indices] = True
        exact_tokens[audio_indices] = True

        self._usp_attention_kwargs.update(
            {
                "indices_k": indices_k,
                "cu_seqlens_k": cu_seqlens_k,
                "max_seqlen_k": max_seqlen_k,
                # _pad_rows appends its rows, so the valid keys are the leading
                # sequence_length rows and nothing beyond them is real.
                "valid_kv_len": valid_len,
                "valid_q_len": valid_len,
                EXACT_KV_TOKENS_KEY: exact_tokens,
            }
        )

        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                packed_hidden_states = self._gradient_checkpointing_func(
                    block,
                    packed_hidden_states,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    None,
                )
            else:
                packed_hidden_states = block(
                    packed_hidden_states,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    None,
                )

        packed_hidden_states = self.norm_out(
            packed_hidden_states,
            temb,
            local_timestep_indices,
        ).to(self.proj_out.weight.dtype)
        local_video_output = self.proj_out(packed_hidden_states)
        local_audio_output = self.audio_proj_out(packed_hidden_states)

        if sp_world_size > 1:
            video_width = local_video_output.shape[-1]
            packed_output = get_sp_group().all_gather(
                torch.cat((local_video_output, local_audio_output), dim=-1),
                dim=1,
            )
            local_video_output, local_audio_output = packed_output.split(
                (video_width, packed_output.shape[-1] - video_width),
                dim=-1,
            )

        local_video_output = local_video_output[:, :sequence_length]
        local_audio_output = local_audio_output[:, :sequence_length]
        video_output = local_video_output.index_select(1, video_indices)
        audio_output = local_audio_output.index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(
            sample=video_output,
            audio_sample=audio_output,
        )
