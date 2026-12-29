import torch
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from torch.nn.utils.rnn import pad_sequence
from typing import List, Optional

from diffusers.models.transformers.transformer_z_image import (
    RopeEmbedder,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import apply_lora_scale


from xfuser.model_executor.layers.attention_mask import MaskMetaCache
from xfuser.model_executor.layers.ulysses_layout import to_send_layout
from xfuser.model_executor.layers.usp import (
    USP,
    USP_bshd,
    key_padding_attention_kwargs,
    key_padding_mask,
    plain_ulysses_exchange,
)
from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    chunk_and_pad_sequence,
    gather_and_unpad,
    halo_chunk,
    halo_chunks,
    local_sp_pad_rows,
    prefix_key_mask,
    share_fused_weights,
    zero_sp_pad_rows,
    zero_sp_pad_rows_hook,
)
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.model_executor.layers.plain_linear import plain_linear
from xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl import (
    flydsl_fused_qk_norm_rope,
)
from xfuser.model_executor.layers.fused_gated_residual_norm_zimage import (
    fused_gated_residual_norm,
)

from xfuser.core.distributed import (
    get_sequence_parallel_world_size,
    get_sequence_parallel_rank,
    get_ulysses_parallel_world_size,
    get_classifier_free_guidance_world_size,
    get_classifier_free_guidance_rank,
    get_cfg_group,
    get_runtime_state,
    runtime_state_is_initialized,
)

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32
_FSDP_MODULES = (FSDPModule, FullyShardedDataParallel)

# Captured before any patching so the fused block forward can defer to the
# genuine upstream implementation on shapes it does not handle.
_UPSTREAM_BLOCK_FORWARD = ZImageTransformerBlock.forward


def _scatter_pad_token(x: torch.Tensor, mask: torch.Tensor, pad_token: torch.Tensor) -> torch.Tensor:
    """``x[mask] = pad_token`` without the device->host sync.

    Boolean-mask ``index_put_`` lowers to ``nonzero()`` on CUDA, which must read the
    match count back to the host to size its output -- a full blocking sync on the
    hot path, twice per denoise step (x tokens and caption tokens).

    ``torch.where`` computes exactly the same result as a data-independent
    elementwise select: no ``nonzero``, no host round-trip, no dynamic shape (which
    also removes a torch.compile graph break).  Rows selected by ``mask`` get
    ``pad_token`` broadcast across the feature dim, all other rows are copied
    verbatim, so the produced tensor is bit-identical to the in-place form.

    Ungated and selected purely from tensor properties; anything that does not
    match the expected 2-D (tokens, dim) / 1-D bool-mask layout falls through to
    the original in-place reference path.
    """
    if (
        x.dim() == 2
        and mask.dim() == 1
        and mask.dtype == torch.bool
        and mask.shape[0] == x.shape[0]
        and pad_token.dim() == 2
        and pad_token.shape[0] == 1
        and pad_token.shape[1] == x.shape[1]
    ):
        return torch.where(mask.unsqueeze(-1), pad_token.to(x.dtype), x)
    # _reference fallback: unchanged upstream behaviour.
    x[mask] = pad_token
    return x


class _RealRopeEmbedder:
    """Upstream's ``RopeEmbedder`` lookup, giving each rotation as an interleaved (cos, sin) pair.

    Upstream returns ``[N, D/2]`` complex64 rotations. This returns the same values as the
    ``[N, D]`` fp32 table that ``torch.view_as_real`` gives for them, which is the layout that the
    fused Q/K norm and RoPE kernel reads. Inductor generates no code for complex operators: with a
    complex table, each lookup, padding, and concatenation of the table in the compiled transformer,
    and the kernel's ``view_as_real`` in each attention call, is a fallback call to eager ATen.

    The tables are built on the CPU when the model is built, outside every compiled graph, from
    upstream's own complex tables, so the values are bit-identical. Upstream builds them in the
    first call, under a ``torch.device`` context that Dynamo cannot trace: this breaks the compiled
    transformer into several graphs. The transformer moves the tables with its parameters (see
    ``xFuserZImageTransformer2DWrapper._apply``).
    """

    def __init__(self, upstream: RopeEmbedder):
        self.axes_dims = upstream.axes_dims
        complex_tables = upstream.precompute_freqs_cis(upstream.axes_dims, upstream.axes_lens, theta=upstream.theta)
        # [axis_len, axis_dim / 2] complex64 -> [axis_len, axis_dim] fp32 (cos, sin) pairs.
        self.tables = [torch.view_as_real(table).flatten(-2) for table in complex_tables]

    def move_to(self, device: torch.device) -> None:
        """Put the tables on ``device``, without a change of dtype."""
        if device.type != "meta" and self.tables[0].device != device:
            self.tables = [table.to(device) for table in self.tables]

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Rotations for ``ids`` (``[N, axes]`` positions) as an ``[N, D]`` fp32 table."""
        assert ids.ndim == 2
        assert ids.shape[-1] == len(self.axes_dims)
        # Usually a no-op: the transformer moves the tables with its parameters. If not (for example,
        # offloaded weights), a compiled caller compiles again after the first call.
        if self.tables[0].device != ids.device:
            self.tables = [table.to(ids.device) for table in self.tables]
        # Each axis's (cos, sin) pairs are contiguous, so concatenating the per-axis rows gives the
        # same interleaved layout as concatenating the complex rows and then applying view_as_real.
        return torch.cat([table[ids[:, axis]] for axis, table in enumerate(self.tables)], dim=-1)


class xFuserZSingleStreamAttnProcessor:
    """
    Processor for Z-Image single stream attention that adapts the existing Attention class to match the behavior of the
    original Z-ImageAttention module.
    """

    def __init__(self, attention_kwargs: Optional[dict] = None):
        self.attention_kwargs = attention_kwargs

    @staticmethod
    def _pad_heads(x: torch.Tensor, pad_heads: int) -> torch.Tensor:
        if pad_heads <= 0:
            return x
        pad_shape = list(x.shape)
        pad_shape[1] = pad_heads
        return torch.cat([x, x.new_zeros(pad_shape)], dim=1)

    @staticmethod
    def _project(attn: Attention, hidden_states: torch.Tensor):
        """Q, K and V as ``[B, S/P, H, D]``; Q and K from one projection where the runner fused them."""
        to_qk = getattr(attn, "to_qk", None)
        if to_qk is not None:
            # The halves are row-strided views, which the fused norm/RoPE kernel reads in place.
            query, key = to_qk(hidden_states).chunk(2, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        return tuple(x.unflatten(-1, (attn.heads, -1)) for x in (query, key, value))

    def _attend_token_major(
        self, attn: Attention, query, key, value, freqs_cis, world: int, attention_mask=None
    ) -> torch.Tensor:
        """A bare all-to-all around the backend: Q/K/V travel in the layout the backend reads in place.

        Head-major tensors cost a copy of each of Q, K and V after the input exchange and one of the
        output before the output exchange. The norm/RoPE kernel writes Q and K into their send buffers.
        """
        batch, _, heads, _ = value.shape
        dtype = query.dtype
        query, key = flydsl_fused_qk_norm_rope(query, key, attn.norm_q, attn.norm_k, freqs_cis, send_world=world)
        query, key = query.to(dtype), key.to(dtype)
        attention_kwargs = key_padding_attention_kwargs(self.attention_kwargs, attention_mask)
        return USP_bshd(query, key, to_send_layout(value, world), attention_kwargs, batch=batch, heads=heads)

    def _attend_head_major(
        self, attn: Attention, query, key, value, freqs_cis, world: int, attention_mask=None
    ) -> torch.Tensor:
        """Everything else goes through USP: no Ulysses, FP8 comms, SDMA, ring, PipeFusion's KV cache."""
        query, key = flydsl_fused_qk_norm_rope(query, key, attn.norm_q, attn.norm_k, freqs_cis)

        # Cast to correct dtype
        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        # Transpose for attention
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        pad_heads = 0
        if world > 1:
            pad_heads = (world - (query.shape[1] % world)) % world
            if pad_heads:
                query = self._pad_heads(query, pad_heads)
                key = self._pad_heads(key, pad_heads)
                value = self._pad_heads(value, pad_heads)

        # The wrapper passes a key-padding mask only when the batch items differ in length.
        hidden_states = USP(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
            attn_layer=attn,
            attention_kwargs=key_padding_attention_kwargs(self.attention_kwargs, attention_mask),
        )

        if pad_heads:
            hidden_states = hidden_states[:, :-pad_heads, :, :]

        # Transpose back to original shape, then reshape back
        return hidden_states.transpose(1, 2).flatten(2, 3)

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query, key, value = self._project(attn, hidden_states)
        dtype = query.dtype

        # Norms + RoPE happen inside either path. The wrapper selects from tensor properties alone and
        # falls back to the unfused diffusers path (norm then complex rope) whenever the FlyDSL stack is
        # absent or the shape is out of envelope, so it is numerically interchangeable with that code.
        world = get_ulysses_parallel_world_size()
        if world > 1 and plain_ulysses_exchange(attn):
            hidden_states = self._attend_token_major(attn, query, key, value, freqs_cis, world, attention_mask)
        else:
            hidden_states = self._attend_head_major(attn, query, key, value, freqs_cis, world, attention_mask)
        hidden_states = hidden_states.to(dtype)

        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:  # dropout
            output = attn.to_out[1](output)

        return output


def _fused_block_forward(
    self,
    x: torch.Tensor,
    attn_mask: torch.Tensor,
    freqs_cis: torch.Tensor,
    adaln_input: Optional[torch.Tensor] = None,
    noise_mask: Optional[torch.Tensor] = None,
    adaln_noisy: Optional[torch.Tensor] = None,
    adaln_clean: Optional[torch.Tensor] = None,
):
    """``ZImageTransformerBlock.forward`` with the gated residual pair fused.

    Identical dataflow to upstream; the only change is that

        x = x + gate_msa * attention_norm2(attn_out)
        <ffn_norm1(x) * scale_mlp>

    is handed to one kernel instead of the three row-passes Inductor's
    non-persistent reduction emits for it (see
    ``fused_gated_residual_norm_zimage``).  The closing residual is left alone
    on purpose: Inductor fuses it with the *next* block's opening norm into a
    single kernel, and splitting that pair would cost more than it saves.

    Anything outside the fused path's envelope -- per-token modulation, the
    unmodulated context-refiner blocks, a grad-enabled call -- runs the upstream
    expression unchanged via the wrapper's own fallback.
    """
    if noise_mask is not None:
        return _UPSTREAM_BLOCK_FORWARD(
            self,
            x,
            attn_mask,
            freqs_cis,
            adaln_input,
            noise_mask,
            adaln_noisy,
            adaln_clean,
        )
    if not self.modulation:
        return _UPSTREAM_BLOCK_FORWARD(self, x, attn_mask, freqs_cis, adaln_input)

    mod = self.adaLN_modulation(adaln_input)
    scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
    gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
    scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

    attn_out = self.attention(self.attention_norm1(x) * scale_msa, attention_mask=attn_mask, freqs_cis=freqs_cis)
    x, h = fused_gated_residual_norm(x, attn_out, gate_msa, self.attention_norm2, self.ffn_norm1, scale_mlp)
    return x + gate_mlp * self.ffn_norm2(self.feed_forward(h))


def _stack_modulation(layers, adaln_input):
    """``(scale_msa, gate_msa, scale_mlp, gate_mlp)`` for a whole stack at once.

    Each is ``(L, B, 1, D)``, indexed by layer.  Two things are going on:

    *Hoisting* -- the runner needs block ``i + 1``'s opening scale while it is
    still closing block ``i``, so the modulation cannot stay inside the block.
    It also has to be a real tensor: left as an expression, the ``tanh`` fuses
    into whichever row kernel consumes it and is then re-evaluated once per
    activation element (tens of millions) instead of once per channel (a few
    thousand).

    *Batching* -- done per layer this is ~4 launches x L per denoise step, each
    moving a few KB, which is pure launch overhead.  Stacking first lets the
    whole stack's ``chunk``/``tanh``/``1 +`` collapse into one kernel.  The
    ``adaLN_modulation`` GEMMs stay per layer: folding those would mean carrying
    a second, concatenated copy of every block's projection weight, and they are
    only a fraction of what the pointwise tail costs.
    """
    mod = torch.stack([layer.adaLN_modulation(adaln_input) for layer in layers], dim=0)
    num_layers, bsz, _ = mod.shape
    # (L, B, 4, D) -> four (L, B, 1, D) views, contiguous in D so each layer's
    # slice reshapes to the (B, D) the fused kernel wants without a copy.
    mod = mod.view(num_layers, bsz, 4, -1)
    scale_msa, gate_msa, scale_mlp, gate_mlp = (mod[:, :, i] for i in range(4))
    return (
        (1.0 + scale_msa).unsqueeze(2),
        gate_msa.tanh().unsqueeze(2),
        (1.0 + scale_mlp).unsqueeze(2),
        gate_mlp.tanh().unsqueeze(2),
    )


def _stack_is_pipelinable(layers) -> bool:
    """True when the runner may drive the blocks' internals directly.

    Compiled blocks and blocks with Diffusers or Accelerate hook registries
    use the per-layer loop. This preserves their compiled forward calls and
    device-placement hooks.
    """
    return bool(layers) and all(
        type(layer) is ZImageTransformerBlock
        and getattr(layer, "modulation", False)
        and not hasattr(layer, "_diffusers_hook")
        and not hasattr(layer, "_hf_hook")
        for layer in layers
    )


def _run_modulated_stack(layers, x, attn_mask, freqs_cis, adaln_input, pad_rows: int = 0):
    """Run a stack of modulated blocks, software-pipelined by one norm.

    A Z-Image block opens with ``attention_norm1(x) * scale_msa`` and closes
    with ``x + gate_mlp * ffn_norm2(ffn_out)``.  Run block by block, those are
    two separate trips over the residual stream per boundary.  They are really
    one producer-consumer pair, so this runner rotates the opening norm of block
    ``i + 1`` into the closing kernel of block ``i``: one fused
    ``gated residual -> renorm`` launch per boundary instead of two row passes,
    with the peeled first opening and last closing left to the ordinary path.

    Falls back to the plain per-layer loop whenever the stack is not
    pipelinable, so this changes the schedule, never the result.

    ``pad_rows`` is this rank's trailing SP pad row count, and clearing those
    rows is this runner's job rather than the hook's.  The wrapper hangs
    ``zero_sp_pad_rows_hook`` on every block, but a hook only fires through
    ``Module.__call__`` and the pipelined path never gets there -- it drives
    ``layer.attention`` and ``layer.feed_forward`` directly.  So each block
    output this loop produces is cleared here instead.

    It matters because what a block leaves in its pad rows feeds per-tensor
    statistics that real tokens share: FP8-comms calibration, the step cache's
    residual, Sage / AITER FP8 query scales.

    Clearing *after* the rotated call reaches the same values the hook would
    have produced.  The unfused pair zeroes block ``i``'s output and then norms
    it for block ``i + 1``, and ``RMSNorm(0) * scale`` is zero, so both outputs
    of the rotated call are zero on a pad row -- computing them from stale data
    and overwriting lands exactly on the reference.  The pair *inside* a block
    is left alone: it crosses no block boundary, and upstream does not zero
    between those two either.

    Nothing here branches on the pad count, so every rank issues the same
    sequence of launches and the collectives inside attention stay in lockstep.
    """
    if torch.is_grad_enabled() or not _stack_is_pipelinable(layers):
        # This loop goes through layer.forward, so zero_sp_pad_rows_hook fires
        # and owns the pad rows; clearing them again here would be redundant.
        for layer in layers:
            x = layer(x, attn_mask, freqs_cis, adaln_input)
        return x

    all_scale_msa, all_gate_msa, all_scale_mlp, all_gate_mlp = _stack_modulation(layers, adaln_input)
    # Peeled prologue: the first block's opening norm has no predecessor.
    h = layers[0].attention_norm1(x) * all_scale_msa[0]
    last = len(layers) - 1

    for i, layer in enumerate(layers):
        attn_out = layer.attention(h, attention_mask=attn_mask, freqs_cis=freqs_cis)
        x, h_ffn = fused_gated_residual_norm(
            x,
            attn_out,
            all_gate_msa[i],
            layer.attention_norm2,
            layer.ffn_norm1,
            all_scale_mlp[i],
        )
        ffn_out = layer.feed_forward(h_ffn)
        if i < last:
            x, h = fused_gated_residual_norm(
                x,
                ffn_out,
                all_gate_mlp[i],
                layer.ffn_norm2,
                layers[i + 1].attention_norm1,
                all_scale_msa[i + 1],
            )
            # ``x`` is block i's output -- the tensor the hook would have
            # cleared -- and ``h`` is block i + 1's opening norm of it, zero on
            # a pad row for the reason in the docstring.
            zero_sp_pad_rows(x, pad_rows)
            zero_sp_pad_rows(h, pad_rows)
        else:
            # Peeled epilogue: nothing left to pre-normalise for.
            x = x + all_gate_mlp[i] * layer.ffn_norm2(ffn_out)
            zero_sp_pad_rows(x, pad_rows)
    return x


def z_image_attn_modules(transformer) -> list[torch.nn.Module]:
    """Return every Z-Image attention module that executes USP."""
    return [
        layer.attention
        for layer in (
            *transformer.noise_refiner,
            *transformer.context_refiner,
            *transformer.layers,
        )
    ]


class xFuserZImageTransformer2DWrapper(ZImageTransformer2DModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._self_attn_kwargs = {"valid_kv_len": None}
        self._sp_pad = {"local_rows": 0}
        # The ``*_freqs_cis`` tables of ``forward`` are thus real [B, S, D] (cos, sin) tables, which the
        # attention processor gives to the fused Q/K norm and RoPE.
        self.rope_embedder = _RealRopeEmbedder(self.rope_embedder)
        for layer in self.layers + self.context_refiner + self.noise_refiner:
            layer.attention.processor = xFuserZSingleStreamAttnProcessor(attention_kwargs=self._self_attn_kwargs)
            layer.register_forward_hook(zero_sp_pad_rows_hook(self._sp_pad))
            # Bound per instance, so an unpatched ZImageTransformerBlock
            # elsewhere in the process keeps upstream's forward.  Module.__call__
            # resolves ``self.forward`` per call, so the hook above still runs.
            layer.forward = _fused_block_forward.__get__(layer, type(layer))
        register_fp8_comms_eligible_modules(self, z_image_attn_modules(self))
        self._key_padding_cache = MaskMetaCache()
        self._step_constants = PerCallCache()

    def release_step_constants(self) -> None:
        """Drop what the steps of a call share. A runner calls it after each pipeline call, so
        that no prompt's tensors outlive the call."""
        self._step_constants.clear()

    def compile_streams(self, caption_kwargs: dict, denoise_kwargs: dict) -> None:
        """Compile the caption stream and the rest of the forward apart, so that ``forward`` can
        reuse the first between steps."""
        self._caption_stream = torch.compile(self._caption_stream, **caption_kwargs)
        self._denoise = torch.compile(self._denoise, **denoise_kwargs)

    def _caption_stream_varies(self) -> bool:
        """Whether the caption's blocks must run on every step."""
        # A per-step schedule or attention backend reads the step.
        if runtime_state_is_initialized() and getattr(get_runtime_state(), "step_counter", None) is not None:
            return True
        # FSDP and Diffusers' hooks (group offloading) prefetch weights in the order the blocks run.
        blocks = [getattr(block, "_orig_mod", block) for block in self.context_refiner]
        return any(isinstance(block, _FSDP_MODULES) or hasattr(block, "_diffusers_hook") for block in blocks)

    def _key_padding(self, item_seqlens: List[int], keys: int, device: torch.device):
        """The stock model's key-padding mask for one stage, over its ``keys`` padded keys, or None.

        A mask is needed only when the batch items differ in length. Ulysses
        gathers every rank's chunk of the sequence in order, so the keys are the
        single-device keys followed by the sequence-parallel padding. The lengths
        are host integers, so they key the cache rather than a mask tensor, which
        is rebuilt every step.
        """
        if all(seq_len == item_seqlens[0] for seq_len in item_seqlens):
            return None
        return key_padding_mask(self._key_padding_cache, None, prefix_key_mask, tuple(item_seqlens), keys, device)

    def _apply(self, fn, recurse=True):
        """Also move the RoPE tables when ``to``, ``cuda`` or ``to_empty`` moves the parameters.

        The tables are not buffers, so a cast of the model does not cast them: they stay fp32.
        When the tables are already on the parameters' device, the first compiled call reads
        them in place. If the call had to move them, the guard on their device would fail on
        the next call, and the whole transformer would compile again.
        """
        super()._apply(fn, recurse)
        rope_embedder = getattr(self, "rope_embedder", None)
        parameter = next(self.parameters(), None)
        if isinstance(rope_embedder, _RealRopeEmbedder) and parameter is not None:
            rope_embedder.move_to(parameter.device)
        return self

    @torch.no_grad()
    def fuse_projections_for_inference(self) -> dict[str, int]:
        """Give every attention layer one projection for Q and K, where both are plain linears.

        Only Q and K: with V in it as well the wider GEMM measured no faster. The separate projections
        become views of the fused weight, so fusing costs no memory.
        """
        fused = 0
        for attn in z_image_attn_modules(self):
            q, k = attn.to_q, attn.to_k
            if hasattr(attn, "to_qk") or not (plain_linear(q) and plain_linear(k)):
                continue
            if q.bias is not None or k.bias is not None:
                continue
            to_qk = torch.nn.Linear(
                q.in_features,
                q.out_features + k.out_features,
                bias=False,
                device=q.weight.device,
                dtype=q.weight.dtype,
            )
            to_qk.weight.copy_(torch.cat([q.weight, k.weight]))
            share_fused_weights(to_qk, (q, k))
            attn.to_qk = to_qk
            fused += 1
        return {"qk": fused}

    @apply_lora_scale("joint_attention_kwargs")
    def forward(
        self,
        x: List[torch.Tensor],
        t,
        cap_feats: List[torch.Tensor],
        patch_size=2,
        f_patch_size=1,
        return_dict: bool = True,
        joint_attention_kwargs: Optional[dict] = None,
    ):
        assert patch_size in self.all_patch_size
        assert f_patch_size in self.all_f_patch_size
        cfg_world_size = get_classifier_free_guidance_world_size()
        cfg_rank = get_classifier_free_guidance_rank()
        do_cfg_parallel = cfg_world_size > 1

        if do_cfg_parallel:
            B = len(x) // cfg_world_size
            x = x[cfg_rank * B : (cfg_rank + 1) * B]
            cap_feats = cap_feats[cfg_rank * B : (cfg_rank + 1) * B]
            t = t.chunk(cfg_world_size, dim=0)[cfg_rank]

        def caption_stream(captions):
            return self._caption_stream(x, list(captions), patch_size, f_patch_size)

        # The caption's embedder and blocks take no timestep: their output is the same on every
        # step of a call.
        if self._caption_stream_varies():
            captions, cap_freqs_cis = caption_stream(cap_feats)
        else:
            captions, cap_freqs_cis = self._step_constants("captions", tuple(cap_feats), caption_stream)

        x = self._denoise(x, t, cap_feats, captions, cap_freqs_cis, patch_size, f_patch_size)

        if not return_dict:
            return (x,)

        return Transformer2DModelOutput(sample=x)

    def _caption_stream(self, x: List[torch.Tensor], cap_feats: List[torch.Tensor], patch_size: int, f_patch_size: int):
        """The refined captions, zero past each one's length, and their RoPE tables, both whole on
        every rank. ``x`` only completes the arguments of upstream's patchify."""
        sp_world_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()
        device = cap_feats[0].device
        _, cap_feats, _, _, cap_pos_ids, _, cap_inner_pad_mask = self.patchify_and_embed(
            x, cap_feats, patch_size, f_patch_size
        )

        cap_item_seqlens = [len(_) for _ in cap_feats]
        # assert all(_ % SEQ_MULTI_OF == 0 for _ in cap_item_seqlens)

        cap_feats = torch.cat(cap_feats, dim=0)
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats = _scatter_pad_token(cap_feats, torch.cat(cap_inner_pad_mask), self.cap_pad_token)
        cap_feats = list(cap_feats.split(cap_item_seqlens, dim=0))
        cap_freqs_cis = list(
            self.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split([len(_) for _ in cap_pos_ids], dim=0)
        )

        cap_feats = pad_sequence(cap_feats, batch_first=True, padding_value=0.0)
        cap_freqs_cis = pad_sequence(cap_freqs_cis, batch_first=True, padding_value=0.0)
        # Clarify the length matches to satisfy Dynamo due to "Symbolic Shape Inference" to avoid compilation errors
        cap_freqs_cis = cap_freqs_cis[:, : cap_feats.shape[1]]

        # SP support
        seq_len = cap_feats.shape[1]
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        cap_attn_mask = self._key_padding(cap_item_seqlens, seq_len + pad_amount, device)
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        cap_feats = chunk_and_pad_sequence(cap_feats, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, cap_feats.shape[1], sp_world_rank)
        cap_freqs_cis_chunked = chunk_and_pad_sequence(cap_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=-2)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.context_refiner:
                cap_feats = self._gradient_checkpointing_func(layer, cap_feats, cap_attn_mask, cap_freqs_cis_chunked)
        else:
            for layer in self.context_refiner:
                cap_feats = layer(cap_feats, cap_attn_mask, cap_freqs_cis_chunked)

        # Gather SP outputs and remove padding
        cap_feats = gather_and_unpad(cap_feats, pad_amount, dim=-2)
        # A new tensor, not a compiled block's output, which the next replay of its CUDA graph overwrites.
        captions = pad_sequence([cap[:n] for cap, n in zip(cap_feats, cap_item_seqlens)], batch_first=True)
        return captions, cap_freqs_cis

    def _denoise(
        self,
        x: List[torch.Tensor],
        t,
        cap_feats: List[torch.Tensor],
        captions: torch.Tensor,
        cap_freqs_cis: torch.Tensor,
        patch_size: int,
        f_patch_size: int,
    ) -> List[torch.Tensor]:
        """What depends on the step: the image refiner, the joint blocks and the final layer."""
        sp_world_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()

        bsz = len(x)
        device = x[0].device
        # The pipeline keeps the timestep schedule host-resident so that its
        # per-step ``t_norm = timestep[0].item()`` is not a blocking D2H sync
        # (see xfuser/model_executor/models/runner_models/z_image.py::
        # _keep_timesteps_host_resident).  Pay for that with one cheap
        # non-blocking H2D copy of the (B,) timestep vector instead of a full
        # queue drain per denoise step.  Selected purely from tensor properties;
        # if ``t`` is already on-device this is a no-op and the original
        # behaviour is preserved byte for byte.
        if isinstance(t, torch.Tensor) and t.device != device:
            t = t.to(device, non_blocking=True)
        t = t * self.t_scale
        t = self.t_embedder(t)

        (
            x,
            cap_feats,
            x_size,
            x_pos_ids,
            cap_pos_ids,
            x_inner_pad_mask,
            cap_inner_pad_mask,
        ) = self.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

        # x embed & refine
        x_item_seqlens = [len(_) for _ in x]
        # assert all(_ % SEQ_MULTI_OF == 0 for _ in x_item_seqlens)

        x = torch.cat(x, dim=0)
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](x)

        # Match t_embedder output dtype to x for layerwise casting compatibility
        adaln_input = t.type_as(x)
        x = _scatter_pad_token(x, torch.cat(x_inner_pad_mask), self.x_pad_token)
        x = list(x.split(x_item_seqlens, dim=0))
        x_freqs_cis = list(self.rope_embedder(torch.cat(x_pos_ids, dim=0)).split([len(_) for _ in x_pos_ids], dim=0))

        x = pad_sequence(x, batch_first=True, padding_value=0.0)
        x_freqs_cis = pad_sequence(x_freqs_cis, batch_first=True, padding_value=0.0)
        # Clarify the length matches to satisfy Dynamo due to "Symbolic Shape Inference" to avoid compilation errors
        x_freqs_cis = x_freqs_cis[:, : x.shape[1]]

        # SP support
        seq_len = x.shape[1]
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        x_attn_mask = self._key_padding(x_item_seqlens, seq_len + pad_amount, device)
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        x = chunk_and_pad_sequence(x, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, x.shape[1], sp_world_rank)
        x_freqs_cis_chunked = chunk_and_pad_sequence(x_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=-2)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.noise_refiner:
                x = self._gradient_checkpointing_func(layer, x, x_attn_mask, x_freqs_cis_chunked, adaln_input)
        else:
            x = _run_modulated_stack(
                self.noise_refiner,
                x,
                x_attn_mask,
                x_freqs_cis_chunked,
                adaln_input,
                pad_rows=self._sp_pad["local_rows"],
            )

        # With the captions whole on every rank, a rank's chunk of [image, caption] is the tail of
        # its image shard, the first rows of the next rank's and caption rows: it needs those rows,
        # not the whole image (halo_chunks).
        cap_item_seqlens = [len(_) for _ in cap_feats]
        halo = None
        if len(set(x_item_seqlens)) == 1:
            halo = halo_chunks(max(cap_item_seqlens), max(x_item_seqlens), sp_world_size, sequence_first=True)
        if halo is None:
            # Gather SP outputs and remove padding
            x = gather_and_unpad(x, pad_amount, dim=-2)

        # unified
        unified = []
        unified_freqs_cis = []
        for i in range(bsz):
            x_len = x_item_seqlens[i]
            cap_len = cap_item_seqlens[i]
            if halo is None:
                unified.append(torch.cat([x[i][:x_len], captions[i][:cap_len]]))
            unified_freqs_cis.append(torch.cat([x_freqs_cis[i][:x_len], cap_freqs_cis[i][:cap_len]]))
        unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
        unified_max_item_seqlen = max(unified_item_seqlens)
        unified_freqs_cis = pad_sequence(unified_freqs_cis, batch_first=True, padding_value=0.0)

        # SP support
        seq_len = unified_max_item_seqlen
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        unified_attn_mask = self._key_padding(unified_item_seqlens, seq_len + pad_amount, device)
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        if halo is None:
            unified = pad_sequence(unified, batch_first=True, padding_value=0.0)
            unified = chunk_and_pad_sequence(unified, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        else:
            unified = halo_chunk(captions, x, halo, sp_world_rank, sequence_first=True)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, unified.shape[1], sp_world_rank)
        unified_freqs_cis = chunk_and_pad_sequence(unified_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=-2)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.layers:
                unified = self._gradient_checkpointing_func(
                    layer, unified, unified_attn_mask, unified_freqs_cis, adaln_input
                )
        else:
            unified = _run_modulated_stack(
                self.layers,
                unified,
                unified_attn_mask,
                unified_freqs_cis,
                adaln_input,
                pad_rows=self._sp_pad["local_rows"],
            )

        # Before the gather: each rank projects its own tokens, and far fewer channels are sent.
        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, adaln_input)
        # Gather SP outputs and remove padding
        unified = gather_and_unpad(unified, pad_amount, dim=-2)
        unified = list(unified.unbind(dim=0))
        x = self.unpatchify(unified, x_size, patch_size, f_patch_size)

        if get_classifier_free_guidance_world_size() > 1:
            x_stacked = torch.stack(x, dim=0)
            x_stacked = get_cfg_group().all_gather(x_stacked, dim=0)
            x = list(x_stacked.unbind(dim=0))
        return x
