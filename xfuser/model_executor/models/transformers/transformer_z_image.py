import torch
from torch.nn.utils.rnn import pad_sequence
from typing import List, Optional

from diffusers.models.transformers.transformer_z_image import (
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import apply_lora_scale


from xfuser.model_executor.layers.ulysses_layout import to_send_layout
from xfuser.model_executor.layers.usp import USP, USP_bshd, plain_ulysses_exchange
from xfuser.model_executor.models.transformers.transformers_utils import (
    chunk_and_pad_sequence,
    gather_and_unpad,
    local_sp_pad_rows,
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
)

import diffusers.models.transformers.transformer_z_image as _dz
import xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl as _fqk
from xfuser.envs import _is_npu

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32

# ===== NPU: real-valued (cos, sin) RoPE for the diffusers Z-Image internals =====
#
# On Ascend, diffusers' complex64 freqs_cis is fragile: ``RopeEmbedder.__call__`` does
# ``freqs_cis[i][index]`` (aclnnIndex rejects DT_COMPLEX64) and ``apply_rotary_emb`` does
# ``view_as_complex(x) * freqs_cis`` (a complex multiply).  Both are patched *at import
# time* to a real rotate-half implementation when running on NPU, so the model builds and
# runs on Ascend.  CUDA/ROCm keep the upstream complex implementation untouched -- the
# patch is installed only when ``_is_npu()`` is true, so the GPU branch is byte-for-byte
# unchanged.
#
# ``RopeEmbedder`` now returns real ``[B, D/2, 2]`` (last dim = ``(cos, sin)``) instead of
# complex64 ``[B, D/2]``; ``apply_rotary_emb`` consumes that with the equivalent real
# rotate-half ``out = [xr*cos - xi*sin, xr*sin + xi*cos]``, reproducing the complex product
# ``(xr + i*xi)(cos + i*sin)`` (view_as_real lays [real, imag] adjacently) exactly.


def _npu_apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Real rotate-half equivalent of diffusers' complex ``x * freqs_cis``.

    ``freqs_cis`` is real ``[..., D/2, 2]`` whose last dim is ``(cos, sin)``.  The
    complex product ``(xr + i*xi)(cos + i*sin)`` has real part ``xr*cos - xi*sin`` and
    imaginary part ``xr*sin + xi*cos``; the stack keeps that adjacent layout so the
    flattened result matches the upstream ``view_as_real(...).flatten(3)`` exactly
    (shape, dtype and element ordering).
    """
    with torch.autocast("npu", enabled=False):
        x = x_in.float().reshape(*x_in.shape[:-1], -1, 2)
        xr, xi = x[..., 0], x[..., 1]
        freqs_cos = freqs_cis[..., 0].unsqueeze(2)
        freqs_sin = freqs_cis[..., 1].unsqueeze(2)
        x_out = torch.stack([xr * freqs_cos - xi * freqs_sin, xr * freqs_sin + xi * freqs_cos], dim=-1).flatten(-2)
        return x_out.type_as(x_in)


def _npu_rope_embedder_call(self, ids: torch.Tensor) -> torch.Tensor:
    """``RopeEmbedder.__call__`` that returns a real ``(cos, sin)`` table on NPU.

    ``torch.view_as_real`` reinterprets the cached complex64 row as a real
    ``[len, d/2, 2]`` tensor (last dim = ``(cos, sin)``); indexing with the integer
    position ids uses ordinary real indexing, avoiding the unsupported complex
    ``aclnnIndex``.  The per-axis tables are concatenated along the ``d/2`` axis.
    """
    assert ids.ndim == 2
    assert ids.shape[-1] == len(self.axes_dims)
    device = ids.device
    if self.freqs_cis is None:
        self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, theta=self.theta)
        self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
    else:
        if self.freqs_cis[0].device != device:
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
    result = []
    for i in range(len(self.axes_dims)):
        index = ids[:, i]
        result.append(torch.view_as_real(self.freqs_cis[i])[index])
    return torch.cat(result, dim=-2)


def _npu_z_single_stream_call(
    self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None
):
    """NPU ``ZSingleStreamAttnProcessor.__call__`` using real rotate-half RoPE.

    Faithful copy of the upstream method except ``apply_rotary_emb`` runs the real
    rotate-half path above (upstream uses complex ``view_as_complex``/``view_as_real``).
    """
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    if freqs_cis is not None:
        query = _npu_apply_rotary_emb(query, freqs_cis)
        key = _npu_apply_rotary_emb(key, freqs_cis)

    dtype = query.dtype
    query, key = query.to(dtype), key.to(dtype)

    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask[:, None, None, :]

    hidden_states = _dz.dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=self._attention_backend,
        parallel_config=self._parallel_config,
    )

    hidden_states = hidden_states.flatten(2, 3)
    hidden_states = hidden_states.to(dtype)

    output = attn.to_out[0](hidden_states)
    if len(attn.to_out) > 1:
        output = attn.to_out[1](output)

    return output


def _npu_reference(query, key, norm_q, norm_k, freqs_cis):
    """NPU fallback for ``fused_qk_rope_zimage_flydsl._reference`` (real rotate-half).

    The xDiT wrapper routes attention through ``flydsl_fused_qk_norm_rope``, which on
    NPU always defers to ``_reference`` (the FlyDSL kernel is CUDA/ROCm-only and the
    device-type guard rejects npu).  ``_reference``'s upstream complex ``apply_rotary_emb``
    would break on the real ``(cos, sin)`` table, so the module's ``_reference`` is
    replaced with this equivalent that uses ``_npu_apply_rotary_emb``.
    """
    if norm_q is not None:
        query = norm_q(query)
    if norm_k is not None:
        key = norm_k(key)
    if freqs_cis is not None:
        query = _npu_apply_rotary_emb(query, freqs_cis)
        key = _npu_apply_rotary_emb(key, freqs_cis)
    return query, key


if _is_npu():
    _dz.RopeEmbedder.__call__ = _npu_rope_embedder_call
    _dz.ZSingleStreamAttnProcessor.__call__ = _npu_z_single_stream_call
    _fqk._reference = _npu_reference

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

    def _attend_token_major(self, attn: Attention, query, key, value, freqs_cis, world: int) -> torch.Tensor:
        """A bare all-to-all around the backend: Q/K/V travel in the layout the backend reads in place.

        Head-major tensors cost a copy of each of Q, K and V after the input exchange and one of the
        output before the output exchange. The norm/RoPE kernel writes Q and K into their send buffers.
        """
        batch, _, heads, _ = value.shape
        dtype = query.dtype
        query, key = flydsl_fused_qk_norm_rope(query, key, attn.norm_q, attn.norm_k, freqs_cis, send_world=world)
        query, key = query.to(dtype), key.to(dtype)
        return USP_bshd(query, key, to_send_layout(value, world), self.attention_kwargs, batch=batch, heads=heads)

    def _attend_head_major(self, attn: Attention, query, key, value, freqs_cis, world: int) -> torch.Tensor:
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

        hidden_states = USP(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
            attn_layer=attn,
            attention_kwargs=self.attention_kwargs,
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
            hidden_states = self._attend_token_major(attn, query, key, value, freqs_cis, world)
        else:
            hidden_states = self._attend_head_major(attn, query, key, value, freqs_cis, world)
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
        for layer in self.layers + self.context_refiner + self.noise_refiner:
            layer.attention.processor = xFuserZSingleStreamAttnProcessor(attention_kwargs=self._self_attn_kwargs)
            layer.register_forward_hook(zero_sp_pad_rows_hook(self._sp_pad))
            # Bound per instance, so an unpatched ZImageTransformerBlock
            # elsewhere in the process keeps upstream's forward.  Module.__call__
            # resolves ``self.forward`` per call, so the hook above still runs.
            layer.forward = _fused_block_forward.__get__(layer, type(layer))
        register_fp8_comms_eligible_modules(self, z_image_attn_modules(self))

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
        sp_world_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()

        cfg_world_size = get_classifier_free_guidance_world_size()
        cfg_rank = get_classifier_free_guidance_rank()
        do_cfg_parallel = cfg_world_size > 1

        if do_cfg_parallel:
            B = len(x) // cfg_world_size
            x = x[cfg_rank * B : (cfg_rank + 1) * B]
            cap_feats = cap_feats[cfg_rank * B : (cfg_rank + 1) * B]
            t = t.chunk(cfg_world_size, dim=0)[cfg_rank]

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
        x_max_item_seqlen = max(x_item_seqlens)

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

        x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(x_item_seqlens):
            x_attn_mask[i, :seq_len] = 1

        # SP support
        seq_len = x.shape[1]
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        x = chunk_and_pad_sequence(x, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, x.shape[1], sp_world_rank)
        x_attn_mask = chunk_and_pad_sequence(x_attn_mask, sp_world_rank, sp_world_size, pad_amount, dim=-1)
        # Chunk the sequence axis by index (always 1) rather than dim=-2: on NPU the
        # real (cos, sin) table is [B, S, D/2, 2] (4-D) where dim=-2 is D/2, while on
        # CUDA/CPU the complex table is [B, S, D/2] (3-D) where -2 == 1 == S.  Indexing
        # dim 1 is the sequence axis in both layouts, so GPU behaviour is unchanged.
        x_freqs_cis_chunked = chunk_and_pad_sequence(x_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=1)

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

        # Gather SP outputs and remove padding
        x = gather_and_unpad(x, pad_amount, dim=-2)

        # cap embed & refine
        cap_item_seqlens = [len(_) for _ in cap_feats]
        # assert all(_ % SEQ_MULTI_OF == 0 for _ in cap_item_seqlens)
        cap_max_item_seqlen = max(cap_item_seqlens)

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

        cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(cap_item_seqlens):
            cap_attn_mask[i, :seq_len] = 1

        # SP support
        seq_len = cap_feats.shape[1]
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        cap_feats = chunk_and_pad_sequence(cap_feats, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, cap_feats.shape[1], sp_world_rank)
        cap_attn_mask = chunk_and_pad_sequence(cap_attn_mask, sp_world_rank, sp_world_size, pad_amount, dim=-1)
        # See the x_freqs_cis_chunked comment: sequence axis is dim 1 for both layouts.
        cap_freqs_cis_chunked = chunk_and_pad_sequence(cap_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=1)

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for layer in self.context_refiner:
                cap_feats = self._gradient_checkpointing_func(layer, cap_feats, cap_attn_mask, cap_freqs_cis_chunked)
        else:
            for layer in self.context_refiner:
                cap_feats = layer(cap_feats, cap_attn_mask, cap_freqs_cis_chunked)

        # Gather SP outputs and remove padding
        cap_feats = gather_and_unpad(cap_feats, pad_amount, dim=-2)

        # unified
        unified = []
        unified_freqs_cis = []
        for i in range(bsz):
            x_len = x_item_seqlens[i]
            cap_len = cap_item_seqlens[i]
            unified.append(torch.cat([x[i][:x_len], cap_feats[i][:cap_len]]))
            unified_freqs_cis.append(torch.cat([x_freqs_cis[i][:x_len], cap_freqs_cis[i][:cap_len]]))
        unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
        assert unified_item_seqlens == [len(_) for _ in unified]
        unified_max_item_seqlen = max(unified_item_seqlens)

        unified = pad_sequence(unified, batch_first=True, padding_value=0.0)
        unified_freqs_cis = pad_sequence(unified_freqs_cis, batch_first=True, padding_value=0.0)
        unified_attn_mask = torch.zeros((bsz, unified_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(unified_item_seqlens):
            unified_attn_mask[i, :seq_len] = 1

        # SP support
        seq_len = unified.shape[1]
        pad_amount = (sp_world_size - (seq_len % sp_world_size)) % sp_world_size
        self._self_attn_kwargs["valid_kv_len"] = seq_len if pad_amount else None
        unified = chunk_and_pad_sequence(unified, sp_world_rank, sp_world_size, pad_amount, dim=-2)
        self._sp_pad["local_rows"] = local_sp_pad_rows(seq_len, unified.shape[1], sp_world_rank)
        unified_attn_mask = chunk_and_pad_sequence(unified_attn_mask, sp_world_rank, sp_world_size, pad_amount, dim=-1)
        # See the x_freqs_cis_chunked comment: sequence axis is dim 1 for both layouts.
        unified_freqs_cis = chunk_and_pad_sequence(unified_freqs_cis, sp_world_rank, sp_world_size, pad_amount, dim=1)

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

        # Gather SP outputs and remove padding
        unified = gather_and_unpad(unified, pad_amount, dim=-2)

        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, adaln_input)
        unified = list(unified.unbind(dim=0))
        x = self.unpatchify(unified, x_size, patch_size, f_patch_size)

        if do_cfg_parallel:
            x_stacked = torch.stack(x, dim=0)
            x_stacked = get_cfg_group().all_gather(x_stacked, dim=0)
            x = list(x_stacked.unbind(dim=0))

        if not return_dict:
            return (x,)

        return Transformer2DModelOutput(sample=x)
