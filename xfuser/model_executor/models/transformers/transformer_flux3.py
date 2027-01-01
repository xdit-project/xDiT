import functools
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch._dynamo import mark_static_address
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_flux3 import (
    Flux3Attention,
    Flux3FeedForward,
    Flux3ModeTransformerBlock,
    Flux3SingleTransformerBlock,
    Flux3Transformer2DModel,
    _get_qkv_projections,
)

from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import (
    ATTENTION_WINDOW_KEY,
    EXACT_KV_TOKENS_KEY,
    EXACT_Q_TOKENS_KEY,
    AttentionWindow,
)
from xfuser.core.distributed import (
    flydsl_ulysses,
    get_cfg_group,
    get_classifier_free_guidance_world_size,
    get_runtime_state,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_ulysses_parallel_group,
)
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.core.distributed.parallel_state import init_shared_sp_group, shared_sequence_parallel
from xfuser.logger import init_logger, log_once
from xfuser.model_executor.layers import fp8_per_token_ln_modulate, usp_sdma
from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear
from xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl import qkv_norm_rope_pack, serves_fp8
from xfuser.model_executor.layers.usp import USP, attention
from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    StaticBlockInputs,
    chunk_and_pad_sequence,
    dealt_chunk,
    gather_and_unpad,
    halo_chunk,
    halo_chunks,
)

logger = init_logger(__name__)

_FSDP_MODULES = (FSDPModule, FullyShardedDataParallel)


class xFuserFlux3AttnProcessor:
    """Flux3AttnProcessor with the attention call routed through USP.

    Each sequence stage (text, image and reference-image modes, then the joint
    blocks) shares one instance. Before a stage runs, the transformer sets
    ``valid_kv_len`` to the stage's real length when the SP pad made the sequence
    longer, so the pad keys are dropped after the all-to-all, and ``local`` when
    every rank holds the whole stream, so attention runs without collectives.

    ``text_only`` marks the text stage's instance, which attends the prompt alone
    and runs on the cross-attention backend: the main backend unless
    ``--cross_attention_backend`` names another. ``exact_tokens`` marks the joint
    stage's prompt tokens, over the padded sequence, for backends that select KV
    blocks: their keys and their own query rows are computed exactly. Every other
    backend ignores it. ``window`` limits the image and joint stages' attention when
    the caller passes one in ``attention_kwargs``.
    """

    def __init__(self, text_only: bool = False):
        self.valid_kv_len: Optional[int] = None
        self.local = False
        self.text_only = text_only
        self.exact_tokens: Optional[torch.Tensor] = None
        self.window: Optional[AttentionWindow] = None

    def _backend(self):
        # The prompt is 80-512 tokens: too few KV blocks for a backend that selects blocks, so a
        # Sol or Sparge run names a dense one for it with --cross_attention_backend.
        return get_runtime_state().get_cross_attention_backend() if self.text_only else None

    def _attention_kwargs(self) -> Optional[Dict[str, Any]]:
        if self.valid_kv_len is None and self.exact_tokens is None and self.window is None:
            return None
        return {
            "valid_kv_len": self.valid_kv_len,
            EXACT_KV_TOKENS_KEY: self.exact_tokens,
            EXACT_Q_TOKENS_KEY: self.exact_tokens,
            ATTENTION_WINDOW_KEY: self.window,
        }

    def __call__(
        self,
        attn: Flux3Attention,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """With ``x_scale``, ``hidden_states`` is the FP8 codes of the bf16 input and ``x_scale`` their row scales
        (`fp8_per_token_ln_modulate`), which per-token FP8 Q, K and V take as they are."""
        if attention_mask is not None:
            raise NotImplementedError("FLUX.3 attention takes no mask.")

        if x_scale is None:
            query, key, value = _get_qkv_projections(attn, hidden_states)
        else:
            query, key, value = (linear(hidden_states, x_scale) for linear in (attn.to_q, attn.to_k, attn.to_v))
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query, key, value = self._norm_rope(attn, query, key, value, image_rotary_emb)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if self.local:
            hidden_states = attention(query, key, value, backend=self._backend())
        else:
            hidden_states = USP(
                query,
                key,
                value,
                attn_layer=attn,
                backend=self._backend(),
                attention_kwargs=self._attention_kwargs(),
                combine_qkv_a2a=True,
            )

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    def attention_and_feed_forward(
        self,
        attn: Flux3Attention,
        ff: Flux3FeedForward,
        hidden_states: torch.Tensor,
        image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
        x_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The attention's output and `ff(hidden_states)`, one after the other. ``x_scale``: as `__call__`'s."""
        attn_output = xFuserFlux3AttnProcessor.__call__(self, attn, hidden_states, None, image_rotary_emb, x_scale)
        if x_scale is None:
            return attn_output, ff(hidden_states)
        return attn_output, ff.linear_out(ff.act_fn(ff.linear_in(hidden_states, x_scale)))

    @staticmethod
    def _norm_rope(attn, query, key, value, image_rotary_emb):
        """QK norm and RoPE of [b, s, heads, d] projections, for any subset of heads."""
        # QK norm and RoPE in fp32 with one cast back, as upstream.
        query = attn.norm_q(query.float())
        key = attn.norm_k(key.float())

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        return query.to(value.dtype), key.to(value.dtype), value


@usp_sdma.sdma_processor(xFuserFlux3AttnProcessor)
class xFuserFlux3SdmaAttnProcessor(xFuserFlux3AttnProcessor):
    """xFuserFlux3AttnProcessor under --ulysses_a2a sdma --ulysses_sdma_overlap_qkv.

    The QK norm and RoPE act per head, so Q/K/V are projected one head group at a time and
    each group's exchange overlaps the next group's projection
    (usp_sdma.grouped_qkv_attention). With FlyDSL, one kernel per group norms and rotates Q/K
    and writes them, with V, straight into the group's send buffer. Calls that path does not
    cover take the base path.

    The block's feed-forward reads the attention's input, so a block that `prepare` set up
    (`_feed_forward_beside_attention`) issues it during the exchange
    (`attention_and_feed_forward`): the gate-up GEMM and the SwiGLU after the last send, before
    finish waits for the inputs; the down GEMM inside finish, after the last output is sent and
    before the waits for the peers' outputs.
    """

    sdma_grouped_qkv = True

    def __call__(
        self,
        attn: Flux3Attention,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self.local and attention_mask is None:
            grouped = self._grouped(attn, hidden_states, image_rotary_emb)
            if grouped is not None:
                return grouped
        return super().__call__(attn, hidden_states, attention_mask, image_rotary_emb)

    def attention_and_feed_forward(
        self,
        attn: Flux3Attention,
        ff: Flux3FeedForward,
        hidden_states: torch.Tensor,
        image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
        x_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The attention's output and `ff(hidden_states)`: with the feed-forward issued after the
        last send where the call takes the grouped path, else as the block runs them, the attention
        and then the feed-forward. ``x_scale``: as the base class's; every head group's GEMM and the
        gate-up GEMM then take the same codes."""
        if not self.local:

            def beside(token):
                # Flux3FeedForward.forward: the gate-up GEMM after the last send, the down GEMM in finish.
                return ff.linear_out, ff.act_fn(usp_sdma.after(token, ff.linear_in, hidden_states, x_scale))

            grouped = self._grouped(attn, hidden_states, image_rotary_emb, beside, x_scale)
            if grouped is not None:
                return grouped
        return super().attention_and_feed_forward(attn, ff, hidden_states, image_rotary_emb, x_scale)

    def _grouped(self, attn, hidden_states, image_rotary_emb, beside=None, x_scale=None):
        """The attention's output on the grouped path (with `beside`'s as well), or None. ``x_scale``: as
        `attention_and_feed_forward`'s."""
        grouped = usp_sdma.grouped_qkv_attention(
            attn,
            hidden_states,
            lambda q, k, v: self._norm_rope(attn, q, k, v, image_rotary_emb),
            backend=self._backend(),
            attention_kwargs=self._attention_kwargs(),
            group=get_ulysses_parallel_group(),
            pack=lambda qkv, world, head_dim: qkv_norm_rope_pack(
                qkv, attn.norm_q, attn.norm_k, image_rotary_emb, world=world, head_dim=head_dim
            ),
            quant_pack=(
                lambda qkv, world, head_dim, scales, dtype: qkv_norm_rope_pack(
                    qkv,
                    attn.norm_q,
                    attn.norm_k,
                    image_rotary_emb,
                    world=world,
                    head_dim=head_dim,
                    scales=scales,
                    fp8_dtype=dtype,
                )
            )
            if serves_fp8(hidden_states)
            else None,
            beside=beside,
            x_scale=x_scale,
        )
        if grouped is None:
            return None
        out, beside_output = grouped if beside is not None else (grouped, None)
        out = out.transpose(1, 2).flatten(2, 3).to(hidden_states.dtype if x_scale is None else torch.bfloat16)
        out = attn.to_out[1](attn.to_out[0](out))
        return out if beside is None else (out, beside_output)


def _mode_block_forward(
    self,
    hidden_states: torch.Tensor,
    temb_mod: torch.Tensor,
    image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """`Flux3ModeTransformerBlock.forward`, its attention and feed-forward from the processor, which takes the
    block's modulated input or its FP8 codes and row scales (`_fp8_input`)."""
    mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)

    norm_hidden_states, x_scale = _fp8_input(self, (hidden_states, temb_mod))
    if x_scale is None:
        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

    attn_output, ff_output = self.attn.processor.attention_and_feed_forward(
        self.attn, self.ff, norm_hidden_states, image_rotary_emb, x_scale
    )

    return hidden_states + mod_gate * (attn_output + ff_output)


def _single_block_forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb_mod: torch.Tensor,
    temb_mod_context: torch.Tensor,
    image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`Flux3SingleTransformerBlock.forward`, as `_mode_block_forward`."""
    mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)
    c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim=-1)

    combined, x_scale = _fp8_input(self, (encoder_hidden_states, temb_mod_context), (hidden_states, temb_mod))
    if x_scale is None:
        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

        norm_encoder_hidden_states = self.norm(encoder_hidden_states)
        norm_encoder_hidden_states = (1 + c_mod_scale) * norm_encoder_hidden_states + c_mod_shift

        combined = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)

    attn_output, ff_output = self.attn.processor.attention_and_feed_forward(
        self.attn, self.ff, combined, image_rotary_emb, x_scale
    )
    output = attn_output + ff_output

    context_output, content_output = torch.split(
        output, [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1
    )
    encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output
    hidden_states = hidden_states + mod_gate * content_output

    return encoder_hidden_states, hidden_states


_FORWARDS = {Flux3ModeTransformerBlock: _mode_block_forward, Flux3SingleTransformerBlock: _single_block_forward}


def _takes_forward(block) -> bool:
    """Whether a FLUX.3 block may run the forward above, which calls the processor and the
    feed-forward's parts itself. So neither the attention nor the feed-forward may have module hooks,
    and the feed-forward must be diffusers' own. Nor may a diffusers or accelerate hook wrap a
    forward of the three, which binding the block's would replace or bypass."""
    attn, ff = block.attn, block.ff
    if type(ff) is not Flux3FeedForward or any(m._forward_hooks or m._forward_pre_hooks for m in (attn, ff)):
        return False
    return not any(hasattr(m, "_diffusers_hook") or hasattr(m, "_hf_hook") for m in (block, attn, ff))


def _bind_forward(block) -> None:
    # Bound per instance, as FLUX.1's fused single blocks: Module.__call__ resolves `self.forward` per call.
    block.forward = _FORWARDS[type(block)].__get__(block, type(block))


@usp_sdma.sdma_block(Flux3ModeTransformerBlock)
@usp_sdma.sdma_block(Flux3SingleTransformerBlock)
def _feed_forward_beside_attention(block) -> bool:
    """Set a FLUX.3 block up to issue its feed-forward after its attention's last SDMA send, where
    `prepare` set the attention up to project Q/K/V per head group."""
    if not isinstance(block.attn.processor, xFuserFlux3SdmaAttnProcessor) or not _takes_forward(block):
        return False
    if getattr(block.attn, "_xfuser_sdma_qkv_layout", None) is None:
        return False
    usp_sdma.order(block.ff.linear_in)
    usp_sdma.order(block.ff.linear_out)
    _bind_forward(block)
    return True


def flux3_block_lists(transformer) -> tuple:
    """The FLUX.3 block lists in execution order: the text, image and reference-image modes', then the joint one."""
    return (
        transformer.txt_mode_blocks,
        transformer.mode_blocks["image"],
        transformer.mode_blocks["image_cond"],
        transformer.single_transformer_blocks,
    )


def flux3_attn_modules(transformer) -> list[torch.nn.Module]:
    """Return every FLUX.3 attention module that executes USP, in execution order."""
    return [block.attn for blocks in flux3_block_lists(transformer) for block in blocks]


# --- The block's FP8 input from one kernel ------------------------------------------------------
#
# On per-token FP8 linears, the Q/K/V and gate-up GEMMs of a block each quantize the block's
# LayerNorm-modulate output themselves. A block that `use_fp8_input_kernel` set up computes that output's
# FP8 codes and row scales once (fp8_per_token_ln_modulate) and hands them to those GEMMs.


def _fp8_input(block, *segments):
    """The block's LayerNorm-modulated input as FP8 codes [1, rows, K] and row scales [rows, 1] from one kernel.
    ``segments``: one or two (rows [1, n, K], modulation [1, n or 1, 3 K]), in row order. (None, None), and the block
    computes it in bf16, where the block is not set up for the kernel, its LayerNorm is not over K, or a segment has
    another shape or device, is not bf16 or has more than one modulation row (rows of the image and of a reference)."""
    # A rank's chunk of the joint sequence may hold no text rows, or only text rows.
    segments = [(x, mod) for x, mod in segments if x.shape[1] > 0]
    if not segments or not getattr(block, "_xfuser_fp8_input", False):
        return None, None
    width, device = tuple(block.norm.normalized_shape), segments[0][0].device
    for x, mod in segments:
        # The kernel reads K values of every row, shift and scale: a narrower tensor would be read past its end.
        if x.dim() != 3 or tuple(x.shape[2:]) != width or tuple(mod.shape[2:]) != (3 * width[0],):
            return None, None
        one_row = mod.shape[0] == 1 and (mod.shape[1] == 1 or mod.stride(1) == 0)
        if x.shape[0] != 1 or not one_row or x.dtype != torch.bfloat16 or not x.device == mod.device == device:
            return None, None
    *text, content = ((x[0], *torch.chunk(mod[0, 0], 3)[:2]) for x, mod in segments)
    codes, scales = fp8_per_token_ln_modulate.ln_modulate_fp8(*content, block.norm.eps, *text)
    return codes[None], scales


def _takes_fp8_input(block) -> bool:
    linears = (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.ff.linear_in)
    return (
        type(block) in _FORWARDS
        and all(type(m) is xFuserFP8PerTokenLinear for m in linears)
        and all(m.weight_fp8.dtype == fp8_per_token_ln_modulate.FP8_DTYPE for m in linears)
        and type(block.norm) is torch.nn.LayerNorm
        and not block.norm.elementwise_affine
        and not (block.norm._forward_hooks or block.norm._forward_pre_hooks)
        and _takes_forward(block)
    )


def use_fp8_input_kernel(transformer) -> int:
    """Have each block on per-token FP8 linears LayerNorm-modulate and quantize its input in one kernel. Returns
    how many blocks do."""
    if not fp8_per_token_ln_modulate.available():
        return 0
    blocks = [block for blocks in flux3_block_lists(transformer) for block in blocks if _takes_fp8_input(block)]
    for block in blocks:
        block._xfuser_fp8_input = True
        _bind_forward(block)
    return len(blocks)


class xFuserFlux3Transformer2DWrapper(Flux3Transformer2DModel):
    """Sequence-parallel FLUX.3 transformer.

    Every sequence is padded at its end to a multiple of the SP degree and split
    evenly across ranks, so after the Ulysses all-to-all the pad is a uniform
    suffix that ``valid_kv_len`` removes:

    - Per-mode blocks: the text, image and reference-image streams are attended
      separately. The image and reference streams are sharded, then gathered. A
      text stream of at most ``replicate_text_max_tokens`` runs whole on every
      rank instead, which skips its collectives for a little repeated compute.
    - Joint blocks: ``[text, image, reference]`` is sharded as one sequence. A
      rank's chunk can straddle the text/content boundary, so each block gets
      the chunk's text part (possibly empty) as ``encoder_hidden_states`` and the
      rest as ``hidden_states``. The blocks run unmodified; with one rank this is
      exactly the upstream call. While the text runs whole on every rank, a rank's
      chunk of ``[text, image]`` is text it holds, the previous rank's last image
      rows and its own first ones, so the image stays sharded and only those rows
      are exchanged (``halo_chunk``).

    Under CFG parallelism the image blocks compute the same in every guidance branch:
    they read the latents, the timestep and the image ids, not the prompt. The ranks of
    all branches then run them together, once, as one Ulysses group
    (``share_image_blocks``), and each rank gets its joint chunk's image rows from all of
    them (``dealt_chunk``).

    The text and the references run at timestep 0, so a call's steps share their
    conditioning, and the steps share the RoPE tables of the call's ids. Each is
    computed on the call's first step, once per CFG branch, and reused by its later
    steps. So is the output of a replicated text stream, unless something makes it
    differ between steps (``_text_stream_varies``).
    """

    # Measured on 8x MI350X at 1024² (u8): replicating 80 or 400 text tokens saves about
    # 1.5 ms per eager forward of 38 ms; under HIP graphs the difference vanishes.
    replicate_text_max_tokens = 512

    # ConfigMixin picks the config keys to pass from this signature. Wrapping upstream's
    # __init__ shows it upstream's parameters; behind a bare **kwargs every key, flow_map
    # included, would fall back to its default.
    @functools.wraps(Flux3Transformer2DModel.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._txt_processor = xFuserFlux3AttnProcessor(text_only=True)
        self._image_processor = xFuserFlux3AttnProcessor()
        self._image_cond_processor = xFuserFlux3AttnProcessor()
        self._joint_processor = xFuserFlux3AttnProcessor()
        self._exact_tokens: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
        stages = (
            (self.txt_mode_blocks, self._txt_processor),
            (self.mode_blocks["image"], self._image_processor),
            (self.mode_blocks["image_cond"], self._image_cond_processor),
            (self.single_transformer_blocks, self._joint_processor),
        )
        for blocks, processor in stages:
            for block in blocks:
                block.attn.processor = processor
        register_fp8_comms_eligible_modules(self, flux3_attn_modules(self))
        # The RoPE tables and modulations every compiled block of a step reads, and the
        # RoPE tables (float64, many small kernels) and text projection of a call's ids and
        # prompt embeddings, which its steps share.
        self._block_inputs = StaticBlockInputs()
        self._step_constants = PerCallCache()
        self._shares_image_blocks = False

    def share_image_blocks(self) -> bool:
        """Have the ranks of all CFG-parallel branches run the image blocks together where a call allows it
        (``_dealt_txt_lens``). Collective over the DiT ranks, before ``usp_sdma.prepare`` and compilation.
        Returns whether they will."""
        sp_world_size = get_sequence_parallel_world_size()
        world_size = get_classifier_free_guidance_world_size() * sp_world_size
        # Measured on 2x MI350X, one a branch: a branch on one GPU exchanges nothing, and with the exchanges that shared
        # blocks bring, an image takes 7 % longer at 1024² and as long as before at 2048².
        if sp_world_size == 1:
            return False
        if self.config.num_attention_heads % world_size or not init_shared_sp_group():
            return False
        for block in self.mode_blocks["image"]:
            block.attn.shared_ulysses_degree = world_size
        if flydsl_ulysses.selected() and world_size in flydsl_ulysses.WORLD_SIZES:
            # Start-up checked the ranks of each branch. Now those of all branches exchange, and must set the same limit.
            with shared_sequence_parallel():
                flydsl_ulysses.preflight(get_ulysses_parallel_group())
        self._shares_image_blocks = True
        return True

    def _dealt_txt_lens(
        self, prompt_embeds: torch.Tensor, image_seq_len: int, references: bool, windowed: bool
    ) -> Optional[Tuple[int, ...]]:
        """The text length of every guidance branch, where this call's image blocks run on the ranks of all of them and
        its image rows are dealt over those (``dealt_chunk``); else None. All their ranks must decide alike, so what
        may differ between the branches counts from all of them: the prompt, and whether there are references or a
        window."""
        if not self._shares_image_blocks:
            return None
        # Gathered on every step. A rank can compare only its own prompt with the last step's: one that kept the answer
        # while another branch's prompt changed would leave that branch waiting here. Over the CPU, so that the host does
        # not wait for the GPU.
        calls = get_cfg_group().all_gather_object((prompt_embeds.shape[1], references, windowed))
        txt_lens, with_references, with_window = zip(*calls)
        sp_world_size = get_sequence_parallel_world_size()
        world_size = get_classifier_free_guidance_world_size() * sp_world_size
        backend = attention_registry.get(get_runtime_state().attention_backend)
        reason = None
        if any(with_references):
            reason = "reference images follow the image in the joint sequence"
        elif max(txt_lens) > self.replicate_text_max_tokens:
            reason = f"a branch shards its text of more than {self.replicate_text_max_tokens} tokens over its SP ranks"
        elif image_seq_len % world_size:
            reason = f"{image_seq_len} image tokens do not divide over {world_size} ranks"
        elif backend is not None and backend.prefers_local_token_order:
            reason = f"{backend.type.value} attention takes its blocks from neighbouring tokens"
        elif any(with_window):
            reason = "each token attends to its neighbours in an attention window"
        log_once(
            logger,
            ("shared_image_blocks", reason),
            f"FLUX.3 runs its image blocks once for all guidance branches, on {world_size} ranks."
            if reason is None
            else f"FLUX.3 runs its image blocks in each guidance branch: {reason}.",
        )
        return txt_lens if reason is None else None

    def release_step_constants(self) -> None:
        """Drop the per-call cache, and with it the prompt embeddings and ids it holds, and the
        tensors the block inputs last copied."""
        self._step_constants.clear()
        self._block_inputs.forget_sources()

    def _modulation(self, name: str, mod_row: torch.Tensor, seq_len: int) -> torch.Tensor:
        """The (batch, seq_len, 3 * dim) modulation of a mode whose tokens share one row."""
        mod = self._block_inputs(name, mod_row).expand(-1, seq_len, -1)
        mark_static_address(mod)
        return mod

    def _content_modulation(self, mod_rows, stream_lens, start: int, length: int) -> torch.Tensor:
        """The joint-block modulation of this rank's content tokens: positions ``start`` to
        ``start + length`` of the concatenated content streams, each with its own row.
        SP pad positions past the end take the last stream's row; their outputs are dropped."""
        pieces = []
        offset = 0
        for index, (mod_row, stream_len) in enumerate(zip(mod_rows, stream_lens)):
            end = offset + stream_len if index < len(mod_rows) - 1 else start + length
            overlap = min(end, start + length) - max(offset, start)
            if overlap > 0:
                pieces.append((index, mod_row, overlap))
            offset += stream_len
        if len(pieces) <= 1:
            index, mod_row, _ = pieces[0] if pieces else (0, mod_rows[0], 0)
            return self._modulation(f"joint.content_mod{index}", mod_row, length)
        return torch.cat([mod_row.expand(-1, overlap, -1) for _, mod_row, overlap in pieces], dim=1)

    def _rotary(self, name: str, rotary_emb: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._block_inputs(f"{name}.cos", rotary_emb[0]), self._block_inputs(f"{name}.sin", rotary_emb[1])

    def _rotary_chunk(
        self, name: str, rotary_emb: Tuple[torch.Tensor, torch.Tensor], sp_rank: int, sp_world_size: int, pad: int
    ) -> Tuple[torch.Tensor, ...]:
        """This rank's chunk of a call's RoPE tables, taken once per call: the same tensors on
        every step, which the static block inputs then copy once."""
        return self._step_constants(
            f"{name}.rotary_chunk",
            tuple(rotary_emb),
            lambda tables: tuple(chunk_and_pad_sequence(r, sp_rank, sp_world_size, pad, dim=0) for r in tables),
        )

    def _zero_timestep_conditioning(
        self,
        prompt_embeds: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        target_temb: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """silu of the timestep-0 embedding, which conditions the text and the references, and
        the text's two modulations of it. Without a target timestep it is the same on every
        step, so it is computed once per call and prompt."""

        def compute(_):
            zero_temb = self.time_proj(torch.zeros(batch_size, device=device, dtype=dtype))
            zero_temb = self.timestep_embedder(zero_temb.to(dtype))[:, None, :]
            if target_temb is not None:
                zero_temb = zero_temb + target_temb
            zero_temb_act = F.silu(zero_temb)
            # Every token of a mode has the same timestep, so each modulation is computed on
            # one row and broadcast instead of on every token of every rank.
            txt_early_mod = self.early_stream_modulations["txt"](zero_temb_act)
            txt_single_mod = self.single_stream_modulations["txt"](zero_temb_act)
            return zero_temb_act, txt_early_mod, txt_single_mod

        if target_temb is not None:
            return compute(prompt_embeds)
        return self._step_constants("zero_temb", prompt_embeds, compute)

    def _text_stream_varies(self, target_timestep: Optional[torch.Tensor]) -> Optional[str]:
        """Why a replicated text stream's blocks must run on every step, or None when every
        step gives them the same inputs: the call's text projection, RoPE and conditioning."""
        if target_timestep is not None:
            return "the target timestep conditions the text"
        if getattr(get_runtime_state(), "step_counter", None) is not None:
            return "a per-step schedule or attention backend reads the step"
        blocks = [getattr(b, "_orig_mod", b) for b in self.txt_mode_blocks]
        if any(isinstance(b, _FSDP_MODULES) for b in blocks):
            # FSDP gathers each block's weights as it runs and prefetches the next ones.
            return "FSDP shards the text blocks"
        if any(hasattr(b, "_diffusers_hook") for b in blocks):
            # Group offloading, for one, prefetches each block's weights in the order its first
            # call ran the blocks.
            return "a Diffusers hook, such as group offloading's, wraps the text blocks"
        return None

    def _joint_exact_tokens(self, txt_seq_len: int, padded_len: int, device: torch.device) -> torch.Tensor:
        # The prompt is a few percent of the joint sequence. A backend that selects KV blocks keeps
        # its keys exact for every query, and computes its own rows exactly: they become the text
        # stream every later joint block conditions on.
        # One tensor per shape, kept: the CUDA-graph-compiled joint blocks read it as a static
        # input, and a new tensor would make every block re-record its graph. Sequential CFG
        # alternates two shapes when the prompts' text windows differ (a long prompt against the
        # empty negative one).
        key = (txt_seq_len, padded_len, device)
        exact_tokens = self._exact_tokens.get(key)
        if exact_tokens is None:
            exact_tokens = torch.zeros(padded_len, dtype=torch.bool, device=device)
            exact_tokens[:txt_seq_len] = True
            self._exact_tokens[key] = exact_tokens
        return exact_tokens

    def _run_mode_blocks(
        self,
        name: str,
        blocks: torch.nn.ModuleList,
        processor: xFuserFlux3AttnProcessor,
        hidden_states: torch.Tensor,
        mod_row: torch.Tensor,
        rotary_emb: Tuple[torch.Tensor, torch.Tensor],
        local: bool = False,
        gather: bool = True,
        dealt: bool = False,
    ) -> torch.Tensor:
        """The blocks' output: the whole stream, or with ``gather`` False this rank's shard. With ``dealt`` the stream's
        rows are dealt over the ranks one by one, not in chunks, and the output is the shard (``dealt_chunk``)."""
        processor.local = local
        sp_world_size = get_sequence_parallel_world_size()
        seq_len = hidden_states.shape[1]
        pad = 0 if local else (sp_world_size - seq_len % sp_world_size) % sp_world_size
        processor.valid_kv_len = seq_len if pad else None
        if dealt:
            sp_rank = get_sequence_parallel_rank()
            hidden_states = hidden_states[:, sp_rank::sp_world_size].contiguous()
            rotary_emb = self._step_constants(
                f"{name}.rotary_dealt",
                tuple(rotary_emb),
                lambda tables: tuple(table[sp_rank::sp_world_size].contiguous() for table in tables),
            )
        elif not local:
            sp_rank = get_sequence_parallel_rank()
            hidden_states = chunk_and_pad_sequence(hidden_states, sp_rank, sp_world_size, pad, dim=1)
            rotary_emb = self._rotary_chunk(name, rotary_emb, sp_rank, sp_world_size, pad)

        temb_mod = self._modulation(f"{name}.mod", mod_row, hidden_states.shape[1])
        rotary_emb = self._rotary(name, rotary_emb)
        for block in blocks:
            hidden_states = block(hidden_states, temb_mod, rotary_emb)
        return hidden_states if local or dealt or not gather else gather_and_unpad(hidden_states, pad, dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: Optional[torch.Tensor] = None,
        image_cond_ids: Optional[torch.Tensor] = None,
        target_timestep: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[Transformer2DModelOutput, Tuple[torch.Tensor]]:
        if image_cond_hidden_states is not None and image_cond_ids is None:
            raise ValueError("`image_cond_hidden_states` requires `image_cond_ids`.")
        if image_cond_hidden_states is None and image_cond_ids is not None:
            raise ValueError("`image_cond_ids` was passed without `image_cond_hidden_states`.")
        if (target_timestep is not None) != bool(self.config.flow_map):
            raise ValueError("`target_timestep` is required by, and only by, a flow-map transformer (`flow_map=True`).")

        window = (attention_kwargs or {}).get(ATTENTION_WINDOW_KEY)
        if window is not None and image_cond_hidden_states is not None:
            raise ValueError("FLUX.3 attends within a window over the target image only, without reference images.")

        batch_size, image_seq_len = hidden_states.shape[:2]
        dtype = hidden_states.dtype
        prompt_embeds = encoder_hidden_states
        # One forward is one entry of the per-step schedules (--solattn_beta_schedule).
        get_runtime_state().increment_step_counter()

        # 1-4. Timestep embeddings, modulations, input projections and RoPE, as upstream.
        image_temb = self.time_proj(timestep.to(dtype) * 1000)
        image_temb = self.timestep_embedder(image_temb.to(dtype))[:, None, :]
        target_temb = None
        if target_timestep is not None:
            target_temb = self.time_proj(target_timestep.to(dtype) * 1000)
            target_temb = self.target_timestep_embedder(target_temb.to(dtype))[:, None, :]
            image_temb = image_temb + target_temb
        zero_temb_act, txt_early_mod, txt_single_mod = self._zero_timestep_conditioning(
            prompt_embeds, batch_size, hidden_states.device, dtype, target_temb
        )
        encoder_hidden_states = self._step_constants("context", encoder_hidden_states, self.context_embedder)
        txt_rotary_emb = self._step_constants("txt_ids", txt_ids, self.pos_embed)

        image_temb_act = F.silu(image_temb)
        image_early_mod = self.early_stream_modulations["image"](image_temb_act)
        image_single_mod = self.single_stream_modulations["image"](image_temb_act)
        hidden_states = self.x_embedders["image"](hidden_states)
        image_rotary_emb = self._step_constants("img_ids", img_ids, self.pos_embed)

        if image_cond_hidden_states is not None:
            cond_early_mod = self.early_stream_modulations["image_cond"](zero_temb_act)
            cond_single_mod = self.single_stream_modulations["image_cond"](zero_temb_act)
            image_cond_hidden_states = self.x_embedders["image_cond"](image_cond_hidden_states)
            cond_rotary_emb = self._step_constants("image_cond_ids", image_cond_ids, self.pos_embed)

        # 5. Per-mode blocks, each mode attended on its own; short text runs whole on every rank.
        replicate_text = (
            get_sequence_parallel_world_size() > 1 and encoder_hidden_states.shape[1] <= self.replicate_text_max_tokens
        )
        text_varies = self._text_stream_varies(target_timestep) if replicate_text else None
        if replicate_text and text_varies is None:
            # Replicated, the text blocks run no collective, so skipping them desynchronises no rank.
            log_once(
                logger,
                "txt_stream_first_step",
                "FLUX.3 runs its text blocks on a call's first step; its later steps reuse their output.",
            )
            encoder_hidden_states = self._step_constants(
                "txt_stream",
                (prompt_embeds, txt_ids),
                # A copy: CUDA graphs reuse the blocks' output memory on later replays.
                lambda _: self._run_mode_blocks(
                    "txt",
                    self.txt_mode_blocks,
                    self._txt_processor,
                    encoder_hidden_states,
                    txt_early_mod,
                    txt_rotary_emb,
                    local=True,
                ).clone(),
            )
        else:
            if text_varies is not None:
                log_once(
                    logger, ("txt_stream", text_varies), f"FLUX.3 runs its text blocks on every step: {text_varies}."
                )
            encoder_hidden_states = self._run_mode_blocks(
                "txt",
                self.txt_mode_blocks,
                self._txt_processor,
                encoder_hidden_states,
                txt_early_mod,
                txt_rotary_emb,
                local=replicate_text,
            )
        # With the text whole on every rank, a rank's chunk of the joint sequence is text it holds,
        # the last image rows of the previous rank's shard and the first of its own: it needs
        # those rows, not the whole image (halo_chunks).
        halo = None
        dealt_txt_lens = self._dealt_txt_lens(
            prompt_embeds, image_seq_len, image_cond_hidden_states is not None, window is not None
        )
        dealt = dealt_txt_lens is not None
        if dealt:
            pass  # From the ranks of every branch (dealt_chunk).
        elif replicate_text and image_cond_hidden_states is None:
            halo = halo_chunks(encoder_hidden_states.shape[1], image_seq_len, get_sequence_parallel_world_size())
            if halo is None:
                log_once(
                    logger,
                    ("joint_halo", encoder_hidden_states.shape[1], image_seq_len),
                    f"FLUX.3 gathers the whole image for its joint blocks: {encoder_hidden_states.shape[1]} text "
                    f"and {image_seq_len} image tokens need an SP pad or more than the neighbouring shard's rows.",
                )
            else:
                received = ", ".join(str(rows.received) for rows in halo)
                log_once(
                    logger,
                    ("joint_halo_rows", encoder_hidden_states.shape[1], image_seq_len),
                    f"FLUX.3 builds each SP rank's joint chunk for {encoder_hidden_states.shape[1]} text and "
                    f"{image_seq_len} image tokens from its image shard and the previous rank's last image rows, "
                    f"without gathering the image: {received} rows on SP ranks 0 to {len(halo) - 1}.",
                )
        elif replicate_text:
            log_once(logger, "joint_halo_references", "FLUX.3 gathers the image and references for its joint blocks.")
        self._image_processor.window = window
        with shared_sequence_parallel(dealt):
            image_group = get_ulysses_parallel_group() if dealt else None
            hidden_states = self._run_mode_blocks(
                "image",
                self.mode_blocks["image"],
                self._image_processor,
                hidden_states,
                image_early_mod,
                image_rotary_emb,
                gather=halo is None,
                dealt=dealt,
            )
        streams = [
            (encoder_hidden_states, txt_single_mod, txt_rotary_emb),
            (hidden_states, image_single_mod, image_rotary_emb),
        ]
        if image_cond_hidden_states is not None:
            image_cond_hidden_states = self._run_mode_blocks(
                "image_cond",
                self.mode_blocks["image_cond"],
                self._image_cond_processor,
                image_cond_hidden_states,
                cond_early_mod,
                cond_rotary_emb,
            )
            streams.append((image_cond_hidden_states, cond_single_mod, cond_rotary_emb))

        # 6. Joint blocks over [text, image, reference], sharded as one sequence.
        txt_seq_len = encoder_hidden_states.shape[1]
        joint_rotary_emb = self._step_constants(
            "joint.rotary",
            tuple(table for s in streams for table in s[2]),
            lambda _: (
                torch.cat([s[2][0] for s in streams], dim=0),
                torch.cat([s[2][1] for s in streams], dim=0),
            ),
        )
        # Lengths from the RoPE tables, a row per token: the image stream may be this rank's shard.
        joint_seq_len = joint_rotary_emb[0].shape[0]
        content_mods = [s[1] for s in streams[1:]]
        content_lens = [s[2][0].shape[0] for s in streams[1:]]

        sp_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()
        pad = (sp_world_size - joint_seq_len % sp_world_size) % sp_world_size
        self._joint_processor.valid_kv_len = joint_seq_len if pad else None
        self._joint_processor.window = None if window is None else AttentionWindow(window.half, text=txt_seq_len)
        self._joint_processor.exact_tokens = self._joint_exact_tokens(
            txt_seq_len, joint_seq_len + pad, encoder_hidden_states.device
        )
        if halo is None and not dealt:
            joint_states = torch.cat([s[0] for s in streams], dim=1)
            joint_states = chunk_and_pad_sequence(joint_states, sp_rank, sp_world_size, pad, dim=1)
        else:
            if dealt:
                joint_states = dealt_chunk(encoder_hidden_states, hidden_states, dealt_txt_lens, image_group)
            else:
                joint_states = halo_chunk(encoder_hidden_states, hidden_states, halo, sp_rank)
            # Nothing refers to the image blocks' output any more, as after a gather: CUDA graph
            # trees track which outputs of a recorded graph stay alive.
            hidden_states = streams = None
        joint_rotary_emb = self._rotary(
            "joint", self._rotary_chunk("joint", joint_rotary_emb, sp_rank, sp_world_size, pad)
        )

        # Text tokens of this rank's chunk: the leading part, possibly none.
        chunk_len = joint_states.shape[1]
        local_txt_len = min(max(txt_seq_len - sp_rank * chunk_len, 0), chunk_len)
        context_states = joint_states[:, :local_txt_len]
        content_states = joint_states[:, local_txt_len:]
        context_mod = self._modulation("joint.txt_mod", txt_single_mod, local_txt_len)
        content_mod = self._content_modulation(
            content_mods,
            content_lens,
            start=max(sp_rank * chunk_len - txt_seq_len, 0),
            length=chunk_len - local_txt_len,
        )

        for block in self.single_transformer_blocks:
            context_states, content_states = block(
                hidden_states=content_states,
                encoder_hidden_states=context_states,
                temb_mod=content_mod,
                temb_mod_context=context_mod,
                image_rotary_emb=joint_rotary_emb,
            )

        # 7. Output layers on this rank's image tokens, which follow its text tokens. They
        #    are per token, so only the output channels need gathering. Every image token
        #    has the same modulation, so the one image_temb row broadcasts.
        local_image_len = min(max(txt_seq_len + image_seq_len - sp_rank * chunk_len, 0), chunk_len) - local_txt_len
        hidden_states = content_states[:, :local_image_len]
        hidden_states = self.norm_out(hidden_states, image_temb)
        output = self.proj_out(hidden_states)
        output = F.pad(output, (0, 0, local_txt_len, chunk_len - local_txt_len - local_image_len))
        output = gather_and_unpad(output, pad, dim=1)[:, txt_seq_len : txt_seq_len + image_seq_len]

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
