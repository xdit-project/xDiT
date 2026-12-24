import functools

import torch
import torch.nn.functional as F

from xfuser.core.distributed import (
    get_runtime_state,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
)
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.model_executor.models.transformers.transformer_ideogram4 import (
    make_xfuser_ideogram_attention_processor,
    prompt_exact_tokens,
)
from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    chunk_and_pad_sequence,
    gather_and_unpad,
)


def _sp_state() -> tuple[int, int]:
    try:
        return get_sequence_parallel_rank(), get_sequence_parallel_world_size()
    except AssertionError:
        return 0, 1


def _make_xfuser_ideogram46_transformer_wrapper():
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from diffusers.models.transformers.transformer_ideogram4_6 import (
        INPUT_IMAGE_LATENT_INDICATOR,
        LLM_TOKEN_INDICATOR,
        OUTPUT_IMAGE_INDICATOR,
        SEQUENCE_PADDING_INDICATOR,
        Ideogram46AttnProcessor,
        Ideogram46Transformer2DModel,
    )
    from diffusers.utils import apply_lora_scale

    processor_class = make_xfuser_ideogram_attention_processor(Ideogram46AttnProcessor)

    def _sequence_layout(indicator: torch.Tensor, segment_ids: torch.Tensor) -> tuple[int, int, int, int]:
        """(pad, text, reference, image) token counts of the packed rows.

        Every row must have the same counts, in the order the pipeline packs them:
        ``[left pad][text][reference latents][image]``, and hold one sample, which is
        what lets attention run without upstream's segment mask. A few host syncs per call.
        """
        roles = (SEQUENCE_PADDING_INDICATOR, LLM_TOKEN_INDICATOR, INPUT_IMAGE_LATENT_INDICATOR, OUTPUT_IMAGE_INDICATOR)
        counts = torch.stack([(indicator == role).sum(dim=1) for role in roles], dim=1)
        if not torch.equal(counts, counts[:1].expand_as(counts)):
            raise ValueError(
                "Ideogram 4.6 xDiT requires the prompts of a batch to have equal text and reference token counts."
            )
        layout = tuple(int(count) for count in counts[0].tolist())
        expected = torch.cat(
            [
                torch.full((count,), role, dtype=indicator.dtype, device=indicator.device)
                for role, count in zip(roles, layout)
            ]
        )
        if layout[0] + layout[1] + layout[2] + layout[3] != indicator.shape[1] or not torch.equal(
            indicator, expected.expand_as(indicator)
        ):
            raise ValueError("Ideogram 4.6 xDiT expects packed rows laid out as [pad][text][reference][image].")
        segments = segment_ids[:, layout[0] :]
        if not torch.equal(segments, segments[:, :1].expand_as(segments)):
            raise ValueError("Ideogram 4.6 xDiT expects one sample per packed row.")
        return layout

    class xFuserIdeogram46Transformer2DWrapper(Ideogram46Transformer2DModel):
        """Sequence-parallel Ideogram 4.6 transformer.

        The pipeline packs each row as ``[left pad][text][reference latents][image]``
        and the upstream forward embeds every role over the whole packed length,
        masking the rest. Here each role is embedded from its own rows, with the same
        terms added in the same order, and the left pad (only there when a batch mixes
        prompt lengths, which this wrapper refuses) is dropped. The remaining
        sequence is padded at its end to a multiple of the SP degree and split evenly
        across ranks; ``valid_kv_len`` drops the pad keys after the all-to-all, and the
        prompt's rows are marked exact for backends that select KV blocks.

        Only image rows carry a prediction; the output's other rows are zeros.
        """

        # ConfigMixin picks the config keys to pass from this signature; behind a bare
        # **kwargs every key would fall back to its default.
        @functools.wraps(Ideogram46Transformer2DModel.__init__)
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # One processor for every layer, so the transformer sets valid_kv_len once per call.
            self._processor = processor_class()
            for layer in self.layers:
                layer.attention.set_processor(self._processor)
            register_fp8_comms_eligible_modules(self, [layer.attention for layer in self.layers])
            # The layout, text projection and RoPE tables of a call's conditioning, which
            # its steps share.
            self._step_constants = PerCallCache()
            # The prompt's rows per (text length, padded length, device), for block-selecting backends.
            self._exact_tokens: dict[tuple[int, int, torch.device], torch.Tensor] = {}

        def release_step_constants(self) -> None:
            """Drop the per-call cache, and with it the conditioning tensors it holds."""
            self._step_constants.clear()

        def _project_text(self, encoder_hidden_states: torch.Tensor, start: int, end: int) -> torch.Tensor:
            text = encoder_hidden_states[:, start:end]
            return self.llm_cond_proj(self.llm_cond_norm(text))

        def _local_rotary(self, position_ids: torch.Tensor, start: int, sp_rank: int, sp_size: int, pad: int):
            positions = chunk_and_pad_sequence(position_ids[:, start:], sp_rank, sp_size, pad, dim=1)
            return self.rotary_emb(positions)

        @apply_lora_scale("attention_kwargs")
        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            position_ids: torch.Tensor,
            segment_ids: torch.Tensor,
            indicator: torch.Tensor,
            reference_hidden_states: torch.Tensor | None = None,
            attention_kwargs: dict | None = None,
            return_dict: bool = True,
        ):
            batch_size, packed_len, in_channels = hidden_states.shape
            if in_channels != self.in_channels:
                raise ValueError(f"Expected last dim {self.in_channels}, got {in_channels}.")
            num_pad, num_text, num_ref, num_image = self._step_constants(
                "layout", indicator, functools.partial(_sequence_layout, segment_ids=segment_ids)
            )
            if num_ref and reference_hidden_states is None:
                raise ValueError("`indicator` marks reference positions, but no `reference_hidden_states` were given.")
            if reference_hidden_states is not None and reference_hidden_states.shape[-1] != self.ref_in_channels:
                raise ValueError(
                    f"Expected `reference_hidden_states` last dim {self.ref_in_channels}, got "
                    f"{reference_hidden_states.shape[-1]}."
                )
            # One forward is one entry of the per-step schedules (hybrid attention and GEMM precision).
            get_runtime_state().increment_step_counter()
            sp_rank, sp_size = _sp_state()
            text_start = num_pad
            ref_start = text_start + num_text
            image_start = ref_start + num_ref

            t_cond = self.t_embedding(timestep)
            if timestep.dim() == 1:
                t_cond = t_cond.unsqueeze(1)
            adaln_input = F.silu(self.adaln_proj(t_cond))

            # Upstream adds, per row, (projection + embed_image_indicator) + reference_latent_indicator,
            # where the projection of the row's own role is the only non-zero term.
            image_indicator = self.embed_image_indicator.weight
            ref_indicator = self.reference_latent_indicator.weight
            segments = []
            if num_text:
                text = self._step_constants(
                    "text",
                    encoder_hidden_states,
                    functools.partial(self._project_text, start=text_start, end=ref_start),
                )
                segments.append((text + image_indicator[0]) + ref_indicator[0])
            if num_ref:
                reference = self.ref_latent_proj(reference_hidden_states[:, ref_start:image_start])
                segments.append((reference + image_indicator[0]) + ref_indicator[1])
            image = self.input_proj(hidden_states[:, image_start:])
            segments.append((image + image_indicator[1]) + ref_indicator[0])
            hidden_states = torch.cat(segments, dim=1) if len(segments) > 1 else segments[0]

            sequence_length = packed_len - num_pad
            pad = (sp_size - sequence_length % sp_size) % sp_size
            hidden_states = chunk_and_pad_sequence(hidden_states, sp_rank, sp_size, pad, dim=1)
            cos, sin = self._step_constants(
                "rotary",
                position_ids,
                functools.partial(self._local_rotary, start=text_start, sp_rank=sp_rank, sp_size=sp_size, pad=pad),
            )
            image_rotary_emb = (cos.to(hidden_states.dtype), sin.to(hidden_states.dtype))
            self._processor.valid_kv_len = sequence_length if pad else None
            # The prompt leads the joint sequence: a backend that selects KV blocks (Sol-Attn)
            # computes its keys and rows exactly. The reference and image rows are routed.
            self._processor.exact_tokens = prompt_exact_tokens(
                self._exact_tokens, num_text, sequence_length + pad, hidden_states.device
            )

            for block in self.layers:
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    hidden_states = self._gradient_checkpointing_func(
                        block, hidden_states, None, image_rotary_emb, adaln_input
                    )
                else:
                    hidden_states = block(hidden_states, None, image_rotary_emb, adaln_input)

            output = self.final_layer(hidden_states, conditioning=adaln_input)
            if sp_size > 1:
                output = gather_and_unpad(output, pad, dim=1)
            output = F.pad(output[:, sequence_length - num_image :], (0, 0, image_start, 0))

            if not return_dict:
                return (output,)
            return Transformer2DModelOutput(sample=output)

    return xFuserIdeogram46Transformer2DWrapper


_wrapper_cls = None


def get_ideogram46_transformer_wrapper_class():
    global _wrapper_cls
    if _wrapper_cls is None:
        _wrapper_cls = _make_xfuser_ideogram46_transformer_wrapper()
    return _wrapper_cls
