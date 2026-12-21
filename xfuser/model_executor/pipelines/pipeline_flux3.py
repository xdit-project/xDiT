"""xDiT changes to the FLUX.3 modular pipeline.

Imported lazily by the FLUX.3 runners: the blocks exist only in diffusers builds with FLUX.3.
"""

import torch
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep

from xfuser.core.utils.runner_utils import log, logger
from xfuser.model_executor.pipelines.guiders import xFuserCFGParallelGuidance


def prepare_flux3_pipeline(pipe, pretrained_model_name_or_path: str):
    """Rebuild a FLUX.3 modular pipeline without the prompt-upsampler step.

    Newer diffusers puts a prompt-upsampler step first, which runs a separate 9B model
    (black-forest-labs/flux-3-image-klein-pup) on every call. xDiT encodes prompts as
    given; upsample them before the run.

    ``pipe.blocks`` is a copy, so the edited blocks need a new pipeline of the same class.
    Call this before loading any component.
    """
    blocks = pipe.blocks
    if blocks.sub_blocks.pop("prompt_upsampler", None) is None:
        return pipe
    log("FLUX.3: prompt upsampler step removed; prompts are encoded as given (the model expects full scene captions).")
    return type(pipe)(blocks=blocks, pretrained_model_name_or_path=pretrained_model_name_or_path)


class xFuserFlux3TextEncoderStep(Flux3TextEncoderStep):
    """Flux3TextEncoderStep that, under CFG parallel, encodes only the prompt of this rank's branch.

    xFuserCFGParallelGuidance gives each rank's denoiser one guidance branch, but the stock step
    encodes the prompt and the negative prompt on every rank. This step encodes its branch's
    prompt with the stock call and fills the other branch's embeddings with NaN, in the shape of
    its own. The FLUX.3 blocks after this step read the other branch's embeddings for their batch
    size, which is this branch's, and for that branch's text ids and guider batch, which the
    guider drops on this rank. A read of their values would put NaN in the output.

    Without CFG parallel, or when the guider needs no unconditional branch, this is the stock step.
    """

    @torch.no_grad()
    def __call__(self, components, state):
        guider = getattr(components, "guider", None)
        branch = guider.local_branch_index() if isinstance(guider, xFuserCFGParallelGuidance) else None
        if branch is None or not components.requires_unconditional_embeds:
            return super().__call__(components, state)

        block_state = self.get_block_state(state)
        self.check_inputs(block_state)
        # The stock step's two prompts: it encodes `negative_prompt or ""` when the guider needs it.
        prompt = (block_state.prompt, block_state.negative_prompt or "")[branch]
        embeds = self._get_qwen3_vl_prompt_embeds(
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            prompt=prompt,
            device=components._execution_device,
            max_sequence_length=block_state.max_sequence_length,
            pad_multiple=self.pad_multiple,
            hidden_states_layers=block_state.text_encoder_out_layers,
        )
        unread = torch.full_like(embeds, float("nan"))
        if branch == 0:
            block_state.prompt_embeds, block_state.negative_prompt_embeds = embeds, unread
        else:
            block_state.prompt_embeds, block_state.negative_prompt_embeds = unread, embeds
        if not getattr(self, "_logged_branch", False):
            self._logged_branch = True
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            name = ("prompt", "negative prompt")[branch]
            log(f"rank {rank}: FLUX.3 CFG parallel: this rank encodes the {name} only.", log_from_all_processes=True)

        self.set_block_state(state, block_state)
        return components, state


def split_cfg_branches(pipe) -> None:
    """Run FLUX.3's two guidance branches on the two CFG-parallel rank groups: each encodes and denoises one.

    The guider becomes xFuserCFGParallelGuidance, and the pipeline's text-encoder step becomes
    xFuserFlux3TextEncoderStep. The step changes class in place, keeping its settings:
    ``pipe.blocks`` is a copy.
    """
    pipe.update_components(guider=xFuserCFGParallelGuidance.from_config(pipe.guider.config))
    step = pipe._blocks.sub_blocks.get("text_encoder")
    if type(step) is Flux3TextEncoderStep:
        step.__class__ = xFuserFlux3TextEncoderStep
    else:
        logger.warning(
            f"FLUX.3 CFG parallel: the text-encoder step is a {type(step).__name__}, not Flux3TextEncoderStep, "
            "so every rank encodes both the prompt and the negative prompt."
        )
