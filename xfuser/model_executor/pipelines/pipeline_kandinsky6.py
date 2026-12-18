"""Kandinsky 6 TI2VA pipeline with its classifier-free guidance branches on the two CFG ranks."""

import inspect
from typing import Any

import torch
from diffusers import Kandinsky6TI2VAPipeline

from xfuser.core.distributed import (
    get_cfg_group,
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
)


class xFuserKandinsky6TI2VAPipeline(Kandinsky6TI2VAPipeline):
    """``Kandinsky6TI2VAPipeline`` that runs the conditional and unconditional branches in parallel.

    The parent pipeline calls the transformer twice per step, conditional then unconditional,
    with the same latents and timestep, and mixes the video and audio predictions as
    ``uncond + guidance_scale * (cond - uncond)``. With a CFG parallel degree of 2, CFG rank 0
    runs the parent with the negative prompt and rank 1 with the prompt, both with guidance
    off, so each rank calls the transformer once per step. A forward hook gathers the two
    predictions and mixes them the same way, so both ranks take the same scheduler step.

    Each rank runs the parent with guidance off, so during and after such a call the pipeline's
    ``guidance_scale`` reads 1.0 and ``do_classifier_free_guidance`` reads False, also in
    ``callback_on_step_end``.
    """

    @torch.no_grad()
    def __call__(self, *args: Any, **kwargs: Any):
        parent_call = super().__call__
        if get_classifier_free_guidance_world_size() != 2:
            return parent_call(*args, **kwargs)

        signature = inspect.signature(parent_call)
        call_args = signature.bind_partial(*args, **kwargs)
        arguments = call_args.arguments
        guidance_scale = arguments.get("guidance_scale", signature.parameters["guidance_scale"].default)
        if guidance_scale <= 1.0:
            return parent_call(*args, **kwargs)
        if arguments.get("expand_prompts"):
            # Expansion rewrites the prompt with the text encoder; the unconditional rank would
            # expand its negative prompt instead.
            raise ValueError("CFG parallel does not support expand_prompts.")
        # Check what the caller passed, on every rank, before the ranks rewrite it differently.
        # Otherwise the stock check sees different arguments on each rank: one rank could raise
        # while the other enters the denoising loop and waits in the gather below.
        given = {name: param.default for name, param in signature.parameters.items()}
        given.update(arguments)
        self.check_inputs(
            prompt=given["prompt"],
            negative_prompt=given["negative_prompt"],
            height=given["height"],
            width=given["width"],
            num_frames=given["num_frames"],
            image=given["image"],
            sample_audio=given["sample_audio"],
            expand_prompts=given["expand_prompts"],
            prompt_embeds=given["prompt_embeds"],
            pooled_prompt_embeds=given["pooled_prompt_embeds"],
            negative_prompt_embeds=given["negative_prompt_embeds"],
            negative_pooled_prompt_embeds=given["negative_pooled_prompt_embeds"],
            callback_on_step_end_tensor_inputs=given["callback_on_step_end_tensor_inputs"],
        )
        if get_classifier_free_guidance_rank() == 0:
            # This rank runs the unconditional branch: its conditioning becomes what the parent
            # would have used as the negative one. The parent encodes a negative prompt with the
            # same call as the prompt, and passes precomputed embeddings through without a mask
            # either way, so the two match.
            if arguments.get("negative_prompt_embeds") is not None:
                arguments["prompt"] = None
                arguments["prompt_embeds"] = arguments["negative_prompt_embeds"]
                arguments["pooled_prompt_embeds"] = arguments.get("negative_pooled_prompt_embeds")
            else:
                prompt = arguments.get("prompt")
                batch_size = len(prompt) if isinstance(prompt, list) else 1
                if prompt is None and arguments.get("prompt_embeds") is not None:
                    batch_size = arguments["prompt_embeds"].shape[0]
                negative_prompt = arguments.get("negative_prompt") or self._DEFAULT_NEGATIVE_PROMPT
                if isinstance(negative_prompt, str):
                    negative_prompt = [negative_prompt]
                if len(negative_prompt) == 1:
                    negative_prompt = negative_prompt * batch_size
                arguments["prompt"] = negative_prompt
                arguments["prompt_embeds"] = None
                arguments["pooled_prompt_embeds"] = None
        for name in ("negative_prompt", "negative_prompt_embeds", "negative_pooled_prompt_embeds"):
            arguments[name] = None
        arguments["guidance_scale"] = 1.0

        def mix_branches(_module, _inputs, output):
            if not isinstance(output, tuple):
                raise TypeError("Kandinsky 6 CFG parallel expects the transformer's tuple output (return_dict=False).")
            mixed = []
            for prediction in output:
                if prediction is None:
                    mixed.append(None)
                    continue
                uncond, cond = get_cfg_group().all_gather(prediction.contiguous(), separate_tensors=True)
                mixed.append(uncond + guidance_scale * (cond - uncond))
            return tuple(mixed)

        hook = self.transformer.register_forward_hook(mix_branches)
        try:
            return parent_call(*call_args.args, **call_args.kwargs)
        finally:
            hook.remove()
