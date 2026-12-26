"""Split the two branches of the modular S2V denoiser without changing its scheduler."""

from diffusers.guiders.classifier_free_guidance import ClassifierFreeGuidance

from xfuser.core.distributed import get_cfg_group, get_classifier_free_guidance_rank


class xFuserKandinskyS2VGuidance(ClassifierFreeGuidance):
    """Compute one prediction per CFG rank and mix both before each Euler update."""

    def prepare_inputs(self, data):
        # Keep num_conditions at two: the upstream encoder uses it to decide
        # whether to prepare the negative text and pooled CLIP embeddings.
        branches = super().prepare_inputs(data)
        if len(branches) != 2:
            raise ValueError("Kandinsky S2V CFG parallel requires two active guidance branches.")
        return [branches[get_classifier_free_guidance_rank()]]

    def __call__(self, data):
        (local,) = data
        cond, uncond = get_cfg_group().all_gather(local.noise_pred.contiguous(), separate_tensors=True)
        return self.forward(pred_cond=cond, pred_uncond=uncond)
