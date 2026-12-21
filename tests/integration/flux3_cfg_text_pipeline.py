"""A tiny FLUX.3 text-to-image pipeline with its text encoder, shared by the Gloo and device tests of CFG parallel.

The diffusers FLUX.3 text-encoder step and core denoise blocks run a tiny real Qwen3-VL and a tiny real
Flux3Transformer2DModel. A character tokenizer stands in for the Qwen3-VL processor, so nothing is downloaded.
The text window is padded to 8 tokens, so the prompt and the negative prompt have windows of different lengths.
"""

import torch
import transformers
from diffusers import FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel
from diffusers.modular_pipelines import SequentialPipelineBlocks
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from diffusers.modular_pipelines.flux3.modular_blocks_flux3 import Flux3CoreDenoiseStep
from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3ModularPipeline

VOCAB = 64
HIDDEN = 32
# The hidden states the embeddings stack, as text_encoder_out_layers.
LAYERS = (2, 4)
PROMPT = "a red fox in the snow"
NEGATIVE_PROMPT = "blurry"


class _CharTokenizer:
    """One token per character."""

    def __call__(self, text, return_tensors, truncation, max_length, padding=None, padding_side="right"):
        ids = [ord(character) % VOCAB for character in text][:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            ids, mask = ids + [0] * (max_length - len(ids)), mask + [0] * (max_length - len(mask))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


class _Processor:
    tokenizer = _CharTokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<user>{messages[0]['content']}<assistant>"


def tiny_pipeline(device, dtype, guider):
    """The pipeline with ``guider``; the same weights on every call."""
    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": 64,
            "num_hidden_layers": max(LAYERS),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32},
    )
    torch.manual_seed(0)
    text_encoder = transformers.Qwen3VLForConditionalGeneration(config).to(device, dtype).eval()
    transformer = Flux3Transformer2DModel(
        in_channels=8,
        cond_in_channels=8,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=len(LAYERS) * HIDDEN,
        timestep_channels=32,
        axes_dims_rope=(4, 4, 4, 4),
    )
    transformer = transformer.to(device, dtype).eval()
    blocks = SequentialPipelineBlocks.from_blocks_dict(
        {"text_encoder": Flux3TextEncoderStep(pad_multiple=8), "denoise": Flux3CoreDenoiseStep()}
    )
    pipe = Flux3ModularPipeline(blocks=blocks)
    pipe.update_components(
        text_encoder=text_encoder,
        tokenizer=_Processor(),
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=6.93),
        guider=guider,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe):
    """The latents of one call, the number of text-encoder forwards and the text each transformer call saw."""
    texts = []
    encodes = []
    hooks = [
        pipe.text_encoder.register_forward_hook(lambda module, args, out: encodes.append(1)),
        pipe.transformer.register_forward_hook(
            lambda module, args, kwargs, out: texts.append(kwargs["encoder_hidden_states"].clone()), with_kwargs=True
        ),
    ]
    try:
        latents = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            height=64,
            width=48,
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(1),
            text_encoder_out_layers=LAYERS,
            output="latents",
        )
    finally:
        for hook in hooks:
            hook.remove()
    return latents, len(encodes), texts
