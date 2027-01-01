# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: prompts only (no reference media).

"""Prompt encoder: the transformer is conditioned on Qwen3.5-27B hidden states, two layers below the top.

MAGI-2 was trained with prompts and reference media in one chat message, so a prompt alone keeps that message's frame:

    <rules> "User Prompt:\n" <prompt>

and the features are those of the prompt's tokens.
"""

import torch

# The conditioning text, verbatim: changing (or translating) it changes the features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # of the 64 decoder layers, counted from 0: hidden_states[-3] of a full capture
FEATURE_DIM = 5120


def _find(ids: list[int], needle: list[int]) -> int:
    for index in range(len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class PromptEncoder:
    """Qwen3.5 features of a prompt. With ``offload`` the weights stay on the host and move to ``device`` only while
    :meth:`encode` runs."""

    def __init__(self, model_path: str, device: torch.device, offload: bool) -> None:
        from transformers import AutoProcessor, Qwen3_5Model

        self.device, self.offload = device, offload
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3_5Model.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        text = self.model.config.text_config
        if text.num_hidden_layers != 64 or text.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        self.model.eval().requires_grad_(False)
        # Moving to the device keeps these host tensors, so offloading only has to point the module back at them.
        self._host = {name: t.data for name, t in self._tensors()} if offload else {}
        if not offload:
            self.model.to(device)

    def _tensors(self):
        return [*self.model.named_parameters(), *self.model.named_buffers()]

    def _to_host(self) -> None:
        for name, t in self._tensors():
            t.data = self._host[name]
        torch.cuda.empty_cache()

    def _inputs(self, prompt: str) -> tuple[dict, int]:
        """Processor tensors of the message and the index of the first prompt token."""
        content = [{"type": "text", "text": RULES}, {"type": "text", "text": USER_PROMPT_MARKER + prompt}]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        # The chat template tokenizes "\n" + prompt together (BPE may merge them) and trims trailing whitespace; the
        # transformer expects the two tokenized apart, so the tail after the label is rebuilt.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not 0 < len(prompt_ids) <= MAX_PROMPT_TOKENS:
            raise ValueError(f"MAGI-2 takes 1 to {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _feature(self, **inputs) -> torch.Tensor:
        """The output [1, L, 5120] of decoder layer ``FEATURE_LAYER``, taken from the layer itself: Transformers releases
        differ in how they index ``output_hidden_states`` and in what the returned tuple holds."""
        outputs = []
        layer = self.model.language_model.layers[FEATURE_LAYER]
        hook = layer.register_forward_hook(lambda module, args, output: outputs.append(output))
        try:
            self.model(**inputs)
        finally:
            hook.remove()
        (output,) = outputs
        return output[0] if isinstance(output, tuple) else output

    @torch.inference_mode()
    def encode(self, prompt: str) -> torch.Tensor:
        """[L, 5120] bf16 features of the prompt tokens, on the host."""
        inputs, prompt_start = self._inputs(prompt)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        if self.offload:
            self.model.to(self.device)
        try:
            embeds = self.model.get_input_embeddings()(inputs["input_ids"])
            positions = self.model.compute_3d_position_ids(
                input_ids=inputs["input_ids"],
                inputs_embeds=embeds,
                image_grid_thw=None,
                video_grid_thw=None,
                attention_mask=inputs["attention_mask"],
                mm_token_type_ids=inputs["mm_token_type_ids"],
            )
            hidden = self._feature(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
            feature = hidden[0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
        finally:
            if self.offload:
                self._to_host()
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        return feature
