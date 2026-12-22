# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
#
# Modified for xDiT: NVlabs/Sana diffusion/model/qwen/qwen3_vl_text.py and the prompt formatting of
# diffusion/utils/av_prompt.py (without the LLM prompt rewriter).
"""Prompt format and Qwen3-VL text features of SANA-Video 2.5."""

import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_FIELD = re.compile(r"(?:^|(?<=\s))(" + "|".join(FIELDS) + r")\s*:\s*")


def parse_av_prompt(text: str) -> Optional[Dict[str, str]]:
    """Return the sections of a structured prompt, or None when ``text`` is plain text."""
    matches = list(_FIELD.finditer(text))
    if not matches or matches[0].group(1) != FIELDS[0]:
        return None
    fields = {}
    for match, following in zip(matches, matches[1:] + [None]):
        fields.setdefault(match.group(1), text[match.end() : following.start() if following else None].strip())
    return fields


def format_av_prompt(prompt: Union[str, Dict[str, str]]) -> str:
    """Serialize a prompt into the model's three-section format. Plain text becomes the description section."""
    fields = prompt if isinstance(prompt, dict) else parse_av_prompt(prompt) or {FIELDS[0]: prompt.strip()}
    return "\n\n".join(f"{key}: {fields[key].strip()}" for key in FIELDS if fields.get(key))


class Qwen3VLTextEncoder:
    """Text-only Qwen3-VL encoder returning concatenated hidden states of several decoder layers.

    The prompt is wrapped in a fixed chat template; the template prefix is removed from the output, and the
    features are left-aligned with a prefix mask, padded to ``max_length``.
    """

    template = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    def __init__(
        self, tokenizer, language_model, layers: Sequence[int] = (6, 12, 18, 24, 30, 36), max_length: int = 1024
    ):
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.model = language_model
        self.layers, self.max_length = tuple(layers), max_length
        self.prefix_length = len(self.tokenizer(self.template.split("{}")[0], add_special_tokens=False).input_ids)

    @classmethod
    def from_pretrained(cls, path: str, device, max_length: int = 1024, **kwargs) -> "Qwen3VLTextEncoder":
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
        full_model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, **kwargs)
        language_model = full_model.model.language_model.eval().requires_grad_(False).to(device)
        del full_model
        return cls(tokenizer, language_model, max_length=max_length)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def num_tokens(self, prompt: str) -> int:
        return (
            len(self.tokenizer(self.template.format(prompt), add_special_tokens=False).input_ids) - self.prefix_length
        )

    @torch.no_grad()
    def __call__(self, prompts: Union[str, List[str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return features (B, max_length, hidden * len(layers)) and a boolean prefix mask (B, max_length)."""
        prompts = [prompts] if isinstance(prompts, str) else prompts
        tokens = self.tokenizer(
            [self.template.format(p) for p in prompts],
            max_length=self.max_length + self.prefix_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, output_hidden_states=True, use_cache=False
        ).hidden_states
        hidden = torch.cat([hidden[layer] for layer in self.layers], dim=-1)
        features = hidden.new_zeros(len(prompts), self.max_length, hidden.shape[-1])
        mask = torch.zeros(len(prompts), self.max_length, dtype=torch.bool, device=hidden.device)
        for i in range(len(prompts)):
            valid = hidden[i, tokens.attention_mask[i].bool()][self.prefix_length :]
            features[i, : len(valid)] = valid
            mask[i, : len(valid)] = True
        return features, mask
