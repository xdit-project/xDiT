"""Cross-attention text K/V across denoising steps (XDIT_CROSS_KV_CACHE=1, opt-in).

The text conditioning is the same for every step of a generation, so each block's cross-attention K (after its
norm) and V are too. With the cache on:

- The transformer (compiled block by block, so its own forward runs eagerly) keeps, per raw prompt tensor, the
  first text states the condition embedder made in this generation and passes those on every later step. Their
  address then names the prompt for the rest of the generation.
- ``xfuser::cross_kv_cached`` projects and normalizes K/V on the first call of a block for those text states and
  returns copies of the stored result afterwards.

``clear()`` runs before every pipeline call (``prepare_run``), so a generation never sees another's text.
"""

import os

import torch

CROSS_KV_CACHE = os.environ.get("XDIT_CROSS_KV_CACHE", "0") == "1"
_TEXT = {}
_KV = {}
_MODULES = {}


def clear():
    _TEXT.clear()
    _KV.clear()


def register(attn) -> int:
    """A cross-attention module the op can find by its id."""
    _MODULES[id(attn)] = attn
    return id(attn)


def text_states(raw: torch.Tensor, processed: torch.Tensor) -> torch.Tensor:
    """The text states this generation first made from ``raw`` (eager code only)."""
    key = (raw.data_ptr(), tuple(raw.shape), raw.dtype)
    got = _TEXT.get(key)
    if got is None or got[1].shape != processed.shape:
        got = _TEXT[key] = (raw, processed)  # holding raw keeps its address for this generation
    return got[1]


@torch.library.custom_op("xfuser::cross_kv_cached", mutates_args=())
def cross_kv_cached(encoder_hidden_states: torch.Tensor, module_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(norm_k(K), V) of the text states for cross-attention module ``module_id``, [B, L, inner] each."""
    key = (module_id, encoder_hidden_states.data_ptr(), tuple(encoder_hidden_states.shape))
    got = _KV.get(key)
    if got is None:
        # At most a few text tensors per block (CFG's two prompts): without stable text states (a forward that
        # did not go through text_states) every step would add an entry.
        mine = [k for k in _KV if k[0] == module_id]
        for k in mine[: max(0, len(mine) - 3)]:
            del _KV[k]
        attn = _MODULES[module_id]
        if attn.fused_projections:
            k, v = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        else:
            k, v = attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)
        got = _KV[key] = (attn.norm_k(k).contiguous(), v.contiguous())
    # Copies: the caller's graph owns its outputs.
    return got[0].clone(), got[1].clone()


@cross_kv_cached.register_fake
def _(encoder_hidden_states, module_id):
    attn = _MODULES[module_id]
    inner = attn.to_kv.out_features // 2 if attn.fused_projections else attn.to_k.out_features
    shape = (*encoder_hidden_states.shape[:-1], inner)
    return encoder_hidden_states.new_empty(shape), encoder_hidden_states.new_empty(shape)
