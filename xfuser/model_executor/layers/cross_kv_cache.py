"""Cross-attention text K/V across denoising steps (``--text_kv_cache``).

The text conditioning is the same for every step of a generation, so each block's cross-attention K (after its
norm) and V are too. With the cache on:

- The transformer (compiled block by block, so its own forward runs eagerly) keeps, per raw prompt tensor and
  transformer, the first text states its condition embedder made in this generation and passes those on every
  later step. Their address then names the prompt for the rest of the generation.
- ``xfuser::cross_kv_cached`` projects and normalizes K/V on the first call of a registered block for those text
  states and returns copies of the stored result afterwards.

``clear()`` runs before and after every generation (``prepare_run``, ``xFuserWan22T2VModel._run_pipe``), so a
generation never sees another's text and none of it outlives the generation.
"""

import os
import weakref

import torch

# XDIT_CROSS_KV_CACHE_CHECK=1 (debug): every hit also recomputes K/V and counts bitwise mismatches.
_CHECK = os.environ.get("XDIT_CROSS_KV_CACHE_CHECK", "0") == "1"
STATS = {"hits": 0, "misses": 0, "mismatches": 0}
_TEXT = {}
_KV = {}
# The registered modules, held weakly. The op finds one by the address of its norm_k weight: a graph input, where
# a key of its own would be a constant that differs per block, and every block would compile again.
_MODULES = []


def clear():
    _TEXT.clear()
    _KV.clear()


def register(attn) -> None:
    """A cross-attention module the op can find by its norm_k weight."""
    _MODULES[:] = [ref for ref in _MODULES if ref() is not None]
    _MODULES.append(weakref.ref(attn))


def is_registered(attn) -> bool:
    return any(ref() is attn for ref in _MODULES)


def cached_kv(attn, encoder_hidden_states):
    """(norm_k(K), V) of ``encoder_hidden_states`` for the registered module ``attn``."""
    inner = attn.to_kv.out_features // 2 if attn.fused_projections else attn.to_k.out_features
    return torch.ops.xfuser.cross_kv_cached(encoder_hidden_states, attn.norm_k.weight, inner)


def _module(anchor):
    # Addresses as of this call: a loader or a move may have replaced the weight since register.
    for ref in _MODULES:
        attn = ref()
        if attn is not None and attn.norm_k.weight.data_ptr() == anchor.data_ptr():
            return attn
    raise LookupError("no cross-attention module is registered with the text K/V cache for this norm_k weight")


def text_states(raw: torch.Tensor, processed: torch.Tensor, owner) -> torch.Tensor:
    """The text states ``owner`` (the transformer: each has its own condition embedder, e.g. Wan2.2 A14B's two
    experts) first made from ``raw`` in this generation (eager code only)."""
    key = (id(owner), raw.data_ptr(), tuple(raw.shape), raw.dtype)
    got = _TEXT.get(key)
    if got is None or got[1].shape != processed.shape:
        got = _TEXT[key] = (raw, processed)  # holding raw keeps its address for this generation
    elif _CHECK and not torch.equal(got[1], processed):
        STATS["mismatches"] += 1
        print("cross_kv_cache MISMATCH: text states changed for a cached prompt", flush=True)
    return got[1]


def _project(attn, encoder_hidden_states):
    if attn.fused_projections:
        k, v = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
    else:
        k, v = attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)
    return attn.norm_k(k).contiguous(), v.contiguous()


@torch.library.custom_op("xfuser::cross_kv_cached", mutates_args=())
def cross_kv_cached(
    encoder_hidden_states: torch.Tensor, anchor: torch.Tensor, inner: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(norm_k(K), V) of the text states, [B, L, inner] each, for the registered module whose norm_k weight is
    ``anchor``."""
    module = anchor.data_ptr()
    key = (module, encoder_hidden_states.data_ptr(), tuple(encoder_hidden_states.shape))
    got = _KV.get(key)
    if got is None:
        # At most a few text tensors per block (CFG's two prompts): without stable text states (a forward that
        # did not go through text_states) every step would add an entry.
        mine = [k for k in _KV if k[0] == module]
        for k in mine[: max(0, len(mine) - 3)]:
            del _KV[k]
        got = _KV[key] = _project(_module(anchor), encoder_hidden_states)
        STATS["misses"] += 1
    else:
        STATS["hits"] += 1
        if _CHECK:
            fresh = _project(_module(anchor), encoder_hidden_states)
            same = all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(fresh, got))
            if not same:
                STATS["mismatches"] += 1
                rel = max(float((a.float() - b.float()).norm() / b.float().norm()) for a, b in zip(fresh, got))
                STATS["max_rel"] = max(STATS.get("max_rel", 0.0), rel)
                if STATS["mismatches"] <= 5:
                    print(f"cross_kv_cache MISMATCH module {module:#x} hit {STATS['hits']} rel {rel:.2e}", flush=True)
            if STATS["hits"] % 400 == 0:
                print(f"cross_kv_cache check: {STATS}", flush=True)
    # Copies: the caller's graph owns its outputs.
    return got[0].clone(), got[1].clone()


@cross_kv_cached.register_fake
def _(encoder_hidden_states, anchor, inner):
    shape = (*encoder_hidden_states.shape[:-1], inner)
    return encoder_hidden_states.new_empty(shape), encoder_hidden_states.new_empty(shape)
