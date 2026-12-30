"""
adapted from https://github.com/ali-vilab/TeaCache.git
adapted from https://github.com/chengzeyi/ParaAttention.git
"""

import dataclasses
from typing import Optional, List
import diffusers
from xfuser.compat import version_at_least
from xfuser.core.distributed import (
    get_sp_group,
    get_sequence_parallel_world_size,
)
from xfuser.envs import get_device

import torch
from torch.nn import Module
from abc import ABC, abstractmethod


# --------- CacheContext --------- #
class CacheContext(Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("default_coef", torch.tensor([1.0, 0.0]).to(get_device(0)))
        self.register_buffer(
            "flux_coef", torch.tensor([498.651651, -283.781631, 55.8554382, -3.82021401, 0.264230861]).to(get_device(0))
        )

        self.register_buffer("original_hidden_states", None, persistent=False)
        self.register_buffer("original_encoder_hidden_states", None, persistent=False)
        self.register_buffer("hidden_states_residual", None, persistent=False)
        self.register_buffer("encoder_hidden_states_residual", None, persistent=False)
        self.register_buffer("modulated_inputs", None, persistent=False)

    def get_coef(self, name: str) -> torch.Tensor:
        return getattr(self, f"{name}_coef")


# ---------  CacheCallback  ---------#
@dataclasses.dataclass
class CacheState:
    transformer: Optional[torch.nn.Module] = None
    transformer_blocks: Optional[List[torch.nn.Module]] = None
    single_transformer_blocks: Optional[List[torch.nn.Module]] = None
    cache_context: Optional[CacheContext] = None
    rel_l1_thresh: float = 0.6
    return_hidden_states_first: bool = True
    use_cache: torch.Tensor = torch.tensor(False, dtype=torch.bool)
    num_steps: int = 8
    name: str = "default"


class CacheCallback:
    def on_init_end(self, state: CacheState, **kwargs):
        pass

    def on_forward_begin(self, state: CacheState, **kwargs):
        pass

    def on_forward_remaining_begin(self, state: CacheState, **kwargs):
        pass

    def on_forward_end(self, state: CacheState, **kwargs):
        pass


class CallbackHandler(CacheCallback):
    def __init__(self, callbacks: Optional[List[CacheCallback]] = None):
        self.callbacks = list(callbacks) if callbacks else []

    def trigger_event(self, event: str, state: CacheState):
        for cb in self.callbacks:
            getattr(cb, event)(state)


# --------- Vectorized Poly1D --------- #
class VectorizedPoly1D(Module):
    def __init__(self, coefficients: torch.Tensor):
        super().__init__()
        self.register_buffer("coefficients", coefficients)
        self.degree = len(coefficients) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(x)
        for i, coef in enumerate(self.coefficients):
            result += coef * (x ** (self.degree - i))
        return result


class CachedTransformerBlocks(torch.nn.Module, ABC):
    def __init__(
        self,
        transformer_blocks: List[Module],
        single_transformer_blocks: Optional[List[Module]] = None,
        *,
        transformer: Optional[Module] = None,
        rel_l1_thresh: float = 0.6,
        return_hidden_states_first: bool = True,
        num_steps: int = -1,
        name: str = "default",
        callbacks: Optional[List[CacheCallback]] = None,
    ):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(transformer_blocks)
        self.single_transformer_blocks = (
            torch.nn.ModuleList(single_transformer_blocks) if single_transformer_blocks else None
        )
        self.transformer = transformer
        self.register_buffer("cnt", torch.tensor(0).to(get_device(0)))
        self.register_buffer("accumulated_rel_l1_distance", torch.tensor([0.0]).to(get_device(0)))
        self.register_buffer("use_cache", torch.tensor(False, dtype=torch.bool).to(get_device(0)))

        self.cache_context = CacheContext()
        self.callback_handler = CallbackHandler(callbacks)

        self.register_buffer(
            "rel_l1_thresh",
            torch.tensor(rel_l1_thresh),
            persistent=False,
        )
        self.return_hidden_states_first = return_hidden_states_first
        self.num_steps = num_steps
        self.name = name
        self.callback_handler.trigger_event("on_init_begin", self)

    @property
    def is_parallelized(self) -> bool:
        return get_sequence_parallel_world_size() > 1

    def all_reduce(self, input_: torch.Tensor, op=torch.distributed.ReduceOp.AVG) -> torch.Tensor:
        return get_sp_group().all_reduce(input_, op=op) if self.is_parallelized else input_

    def l1_distance(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        diff = (t1 - t2).abs().mean()
        norm = t1.abs().mean()
        diff, norm = self.all_reduce(diff.unsqueeze(0)), self.all_reduce(norm.unsqueeze(0))
        return (diff / norm).squeeze()

    @abstractmethod
    def are_two_tensor_similar(self, t1: torch.Tensor, t2: torch.Tensor, threshold: float) -> torch.Tensor:
        pass

    @abstractmethod
    def get_start_idx(self) -> int:
        pass

    @abstractmethod
    def get_modulated_inputs(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, *args, **kwargs):
        pass

    def _store_modulated_inputs(self, tensor: torch.Tensor) -> None:
        self.cache_context.modulated_inputs = tensor

    def reset_cache_state(self) -> None:
        self.cnt = torch.zeros_like(self.cnt)
        self.accumulated_rel_l1_distance = torch.zeros_like(self.accumulated_rel_l1_distance)
        self.use_cache = torch.zeros_like(self.use_cache)

    def start_request(self, num_steps: int) -> None:
        """Forget the previous request and count ``num_steps`` steps from zero."""
        self.reset_cache_state()
        self.num_steps = num_steps
        # Invalidate the cache key without passing None to tensor-only stores
        # or discarding an adapter's persistent backing buffer.
        self.cache_context.modulated_inputs = None

    def _on_uncompared_step(self) -> None:
        """Called for a step that has nothing to compare against and always computes."""

    def process_blocks(self, start_idx: int, hidden: torch.Tensor, encoder: torch.Tensor, *args, **kwargs):
        for block in self.transformer_blocks[start_idx:]:
            hidden, encoder = block(hidden, encoder, *args, **kwargs)
            hidden, encoder = (hidden, encoder) if self.return_hidden_states_first else (encoder, hidden)

        if self.single_transformer_blocks:
            if version_at_least(diffusers.__version__, "0.35.0"):
                for block in self.single_transformer_blocks:
                    encoder, hidden = block(hidden, encoder, *args, **kwargs)
            else:
                hidden = torch.cat([encoder, hidden], dim=1)
                for block in self.single_transformer_blocks:
                    hidden = block(hidden, *args, **kwargs)
                encoder, hidden = hidden.split(
                    [encoder.shape[1], hidden.shape[1] - encoder.shape[1]],
                    dim=1,
                )

        self.cache_context.hidden_states_residual = hidden - self.cache_context.original_hidden_states
        self.cache_context.encoder_hidden_states_residual = encoder - self.cache_context.original_encoder_hidden_states
        return hidden, encoder

    def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
        self.callback_handler.trigger_event("on_forward_begin", self)

        modulated, prev_modulated, orig_hidden, orig_encoder = self.get_modulated_inputs(
            hidden_states, encoder_hidden_states, *args, **kwargs
        )

        self.cache_context.original_hidden_states = orig_hidden
        self.cache_context.original_encoder_hidden_states = orig_encoder

        if prev_modulated is not None and prev_modulated.shape != modulated.shape:
            # Incompatible shapes cannot share step-cache state. Request boundaries
            # must reset it separately, including when the shape stays the same.
            self.reset_cache_state()
            self._store_modulated_inputs(modulated)
            prev_modulated = None

        if prev_modulated is not None:
            self.use_cache = self.are_two_tensor_similar(prev_modulated, modulated, self.rel_l1_thresh)
        else:
            self._on_uncompared_step()
            self.use_cache = torch.tensor(False, dtype=torch.bool)

        self.callback_handler.trigger_event("on_forward_remaining_begin", self)
        if self.use_cache:
            hidden = orig_hidden + self.cache_context.hidden_states_residual
            encoder = orig_encoder + self.cache_context.encoder_hidden_states_residual
        else:
            hidden, encoder = self.process_blocks(self.get_start_idx(), orig_hidden, orig_encoder, *args, **kwargs)

        self.callback_handler.trigger_event("on_forward_end", self)
        return (hidden, encoder) if self.return_hidden_states_first else (encoder, hidden)


class FBCachedTransformerBlocks(CachedTransformerBlocks):
    def __init__(
        self,
        transformer_blocks,
        single_transformer_blocks=None,
        *,
        transformer=None,
        rel_l1_thresh=0.6,
        return_hidden_states_first=True,
        num_steps=-1,
        name="default",
        callbacks: Optional[List[CacheCallback]] = None,
    ):
        super().__init__(
            transformer_blocks,
            single_transformer_blocks=single_transformer_blocks,
            transformer=transformer,
            rel_l1_thresh=rel_l1_thresh,
            num_steps=num_steps,
            return_hidden_states_first=return_hidden_states_first,
            name=name,
            callbacks=callbacks,
        )

    def get_start_idx(self) -> int:
        return 1

    def are_two_tensor_similar(self, t1: torch.Tensor, t2: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(t1.device)
        return self.l1_distance(t1, t2) < threshold

    def get_modulated_inputs(self, hidden_states, encoder_hidden_states, *args, **kwargs):
        original_hidden_states = hidden_states
        first_transformer_block = self.transformer_blocks[0]
        hidden_states, encoder_hidden_states = first_transformer_block(
            hidden_states, encoder_hidden_states, *args, **kwargs
        )
        hidden_states, encoder_hidden_states = (
            (hidden_states, encoder_hidden_states)
            if self.return_hidden_states_first
            else (encoder_hidden_states, hidden_states)
        )
        first_hidden_states_residual = hidden_states - original_hidden_states
        prev_first_hidden_states_residual = self.cache_context.modulated_inputs
        if not self.use_cache:
            self._store_modulated_inputs(first_hidden_states_residual)

        return first_hidden_states_residual, prev_first_hidden_states_residual, hidden_states, encoder_hidden_states


class TeaCachedTransformerBlocks(CachedTransformerBlocks):
    def __init__(
        self,
        transformer_blocks,
        single_transformer_blocks=None,
        *,
        transformer=None,
        rel_l1_thresh=0.6,
        return_hidden_states_first=True,
        num_steps=-1,
        name="default",
        callbacks: Optional[List[CacheCallback]] = None,
    ):
        if transformer_blocks:
            block = transformer_blocks[0]
            block = getattr(block, "_orig_mod", block)
            registry = getattr(block, "_diffusers_hook", None)
            hook = registry.get_hook("group_offloading") if registry is not None else None
            if hook is not None and block in hook.group.modules:
                raise ValueError(
                    "TeaCache cannot be combined with block-level group CPU offload: "
                    "its norm1 probe bypasses the first block's onload hook. "
                    "Disable --cache_method teacache or --enable_group_cpu_offload."
                )
        super().__init__(
            transformer_blocks,
            single_transformer_blocks=single_transformer_blocks,
            transformer=transformer,
            rel_l1_thresh=rel_l1_thresh,
            num_steps=num_steps,
            return_hidden_states_first=return_hidden_states_first,
            name=name,
            callbacks=callbacks,
        )
        self.rescale_func = VectorizedPoly1D(self.cache_context.get_coef(self.name))

    def get_start_idx(self) -> int:
        return 0

    def are_two_tensor_similar(self, t1: torch.Tensor, t2: torch.Tensor, threshold: float) -> torch.Tensor:
        diff = self.l1_distance(t1, t2)
        device = t1.device
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(device)
        accum = self.accumulated_rel_l1_distance.to(device)
        cnt = self.cnt.to(device)
        self.rescale_func.to(device)
        new_accum = accum + self.rescale_func(diff)
        reset_mask = torch.logical_or(cnt == 0, cnt == self.num_steps - 1)
        self.use_cache = torch.logical_and(new_accum < threshold, torch.logical_not(reset_mask))
        self.accumulated_rel_l1_distance = torch.where(
            self.use_cache,
            new_accum,
            torch.zeros_like(new_accum),
        )
        self._advance_step()

        return self.use_cache

    def _on_uncompared_step(self) -> None:
        # The first step of a request computes, but it still counts, so the
        # forced compute at cnt == num_steps - 1 lands on the last step.
        self._advance_step()

    def _advance_step(self) -> None:
        self.cnt = torch.where(self.cnt + 1 < self.num_steps, self.cnt + 1, torch.zeros_like(self.cnt))

    def get_modulated_inputs(self, hidden_states, encoder_hidden_states, *args, **kwargs):
        inp = hidden_states.clone()
        temb_ = kwargs.get("temb", None).clone()
        modulated, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.transformer_blocks[0].norm1(inp, emb=temb_)
        prev_modulated = self.cache_context.modulated_inputs
        self.cache_context.modulated_inputs = modulated
        return modulated, prev_modulated, hidden_states, encoder_hidden_states


def restart_step_caches(module: Module, num_steps: int) -> None:
    """Start a new request of ``num_steps`` steps in every step cache under ``module``."""
    for submodule in module.modules():
        if isinstance(submodule, CachedTransformerBlocks):
            submodule.start_request(num_steps)
