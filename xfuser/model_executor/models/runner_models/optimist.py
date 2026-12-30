"""Optimist (CMU-AIRe): a YAM action policy as a v2 model with sessions.

This is not the LTX-2.5 video runner. The weights are an Orbax checkpoint
(``policy/99999``), which ``LTX2Pipeline`` cannot load. ``_load_model`` builds
``JointLtxDiT`` plus ``PddHeads`` and assigns that tree. A request runs four
unguided PDD video passes, then one L1 action readout (``-velocity`` at timestep
1000), and returns actions ``[90, 20]``.

The session shape follows MAGI-1 and Praxis-1. A request is one observation.
A session keeps the task text, and each step sends the next observation.
Ulysses, ring, and classifier-free guidance stay off. VAE encoding and Gemma
stay outside the model.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from xfuser.interface.outputs import ActionChunkOutput, ModelOutput
from xfuser.model_executor.models.runner_models.base_model import (
    ModelCapabilities,
    ModelSettings,
    register_model,
)
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel
from xfuser.model_executor.models.runner_models.optimist_interface import (
    ACTION_DIMS,
    ACTION_DT,
    OPTIMIST_INTERFACE,
    OptimistNext,
    OptimistOptions,
    OptimistRequest,
    OptimistStream,
)

# Pins from the MI355X policy-only probe (smci355n0413, 2026-12-22).
OPTIMIST_GIT_SHA = "2cb8a0e5218f596976bb534ec1f05a34437a6fd2"
OPTIMIST_WEIGHTS_REVISION = "6670ff0ff292b6f6ed653d32a97a7099605aa971"
LTX25_DIFFUSERS_REVISION = "a97165959b05f5eb52a9f40f19c55957e334abe9"

# Warm JAX request on one MI355X, synthetic YAM probe, actions (90, 20).
JAX_WARM_WALL_S = 2.30
JAX_WARM_VIDEO_MS = 1307
JAX_WARM_ACTION_MS = 466


def _numpy(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def _changed(previous: Optional[np.ndarray], update: Optional[np.ndarray]) -> bool:
    if update is None:
        return False
    if previous is None:
        return True
    return not np.array_equal(previous, update)


@dataclasses.dataclass
class OptimistControlState:
    """One control loop: the observation in effect, and the chunks where the text changed."""

    observation_latents: np.ndarray
    text_features: np.ndarray
    proprio_prefix_current: np.ndarray
    proprio_prefix_lags: np.ndarray
    proprio: Optional[np.ndarray]
    video_latents: Optional[np.ndarray]
    text_mask: Optional[np.ndarray]
    proprio_prefix_lags_is_pad: Optional[np.ndarray]
    seed: Optional[int]
    steps: Optional[int]
    index: int = 0
    text_changes: list = dataclasses.field(default_factory=list)

    def close(self) -> None:
        self.observation_latents = None


@register_model("CMU-AIRe/Optimist")
@register_model("Optimist")
class xFuserOptimistModel(xFuserInterfaceModel):
    """Single-GPU Optimist policy. Sequence parallel stays off at about 1,008 video tokens."""

    interface = OPTIMIST_INTERFACE
    options_type = OptimistOptions
    attention_heads = 32
    attention_head_dims = frozenset({128})
    capabilities = ModelCapabilities(
        ulysses_degree=False,
        ring_degree=False,
        data_parallel_degree=False,
        use_cfg_parallel=False,
        use_parallel_vae=False,
    )
    settings = ModelSettings(model_name="CMU-AIRe/Optimist", output_name="optimist")

    def load_from_state_dict(self, state_dict: dict[str, torch.Tensor], architecture: object | None = None):
        """Test hook: assign an already-mapped torch state dict. Shapes are checked, not transposed."""
        self._injected_state_dict = state_dict
        self._injected_architecture = architecture
        return self._load_model()

    def _load_model(self):
        from xfuser.model_executor.models.runner_models.optimist_joint import OptimistArch, build_optimist_policy
        from xfuser.model_executor.models.runner_models.optimist_orbax import (
            load_orbax_policy_params,
            map_orbax_to_torch_state_dict,
            resolve_optimist_checkpoint,
            validate_torch_state_dict,
        )

        injected = getattr(self, "_injected_state_dict", None)
        architecture = getattr(self, "_injected_architecture", None)
        if injected is None:
            checkpoint = self.options.checkpoint or resolve_optimist_checkpoint(self.config, OPTIMIST_WEIGHTS_REVISION)
            architecture = OptimistArch()
        else:
            checkpoint = None
            architecture = architecture or OptimistArch()
        with torch.device("meta"):
            policy = build_optimist_policy(architecture)
        if injected is not None:
            mapped = validate_torch_state_dict(policy, injected)
        else:
            mapped = self._weights_from_checkpoint(policy, checkpoint, validate_torch_state_dict, map_orbax_to_torch_state_dict, load_orbax_policy_params)
        policy.load_state_dict(mapped, strict=True, assign=True)
        policy.eval()
        # The exported state dict is on CPU. A GPU run uses the same bf16 as the JAX probe.
        policy.to(device=self.device)
        if self.device.type == "cuda" and policy.backbone.proj_in.weight.dtype == torch.float32:
            policy.to(dtype=torch.bfloat16)
        self.policy = policy
        self.pipe = policy
        return policy

    @staticmethod
    def _weights_from_checkpoint(policy, checkpoint, validate, map_orbax, load_orbax):
        path = Path(str(checkpoint))
        if path.is_file() and path.suffix == ".pt":
            mapped = torch.load(path, map_location="cpu", weights_only=True)
            return validate(policy, mapped)
        return map_orbax(policy, load_orbax(checkpoint))

    def _weight(self) -> Optional[torch.Tensor]:
        backbone = getattr(self.policy, "backbone", None)
        proj = getattr(backbone, "proj_in", None)
        return getattr(proj, "weight", None)

    def _batch(self, array: np.ndarray, rank: int, name: str) -> torch.Tensor:
        tensor = torch.from_numpy(np.array(array, copy=True, order="C"))
        if tensor.ndim == rank - 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != rank:
            raise ValueError(f"{name} must have {rank - 1} dimensions, got {tuple(array.shape)}")
        if tensor.shape[0] != 1:
            raise ValueError(f"{name} is one observation per call, got batch {tensor.shape[0]}")
        weight = self._weight()
        if weight is None or not tensor.is_floating_point():
            return tensor
        return tensor.to(device=weight.device, dtype=weight.dtype)

    def _bool(self, array: Optional[np.ndarray], rank: int, name: str) -> Optional[torch.Tensor]:
        if array is None:
            return None
        tensor = torch.from_numpy(np.array(array, copy=True, order="C"))
        if tensor.ndim == rank - 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != rank:
            raise ValueError(f"{name} must have {rank - 1} dimensions, got {tuple(array.shape)}")
        weight = self._weight()
        return tensor if weight is None else tensor.to(device=weight.device)

    def _predict(
        self,
        observation_latents: np.ndarray,
        text_features: np.ndarray,
        proprio_prefix_current: np.ndarray,
        proprio_prefix_lags: np.ndarray,
        *,
        video_latents: Optional[np.ndarray],
        text_mask: Optional[np.ndarray],
        proprio: Optional[np.ndarray],
        proprio_prefix_lags_is_pad: Optional[np.ndarray],
        seed: Optional[int],
    ) -> np.ndarray:
        if self.policy is None:
            raise RuntimeError("Optimist policy is not loaded.")
        actions = self.policy.predict(
            self._batch(observation_latents, 5, "observation_latents"),
            self._batch(text_features, 3, "text_features"),
            self._batch(proprio_prefix_current, 2, "proprio_prefix_current"),
            self._batch(proprio_prefix_lags, 3, "proprio_prefix_lags"),
            video_latents=None if video_latents is None else self._batch(video_latents, 5, "video_latents"),
            text_mask=self._bool(text_mask, 2, "text_mask"),
            proprio=None if proprio is None else self._batch(proprio, 2, "proprio"),
            proprio_prefix_lags_is_pad=self._bool(proprio_prefix_lags_is_pad, 2, "proprio_prefix_lags_is_pad"),
            generator=None if seed is None else self.make_generator(seed),
        )
        return actions[0].detach().float().cpu().numpy()

    def _output(self, actions: np.ndarray, metadata: dict) -> ModelOutput:
        width = actions.shape[-1]
        dims = ACTION_DIMS if width == len(ACTION_DIMS) else tuple(f"a{index}" for index in range(width))
        return ModelOutput(
            items=[
                ActionChunkOutput(
                    "actions",
                    actions,
                    dt=ACTION_DT,
                    dims=dims,
                    units=tuple("normalized model space" for _ in dims),
                )
            ],
            metadata=metadata,
        )

    def infer(self, request: OptimistRequest) -> ModelOutput:
        actions = self._predict(
            _numpy(request.observation_latents),
            _numpy(request.text_features),
            _numpy(request.proprio_prefix_current),
            _numpy(request.proprio_prefix_lags),
            video_latents=_numpy(request.video_latents),
            text_mask=_numpy(request.text_mask),
            proprio=_numpy(request.proprio),
            proprio_prefix_lags_is_pad=_numpy(request.proprio_prefix_lags_is_pad),
            seed=request.seed,
        )
        return self._output(actions, {"horizon": int(actions.shape[0]), "action_dim": int(actions.shape[-1])})

    def open_session(self, options: OptimistStream) -> OptimistControlState:
        return OptimistControlState(
            observation_latents=_numpy(options.observation_latents),
            text_features=_numpy(options.text_features),
            proprio_prefix_current=_numpy(options.proprio_prefix_current),
            proprio_prefix_lags=_numpy(options.proprio_prefix_lags),
            proprio=_numpy(options.proprio),
            video_latents=_numpy(options.video_latents),
            text_mask=_numpy(options.text_mask),
            proprio_prefix_lags_is_pad=_numpy(options.proprio_prefix_lags_is_pad),
            seed=options.seed,
            steps=options.steps,
        )

    def step(self, state: OptimistControlState, request: OptimistNext) -> ModelOutput:
        if state.steps is not None and state.index >= state.steps:
            raise ValueError(f"The stream has ended after {state.steps} chunks")
        if _changed(state.text_features, _numpy(request.text_features)):
            state.text_features = _numpy(request.text_features)
            state.text_changes.append(state.index)
            if request.text_mask is None:
                state.text_mask = None
        if request.text_mask is not None:
            state.text_mask = _numpy(request.text_mask)
        for name in (
            "observation_latents",
            "proprio_prefix_current",
            "proprio_prefix_lags",
            "proprio_prefix_lags_is_pad",
            "proprio",
            "video_latents",
        ):
            update = _numpy(getattr(request, name))
            if update is not None:
                setattr(state, name, update)
        if request.seed is not None:
            state.seed = request.seed
        index = state.index
        actions = self._predict(
            state.observation_latents,
            state.text_features,
            state.proprio_prefix_current,
            state.proprio_prefix_lags,
            video_latents=state.video_latents,
            text_mask=state.text_mask,
            proprio=state.proprio,
            proprio_prefix_lags_is_pad=state.proprio_prefix_lags_is_pad,
            seed=state.seed,
        )
        state.index = index + 1
        return self._output(
            actions,
            {
                "chunk": index,
                "steps": state.steps,
                "last": state.steps is not None and index + 1 == state.steps,
                "text_changed_at": list(state.text_changes),
                "horizon": int(actions.shape[0]),
                "action_dim": int(actions.shape[-1]),
            },
        )

    def close_session(self, state: OptimistControlState) -> None:
        state.close()

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """One action chunk and a two-step loop on random latents. The actions have no meaning."""
        rng = np.random.default_rng(0)
        arrays = {
            "observation_latents": rng.standard_normal((128, 1, 2, 2)).astype(np.float32),
            "text_features": rng.standard_normal((4, 4096)).astype(np.float32),
            "proprio_prefix_current": rng.standard_normal((20,)).astype(np.float32),
            "proprio_prefix_lags": rng.standard_normal((15, 20)).astype(np.float32),
        }
        for name, value in arrays.items():
            np.save(directory / f"{name}.npy", value)
        nxt = rng.standard_normal((128, 1, 2, 2)).astype(np.float32)
        np.save(directory / "observation_1.npy", nxt)
        common = {name: f"{name}.npy" for name in arrays}
        common["seed"] = 0
        return [common, {"session": {**common, "steps": 2}, "steps": [{}, {"observation_latents": "observation_1.npy"}]}]
