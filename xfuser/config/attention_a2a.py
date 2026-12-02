"""Attention A2A profiles and their configuration.

Do not import torch or the runtime at module level. The argument parser
imports this module and must load without them, for example to show
``--help``. tests/integration/cpu/test_startup_imports.py checks this.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

_PROFILE_RECIPES = {
    "e4m3-e4m3": {
        "codecs": ("e4m3", "e4m3", "e4m3"),
        "consumer_codecs": ("e4m3", "e4m3", "e4m3"),
        "scale_modes": ("f32_per_tensor",) * 3,
        "attention_backend": "aiter_fp8",
        "archs": ("gfx942", "gfx950"),
        "v_pack": "default",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
    },
    "int8-e4m3": {
        "codecs": ("int8", "int8", "e4m3"),
        "consumer_codecs": ("int8", "int8", "e4m3"),
        "scale_modes": ("f32_per_tensor",) * 3,
        "attention_backend": "aiter_i8fp8",
        "archs": ("gfx942", "gfx950"),
        "v_pack": "default",
        "pad_multiple": 32,
        "default_hadamard": "none",
    },
    "mxfp8-e4m3": {
        "codecs": ("mxfp8", "mxfp8", "e4m3"),
        "consumer_codecs": ("e4m3", "e4m3", "e4m3"),
        "scale_modes": (
            "e8m0_per_1x32",
            "e8m0_per_1x32",
            "f32_per_tensor",
        ),
        "attention_backend": "aiter_mxfp8",
        "archs": ("gfx950",),
        "v_pack": "default",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
    },
    "e4m3-mxfp6": {
        "codecs": ("e4m3", "e4m3", "mxfp6_p"),
        "consumer_codecs": ("e4m3", "e4m3", "mxfp6"),
        "scale_modes": (
            "f32_per_tensor",
            "f32_per_tensor",
            "e8m0_per_1x32",
        ),
        "attention_backend": "aiter_f8f6",
        "archs": ("gfx950",),
        "v_pack": "fp6_p",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
    },
    "mxfp6-e4m3": {
        "codecs": ("mxfp6", "mxfp6", "e4m3_pc"),
        "consumer_codecs": ("mxfp6", "mxfp6", "e4m3"),
        "scale_modes": (
            "e8m0_per_1x32",
            "e8m0_per_1x32",
            "f32_per_channel",
        ),
        "attention_backend": "aiter_mxfp6",
        "archs": ("gfx950",),
        "v_pack": "default",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
        "block_num": 256,
    },
    "mxfp6-mxfp6": {
        "codecs": ("mxfp6", "mxfp6", "mxfp6_p"),
        "consumer_codecs": ("mxfp6", "mxfp6", "mxfp6"),
        "scale_modes": ("e8m0_per_1x32",) * 3,
        "attention_backend": "aiter_f6f6",
        "archs": ("gfx950",),
        "v_pack": "fp6_p",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
        "direct_kv_output": True,
        "block_num": 256,
    },
    "mxfp4-mxfp4": {
        "codecs": ("mxfp4", "mxfp4", "mxfp4"),
        "consumer_codecs": ("mxfp4", "mxfp4", "mxfp4"),
        "scale_modes": ("e8m0_per_1x32",) * 3,
        "attention_backend": "aiter_mxfp4",
        "archs": ("gfx950",),
        "v_pack": "fp6_p",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
        "direct_kv_output": True,
    },
    "mxfp6-mxfp4": {
        "codecs": ("mxfp6", "mxfp6", "mxfp4"),
        "consumer_codecs": ("mxfp6", "mxfp6", "mxfp4"),
        "scale_modes": ("e8m0_per_1x32",) * 3,
        "attention_backend": "aiter_f6f4",
        "archs": ("gfx950",),
        "v_pack": "fp6_p",
        "pad_multiple": 32,
        "default_hadamard": "preprocess",
        "direct_kv_output": True,
        "block_num": 256,
    },
}

_BACKEND_PROFILES = {
    recipe["attention_backend"]: profile for profile, recipe in _PROFILE_RECIPES.items() if recipe.get("auto", True)
}
_BACKEND_PROFILES["aiter_f4f4"] = "mxfp4-mxfp4"
_UNSUPPORTED_BACKEND_REASONS = {
    "aiter_mxfp4_sparge": "Attention A2A currently supports dense MHA-v4 only",
}

ATTENTION_A2A_PROFILES = ("none", "auto", *_PROFILE_RECIPES)
ATTENTION_A2A_HADAMARD_PLACEMENTS = (
    "auto",
    "preprocess",
    "transport",
    "epilogue",
    "none",
)
ATTENTION_A2A_OUTPUT_HOPS = ("none", "mori")


@dataclass(frozen=True)
class AttentionA2AConfig:
    """Validated configuration for the dense Ulysses Attention A2A hops."""

    profile: str = "none"
    hadamard: str = "auto"
    output: str = "none"

    def __post_init__(self) -> None:
        profile = self.profile.strip().lower()
        hadamard = self.hadamard.strip().lower()
        output = self.output.strip().lower()
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "hadamard", hadamard)
        object.__setattr__(self, "output", output)

        if profile not in ATTENTION_A2A_PROFILES:
            raise ValueError(
                f"unsupported Attention A2A profile {profile!r}; expected one of {', '.join(ATTENTION_A2A_PROFILES)}"
            )
        if hadamard not in ATTENTION_A2A_HADAMARD_PLACEMENTS:
            raise ValueError(
                f"unsupported Attention A2A Hadamard placement {hadamard!r}; "
                f"expected one of {', '.join(ATTENTION_A2A_HADAMARD_PLACEMENTS)}"
            )
        if output not in ATTENTION_A2A_OUTPUT_HOPS:
            raise ValueError(
                f"unsupported Attention A2A output hop {output!r}; "
                f"expected one of {', '.join(ATTENTION_A2A_OUTPUT_HOPS)}"
            )
        if profile == "none" and hadamard != "auto":
            raise ValueError("--attention_a2a_hadamard requires an enabled --attention_a2a profile")
        if profile == "none" and output != "none":
            raise ValueError("--attention_a2a_output requires an enabled --attention_a2a profile")
        if profile == "int8-e4m3" and hadamard == "transport":
            raise ValueError(
                "INT8 Attention A2A cannot apply Hadamard in transport; use "
                "preprocess to rotate explicitly, or auto/none for the native recipe"
            )

    @property
    def enabled(self) -> bool:
        return self.profile != "none"

    @property
    def is_auto(self) -> bool:
        return self.profile == "auto"

    @property
    def output_enabled(self) -> bool:
        return self.output != "none"

    def resolve_for_backend(self, backend) -> AttentionA2AConfig:
        """Resolve ``auto`` and validate explicit profiles against one backend."""
        if not self.enabled:
            return self
        backend_name = backend.name.lower() if hasattr(backend, "name") else str(backend).strip().lower()
        if self.is_auto:
            try:
                profile = _BACKEND_PROFILES[backend_name]
            except KeyError:
                detail = _UNSUPPORTED_BACKEND_REASONS.get(backend_name)
                raise ValueError(
                    f"attention backend {backend_name!r} has no packed Attention "
                    "A2A recipe" + (f": {detail}" if detail else "")
                ) from None
            return replace(self, profile=profile)
        compatible_backends = {self.attention_backend}
        if self.profile == "mxfp4-mxfp4":
            compatible_backends.add("aiter_f4f4")
        if backend_name not in compatible_backends:
            raise ValueError(
                f"Attention A2A profile {self.profile} requires backend {self.attention_backend}, got {backend_name}"
            )
        return self

    def _recipe(self):
        if not self.enabled or self.is_auto:
            raise RuntimeError(f"Attention A2A profile {self.profile!r} has no concrete recipe")
        return _PROFILE_RECIPES[self.profile]

    @property
    def codecs(self) -> tuple[str, str, str]:
        if not self.enabled:
            return ("e4m3", "e4m3", "e4m3")
        return self._recipe()["codecs"]

    @property
    def consumer_codecs(self) -> tuple[str, str, str]:
        if not self.enabled:
            return ("e4m3", "e4m3", "e4m3")
        return self._recipe()["consumer_codecs"]

    @property
    def scale_modes(self) -> tuple[str, str, str]:
        if not self.enabled:
            return ("f32_per_tensor",) * 3
        return self._recipe()["scale_modes"]

    @property
    def attention_backend(self) -> str | None:
        if not self.enabled:
            return None
        if self.is_auto:
            return None
        return self._recipe()["attention_backend"]

    @property
    def archs(self) -> tuple[str, ...]:
        """GPU architectures whose AITER serves this profile."""
        return self._recipe()["archs"]

    @property
    def v_pack(self) -> str:
        if not self.enabled:
            return "default"
        return self._recipe()["v_pack"]

    @property
    def local_sequence_multiple(self) -> int:
        if not self.enabled:
            return 1
        return self._recipe()["pad_multiple"]

    @property
    def block_num(self) -> int:
        if not self.enabled:
            return 128
        return self._recipe().get("block_num", 512)

    @property
    def supports_direct_kv_output(self) -> bool:
        if not self.enabled or self.is_auto:
            return False
        return self._recipe().get("direct_kv_output", False)

    @property
    def hadamard_placement(self) -> str:
        if not self.enabled:
            return "none"
        if self.hadamard != "auto":
            return self.hadamard
        return self._recipe()["default_hadamard"]


def attention_a2a_profile_help() -> str:
    return ", ".join(ATTENTION_A2A_PROFILES)


def attention_a2a_profiles_for_arch(arch: str) -> tuple[str, ...]:
    """The concrete profiles whose transport AITER serves on ``arch``."""
    return tuple(profile for profile, recipe in _PROFILE_RECIPES.items() if arch in recipe["archs"])
