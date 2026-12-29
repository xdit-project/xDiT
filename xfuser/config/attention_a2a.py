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
        "attention_backend": "aiter_f6f8",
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
        "attention_backend": "aiter_mxfp6",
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
_BACKEND_PROFILES["aiter_f6f6"] = "mxfp6-mxfp6"
_BACKEND_PROFILES["aiter_f4f4"] = "mxfp4-mxfp4"
# Sol-Attn rows that consume the input hop's packed operands, each the profile of the dense row
# with its formats: backend -> (profile, Sol recipe). The rows with addressable codes (per-tensor,
# and MXFP8's FP8 codes under E8M0 scales) route and pool on them, as the dense rows of the same
# formats read them. The rows with packed MXFP4 or MXFP6 operands route and pool on block means,
# which AITER's mha_v4_sol_prequantized takes from the codes; the runtime keeps their steps on the
# output hop alone with an AITER without it.
_SOL_INPUT_RECIPES = {
    "aiter_i8fp8_sol": ("int8-e4m3", "i8fp8"),
    "aiter_fp8_sol": ("e4m3-e4m3", "fp8"),
    "aiter_mxfp8_sol": ("mxfp8-e4m3", "mxfp8"),
    "aiter_f8f6_sol": ("e4m3-mxfp6", "f8f6"),
    "aiter_f6f8_sol": ("mxfp6-e4m3", "f6f8"),
    "aiter_mxfp6_sol": ("mxfp6-mxfp6", "mxfp6"),
    "aiter_f6f6_sol": ("mxfp6-mxfp6", "mxfp6"),
    "aiter_f6f4_sol": ("mxfp6-mxfp4", "f6f4"),
    "aiter_mxfp4_sol": ("mxfp4-mxfp4", "mxfp4"),
}
_BACKEND_PROFILES.update({backend: profile for backend, (profile, _) in _SOL_INPUT_RECIPES.items()})
_UNSUPPORTED_BACKEND_REASONS = {
    "aiter_mxfp4_sparge": "Attention A2A currently supports dense MHA-v4 only",
}


def sol_input_recipe(backend) -> str | None:
    """The Sol-Attn recipe that consumes the input hop's operands under ``backend``, or None if it is not a Sol-Attn backend."""
    name = backend.name.lower() if hasattr(backend, "name") else str(backend).strip().lower()
    entry = _SOL_INPUT_RECIPES.get(name)
    return None if entry is None else entry[1]


def sol_input_is_packed_mx(backend) -> bool:
    """Whether the input hop hands ``backend``'s Sol-Attn row an MXFP4 or MXFP6 operand, whose codes
    AITER's mha_v4_sol_prequantized routes and pools on (SOL_ATTN_PREQUANTIZED_MX_RECIPES)."""
    name = backend.name.lower() if hasattr(backend, "name") else str(backend).strip().lower()
    entry = _SOL_INPUT_RECIPES.get(name)
    return entry is not None and not {"mxfp4", "mxfp6"}.isdisjoint(_PROFILE_RECIPES[entry[0]]["consumer_codecs"])


def sol_input_scales_span_kv_pad(backend) -> bool:
    """Whether the input hop takes one of ``backend``'s Sol-Attn K/V scales over the whole exchanged
    sequence, trailing pad included, which Sol-Attn's own quantization never sees: a per-tensor or
    per-channel K or V scale, which the hop takes before it drops the pad."""
    name = backend.name.lower() if hasattr(backend, "name") else str(backend).strip().lower()
    entry = _SOL_INPUT_RECIPES.get(name)
    if entry is None:
        return False
    recipe = _PROFILE_RECIPES[entry[0]]
    spans = {"f32_per_tensor", "f32_per_channel"}
    return bool(spans.intersection(recipe["scale_modes"][1:])) and not recipe.get("direct_kv_output", False)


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
    """Validated configuration for the Ulysses Attention A2A hops.

    ``profile`` selects the input hop, which needs an MHA v4 recipe: a dense row or a Sol-Attn
    row. ``output`` selects the output hop, which serves any attention backend. With ``profile``
    none and ``output`` mori only the output hop runs, after the regular input all-to-all.
    """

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

    @property
    def any_enabled(self) -> bool:
        """Whether either hop runs, and so whether the A2A runtime is needed."""
        return self.enabled or self.output_enabled

    def resolve_for_backend(self, backend) -> AttentionA2AConfig:
        """Resolve ``auto`` and validate explicit profiles against one backend.

        Under ``auto``, a backend without an input recipe keeps the output hop alone
        when it is enabled; otherwise there would be no hop to run, which is an error.
        """
        if not self.enabled:
            return self
        backend_name = backend.name.lower() if hasattr(backend, "name") else str(backend).strip().lower()
        if self.is_auto:
            profile = _BACKEND_PROFILES.get(backend_name)
            if profile is not None:
                return replace(self, profile=profile)
            if self.output_enabled:
                return replace(self, profile="none", hadamard="auto")
            detail = _UNSUPPORTED_BACKEND_REASONS.get(backend_name)
            raise ValueError(
                f"attention backend {backend_name!r} has no packed Attention "
                "A2A recipe" + (f": {detail}" if detail else "")
            )
        compatible_backends = sorted(
            backend for backend, profile in _BACKEND_PROFILES.items() if profile == self.profile
        )
        if backend_name not in compatible_backends:
            raise ValueError(
                f"Attention A2A profile {self.profile} requires backend "
                f"{' or '.join(compatible_backends)}, got {backend_name}"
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
