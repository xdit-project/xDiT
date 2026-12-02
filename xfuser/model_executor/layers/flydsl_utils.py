from typing import Callable, Optional

import torch

from xfuser.model_executor.layers.aiter_imports import load_aiter, require_aiter

_TENSOR_SHIM = "aiter.ops.flydsl.kernels.tensor_shim"


def flydsl_check(flydsl_imported: bool) -> Callable[[], bool]:
    """Return the availability check of a FlyDSL kernel module.

    The check returns True if the module imported FlyDSL and AITER's FlyDSL
    tensor shim loads. The transformers call it in forward, so Dynamo marks it
    as a constant: Dynamo runs it once in Python and puts only the result into
    the graph. If the first call occurs during tracing, the AITER import
    occurs then, but it stays out of the graph.
    """

    @torch.compiler.assume_constant_result
    def has_flydsl() -> bool:
        return flydsl_imported and load_aiter(_TENSOR_SHIM) is not None

    return has_flydsl


# The FlyDSL kernels and their launches call these when FlyDSL builds or runs
# a kernel, so the shim loads on first use and not with the kernel modules.
def GTensor(*args, **kwargs):  # noqa: N802 - the kernels use the name of AITER's class
    """Make a GTensor of AITER's FlyDSL tensor shim."""
    return require_aiter(_TENSOR_SHIM).GTensor(*args, **kwargs)


def run_compiled(*args, **kwargs):
    """Launch a compiled FlyDSL kernel with AITER's FlyDSL tensor shim."""
    return require_aiter(_TENSOR_SHIM)._run_compiled(*args, **kwargs)


def get_device_wave_size(tensor: torch.Tensor) -> Optional[int]:
    properties = torch.cuda.get_device_properties(tensor.device)
    wave_size = getattr(properties, "warp_size", None)
    if not isinstance(wave_size, int) or wave_size < 2 or wave_size & (wave_size - 1):
        return None
    return wave_size
