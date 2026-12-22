"""The steps of the rank that depend on the device, and CPU mode (instance_a_2_8.md: 2.8).

`configure_mode()` decides the mode once. `synchronize()`, `get_rng_states()` and `set_rng_states()` then do the correct
thing in both modes, so callers do not test the mode before they call them. Callers call them through the module object
(`device.synchronize()`), so that a test can replace them.

Benchmarks can use this module, so it uses no rank log, no pytest and no xfuser (instance_a_2_3.md: 2.3.4).
"""

import torch


RngStates = tuple[torch.Tensor, torch.Tensor | None]
"""`(cpu_state, cuda_state)`: CPU `uint8` tensors. `cuda_state` is `None` in CPU mode."""

# Both are None until configure_mode(). In CPU mode, _cuda_device stays None.
_cpu_mode: bool | None = None
_cuda_device: torch.device | None = None


def configure_mode() -> bool:
    """Set the mode and, in GPU mode, the CUDA device of the rank. Return `True` for CPU mode.

    The mode is CPU mode if the backend of the default process group is `gloo`. Otherwise, the current CUDA device
    becomes the device of all later calls, also if a component changes the current device afterwards. The default
    process group must be initialized. A second call reads the backend and the device again and replaces the configuration.
    If this function raises, the previous configuration stays.
    """
    global _cpu_mode, _cuda_device
    cpu_mode = torch.distributed.get_backend() == "gloo"
    # No CUDA call in CPU mode: it would create a device context on a GPU of the machine (instance_a_2_8.md: 2.8.2.4).
    cuda_device = None if cpu_mode else torch.device("cuda", torch.cuda.current_device())
    _cpu_mode, _cuda_device = cpu_mode, cuda_device
    return cpu_mode


def is_cpu_mode() -> bool:
    """Return the mode that `configure_mode()` set. Raises `RuntimeError` before `configure_mode()`."""
    if _cpu_mode is None:
        raise RuntimeError("the device mode is not configured; call configure_mode() first")
    return _cpu_mode


def synchronize() -> None:
    """Wait for the work of all streams of the device; do nothing in CPU mode.

    Raises `RuntimeError` before `configure_mode()`. An asynchronous error of earlier device work can also show here
    (requirements_RL.md: RL65).
    """
    if not is_cpu_mode():
        torch.cuda.synchronize(_cuda_device)


def get_rng_states() -> RngStates:
    """Return the current random-number states. Raises `RuntimeError` before `configure_mode()`."""
    cuda_state = None if is_cpu_mode() else torch.cuda.get_rng_state(_cuda_device)
    return torch.get_rng_state(), cuda_state


def set_rng_states(states: RngStates) -> None:
    """Set the random-number states that `get_rng_states()` returned in the same mode.

    Raises `RuntimeError` before `configure_mode()`, and `ValueError` before it sets a state if `states` does not match
    the mode. In GPU mode, a return without an error does not show that the device is usable
    (_facts/cuda-rng-set-state-host-only.md).
    """
    cpu_mode = is_cpu_mode()
    cpu_state, cuda_state = states
    if cpu_mode and cuda_state is not None:
        raise ValueError("the random-number states have a CUDA state, but the rank runs in CPU mode")
    if not cpu_mode and not isinstance(cuda_state, torch.Tensor):
        raise ValueError(f"the CUDA random-number state must be a tensor in GPU mode, not {type(cuda_state).__name__}")

    torch.set_rng_state(cpu_state)
    if not cpu_mode:
        torch.cuda.set_rng_state(cuda_state, _cuda_device)


def alignment(device: torch.device) -> int:
    """Return the alignment in bytes that the allocator of torch guarantees for storage data on `device`.

    It does not depend on the mode. Raises `ValueError` for a device type other than `cpu` and `cuda`.
    """
    # torch has no function for these values. instance_a_2_8.md: 2.8.3.7 gives their sources in torch 2.13.
    if device.type == "cpu":
        return 64
    if device.type == "cuda":
        return 512
    raise ValueError(f"no alignment is known for the device type {device.type!r}")
