# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See [instance_a.md](instance_a.md)

### 2.8 Device and CPU mode

1. **Rule** ([requirements_HL.md](requirements_HL.md): HL140). When the backend of the default process group of `torch.distributed` is `gloo`, the rank runs
   in CPU mode: it uses no device and makes no CUDA call. Otherwise, it runs in GPU mode and records the explicit
   device `torch.device("cuda", torch.cuda.current_device())` set by the runner for the rank. The rank calls
   `device.configure_mode()` once in phase=loading directly after `load_model()` and the rank/world-size check
   ([instance_a_4.md](instance_a_4.md): 4.3), before `after_load()`, and keeps that mode and device until the end.
2. **Reasons for this rule.**
   1. It needs no interface besides the contract of the runner: a fake runner on CPU initializes `gloo`.
   2. torch keeps the tensors of the collectives of `gloo` on the CPU, so the backend already decides where the
      collectives of the rank run ([requirements_RL.md](requirements_RL.md): RL80, RL100, [instance_a_8.md](instance_a_8.md): 8).
   3. xDiT initializes the default process group with `gloo` only on Apple MPS
      ([envs.py:142-152](../../../xfuser/envs.py#L142-L152)), which the harness does not support
      ([index.md](index.md): 2.2.7). xDiT also makes `gloo` subgroups, but the rule reads only the default
      process group.
   4. A CUDA call in CPU mode would create a device context on a GPU of the machine, also in a test that must run on
      CPU only.
   5. Passing the explicit `torch.device("cuda", idx)` captured at `configure_mode()` to `torch.cuda.synchronize()`,
      `torch.cuda.get_rng_state()`, and `torch.cuda.set_rng_state()` prevents operating on the wrong GPU if a component
      mutated `current_device()`, and [avoids calling `current_device()`](_facts/cuda-rng-set-state-host-only.md) during
      `set_rng_state()` cleanup on a broken device.
3. **Public API of `harness/device.py`.** `device.py` keeps module state initialized as unconfigured (`_cpu_mode: bool
   | None = None`, `_cuda_device: torch.device | None = None`). Calling `synchronize()`, `get_rng_states()`, or
   `set_rng_states()` before `configure_mode()` raises `RuntimeError`.
   1. `RngStates = tuple[torch.Tensor, torch.Tensor | None]`: `(cpu_state, cuda_state)` where `cpu_state` is the CPU
      `uint8` tensor from `torch.get_rng_state()` and `cuda_state` is `None` in CPU mode or the CPU `uint8` tensor from
      `torch.cuda.get_rng_state(cuda_device)` in GPU mode.
   2. `configure_mode() -> bool`: reads `torch.distributed.get_backend() == "gloo"`, sets `_cpu_mode` and (in GPU mode)
      `_cuda_device = torch.device("cuda", torch.cuda.current_device())`, and returns `_cpu_mode`.
   3. `is_cpu_mode() -> bool`: returns the configured mode (or raises `RuntimeError` if unconfigured).
   4. `synchronize() -> None`: no-op in CPU mode (HL140); calls `torch.cuda.synchronize(_cuda_device)` in GPU mode.
      Used for RL65.3, RL65.1, RL65.4, and RL65.2.
   5. `get_rng_states() -> RngStates`: returns `(torch.get_rng_state(), None)` in CPU mode, or
      `(torch.get_rng_state(), torch.cuda.get_rng_state(_cuda_device))` in GPU mode ([requirements_IA.md](requirements_IA.md): IA20, RL100.4).
   6. `set_rng_states(states: RngStates) -> None`: validates that `states` matches the configured mode (`cuda_state is
      None` in CPU mode, `isinstance(cuda_state, torch.Tensor)` in GPU mode) and raises `ValueError` before it sets a state if it does not match,
      then calls `torch.set_rng_state(cpu_state)`,
      and in GPU mode calls `torch.cuda.set_rng_state(cuda_state, _cuda_device)`.
   7. `alignment(device: torch.device) -> int`: returns the allocator alignment guarantee ([requirements_FD.md](requirements_FD.md): FD30.4): `64` bytes for
      `device.type == "cpu"` (`gAlignment` in `c10/core/alignment.h`), `512` bytes for `device.type == "cuda"` (the
      caching allocator rounds each block size up to a multiple of `kMinBlockSize`, 512, in
      `c10/core/AllocatorConfig.h` and `round_size()` in `c10/cuda/CUDACachingAllocator.cpp`, torch 2.13; a probe with
      ROCm found storage data pointers `0 mod 512` before and after `torch.load()`), and raises `ValueError` for any
      other device type. `alignment()` does not depend on `_cpu_mode`.

   `capture.py` and `replay.py` always call `device.synchronize()`, `device.get_rng_states()`, and
   `device.set_rng_states()` unconditionally through the `device` module object (not bound at import and without
   gating on `is_cpu_mode()` at the call site), so the tests of HL140 can monkey-patch them in CPU mode. The barriers
   of RL100 work with `gloo`. The placement of the inputs of a replay on a device needs no step of this module:
   `torch.load()` puts each tensor on the device of the run (FD30.1), and rank r of A and rank r of B use the same
   device, because the xDiT runner selects the device of a rank by its local rank
   ([parallel_state.py:258-271](../../../xfuser/core/distributed/parallel_state.py#L258-L271)).
