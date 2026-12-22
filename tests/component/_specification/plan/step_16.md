# Step 16: Device helpers and CPU mode

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/device.py`: the CPU mode, the explicit CUDA device, the device
   synchronization, the get and the set of the random-number states, and the alignment values.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 13 (gate: Q16.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/device.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3, [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3).
   2. `<harness tests>/test_device.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL100 ([requirements_HL.md](../requirements_HL.md)), HL140, IA20 ([requirements_IA.md](../requirements_IA.md)), RL65 ([requirements_RL.md](../requirements_RL.md)), RL100, FD30.4 ([requirements_FD.md](../requirements_FD.md)).
   2. Up-to-date specification: instance_a_2_3.md: 2.3, instance_a_2_8.md: 2.8.
   3. Facts: [cuda-rng-set-state-host-only.md](../_facts/cuda-rng-set-state-host-only.md).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q16.1: For a `states` value that does not match the configured mode, `set_rng_states()` raises `ValueError` before it sets a state (instance_a_2_8.md: 2.8.3.6).
6. **Scope and key invariants.** All items come from instance_a_2_8.md: 2.8.3.
   1. Module state, unconfigured at the start: `_cpu_mode: bool | None = None` and
      `_cuda_device: torch.device | None = None`. `is_cpu_mode()`, `synchronize()`, `get_rng_states()` and
      `set_rng_states()` raise `RuntimeError` before `configure_mode()`.
   2. `RngStates = tuple[torch.Tensor, torch.Tensor | None]`: `(cpu_state, cuda_state)`. `cpu_state` is the CPU
      `uint8` tensor of `torch.get_rng_state()`. `cuda_state` is `None` in CPU mode, or the CPU `uint8` tensor of
      `torch.cuda.get_rng_state(cuda_device)` in GPU mode.
   3. `configure_mode() -> bool` reads `torch.distributed.get_backend() == "gloo"`, sets `_cpu_mode`, sets
      `_cuda_device = torch.device("cuda", torch.cuda.current_device())` in GPU mode, and returns `_cpu_mode`.
   4. `is_cpu_mode() -> bool` returns the configured mode.
   5. `synchronize() -> None` does nothing in CPU mode (HL140) and calls `torch.cuda.synchronize(_cuda_device)` in
      GPU mode.
   6. `get_rng_states() -> RngStates` returns `(torch.get_rng_state(), None)` in CPU mode, and
      `(torch.get_rng_state(), torch.cuda.get_rng_state(_cuda_device))` in GPU mode (IA20, RL100.4).
   7. `set_rng_states(states: RngStates) -> None` validates that `states` matches the configured mode
      (`cuda_state is None` in CPU mode, `isinstance(cuda_state, torch.Tensor)` in GPU mode), calls
      `torch.set_rng_state(cpu_state)`, and in GPU mode calls `torch.cuda.set_rng_state(cuda_state, _cuda_device)`.
      The exception of the validation follows Q16.1.
   8. `alignment(device: torch.device) -> int` returns 64 for `device.type == "cpu"` and 512 for
      `device.type == "cuda"`, and raises `ValueError` for each other device type (FD30.4). It does not depend on
      `_cpu_mode`.
   9. In CPU mode the module makes no CUDA call (instance_a_2_8.md: 2.8.1, 2.8.2.4). In
      GPU mode it gives the explicit device of `configure_mode()` to each `torch.cuda` call (instance_a_2_8.md: 2.8.2.5).
   10. The module imports torch. It uses no rank log, no pytest and no xfuser (instance_a_2_3.md: 2.3; HL100).
   11. Not in this step: the callers. `capture.py` (Step 25) and `replay.py` (Step 27) call the functions through
       the module object. `instance_rank.py` (Step 28) calls `configure_mode()`.
7. **Estimated production code lines.** About 60.
8. **Required tests.** All tests run on CPU (HL140). Each test sets the module state back to unconfigured.
   1. Each of the four functions of item: 6.1 raises `RuntimeError` before `configure_mode()`.
   2. `alignment()`: 64 for `cpu`, 512 for `cuda`, `ValueError` for `meta`, the same results before and after
      `configure_mode()`.
   3. CPU mode (`torch.distributed.get_backend()` replaced, returns `"gloo"`): `configure_mode()` returns `True`;
      `synchronize()` does nothing; `set_rng_states(get_rng_states())` gives the same random draws again; a
      `cuda_state` that is not `None` gives the exception of Q16.1; no function of `torch.cuda` is called
      (functions replaced by test doubles that fail).
   4. GPU mode (`get_backend()` returns `"nccl"`, the functions of `torch.cuda` replaced by test doubles):
      `configure_mode()` returns `False`; `synchronize()`, `get_rng_state()` and `set_rng_state()` get the device
      that `configure_mode()` read, also after the double of `current_device()` returns another index; a
      `cuda_state` `None` gives the exception of Q16.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_device.py`, started as Step 01 defines.
   2. Checklist:
      1. each function is as instance_a_2_8.md: 2.8.3 gives it;
      2. no CUDA call in CPU mode;
      3. no rank-log, xfuser or pytest import;
      4. the real CUDA calls have no test in this step; Milestone M1 (Step 31) is the first run that uses them.
