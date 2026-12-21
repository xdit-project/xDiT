# Copies of an owner object call the attribute wrapper of the original

## Facts

1. The attribute wrapper of [component_paths_5.md](../component_paths_5.md): 5.4, is a plain function in the
   instance dictionary of the owner object. `copy.copy(owner)` copies that dictionary shallowly, and
   `copy.deepcopy(owner)` returns the same function object for it, because `copy.deepcopy()` does not copy functions.
   Thus the copies hold the same wrapper under the same name.
2. For a bound method as the original value, the wrapper calls that bound method, whose `__self__` is the original
   owner. A call `copy_of_owner.step(...)` thus runs `step` on the original owner, changes the state of the original
   owner, and leaves the copy unchanged. Without the wrapper, the same call runs `step` on the copy.
3. The wrapper starts a call of the element for each such call, because it cannot tell on which object code read the
   attribute.
4. `xfuser/model_executor/pipelines/pipeline_cosmos3_omni.py` deep-copies `self.scheduler` during the pipeline call
   when sound or action latents exist (lines 258-259) and calls `step` of the copies (lines 335 and 346). The xDiT
   Cosmos3 runner passes `enable_sound=False` and no action input
   ([cosmos3.py:139-156](../../../../xfuser/model_executor/models/runner_models/cosmos3.py#L139-L156)), so
   `prepare_latents` of diffusers leaves both latents `None`
   (`/app/external/diffusers/src/diffusers/pipelines/cosmos/pipeline_cosmos3_omni.py`, lines 953-987), and the current
   runner makes no copy. The diffusers SkyReels-V2 diffusion-forcing
   pipelines also call `deepcopy(self.scheduler)` during the call, for example
   `external/diffusers/src/diffusers/pipelines/skyreels_v2/pipeline_skyreels_v2_diffusion_forcing.py:845`. The diffusers LTX-2 pipelines that the LTX-2.x runners of xDiT load do the same in each call ([ltx2-scheduler-deepcopy.md](ltx2-scheduler-deepcopy.md)).

Limits: the probe used a plain class with a counter as the owner, not a diffusers scheduler. The hooks of component_paths_5.md: 5.2
(component_paths_5.md: 5.2.7) and the class swap of component_paths_5.md: 5.3 (component_paths_5.md: 5.3.3) do not have this effect, because they run the call on
the copy.

## Consequences

1. With an attribute wrapper on `pipe.scheduler.step`, a call of the Cosmos3 omni pipeline of xDiT with sound or
   action latents advances the original scheduler for the calls of its copies, so the run under test differs from
   production, in A and in B alike. The current xDiT Cosmos3 runner does not enable these latents (item: fact 4).
2. The calls of the copies count as calls of the element and can be captured as its calls (CP15 says that they are not
   calls of the element).
3. A wrapper stored in `vars(owner)` cannot fix this alone: a shallow copy of the owner gives it no chance to run code.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, with `_install_attribute_wrapper()` of
[call_tracking.py](../../harness/call_tracking.py) and the stub call handler of
[test_interception.py](../../harness/harness_tests/cpu/test_interception.py). The script installs the wrapper on
`s.step`, where `step` increments `s.step_index`, calls `step` of `copy.copy(s)` and of `copy.deepcopy(s)`, and prints
`s.step_index` and the number of started calls: `0` and `0` without the wrapper, `2` and `2` with it. A second check
showed `vars(copy.deepcopy(owner))["method"] is vars(owner)["method"]`. The xDiT and diffusers locations come from a
search for `deepcopy(self.` and `copy.copy(self.` in `xfuser/` and in `external/diffusers/src/diffusers/pipelines/`.
