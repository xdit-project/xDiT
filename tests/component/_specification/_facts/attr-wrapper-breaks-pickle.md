# An owner object with an attribute wrapper cannot be pickled

## Facts

1. After `_install_attribute_wrapper(owner, name, original, ...)` of [call_tracking.py](../../harness/call_tracking.py)
   puts the attribute wrapper into `vars(owner)`, `pickle.dumps(owner)` fails for each protocol from 0 to 5, and
   `torch.save(owner, ...)` fails with the same error. Before the installation, and after `del vars(owner)[name]`,
   the same pickles succeed.
2. The error depends on the original value, because `functools.wraps()` copies `__module__` and `__qualname__` of the
   original value to the wrapper, and pickle saves a function by reference to these names:
   1. a bound method or a module-level function: `pickle.PicklingError` "Can't pickle <function Sched.step at 0x...>:
      it's not the same object as M.Sched.step" (or `M.func`); pickle finds the original function under that name and
      rejects the wrapper;
   2. a `functools.partial` object, which has no `__qualname__`: `AttributeError` "Can't pickle local object
      '_make_attribute_wrapper.<locals>.wrapper'".
3. `copy.deepcopy(owner)` succeeds, and the copy holds the same wrapper
   ([attr-wrapper-owner-copies.md](attr-wrapper-owner-copies.md)).

Limits: the owners were plain classes without `__reduce__`, `__getstate__` or `__reduce_ex__` overrides; an owner
whose pickled state leaves out `vars(owner)[name]` keeps pickling.

## Consequences

1. Code that pickles the owner object of a tracked element of the attribute rule, or data that contains it, fails
   while the interception is installed, also outside `counting()` (the interceptions stay until the rank ends,
   [component_paths_5.md](../component_paths_5.md): 5.1.4). This is the attribute-wrapper counterpart of
   [class-swap-breaks-pickle.md](class-swap-breaks-pickle.md).
2. The message names the original method or function of the user, or a local function of the harness, not the
   attribute wrapper; a `partial` original gives `AttributeError`, not `PicklingError`.
3. For `pipe.vae.decode` in xDiT, pickling of the VAE very likely fails also without the harness, by the mechanism of
   item: fact 2.1 (inferred, not run on a VAE): xDiT already writes its local function `decode_guard`, made with
   `functools.wraps(original_decode)`, into `vars(vae)`
   ([vae_manager.py:350-377](../../../../xfuser/model_executor/models/runner_models/vae_manager.py#L350-L377)).
   For `pipe.scheduler.step`, the harness makes a scheduler unpicklable, if it was picklable before (item: fact 1).

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with `_install_attribute_wrapper()` of
[call_tracking.py](../../harness/call_tracking.py) and the handler `None`. Owners: a plain class `Sched` with a method
`step` (original value `owner.step`), and a plain class `Holder` with the original values `func` (a module-level
function) and `functools.partial(func, 2)`; all classes were in an importable module. For each owner, the script
pickled the owner with protocols 0-5 before the installation, after it, and after `del vars(owner)[name]`, and called
`torch.save(owner, io.BytesIO())` after the installation.
