# A class-swapped object cannot be pickled

## Facts

1. Let `sub` be the class swap subclass of a class `cls`, made as [component_paths_5.md](../component_paths_5.md): 5.3.2, requires: it has the `__name__`, `__qualname__` and `__module__` of `cls`. After `obj.__class__ = sub`,
   `pickle.dumps(obj)` raises `pickle.PicklingError` "Can't pickle <class 'M.Cls'>: it's not the same object as M.Cls"
   for each protocol from 0 to 5, and `torch.save(obj, ...)` raises the same error. The reason: pickle saves a class
   by reference, finds it again by `__module__` and `__qualname__`, gets `cls`, and rejects it because it is not
   `type(obj)`.
2. `copy.copy(obj)` and `copy.deepcopy(obj)` succeed and give objects of `sub`, because the `copy` module uses
   `type(obj)` itself and does not look the class up by name.
3. After `obj.__class__ = cls`, which the undo of the class swap test of [component_paths_4.md](../component_paths_4.md): 4.2.4.2 does, `pickle.dumps(obj)`
   succeeds again.

Limits: the probe used one plain class without its own pickling; the lookup by name is the same for each class whose
subclass keeps its names. A class whose own reduction names the original class keeps pickling, and one whose reduction
returns `type(self)` fails ([hooked-module-breaks-pickle.md](hooked-module-breaks-pickle.md): fact 2.1).

## Consequences

1. Code that pickles an object of a tracked element of the class swap with the default pickling, for example `torch.save()`,
   `torch.distributed.broadcast_object_list()` or `multiprocessing`, fails with `PicklingError` while the interception
   is installed, also outside `counting()`, because the interceptions stay installed until the rank ends (component_paths_5.md: 5.1.4).
2. The class swap test of the path checks does not change the pickling of the object, because it undoes the swap.
3. Not checked: whether xDiT pickles a pipeline or another object of the class swap after the loading. A search of
   `xfuser/` for `pickle.dump`, `broadcast_object_list` and `send_object` found calls during the loading
   (`loading/meta_load.py`) and calls that send metadata, but the payloads of all calls were not checked.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with `_SubclassTable.subclass_of()` of
[call_tracking.py](../../harness/call_tracking.py): the script makes the subclass of a plain callable class, swaps the
class of one object, pickles the object with each protocol and with `torch.save()` into a `BytesIO`, copies it with
`copy.copy()` and `copy.deepcopy()`, and pickles it again after the undo. The code is in
[class-swap-breaks-pickle_code.md](class-swap-breaks-pickle_code.md).
