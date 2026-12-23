# Capture, count, copy and pickle objects

## module-copy-keeps-hooks.md

`copy.copy()` and `copy.deepcopy()` of an `nn.Module` keep its forward hooks, so calls of the copy run the hooks of the original.

1. Hooks that intercept one module also see calls of its copies, unless they check `module is` the original.
2. Such calls would change the counters of the original element and could be captured as its calls.

## class-swap-breaks-pickle.md

An object whose class the class swap replaced fails the default `pickle.dumps()` and `torch.save()` until the swap is undone; its copies keep the subclass.

1. Default pickling of a tracked object of the class swap fails while the interception is installed.
2. The class swap test of the path checks leaves pickling intact, because it undoes the swap.

## attr-wrapper-owner-copies.md

Copies of an owner object keep the attribute wrapper, so their method calls run on the original owner and count as calls of the element.

1. Wrapping `scheduler.step` changes LTX-2 pipeline calls and Cosmos3 omni calls that have sound or action latents.
2. Calls of owner copies are captured as element calls, although [requirements_CP.md](../../requirements_CP.md): CP15 excludes them.
3. A wrapper in `vars(owner)` cannot detect shallow copies; a fix needs another mechanism or a documented limitation.

## wrapper-object-deepcopy.md

An attribute wrapper object whose `__deepcopy__` deep-copies the original value leaves deep copies of the owner unwrapped; shallow copies still share it.

1. The solution in [attribute_wrapper_copies.md](../../future_work/attribute_wrapper_copies.md): 4.1 works for deep copies and keeps `inspect.signature()` without a copied `__signature__`.
2. `inspect.isfunction()` of the attribute becomes false, which can change branches.

## type-call-uses-base-metaclass.md

A three-argument `type(name, (cls,), ns)` creates the class with the metaclass of `cls`, as `type(cls)(...)` does, unless a meta-metaclass overrides `__call__`.

1. For `ABCMeta` and similar metaclasses, `type(...)` and `type(cls)(...)` of [component_paths_5.md](../../component_paths_5.md): 5.3.2.1 agree.
2. Tests cannot tell `type(...)` from `type(cls)(...)` without a meta-metaclass `__call__`; such mutants are equivalent.

## attr-wrapper-breaks-pickle.md

While an attribute wrapper is installed, the default pickling of its owner object fails; a `partial` original gives `AttributeError`.

1. Default pickling of an owner of a tracked attribute element fails while the interception is installed.
2. For `pipe.scheduler.step`, the harness makes a picklable scheduler unpicklable; the xDiT VAE likely is already.

## shallow-copy-shares-hooks.md

A module and its shallow copy made before the installation share the harness hooks; if both are tracked, hooks that look up the element by `element_of` start it twice.

1. Hooks that skip copies only by `handler.element_of(mod)` double-count such a module pair.
2. A hook check `mod is module` of the installed module removes the double start and still skips copies.

## torch-hook-order-capture.md

Hooks that torch runs before the harness pre-hook or after the harness forward hook can change the captured values, hide a later exception, or leave a failed call uncounted.

1. The saved inputs can differ from the arguments that the caller passed.
2. A replay applies a global forward pre-hook again if it is still registered.
3. A later default-order forward hook's result change or exception escapes the capture; a later prepend one does not.
4. A pre-hook failure before the harness pre-hook shifts the later call numbers of the module.

## class-swap-call-descriptors.md

An override that always passes the object breaks a `__call__` that is not a plain function: calls raise or get an extra argument.

1. Such tracked objects fail after the installation, also with counting off, unless the override binds as Python does.
2. The override needs one function per object for the tracking identity, also when the bound target is shared.
3. A raising binding is not counted. An override that keeps the first `__call__` does not see a later replacement.

## hooked-module-breaks-pickle.md

While the harness hooks are installed, pickling an `nn.Module` with them fails with `AttributeError` naming the local hook function of the harness.

1. Code that pickles a whole tracked module, for example with `torch.save(module)`, fails until the rank ends.
2. A class-swapped object pickles only if its own reduction names the original class, not `type(self)`.
3. A save fails if it pickles the owner of an attribute wrapper itself, not only its field values.

## wraps-metadata-pitfalls.md

`functools.wraps` raises for a callable whose `__name__` is not a string, and on a bound method it copies a signature that includes the receiver.

1. A class swap override that copies names at each call breaks such callables, also with counting off.
2. Wrappers of bound methods must not keep a copied `__signature__`; `__wrapped__` alone gives the right signature.
3. Such a `__name__` makes the creation of an attribute wrapper raise, also during the path checks.

## scheduler-setattr-forwarding.md

`setattr` of an attribute wrapper on an xDiT scheduler wrapper writes to the wrapped scheduler, so `step` can recurse, and an undo that checks only `vars(owner)` misses it.

1. A path check of `pipe.scheduler.step` with `setattr` breaks Stable Diffusion 3 and Lumina2 runs without PipeFusion or sequence parallelism.
2. An installation with `setattr` can break the same schedulers; a compiled module also forwards assignments.
3. `object.__setattr__`, or `type.__setattr__` for a class, writes into the instance dictionary and can be undone.
4. The base setter raises for an owner whose C type has its own setter, such as `threading.local`.
5. `obj.__class__ = sub` can also fail silently or change another object.
6. The base setter avoids this only for a class without an own `__class__` (own-class-attribute-swap.md).

## own-class-attribute-swap.md

The base setter does not swap the class of an object whose class defines `__class__`, and an undo misses the change; an own `__dict__` hides attribute writes.

1. A class swap with the base setter accepts such an object, and its calls do not reach the harness.
2. The write can change the class of a wrapped object, or leave a key in the instance dictionary.
3. An undo that checks only `type(obj)` or `vars(owner)` leaves these changes in the model.
4. The setter of `object.__dict__["__class__"]` swaps and restores such objects, also for `threading.local` subclasses.

## attr-wrapper-accepted-misses.md

An attribute wrapper can pass the path checks and still miss calls behind a forwarding object or a wrapped function, or break static and class methods of a class.

1. A path to a plain function behind `__getattr__` misses the calls that the wrapped object makes on itself.
2. The installation order decides if a path through a wrapped function reaches the later element.
3. A wrapper on a class makes calls of its static and class methods through objects raise.
4. The affected cases miss calls or get NOT_REACHED without a path error.

## module-proxy-misses-hooks.md

A proxy whose class gives a module class as `__class__` passes `isinstance(obj, torch.nn.Module)`, but hooks installed through it never count its calls.

1. With `isinstance()` in the path checks, a case on a forwarding module proxy gets NOT_REACHED without a path error.
2. A fake module class without forwarded attributes makes the hook registration raise, which ends the rank.
3. A check of `type(obj)` instead of `isinstance()` sends such objects to the class swap.

## processor-misses-hooks.md

The diffusers module `IPAdapterAttnProcessor2_0` runs its own `__call__` without invoking its registered forward hooks.

1. Checking that hooks remain installed misses this loss of capture.
2. An unseen processor case gets NOT_REACHED instead of an UNSUPPORTED call for its module argument.

## hidden-dict-owner-writes.md

If `vars(owner)` is not the real instance dictionary, an attribute test that compares it leaves its wrapper on the owner, where it can replace another value.

1. A class with a forwarding `__getattribute__` has this effect without an own `__dict__`.
2. Such a path check can change what an attribute of the model calls, although it reports a path error.

## hidden-dict-own-field-lost.md

If `vars(owner)` is not the real instance dictionary, an attribute test that compares it can overwrite the field of a forwarding owner, or leave the original value on the owner.

1. Such a path check can break every read of the owner, although it reports a path error.
2. A path without a path error can also leave a new key on the owner.
3. `object.__getattribute__` and `object.__delattr__` find the real state, so an exact undo is possible.

## owner-probe-hidden-writes.md

A dictionary subclass or a descriptor's metaclass can hide an attribute write from the checks even when `vars(owner)` returns the real dictionary.

1. An overridden `dict.get` can conceal an existing key and its replacement from undo.
2. A hidden `__set__` can redirect the base setter to another field.
3. A rejected path can leave the test wrapper in either field.

## moduledict-proxy-index.md

A container's `__class__` can make `isinstance` report an unrelated `nn.ModuleDict` or raise before indexing.

1. Numeric indexes can silently select the string key instead of the integer key.
2. Other mappings can pass the check for named keys.
3. A raising `__class__` can end the rank before a valid integer lookup.

## swap-missing-override.md

A class swap can succeed without the supplied `__call__` when a metaclass returns the original class or `__init_subclass__` replaces the override.

1. Checking the assigned type alone cannot establish interception.
2. The factory can cache an unusable class for every object of the same type.
3. Calls can bypass the tracker without a path error.

## instance-dict-without-vars.md

The built-in `__dict__` descriptor in the real MRO gives the dictionary that attribute writes change, also when the class or its metaclass overrides attribute reads.

1. An attribute test can note and undo its write without `vars(owner)`.
2. A class with its own `__dict__` can be refused before the write.
3. The check must accept getset and member descriptors, or it refuses module objects and `SimpleNamespace`.
4. `dict.get(attributes, name)` avoids an overridden `get` of a dictionary subclass.

## class-owner-wrapper-binding.md

On a class, `staticmethod(wrapper)` binds class methods to the wrong class for subclasses, and a plain wrapper breaks builtin functions, `functools.partial` objects and classes called through an object.

1. A class method that a subclass calls silently gets the listed class as `cls`.
2. A rule that names only static and class methods is not complete.
3. A `functools.partialmethod` object needs the plain wrapper, as a plain function does.
4. Installing the wrapper on the class before the wrapper of the class lets path calls reach it.

## dict-slot-alias-hides-writes.md

A pure Python class can define `__dict__` with the descriptor of a slot, which passes a check of the descriptor type but gives another dictionary.

1. The attribute test then leaves its wrapper on the owner, where it can replace another value.
2. The `__name__` of the descriptor shows such an alias before the write.
3. A write without an exception that the dictionary does not show has changed another place.

## class-owner-c-classmethod.md

On a class, a plain wrapper of a class method that a C type defines, for example `dict.fromkeys`, breaks calls through objects, with or without an exception.

1. A rule for `classmethod` objects and for definitions without `__get__` misses such a definition.
2. A subclass that calls `super()` in its override, or that uses a metaclass method, silently gets the wrong `cls`.
3. A test wrapper written as `staticmethod(wrapper)` makes the path of a class method through an object pass.

## class-new-undo-breaks-init.md

An attribute test of `__new__` on a class that inherits it from `object` leaves the class unable to accept constructor arguments, although its namespace is restored.

1. The path passes the path checks, and later constructions of the class raise `TypeError`.
2. A comparison of the class namespace after the undo does not find this change.

## class-owner-dispatch-binding.md

On a class, a plain wrapper makes a `functools.singledispatchmethod` select the wrong implementation without an exception, and calls through objects of the class count.

1. A rule or a limitation for descriptors that ignore the object does not cover such a method.
2. A `functools.partialmethod` object around a static or class method needs `staticmethod(wrapper)`.
3. The counters include calls that the attribute rule of CP15.2 excludes.

## attr-wrapper-own-attributes.md

An attribute wrapper replaces the original's `__wrapped__` with the original itself, and lacks attributes outside the original's `__dict__`, for example `args` of a `functools.partial` object.

1. Model code that calls `__wrapped__` of a tracked function silently runs another function; for a method, it raises or silently shifts the arguments.
2. A path that ends with `__wrapped__` passes the path checks, but its calls miss the wrapper.
3. No installation order avoids this.

## dict-type-equality.md

A custom descriptor named `__dict__` can pass a tuple membership test for built-in types when its metaclass overrides equality.

1. A failed path check can leave its test wrapper on another object even after the name check passes.
2. Compare descriptor types by identity before trusting the dictionary for undo.

## swap-call-lookup.md

After a class swap, metaclass lookup of `__call__` can select a different function, and a callable posing as a function can get an extra argument.

1. A successful path check and a matching replay can both hide the change in result.
2. Compare the original call with calls under the tracker, including calls with counting off.

## dict-key-equality.md

A key with its own `__eq__` in the instance dictionary runs during `dict.get()` and can make an attribute test leave the owner changed.

1. Built-in descriptors and `dict` methods alone do not keep owner code out of a path check.
2. The comparison after the undo can miss the change.

## call-signature-lookup.md

`inspect.signature(obj)` can bind `__call__` in another way than a call does when a metaclass hides `__get__`.

1. An override that gives both reads the same `__wrapped__` can lose `inspect.signature(obj)` or `inspect.signature(obj.__call__)`.
2. Callers that read the signature can pass other keyword arguments than without the harness.
3. `functools.wraps` of a function with `__signature__ = None` can lose the signature.

## temporary-id-reuse-memo.md

A copy memo keyed by `id()` silently returns the copy of another object when a getter gives temporary objects.

1. The memo keeps a reference to each original object, not only its `id()`.
2. Sets of visited `id()` values have the same hazard.
3. A test with a few instances and a getter shows the defect.
