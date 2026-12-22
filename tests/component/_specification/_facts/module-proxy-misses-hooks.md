# A proxy that passes `isinstance(obj, torch.nn.Module)` gets hooks that never count its calls

## Facts

1. `isinstance(obj, torch.nn.Module)` also accepts an object whose class gives a module class as `__class__`, for example a proxy that forwards `__class__` to a wrapped module. `type(obj)` is then not a subclass of `torch.nn.Module`.
2. A check with `isinstance()` thus chooses hooks for such an object.
3. If the proxy also forwards the reads of unknown attributes to the wrapped module, `proxy.register_forward_pre_hook` is the method of the wrapped module. The registration raises nothing and puts the hooks on the wrapped module. A call `proxy(x)` that calls the wrapped module runs the hooks with the wrapped module as their `module` argument. The hooks of the harness then return at once, because their argument is not the object that they were installed for ([component_paths_5.md](../component_paths_5.md): 5.2.7). The handler gets no start.
4. If the class only has a class attribute `__class__ = torch.nn.Linear` and forwards nothing, the registration of the hooks raises `AttributeError`.

Limits: the experiment used small fake classes. A search of the Python files of the installed packages and of `xfuser/` for definitions of `__class__` in a class body found no proxy of a module. C extensions were not searched.

## Consequences

1. If the path checks choose the hooks with `isinstance()`, a case on such a proxy passes them and gets NOT_REACHED, or its rank crashes when the hooks are installed.
2. A check with `issubclass(type(obj), torch.nn.Module)` sends such an object to the class swap instead, which intercepts its calls. [component_paths_4.md](../component_paths_4.md): 4.2.4.1 uses this check ([own-class-attribute-swap.md](own-class-attribute-swap.md): fact 3).

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU, with `_install_hooks()` and `_install_class_swap()` of [call_tracking.py](../../harness/call_tracking.py). The code is in [module-proxy-misses-hooks_code.md](module-proxy-misses-hooks_code.md).
