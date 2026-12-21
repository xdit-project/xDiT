# `TORCH_FORCE_WEIGHTS_ONLY_LOAD` overrides `weights_only=False`

## Facts

1. In torch 2.13, `torch.load()` reads the environment variable `TORCH_FORCE_WEIGHTS_ONLY_LOAD` at each call. If
   `value.lower()` is one of `"1"`, `"y"`, `"yes"` and `"true"`, it sets `weights_only = True`, also when the caller
   passed `weights_only=False`
   ([serialization.py:1479-1494](/venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494)).
   So `TRUE` and `Y` count as true, and `0` or an empty value do not.
2. If both `TORCH_FORCE_WEIGHTS_ONLY_LOAD` and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` have such a value, `torch.load()`
   raises `RuntimeError("Only one of ... should be set, but both were set.")` for every file.
   `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` alone does not change an explicit `weights_only=True`.
3. With `weights_only=True`, a file with only tensors (also views at a storage offset and transposed views), `int`,
   `str`, `float`, `None`, `dict` and `tuple` values, and a CPU random-number state from `torch.get_rng_state()` loads
   without an error. A file with a `torch.Generator` or with an instance of a dataclass raises
   `pickle.UnpicklingError`. The error message does not name the environment variable.
4. item: facts 1-2 come from reading the source only. item: fact 3 was probed on the CPU only.

## Consequences

1. With the variable set, code that reads its files with `torch.load(weights_only=False)` fails only for files with
   types that the weights-only unpickler does not know. So the failure depends on the content of the file, and the error
   does not name its cause.
2. Code that must not depend on the variable can check it with the rule of item: fact 1 and fail early, or name the variable
   in the error of a failed read. A copy of the rule permits the check without an import of torch.
3. A test of this behavior must use a file with a type that the weights-only unpickler rejects, for example a
   `torch.Generator`. A file with only tensors and built-in values does not fail.

## How the facts were established

1. item: facts 1-2: reading `/venv/lib/python3.12/site-packages/torch/serialization.py` of torch 2.13.0+git3369fa2,
   lines 1479-1494 (2026-12-09).
2. item: fact 3: probe on 2026-12-09, torch 2.13.0+git3369fa2, Python 3.12.3, CPU only. The script
   ([weights-only-env-override_code.md](weights-only-env-override_code.md)) saves three objects to a `BytesIO` and
   loads them with `weights_only=True`: a dictionary with tensor views, built-in values and a CPU random-number
   state (loads), a tuple with a `torch.Generator`, and a tuple with a dataclass instance (both fail with
   `UnpicklingError`).
