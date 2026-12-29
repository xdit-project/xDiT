# The weights-only unpickler rejects `numpy.float64`

## Facts

1. `save_outputs()` saves a `numpy.float64` leaf as it is. With `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`, `read_outputs()` of this valid file fails: the cause is an `UnpicklingError` that names `numpy._core.multiarray.scalar`.
2. A file with the Python `float` of the same value loads with the variable set. Both files load with the value `0`.

## Consequences

1. A test of the forced weights-only mode can use a valid outputs file with a `numpy.float64`. It needs no injected error and no inputs file.
2. A test that saves and loads a NumPy scalar fails if the caller of pytest sets the variable ([weights-only-env-override.md](weights-only-env-override.md): fact 1).

## How the facts were established

[CPU probe](numpy-scalar-weights-only_code.md) on 2026-12-29 with CPython 3.12.3 and torch `2.13.0+git3369fa2`. Other torch and NumPy versions were not tested.
