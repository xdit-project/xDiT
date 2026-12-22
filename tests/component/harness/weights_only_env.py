"""The rule of torch for the environment variable `TORCH_FORCE_WEIGHTS_ONLY_LOAD` (instance_a_7_4.md: 7.4.4-7.4.5).

The launcher uses this module without an import of torch, so the module imports no torch and no xfuser. Benchmarks can
use it, so it uses no rank log and no pytest (instance_a_2_3.md: 2.3.4).
"""

from collections.abc import Mapping


def forced_weights_only_value(environ: Mapping[str, str]) -> str | None:
    """Return the value of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` in `environ` if torch reads it as true, and `None` otherwise.

    With such a value, `torch.load()` uses `weights_only=True` also for a call with `weights_only=False`.
    """
    value = environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")
    # A copy of the rule of torch 2.13, because torch has no function for it:
    # /venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1483 (instance_a_7_4.md: 7.4.5).
    if value is not None and value.lower() in ("1", "y", "yes", "true"):
        return value
    return None
