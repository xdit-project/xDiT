# Copy errors before validation of overrides

## Facts

1. A value whose `__deepcopy__` raised `RuntimeError("copy")` caused that exception to escape the merge for `model`, `args["x"][0]` and `revision`.
2. A generator at each of the same positions raised `TypeError` with the message `cannot pickle 'generator' object`. None of the six errors named the field.

## Consequences

The top-level merge (`12723f47:tests/component/harness/settings.py#L64-L74`) and the merge of arguments (`12723f47:tests/component/harness/settings.py#L147-L152`) copy values before the merged settings check. A copy failure bypasses the rule-specific error for an invalid value. This applies to Python overrides. The probe did not supply such objects through YAML.

## Evidence

The [CPU probe](override-copy-errors_code.md) ran on CPython 3.12.3 with PyYAML 6.0.3 at xDiT commit `12723f47ab8a86646e434da10334890e22cbb939`.
