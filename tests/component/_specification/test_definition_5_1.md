# Test definition

See [test_definition.md](test_definition.md)

## 5. Tolerances and output names

See [test_definition.md](test_definition.md)

### 5.1 Rules

1. `components` maps each component path to a mapping from an output name to a `harness.Tolerance` ([requirements_TM.md](requirements_TM.md): TM50).
   [component_paths.md](component_paths.md) describes the component paths.
2. Every output of the component must have a key in the mapping of its path, also an output that is not a tensor
   (TM20). An output without a key, and a key that names no output, fail the test ([requirements_PM.md](requirements_PM.md): PM50). The test function checks the
   names for each call when it loads the outputs of A and of B. The message lists, for each call, the outputs without
   a key and the keys without an output (TM20). [checks.md](checks.md) describes the check.
3. `harness.Tolerance` is a `typing.NamedTuple` with two fields (TM50):
   1. `abs`: the tolerance of the maximum absolute deviation (TM10.1);
   2. `rel`: the tolerance of the relative L2 deviation (TM10.2).

   The default of each field is `1e-10` (TM10). This value is so small that a new case usually fails. The user then
   sets the tolerances from the metrics that the test reports (TM30, [requirements_UC.md](requirements_UC.md): UC6).
4. A tolerance value is a finite `int` or `float` that is not negative and not a `bool`. Reason: a NaN tolerance makes
   every check fail ([requirements_HL.md](requirements_HL.md): HL150), and an infinite tolerance turns off the assertion of TM10. A metric passes only if it is
   strictly below its tolerance (TM70), so a tolerance of 0 never passes. The harness does not reject it, and the user
   is responsible.
5. One `Tolerance` applies to all ranks and all calls of the case. The test function checks each rank and each call
   separately (TM10, TM30).
6. The leaves of an output use the tolerance as follows (TM10):
   1. a tensor, a NumPy array, a PIL image or a Python `float`: the maximum absolute deviation and the relative L2 deviation are checked against
      the tolerance, and the cosine similarity is reported without a check. A `float` is compared as a 0-dimensional
      floating-point tensor, and an array or an image as a tensor with the same values;
   2. an `int`, a `bool`, a `str` or `None`: the values must be equal. The harness does not use the `Tolerance` of such
      an output, but the key is still required (item: 5.1.2).
7. Checks during collection: `components` is a non-empty mapping with `str` keys. Each value is a mapping with `str`
   keys and `harness.Tolerance` values. A value can be an empty mapping, because a component that returns an empty
   container has no outputs. The decorator does not check the syntax of the output names. A name that names no output
   fails the test (item: 5.1.2).
