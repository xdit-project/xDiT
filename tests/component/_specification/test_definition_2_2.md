# Test definition

See [test_definition.md](test_definition.md)

## 2. The configuration call

See [test_definition.md](test_definition.md)

### 2.2 Parameters

The configuration call is `harness.configuration(*, yaml_path=None, entry=None, overrides=None, components,
fidelity_check_override=None, deadlines=None, reference=None)`. All parameters are keyword-only.

1. `yaml_path`: a `str`, an `os.PathLike` or `None`. The path of a CI benchmark YAML file ([requirements_TD.md](requirements_TD.md): TD20). The decorator
   resolves a relative path from `os.getcwd()` when it runs, that is during collection. The example in [test_definition_2_1.md](test_definition_2_1.md): 2.1 gives the absolute path of the CI file on the development machine.
2. `entry`: a `str` or `None`. The `name` of one entry in the YAML file (TD20).
3. `overrides`: a mapping with the structure of a YAML entry, or `None`. `None` has the effect of an empty mapping. The
   overrides change the entry (TD30, [test_definition_3_1.md](test_definition_3_1.md): 3.1).
4. `components`: a mapping from a component path to the tolerances of its outputs ([requirements_TM.md](requirements_TM.md): TM50, test_definition.md: 5). It is required and
   must not be empty. Each key is one case ([requirements_CP.md](requirements_CP.md): CP20). The order of the keys is the order of the cases, and the order in
   which the ranks check the paths (CP80.5). A Python dictionary literal that repeats a key keeps only the last value,
   without an error. The harness cannot detect this.
5. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None`. `None` has the effect of an empty
   mapping. The fidelity check override flags of A ([test_definition_8.md](test_definition_8.md): 8).
6. `deadlines`: a `harness.Deadlines` or `None`. `None` has the effect of `harness.Deadlines()`. The deadlines of A ([test_definition_6.md](test_definition_6.md): 6).
7. `reference`: a `harness.Reference` or `None`. `None` has the effect of `harness.Reference()`. The parameters of B ([test_definition_4.md](test_definition_4.md): 4).
8. **Copies.** A mapping parameter is a `collections.abc.Mapping`. The decorator keeps no reference to a mutable value
   of a parameter. It converts these mappings to `dict` objects with `dict()`: `overrides`, `overrides["args"]` if it
   is a mapping, `components` and each of its values, `fidelity_check_override` and
   `reference.fidelity_check_override`. The merge copies the values of `overrides["args"]` and the other values of
   `overrides` ([test_definition_3_1.md](test_definition_3_1.md): 3.1.4.7). The values of the other mappings are immutable (`harness.Tolerance` and `bool`),
   so they need no copy.
   1. Reason for the copies: configurations share plain Python values ([requirements_UC.md](requirements_UC.md): UC4). A configuration must not change a shared
      value, and a later change of a shared value must not change a configuration. A frozen `harness.Reference` does
      not freeze the mapping in its field.
   2. Reason for `dict()`: it accepts each mapping, for example a `types.MappingProxyType`, which `copy.deepcopy` cannot copy.

The configuration call has no `name` parameter. The configuration name is the `name` field of the merged xDiT settings
(TD60, [test_definition_7.md](test_definition_7.md): 7).
