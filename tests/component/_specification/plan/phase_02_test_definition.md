# Phase 02: Test definition and collection

Master index: [plan.md](../plan.md). All steps in this phase are torch-free and xfuser-free collection-time code
governed by the up-to-date [test_definition.md](../test_definition.md), with no open questions.

## Step 05: Configuration types and parameter validation

1. **Goal.** Implement the public value types `Tolerance`, `Deadlines`, `Reference`, internal validated configuration
   structures, and deep-copying/validation helpers for `harness.configuration()` parameters.
2. **Prerequisites.** Step 03.
3. **Target files.**
   1. `xDiT/tests/component/harness/config_types.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_config_types.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD10, TD100, TM10, TM50, IA50, IB10.1, IB70, IB80, HL150).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.9.3, 2.2, 4, 5.1, 6, 8.
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `Tolerance(NamedTuple)` with fields `abs: float = 1e-10` and `rel: float = 1e-10` (TM50, TM10). Validate each
      value is a finite non-negative `int` or `float` and not a `bool` (`0` is allowed).
   2. `Deadlines`: frozen dataclass with keyword-only fields `loading`, `run`, `after_run`, `cleanup`, `call`,
      `since_last_record`, each `timedelta | None = None`. Validate positive `timedelta` when set. Provide default
      deadline tables for A and B ([test_definition.md](../test_definition.md) section 6.1).
   3. `Reference`: frozen dataclass with keyword-only fields `dtype: str = "float32"`,
      `self_attention_backend: str = "sdpa_efficient"`, `cross_attention_backend: str | None = None`,
      `fidelity_check_override: Mapping[str, bool] | None = None`, `deadlines: Deadlines | None = None`. Validate
      `dtype in ("float32", "bfloat16", "float16")` and non-empty `str` backend names.
   4. Validate `components` (non-empty `Mapping` of `str -> Mapping[str, Tolerance]`; inner mapping may be empty),
      `fidelity_check_override` and `reference.fidelity_check_override` (keys must exist in `components`, values must
      be `bool`; B falls back to A's flag per key when absent).
   5. Copy all mapping parameters via `dict()` (and `copy.deepcopy()` for `overrides` values) so caller mutations
      never affect a configuration and `types.MappingProxyType` works ([test_definition.md](../test_definition.md)
      section 2.2.8).
   6. Raise `TypeError` for wrong types and `ValueError` for invalid values ([test_definition.md](../test_definition.md)
      section 1.9.3). Import no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~130.
8. **Required tests.**
   1. Defaults and validation of `Tolerance` (including `bool`, negative, `NaN`, `inf`, `0`), `Deadlines` (zero and
      negative `timedelta`, wrong type, A/B default resolution), and `Reference` (all three valid dtypes, invalid
      dtype, empty backend names, `None` cross-attention).
   2. `components` (empty outer mapping rejected, empty inner mapping accepted, non-`Tolerance` value rejected) and
      `fidelity_check_override` (unknown path rejected, non-`bool` rejected, B inheriting A's flag and overriding it
      to `False`).
   3. Isolation from caller mutations and support for `MappingProxyType`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_config_types.py`.
   2. Checklist: exact field names, keyword-only signatures, `TypeError` vs `ValueError` split, and deep-copy rules
      match [test_definition.md](../test_definition.md) sections 2.2, 4, 5.1, 6, and 8; no `torch`, `xfuser`, or
      `pytest` imports.

## Step 06: Merged xDiT settings and layer-2 forced settings

1. **Goal.** Implement YAML-entry merging, merged xDiT settings validation (TD20, TD30, HL120, HL160), and the
   layer-2 forced settings builder for instance A (TD90, `expected_flags`, `expected_fields`).
2. **Prerequisites.** Steps 01, 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/settings.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_settings.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD20, TD30, TD60, TD80, TD90, HL120, HL160).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.9.3, 3.1, 3.2.1–3.2.2;
      [instance_a.md](../instance_a.md) section 2.2.3.
5. **Open questions to ask the user before coding.** None. (Layer-3 settings for instance B are added in Step 24.)
6. **Scope and key invariants.**
   1. Resolve relative `yaml_path` against `os.getcwd()`, load entry via `harness/ci_shared.py`, reject unknown
      top-level fields (even with value `None`) in both entry and `overrides`.
   2. Merge `overrides` into a deep copy of the entry preserving `dict` key order ([test_definition.md](../test_definition.md)
      section 3.1.3): non-`args` `None` removes the field; `overrides["args"] is None` removes `args`; mapping
      `overrides["args"]` merges key by key (requiring entry `args` to be absent or a mapping, else `TypeError`;
      `None` removes key; non-`None` replaces key value as a whole).
   3. Validate merged settings ([test_definition.md](../test_definition.md) section 3.1.4): `name` is `str` passing
      `check_config_name()`; `model` is non-empty `str`; `args` keys are non-empty `str` and all nested values are
      strict JSON types (`None`, `bool`, `int`, finite `float`, `str`, `list`, `dict` with `str` keys — wrong type
      raises `TypeError`, non-finite `float` raises `ValueError`); `runner` absent or `"xdit"`; `num_gpus` absent,
      `None`, or positive `int` (not `bool`).
   4. Build instance-A settings by applying layer 2 (TD90): set `args["warmup_calls"] = 0`,
      `args["num_iterations"] = 1`, `args["use_torch_compile"] = False`, and produce `expected_flags` (using
      `build_runner_flags(model, layer2_args)`) and `expected_fields` (`["warmup_calls", "num_iterations",
      "use_torch_compile"]`). Keep an extensibility seam for Step 24 to apply layer 3 for B.
   5. Import no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~120.
8. **Required tests.**
   1. Merging: YAML + overrides, overrides-only (`yaml_path=None, entry=None`), removing top-level fields and `args`
      keys via `None`, replacing nested dicts as a whole, preserving key order, entry `args=None` with mapping
      `overrides["args"]` raising `TypeError`, unknown fields rejected even if `None`.
   2. Validation: invalid `name` type vs invalid `name` value, empty `model`, invalid `runner`, `num_gpus` (`True`,
      `0`, `-1`, `"2"`, `None`, `8`), non-JSON value types (`tuple`, `set`, object) -> `TypeError`, `NaN`/`inf` float
      in nested `args` -> `ValueError`, non-`str` key in nested `args` dict -> `TypeError`.
   3. Layer-2 builder: overrides existing `warmup_calls`/`num_iterations`/`use_torch_compile`, creates `args` when
      absent, generates expected `expected_flags` and `expected_fields` without mutating merged settings.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_settings.py`.
   2. Checklist: exact merge semantics, key order preservation, `TypeError` vs `ValueError` split, and layer-2
      `expected_flags`/`expected_fields` match [test_definition.md](../test_definition.md) sections 3.1–3.2; no
      `torch`, `xfuser`, or `pytest` imports.

## Step 07: TD70 registry, `@configuration`, and lazy `harness/__init__.py`

1. **Goal.** Implement the `harness.configuration()` decorator with all collection-time checks, the TD70 session
   registry, `pytest_generate_tests()`, and the lazy PEP 562 `harness/__init__.py`.
2. **Prerequisites.** Steps 01, 03, 05, 06.
3. **Target files.**
   1. `xDiT/tests/component/harness/test_definition.py` (suggested).
   2. `xDiT/tests/component/harness/__init__.py` (mandated by [test_definition.md](../test_definition.md) section 1.3).
   3. `xDiT/tests/component/harness_tests/test_test_definition.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD10, TD40, TD60, TD70, TD80, CP60, CP140, PI50, PI60.1,
      FD40, HL30).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.3–1.9, 2.2, 7.4;
      [instance_a.md](../instance_a.md) section 2.3.3.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 6, 11; `harness_tests.md`: 8,
      17).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `harness.configuration(*, yaml_path=None, entry=None, overrides=None, components, fidelity_check_override=None,
      deadlines=None, reference=None)` stores parameters and validates everything when applied to `cls` in the exact
      order of [test_definition.md](../test_definition.md) section 1.9.1 (1 through 8), chaining helper exceptions with
      `raise ... from` and naming module, class, and rule.
   2. Validate class rules ([test_definition.md](../test_definition.md) section 1.4): `cls` is a `type`, name starts
      with `Test`, `cls.__bases__ == (object,)`, `cls.__qualname__ == cls.__name__`, and `cls.__dict__` defines none
      of `__init__`, `__new__`, `__test__`, `test_c`, `pytest_generate_tests`, or `xdittest_*`.
   3. Validate every component path with `parse_component_path()`, validate metrics basename length with
      `metrics_file_path(".", config_name, case_id)` (FD40), then register `(config_name, module, qualname)` in the
      TD70 session registry (providing `reset_registry()` for `pytest_configure`).
   4. Attach `test_c`, `xdittest_configuration` (class-scoped fixture), `xdittest_case` (function-scoped fixture), and
      `pytest_generate_tests()` to `cls` and return `cls`. Implement `pytest_generate_tests()` in full: check
      `metafunc.module.__name__ == metafunc.cls.__module__` and `metafunc.definition.parent.name ==
      metafunc.cls.__name__` (TD70), and parametrize only `test_c` using `tstcase_id(config_name, case_id)` (PI50).
      Have `xdittest_configuration`, `xdittest_case`, and `test_c` delegate via lazy imports inside their bodies to
      runtime functions completed in Step 40 so collection never imports `torch` or `xfuser`.
   5. `harness/__init__.py` exports `configuration`, `Tolerance`, `Deadlines`, and `Reference` lazily via
      `__getattr__` (PEP 562), importing nothing at module level.
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. Every collection error in [test_definition.md](../test_definition.md) section 1.9.1 in order: wrong parameter
      types, non-class, class not starting with `Test`, inherited base class, forbidden member names (`__init__`,
      `__new__`, `__test__`, `test_c`, `pytest_generate_tests`, `xdittest_*`), nested/factory class, invalid merged
      settings, invalid B/tolerance/deadline/override params, bad config name, path syntax / `:0` last element,
      >255-byte metrics basename, duplicate config name across classes, duplicate `(module, qualname)` in one module,
      and ensuring failed registration does not pollute the registry.
   2. `pytest_generate_tests()` checks via fake `metafunc` or `pytester`: imported class in another module rejected,
      aliased class (`TestB = TestA`) rejected, other test methods on the class left unparametrized, `test_c` IDs
      match `tstcase_id()`.
   3. Subprocess import-isolation check: `import harness` loads no `harness.*`, `torch`, `xfuser`, or `pytest`;
      accessing `harness.configuration` loads no `torch` or `xfuser`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_test_definition.py`.
   2. Checklist: exact validation order of [test_definition.md](../test_definition.md) section 1.9.1; `raise ... from`
      chaining with module/class/rule; `harness/__init__.py` passes subprocess zero-import check; other class members
      (helpers, other tests, `pytestmark`) remain permitted.
