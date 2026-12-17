# Test definition

This document describes how a test module defines its configurations: the configuration classes, the configuration
call and its parameters, the merged xDiT settings and the command-line flags, the forced settings, the parameters of
B, the output names and tolerances, the deadlines, the configuration name, the fidelity check override flags, and the
errors during collection.

## 1. Test modules and configuration classes

1. A test module covers many or all configurations of one xDiT model (UC4, PI60.1). This is a convention. The harness
   does not check it.
2. Test modules go directly into `xDiT/tests/component/`, as `test_c_<model>.py`. Reason: `tests/` and
   `tests/component/` have no `__init__.py`, so pytest imports a test module by its basename. A session that collects
   two test modules with the same basename stops with an error
   ([pathlib.py:597-610](../../../../../venv/lib/python3.12/site-packages/_pytest/pathlib.py#L597-L610)), and test
   modules such as [test_wan.py](../../unit/model_executor/runner_models/test_wan.py) already exist.
3. The harness package goes into `xDiT/tests/component/harness/`. `harness/__init__.py` exports its public names
   lazily (a PEP 562 module `__getattr__`), and imports no harness module, no torch, no xfuser and no pytest at module
   level ([instance_a.md](instance_a.md), section 2.3.3).
   1. **How the package becomes importable.** The first statements of `xDiT/tests/component/conftest.py`, at module
      level, import the module `harness/pythonpath.py` and call its function `inject_self_to_pythonpath()` (section
      1.3.2). Then the conftest sets `collect_ignore = ["harness", "_prototypes"]` (section 1.3.5 and
      [prototype_changes_new.md](prototype_changes_new.md)). pytest puts the directory of each `conftest.py` that it
      loads on `sys.path`, so the conftest and the test modules can import `harness`
      ([pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md), fact 2). In a session of the
      component tests, pytest loads this conftest before it imports a test module
      ([pytest-conftest-scope.md](_facts/pytest-conftest-scope.md), fact 1), so the helper runs before a test or a
      fixture starts a child process. A session that uses `harness/pytest.ini` ([harness_tests.md](harness_tests.md),
      section 3.1) does not load this conftest; `harness/conftest.py` calls the helper there (section 3.2 of that file).
   2. **The helper** `inject_self_to_pythonpath() -> str`. The module `harness/pythonpath.py` imports only `os`.
      1. The root is the parent directory of the package directory, from `os.path.abspath` of the path of the package. The helper does not resolve symbolic links. Reason: the root is then the path through which the process that calls the helper imported the package, also through a symbolic link. Thus its child processes import the package under the same paths, and an absolute first entry of `PYTHONPATH` through which the process imported the package counts as the root ([symlinked-cwd-import-paths.md](_facts/symlinked-cwd-import-paths.md)).
      2. If `PYTHONPATH` is unset or empty, the helper sets it to the root alone. Reason: an empty entry puts the
         working directory of each child process on `sys.path`
         ([pythonpath-child-processes.md](_facts/pythonpath-child-processes.md), fact 1).
      3. If the first entry of `PYTHONPATH` is an absolute path that is equal to the root after `os.path.normpath`,
         the helper changes nothing. Otherwise it puts the root first: the root, `os.pathsep` and the old value,
         unchanged. Reasons:
         1. A child process imports `harness` from the first entry that contains a package `harness`. Thus only the
            first position makes the children import the same copy of the package as the pytest process
            ([pythonpath-order-and-isolated.md](_facts/pythonpath-order-and-isolated.md), fact 1). A second entry
            of the root does no harm.
         2. A relative entry does not count, because each child process resolves it against its own working
            directory.
      4. The helper is idempotent. It changes only `os.environ`, not `sys.path`, and it returns the root.
   3. **Child processes.** Each process that the pytest process starts, directly or through other processes, inherits
      `PYTHONPATH` and thus imports `harness` from the root: the supervisor of `run_in_pty()` that starts the launcher
      ([processes.md](processes.md), section 1.2), the launcher, torchrun, the ranks, and the child processes and the
      `pytester` sessions of the tests
      ([pythonpath-child-processes.md](_facts/pythonpath-child-processes.md), facts 2-4).
      1. The supervisor imports only the standard library. Thus it also works when it is started with `python -I`, as
         in the prototype. `-I` keeps `PYTHONPATH` in `os.environ`
         ([pythonpath-order-and-isolated.md](_facts/pythonpath-order-and-isolated.md), fact 2).
      2. Each environment that the harness builds for a child process starts from `os.environ`.
      3. The launcher has no code for `PYTHONPATH` ([instance_a.md](instance_a.md), section 2.2.5).
   4. **Commands.** In version 1, a pytest command of the component tests starts in `xDiT/tests/component/` and needs
      no extra options. [harness_tests.md](harness_tests.md), sections 3 and 4, gives the commands of the harness
      tests and of the scripts that a user starts by hand.
   5. **Collection.** pytest does not collect `harness/` or its subdirectories:
      1. `collect_ignore` (section 1.3.1) removes `harness/` from the collection of the directory `xDiT/tests/component`
         and of its parent directories. It does not remove an explicit path below `harness/`
         ([pytest-conftest-scope.md](_facts/pytest-conftest-scope.md), fact 6).
      2. No module below `harness/`, other than the test modules of `harness/harness_tests/`, has a name that matches
         `test_*.py` or `*_test.py`. Reason: pytest collects such a module as a test module when a command names
         `harness/` or a directory below it
         ([pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md), fact 3 and consequence 2).
   6. **Module names.** No module or subpackage of `harness` has the name of a public name that `harness/__init__.py`
      exports lazily. Reason: after the import of such a submodule, the attribute of the package is the submodule,
      and the module `__getattr__` does not run for that name. The decorator `harness.configuration()` is in
      `harness/config_decorator.py`. A test module uses `import harness` with `@harness.configuration(...)`, or
      `from harness import configuration`.
4. **Configuration class.** Each configuration is one class of the test module with one call of the decorator
   `harness.configuration()`: the configuration call (TD10, section 2). The decorated object must be a class. The class
   must follow these rules:
   1. Its name starts with `Test` (TD10). With its default `python_classes` value, pytest collects only such classes
      ([python.py:94-97](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L94-L97), pytest 9.0.3).
   2. Its only base class is `object`.
   3. Its body does not define these names: `__init__`, `__new__`, `__test__`, `test_c`,
      `pytest_generate_tests`, and the names that start with `xdittest_`. The decorator checks the keys of
      `cls.__dict__`. Reasons:
      1. pytest does not collect a class that defines `__init__` or `__new__`, and it shows only a warning
         ([python.py:759-776](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L759-L776)). It skips
         a class with a false `__test__` without a warning
         ([python.py:757-758](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L757-L758)). Thus all
         cases of the configuration would disappear without an error.
      2. The decorator adds `test_c`, `pytest_generate_tests()` and the members whose names start with
         `xdittest_` (item 5), and it would replace a member of the user with the same name. The prefix `xdittest_` is
         reserved for the harness, so that a later version of the harness can add members without a conflict with the
         members of the user.

      The class can define all other members, for example helper methods, class attributes, other test functions,
      fixtures and `pytestmark`. The harness does not check them, and the user is responsible for their effects.
      Example: the check reads the names of the members, not the names of the fixtures, so a member that defines a
      fixture with `@pytest.fixture(name="xdittest_case")` passes the check.
   4. It is defined at the top level of the test module: `cls.__qualname__` is equal to `cls.__name__`. Thus a class
      that a function makes, or a class in another class, is an error. Reasons:
      1. All classes that one function makes have the same qualified name, so the check of section 7.4.2 cannot
         tell them apart.
      2. pytest collects a class in another class with a node ID that contains the outer class, which differs from the
         node ID of PI50.

   Reason for item 2: the check of item 3 reads only `cls.__dict__`, which does not contain inherited members. pytest
   reads `__init__`, `__new__` and `__test__` with `getattr()`, so it also finds inherited values
   ([python.py:757](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L757-L757),
   [python.py:851-862](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L851-L862)).
5. **Members that the decorator adds** (TD10). The decorator adds these members to the class and returns the same
   class:
   1. the test function `test_c`;
   2. the configuration fixture `xdittest_configuration`, with class scope (TD40);
   3. the case fixture `xdittest_case`, with function scope (TD40);
   4. the hook `pytest_generate_tests()`. pytest calls the hook of a class for each test function of the class
      ([python.py:473-474](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L473-L474)). The hook
      gives `test_c` one case for each component path (PI60.1). It does not parametrize the other test
      functions of the class (item 4.3).

   [pytest_integration.md](pytest_integration.md) describes what these members do. The node ID of a case is
   `<module path>::<class name>::test_c[<test case ID>]` (PI50).
6. **Generic tests** (HL30). The members of item 5 are the same for every configuration, so the tests do not depend on
   the details of a configuration. Configurations can share settings through plain Python values (UC4), for example
   one dictionary of components. The decorator copies these values (section 2.2.8).
   1. PI50 permits only the parametrization that the hook of item 5.4 makes. These can add another parametrization to
      `test_c`:
      1. a `parametrize` marker on a configuration class or in a module-level `pytestmark`;
      2. a `pytest_generate_tests()` hook of the test module, of a `conftest.py` or of a plugin;
      3. a fixture with `params=` in the fixture closure of `test_c`, for example an `autouse` fixture or a
         fixture that a `usefixtures` marker names. The fixture can be a member of the configuration class (item 4.3),
         of the test module or of a `conftest.py`.

      pytest checks each parametrized name of a test function against the fixture closure of that function (its
      arguments, the fixtures that these request, the `autouse` fixtures and the fixtures that a `usefixtures` marker
      names), and raises a collection error for a name that is not in it
      ([python.py:1515-1533](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L1515-L1533)). The
      decorator defines the arguments of `test_c`, so only the name of a fixture in its fixture closure can be
      parametrized. A `parametrize` marker on the configuration class applies to every test function of the class,
      also to `test_c`
      ([python.py:121-123](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L121-L123)). A direct
      parametrization (not `indirect`) of the name of a fixture of item 5, for example `xdittest_configuration`,
      replaces that fixture without an error
      ([python.py:1362-1380](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L1362-L1380)), so the
      configuration fixture does not run. In all these cases, the test case IDs differ from PI50. The harness does not
      check them, and the user is responsible.
7. The definition is in Python (TD10).
8. **Collection.** The decorator runs when pytest imports the test module. It makes the configuration from the
   parameters of the configuration call. It builds no model, does not import the xDiT runtime and starts no GPU work.
9. **Errors during collection.**
   1. `harness.configuration(...)` only stores its parameters and returns the decorator. The decorator checks these
      rules when it gets the class, so that each message can name the class. It checks them in this order and stops at
      the first error:
      1. the parameters of the configuration call and their types (section 2.2);
      2. the rules of the configuration class (item 4);
      3. the merged xDiT settings: TD20, TD30, HL120 and HL160 (section 3.1). Among them: `name` is present,
         otherwise `ValueError`, and it is a `str`, otherwise `TypeError` (section 3.1.4.1);
      4. the parameters of B (section 4), the tolerances (section 5.1), the deadlines (section 6) and the fidelity
         check override flags (section 8);
      5. the configuration name (TD80, section 7.3): the decorator calls `check_config_name()` of Appendix A, and it
         chains the error of this function (section 1.9.3.2);
      6. the path errors that need no model: a path that breaks the syntax of CP30 or of CP50, and a call number that
         is not a non-negative integer or the call number 0 on the last element (CP60, CP140).
         [component_paths.md](component_paths.md), section 2, gives the rules;
      7. the length of the basename of each metrics file (FD40). The decorator calls
         `metrics_file_path(".", <configuration name>, <case identifier>)` of
         [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). The basename
         does not depend on the root directory, so any root gives the same check;
      8. the unique names (TD70, sections 7.4.1 and 7.4.2). This check comes last, because it registers the
         configuration, and the registry must hold only configurations that passed all other checks.
   2. `pytest_generate_tests()` checks that pytest collects the class in the module that defines it, and under its own
      name (TD70, section 7.4.3).
   3. A value of a wrong type raises `TypeError`. Every other error raises `ValueError`. The message names the module,
      the class and the rule.
      1. The decorator checks the type of a value before it uses the value. Example: `check_config_name()` of
         Appendix A raises `ValueError` also for a name that is not a `str`, so the decorator checks the type of `name`
         first.
      2. If a function that the decorator calls raises the error, for example a function of Appendix A, `open()` or
         `yaml.safe_load()`, the decorator raises a new exception with this information, chained with
         `raise ... from`.
      3. Python itself raises the `TypeError` for a missing or an unknown parameter of `harness.configuration()`. This
         message does not name the class.
      4. A `bool` where a rule says "not a `bool`" is a value of a wrong type, so it raises `TypeError`. A value of the
         right type outside its permitted range raises `ValueError`.
      5. For a `TypeError` of the entry helper (section 3.1.1.3), the decorator raises a new `TypeError`, chained
         (section 1.9.3.2). For each other `Exception` of the helper or of the read of the file (for example
         `ValueError`, `OSError`, `UnicodeDecodeError` or `yaml.YAMLError`), it raises a new `ValueError`, chained.
   4. An error in the decorator stops the import of the test module, so pytest collects no configuration of that
      module. An error in `pytest_generate_tests()` stops the collection of one configuration class.
   5. With an error during collection, pytest by default runs no test of the session
      ([main.py:386-389](../../../../../venv/lib/python3.12/site-packages/_pytest/main.py#L386-L389), pytest 9.0.3). The
      option `--continue-on-collection-errors` changes this.
      1. The benefit: the user sees the error at once, before any GPU run.
      2. The cost: one wrong configuration stops all configurations of the session until the user corrects it.
   6. The launcher finds the errors of the flags: it parses all flags before the ranks start, and an error ends it
      with a nonzero exit code (TD140, section 3.1.7). The ranks find the other errors, for example a path error that
      needs a model (CP140).

## 2. The configuration call

### 2.1 Example

This test module defines the configurations of [index.md](index.md), section 2.2.3. The two configurations share their
settings through plain Python values (section 1.6).

```python
from datetime import timedelta

import harness

WAN22_YAML = "/app/.ci/benchmark_configs/wan2_2.yaml"
FEW_STEPS = {"args": {"num_inference_steps": 5}}
COMPONENTS = {
    "pipe.transformer": {"[0]": harness.Tolerance(abs=0.5, rel=0.05)},
    "pipe.transformer.blocks[0]": {"": harness.Tolerance()},
    "pipe.transformer_2:5": {"[0]": harness.Tolerance()},
    "pipe.vae.decode": {"[0]": harness.Tolerance()},
}


@harness.configuration(
    yaml_path=WAN22_YAML,
    entry="wan2_2.default.gfx950",
    overrides=FEW_STEPS,
    components=COMPONENTS,
)
class TestWan22Default:
    """Wan2.2 I2V A14B with bf16 attention."""


@harness.configuration(
    yaml_path=WAN22_YAML,
    entry="wan2_2.quantgemm_quantattn.gfx950",
    overrides=FEW_STEPS,
    components=COMPONENTS,
    fidelity_check_override={"pipe.vae.decode": True},
    deadlines=harness.Deadlines(run=timedelta(minutes=15)),
    reference=harness.Reference(fidelity_check_override={"pipe.vae.decode": False}),
)
class TestWan22QuantGemmQuantAttn:
    """Wan2.2 I2V A14B with quantized GEMMs and quantized attention."""
```

1. The tolerances, the fidelity check override flags and the deadline only show the syntax. They are not tuned values.
2. `pipe.transformer_2:5` selects the fifth call of `transformer_2`. With 5 steps, `transformer_2` has 6 calls
   (section 3.3).
3. The output names of the transformers and of the block follow section 5.2.4. The pipeline calls
   `self.vae.decode(latents, return_dict=False)[0]`
   ([pipeline_wan_i2v.py:272](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L272-L272)), and diffusers
   then returns `(decoded,)`
   ([autoencoder_kl_wan.py:1239-1240](../../../../external/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_wan.py#L1239-L1240),
   diffusers 0.41.0.dev0). Thus the output name of `pipe.vae.decode` is `[0]`. The parallel VAE of these
   configurations does not change this: DistVAE replaces only `vae.decoder`
   ([parallel.py:281](../../../../external/DistVAE/distvae/vae/parallel.py#L281-L281)), and the wrappers that xDiT
   puts on `vae.decode` return the value of the original method
   ([vae_manager.py:174-184](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L174-L184),
   [vae_manager.py:357-377](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L357-L377)).

### 2.2 Parameters

The configuration call is `harness.configuration(*, yaml_path=None, entry=None, overrides=None, components,
fidelity_check_override=None, deadlines=None, reference=None)`. All parameters are keyword-only.

1. `yaml_path`: a `str`, an `os.PathLike` or `None`. The path of a CI benchmark YAML file (TD20). The decorator
   resolves a relative path from `os.getcwd()` when it runs, that is during collection. The example in section 2.1
   gives the absolute path of the CI file on the development machine.
2. `entry`: a `str` or `None`. The `name` of one entry in the YAML file (TD20).
3. `overrides`: a mapping with the structure of a YAML entry, or `None`. `None` has the effect of an empty mapping. The
   overrides change the entry (TD30, section 3.1).
4. `components`: a mapping from a component path to the tolerances of its outputs (TM50, section 5). It is required and
   must not be empty. Each key is one case (CP20). The order of the keys is the order of the cases, and the order in
   which the ranks check the paths (CP80.5). A Python dictionary literal that repeats a key keeps only the last value,
   without an error. The harness cannot detect this.
5. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None`. `None` has the effect of an empty
   mapping. The fidelity check override flags of A (section 8).
6. `deadlines`: a `harness.Deadlines` or `None`. `None` has the effect of `harness.Deadlines()`. The deadlines of A
   (section 6).
7. `reference`: a `harness.Reference` or `None`. `None` has the effect of `harness.Reference()`. The parameters of B
   (section 4).
8. **Copies.** A mapping parameter is a `collections.abc.Mapping`. The decorator keeps no reference to a mutable value
   of a parameter. It converts these mappings to `dict` objects with `dict()`: `overrides`, `overrides["args"]` if it
   is a mapping, `components` and each of its values, `fidelity_check_override` and
   `reference.fidelity_check_override`. It copies the values of `overrides["args"]`, and the other values of
   `overrides`, with `copy.deepcopy`. The values of the other mappings are immutable (`harness.Tolerance` and `bool`),
   so they need no copy.
   1. Reason for the copies: configurations share plain Python values (UC4). A configuration must not change a shared
      value, and a later change of a shared value must not change a configuration. A frozen `harness.Reference` does
      not freeze the mapping in its field.
   2. Reason for `dict()`: `copy.deepcopy` cannot copy some mappings, for example a `types.MappingProxyType`.

The configuration call has no `name` parameter. The configuration name is the `name` field of the merged xDiT settings
(TD60, section 7).

## 3. xDiT settings

### 3.1 The merged xDiT settings

1. **The entry** (TD20). A helper gives the entry from `yaml_path` and `entry`.
   1. If both are `None`, the entry is an empty mapping. The merged xDiT settings then come from `overrides` only.
   2. If both are set, the helper reads the file with `yaml.safe_load` and goes through the items of the top-level
      list ([run.py:617-623](../../../../.ci/run.py#L617-L623)). An item that is not a mapping has no `name`; the
      helper does not select it and does not check it ([future_work/ci_refactoring.md](future_work/ci_refactoring.md),
      section 1.5.2). CI raises `TypeError` for such an item. The helper returns one entry whose `name` is equal to
      `entry`, as `_filter_experiments_by_name()` of CI selects entries
      ([run.py:201-208](../../../../.ci/run.py#L201-L208)). If several entries have this name, the helper may return
      any of them. The user is responsible for unique entry names in a YAML file. The helper does not check the other
      entries of the file. **Shared with CI**
      ([future_work/ci_refactoring.md](future_work/ci_refactoring.md), sections 2.2 and 2.3).
   3. These are errors, each with its exception class:
      1. only one of `yaml_path` and `entry` is set: `ValueError`;
      2. the file cannot be read, cannot be decoded, or is not valid YAML: the exception of the read, which the
         decorator turns into a chained `ValueError` (section 1.9.3.5);
      3. the top level is not a list: `TypeError`;
      4. no mapping in the list has the `name` `entry`: `ValueError`.
2. **Fields** (TD30). The permitted fields of the entry and of `overrides` are the fields of the `Experiment` class of
   CI ([run.py:84-93](../../../../.ci/run.py#L84-L93)): `name`, `tags`, `runner`, `model`, `args`, `entrypoint`,
   `num_gpus` and `revision`. Another field in the entry or in `overrides` is an error, also with the value `None`. CI
   also rejects other fields of an entry, because `Experiment(**bench)`
   ([run.py:622](../../../../.ci/run.py#L622-L622)) raises `TypeError`. The harness keeps its own copy of this set of
   field names. **Shared with CI** ([future_work/ci_refactoring.md](future_work/ci_refactoring.md), section 2.1).
3. **Merge** (TD30). The merged xDiT settings are `dict` objects: a deep copy (`copy.deepcopy`) of the entry, changed
   by the copy of `overrides` (section 2.2.8):
   1. `overrides` must be a mapping.
   2. Each field of `overrides` other than `args` replaces the field of the entry. The value `None` removes the field.
   3. `overrides["args"]` with the value `None` removes the field `args`. A mapping is merged key by key into the
      `args` of the entry, or into an empty mapping if the entry has no `args`. The `args` of the entry must then be
      absent or a mapping. Another value, also `None`, is a `TypeError`. A key with the value `None` is removed. Any
      other value replaces the value of the key as a whole, also a nested mapping. Another type of
      `overrides["args"]` is an error.
   4. The merge keeps the key order of a `dict` update: a replaced key keeps its position, and a new key goes to the
      end. Reason: the flags follow the order of `args` (item 6), and argparse keeps the last of two spellings of one
      flag (section 3.2.4).
4. **Checks of the merged xDiT settings.**
   1. `name` is required and is a `str`. The decorator checks TD80 (section 7.3) at section 1.9.1.5.
   2. `model` is required and is a non-empty `str`.
   3. `args` is optional. If it is present, it is a mapping whose keys are non-empty strings. Each value, also each
      value in a list or in a `dict`, is `None`, a `bool`, an `int`, a finite `float` (`math.isfinite`), a `str`, a
      `list` or a `dict` with `str` keys. Another type is a `TypeError`, and a non-finite `float` is a `ValueError`.
      A value that contains itself, for example through a YAML alias, is a `ValueError`, as in `json.dumps` (User's
      decision; [yaml-cyclic-alias-values.md](_facts/yaml-cyclic-alias-values.md)). Reason: the settings go from the
      configuration fixture to the launcher, and the flags go from the launcher to the ranks, as strict JSON
      (`allow_nan=False`, HL160), and strict JSON keeps only these types and finite floats, and no cycles (User's
      decision). All entries of the CI benchmark files follow this rule.
   4. `runner` is absent or `"xdit"`. Reason: the harness runs only the xDiT runner (HL20).
   5. `num_gpus` is absent, `None`, or a positive `int` that is not a `bool` (HL120). `None` means that the field is not
      set.
   6. The harness does not check the meaning of `tags`, `entrypoint` and `revision`. If such a field is present, its
      value follows the rules of item 4.3 for a value of `args`: another type is a `TypeError`, and a non-finite `float`
      and a value that contains itself are a `ValueError`. Reason: the xDiT settings go to the launcher as strict JSON (HL160), and `yaml.safe_load()`
      can give values that strict JSON rejects or changes, for example an unquoted date
      ([yaml-values-strict-json.md](_facts/yaml-values-strict-json.md)). All entries of the CI benchmark files follow
      this rule.
5. **Use of the fields.**
   1. `name`: the configuration name (section 7).
   2. `model`: the flag `--model` (item 6).
   3. `args`: the other flags (item 6).
   4. `runner`: only the check of item 4.4.
   5. `num_gpus`: the option `--nproc_per_node=<num_gpus>`, which the launcher puts before the flags of item 6, as CI
      gives this field to `xdit` ([run.py:544-545](../../../../.ci/run.py#L544-L545)). The launcher gets N from the
      flags as `xdit` does (HL120, item 6.4). [processes.md](processes.md) describes how. **Shared with CI**
      ([future_work/ci_refactoring.md](future_work/ci_refactoring.md), section 2.5).
   6. `tags`: no effect in version 1. The item "Hardware tags" of [future_work/index.md](future_work/index.md)
      describes a future use.
   7. `revision` and `entrypoint`: no effect. CI uses `revision` only to download the model
      ([run.py:257-263](../../../../.ci/run.py#L257-L263), [run.py:672-676](../../../../.ci/run.py#L672-L676)), and it
      does not use `entrypoint` with the `xdit` runner ([run.py:540-542](../../../../.ci/run.py#L540-L542)).
6. **Flags** (TD50). The launcher builds the command-line flags from the xDiT settings of the instance (section 3.2)
   with the rules of CI ([run.py:581-606](../../../../.ci/run.py#L581-L606)). **Shared with CI**
   ([future_work/ci_refactoring.md](future_work/ci_refactoring.md), section 2.4).
   1. `--model <model>` is the first flag. Only the option `--nproc_per_node` of item 5.5 comes before it.
   2. Then each key of `args`, in the order of `args`, gives the flag `--<key>` as follows:
      1. a `bool`: `True` gives the flag alone, and `False` gives nothing. Thus the value `False` in
         `overrides["args"]` removes a boolean flag of the entry;
      2. a `list`: the flag followed by `str(item)` for each item. An empty list gives nothing;
      3. a `dict`: the flag followed by one `json.dumps(value)` string. An empty `dict` gives nothing;
      4. any other value: the flag followed by `str(value)`. A `None` that stays in `args` gives `--<key> None`, as in
         CI. This is possible only from the YAML entry, because `None` in `overrides["args"]` removes the key.
   3. The harness does not add `--output-directory`, which CI adds outside the flags of the entry
      ([run.py:689](../../../../.ci/run.py#L689-L689)). xDiT writes into this directory only when it saves outputs,
      timings or profiles
      ([base_model.py:1634-1661](../../../xfuser/model_executor/models/runner_models/base_model.py#L1634-L1661)), and the
      ranks of the harness do not call these savers. The determinism check of the run loop also saves outputs, but only
      from the second iteration on
      ([base_model.py:1411-1429](../../../xfuser/model_executor/models/runner_models/base_model.py#L1411-L1429)), and
      TD90 forces one iteration. The model constructor creates the directory
      ([base_model.py:462](../../../xfuser/model_executor/models/runner_models/base_model.py#L462-L462)). The default
      `.` exists already.
   4. The launcher takes the torchrun options out of the flags as `xdit` does and gives them to torchrun (HL120). The
      ranks get only the other flags. [processes.md](processes.md) describes these steps.
7. **Parse** (TD50). The rank parses the flags that the launcher gives it (item 6.4) with the parser of the xDiT
   runner: `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`, as
   `xfuser.runner.main()` does
   ([runner.py:198-199](../../../xfuser/runner.py#L198-L199)). The launcher parses all flags first, as `xdit` does
   (HL120). Its parser has all options of the parser of the rank ([cli.py:93-111](../../../xfuser/cli.py#L93-L111)),
   so a flag error ends the launcher before a rank starts (TD140). If the parser of the rank still finds an error, it
   ends the rank, so the instance ends as a crash (IA80). [instance_a.md](instance_a.md) describes the rank.

### 3.2 The xDiT settings of an instance

The configuration fixture makes the xDiT settings of each instance from the merged xDiT settings (TD40). Layers 2
and 3 change `args` with the key order of a `dict` update, as the merge does (section 3.1.3.4): a key that `args`
already has keeps its position, and a new key goes to the end. The fixture applies these layers in this order:

1. the merged xDiT settings (section 3.1);
2. the forced settings (TD90), in A and in B: in `args`, `warmup_calls` is `0`, `num_iterations` is `1` and
   `use_torch_compile` is `False`. These values replace the values of the merged xDiT settings. If the settings have no
   `args`, this layer adds it. `False` gives no flag (section 3.1.6), so the parser keeps its default for `use_torch_compile`, which is off
   ([args.py:1100-1104](../../../xfuser/config/args.py#L1100-L1104));
3. the settings of B, in B only (IB10, IB70, IB80). [instance_b.md](instance_b.md) lists them. For the attention
   backends, `attention_backend` is the self-attention backend of B, and `cross_attention_backend` is the
   cross-attention backend of B if the user set it (section 4). If the user did not set it, B removes the key
   `cross_attention_backend` from `args` (IB80).

Then:

4. **Check after the parse.** The xDiT parser also accepts other spellings of a flag: `-` in place of `_`
   ([args.py:40-52](../../../xfuser/config/args.py#L40-L52)), and a unique prefix of a flag (the argparse option
   `allow_abbrev`, which is on by default). Thus an `args` key such as `use-torch-compile: true` can keep a setting of
   layer 2 from taking effect, and a key such as `cross-attention-backend: aiter_bf16` can give B the cross-attention
   backend of A. After the parse, the rank checks each setting that layers 2 and 3 set or remove:
   1. in A and in B: `warmup_calls` is `0`, `num_iterations` is `1` and `use_torch_compile` is `False`;
   2. in B: `attention_backend` is the self-attention backend of B, and `cross_attention_backend` is the
      cross-attention backend of B, or `None` if the user did not set it. `None` is the default of the parser
      ([args.py:1110-1115](../../../xfuser/config/args.py#L1110-L1115));
   3. in B: the other settings of layer 3 that [instance_b.md](instance_b.md) lists.

   If a value differs, the rank writes the instance-level record `status=UNSUPPORTED reason=<the setting>` and exits
   (RL40). The rank compares the parse of its flags with a parse of the flags of only the settings of layers 2 and 3,
   which the configuration fixture gives in the rank input. [instance_a.md](instance_a.md), sections 2.2 and 3.4,
   describes this check.
5. **Effect of the forced settings.** The run loop of the xDiT runner runs the pipeline code of the runner once for
   each warmup call
   ([base_model.py:1449-1453](../../../xfuser/model_executor/models/runner_models/base_model.py#L1449-L1453)) and once
   for each iteration
   ([base_model.py:1472-1481](../../../xfuser/model_executor/models/runner_models/base_model.py#L1472-L1481)). With
   `use_torch_compile` off, the runner runs neither the compile warmup during the initialization
   ([base_model.py:597-600](../../../xfuser/model_executor/models/runner_models/base_model.py#L597-L600)) nor the
   warmup that captures CUDA graphs
   ([base_model.py:1540-1541](../../../xfuser/model_executor/models/runner_models/base_model.py#L1540-L1541)). Thus the
   run loop runs the pipeline code once. The pipeline code of the runner can still call a pipeline or a component
   several times. The counters count every call (CP80.4, CP110). Note that in `phase=loading`, enabling
   `--use_fp8_comms` without `--fp8_comms_scale` causes `xFuserModel.initialize()`
   ([base_model.py:554-563](../../../xfuser/model_executor/models/runner_models/base_model.py#L554-L563)) to execute a
   full eager calibration pass before `phase=run`; such configurations may need `--fp8_comms_scale` or an increased
   `Deadlines.loading` override ([instance_a.md](instance_a.md), section 4.2).

### 3.3 The step override of the configurations of index.md section 2.2.3

This section explains the override `num_inference_steps: 5` of the configurations of [index.md](index.md), section
2.2.3. The numbers are specific to the Wan2.2 I2V A14B model. Another model can need another value, but the method is
the same.

1. Both entries set `num_inference_steps` 40
   ([wan2_2.yaml:23-39](../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39),
   [wan2_2.yaml:211-229](../../../../.ci/benchmark_configs/wan2_2.yaml#L211-L229)). The override
   `overrides={"args": {"num_inference_steps": 5}}` keeps the run time of A and B low.
2. The checkpoint sets `boundary_ratio` 0.9 in its `model_index.json`, and its scheduler has 1000 training timesteps.
   The boundary timestep is thus 900
   ([pipeline_wan_i2v.py:173-176](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L173-L176)). The
   pipeline calls `transformer` for the steps with `t >= 900` and `transformer_2` for the other steps
   ([pipeline_wan_i2v.py:185-192](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L185-L192)).
3. With 5 steps, `transformer` gets 2 steps and `transformer_2` gets 3 steps. This is true for the flow shift 3 of the
   scheduler configuration of the checkpoint, and for the flow shift 5 that the runner sets by default
   ([wan.py:209](../../../xfuser/model_executor/models/runner_models/wan.py#L209-L209),
   [wan.py:257](../../../xfuser/model_executor/models/runner_models/wan.py#L257-L257)). The entries do not set
   `flow_shift`, so the flow shift 5 applies. The UniPC scheduler of the checkpoint gives these timesteps (computed on
   the CPU with diffusers 0.41.0.dev0):
   1. flow shift 3: 999, 923, 818, 667, 429;
   2. flow shift 5: 999, 952, 882, 769, 556.
4. The default `guidance_scale` of the runner is 3.5
   ([wan.py:207](../../../xfuser/model_executor/models/runner_models/wan.py#L207-L207)), so classifier-free guidance is
   on ([pipeline_wan_i2v.py:488-489](../../../../external/diffusers/src/diffusers/pipelines/wan/pipeline_wan_i2v.py#L488-L489)).
   The entries do not set `use_cfg_parallel`
   ([pipeline_wan_i2v.py:130](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L130-L130)), so the
   pipeline calls the transformer two times in each step: the conditional call at
   [pipeline_wan_i2v.py:207](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L207-L207) and the
   unconditional call at
   [pipeline_wan_i2v.py:226](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L226-L226). Thus
   `pipe.transformer` has 4 calls and `pipe.transformer_2` has 6 calls.
5. Fewer steps can remove a selected call from the run. Example: with 3 steps and the flow shift 5, the timesteps are
   999, 909 and 714. `transformer_2` then gets 1 step and 2 calls, so the case `pipe.transformer_2:5` has no call and
   gets NOT_REACHED (RL80). Such a case cannot pass (HLS17, row 19).

## 4. Parameters of B

`harness.Reference` is a frozen dataclass with keyword-only fields. The fields are the parameters of B (IB70):

1. `dtype`: the reference dtype (IB10.1). One of `"float32"` (the default), `"bfloat16"` and `"float16"`. IB10.1 needs
   the parameter for models that need a smaller dtype than fp32. The values are strings, because the decorator does not
   import torch (section 1.8).
2. `self_attention_backend`: the default is `"sdpa_efficient"` (IB80). B gives it to xDiT as `--attention_backend`.
   Without `cross_attention_backend` in the xDiT settings of B, xDiT also uses it for cross-attention
   ([runtime_state.py:246-264](../../../xfuser/core/distributed/runtime_state.py#L246-L264)).
3. `cross_attention_backend`: `None` (the default) or a backend name.
   1. A name: B gives it to xDiT as `--cross_attention_backend` (IB80).
   2. `None`: B removes `cross_attention_backend` from its `args` (IB80, section 3.2). This also applies when the entry
      sets the field for A, for example `aiter_bf16` in `wan2_2.quantgemm_quantattn.gfx950`
      ([wan2_2.yaml:227](../../../../.ci/benchmark_configs/wan2_2.yaml#L227-L227)).
   3. For a model without a separate cross-attention backend, xDiT rejects a name: the check of the model capabilities
      raises `ValueError`
      ([base_model.py:884-897](../../../xfuser/model_executor/models/runner_models/base_model.py#L884-L897)). B then
      ends as a crash (IA80), after A ran.
4. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None` (the default, with the effect of
   an empty mapping). The fidelity check override flags of B (section 8).
5. `deadlines`: a `harness.Deadlines` or `None` (the default, with the effect of `harness.Deadlines()`). The deadlines
   of B (section 6).

Checks during collection: the types of the fields, the value of `dtype`, and that each backend name is a non-empty
`str` (or `None` for `cross_attention_backend`). The harness does not check the backend names against xDiT. xDiT reads
a name as the member name of `AttentionBackendType`, without regard to case
([base_model.py:118-124](../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)), and
`AttentionBackendType` is in a module that imports torch ([spec.py:14](../../../xfuser/core/attention/spec.py#L14-L14)).
A wrong name thus shows only in B, after A ran. B also checks that a backend declares no fallback and needs no blocked
vendor package (IB80). [instance_b.md](instance_b.md) describes these checks.

## 5. Tolerances and output names

### 5.1 Rules

1. `components` maps each component path to a mapping from an output name to a `harness.Tolerance` (TM50).
   [component_paths.md](component_paths.md) describes the component paths.
2. Every output of the component must have a key in the mapping of its path, also an output that is not a tensor
   (TM20). An output without a key, and a key that names no output, fail the test (PM50). The test function checks the
   names for each call when it loads the outputs of A and of B. The message lists, for each call, the outputs without
   a key and the keys without an output (TM20). [checks.md](checks.md) describes the check.
3. `harness.Tolerance` is a `typing.NamedTuple` with two fields (TM50):
   1. `abs`: the tolerance of the maximum absolute deviation (TM10.1);
   2. `rel`: the tolerance of the relative L2 deviation (TM10.2).

   The default of each field is `1e-10` (TM10). This value is so small that a new case usually fails. The user then
   sets the tolerances from the metrics that the test reports (TM30, UC6).
4. A tolerance value is a finite `int` or `float` that is not negative and not a `bool`. Reason: a NaN tolerance makes
   every check fail (HL150), and an infinite tolerance turns off the assertion of TM10. A metric passes only if it is
   strictly below its tolerance (TM70), so a tolerance of 0 never passes. The harness does not reject it, and the user
   is responsible.
5. One `Tolerance` applies to all ranks and all calls of the case. The test function checks each rank and each call
   separately (TM10, TM30).
6. The leaves of an output use the tolerance as follows (TM10):
   1. a tensor or a Python `float`: the maximum absolute deviation and the relative L2 deviation are checked against
      the tolerance, and the cosine similarity is reported without a check. A `float` is compared as a 0-dimensional
      floating-point tensor;
   2. an `int`, a `bool`, a `str` or `None`: the values must be equal. The harness does not use the `Tolerance` of such
      an output, but the key is still required (item 2).
7. Checks during collection: `components` is a non-empty mapping with `str` keys. Each value is a mapping with `str`
   keys and `harness.Tolerance` values. A value can be an empty mapping, because a component that returns an empty
   container has no outputs. The decorator does not check the syntax of the output names. A name that names no output
   fails the test (item 2).

### 5.2 Output names

1. An output name is a path relative to the return value of the component (TM40). The walk that gives the names also
   gives the structure of the outputs that the data files keep (FD30, [files.md](files.md)).
2. The walk checks each value in this order. Items 1-3 use `isinstance()`, so a subclass gets the names of its base
   type:
   1. A leaf: a tensor, a `float`, an `int`, a `bool`, a `str` or `None` (TM10). A return value that is a leaf has the
      empty name `""`, for example a bare tensor.
   2. A `tuple` or a `list`, also a subclass such as a named tuple: `[i]` names item `i`, counted from 0.
   3. A mapping (`collections.abc.Mapping`): `["key"]` names the item with the `str` key `key`. The key is written as
      `json.dumps(key)` writes it with its default arguments, so each key has exactly one name. Examples: `["sample"]`;
      `["a\"b"]` for the key `a"b`; `["\u00e9"]` for the key `é`. A mapping with a key that is not a `str` makes the
      call UNSUPPORTED (TM40, RL60).
   4. A dataclass instance (`dataclasses.is_dataclass(value)` is true, and `value` is not a class): `.name` names each
      field of `dataclasses.fields()`, in that order (TM40). If reading a field raises `AttributeError` (for example an
      uninitialized `field(init=False)` attribute), the walk rejects the value and makes the call UNSUPPORTED (RL60).
   5. Any other value makes the call UNSUPPORTED (TM40, RL60).

   The walk tracks active ancestor container `id()`s along the current recursion path; a cyclic container reference
   causes the walk to reject the value and makes the call UNSUPPORTED (RL60).

   The mapping check comes before the dataclass check. The output classes of diffusers are dataclasses and also
   mappings, because their base class `BaseOutput` is a subclass of `OrderedDict`
   ([outputs.py:40](../../../../external/diffusers/src/diffusers/utils/outputs.py#L40-L40), diffusers 0.41.0.dev0).
   TM40 names their items as the items of a mapping, for example `[0]["sample"]`.
3. Nested containers flatten to their leaves. The name of a leaf joins the names of the steps, for example
   `[0]["sample"]`.
4. Examples:
   1. The Wan transformer of xDiT, called with `return_dict=False`, returns `(output,)`
      ([transformer_wan.py:711-712](../../../xfuser/model_executor/models/transformers/transformer_wan.py#L711-L712)).
      Its output name is `[0]`.
   2. With `return_dict=True`, it returns `Transformer2DModelOutput(sample=output)`
      ([transformer_wan.py:714](../../../xfuser/model_executor/models/transformers/transformer_wan.py#L714-L714)). Its
      output name is `["sample"]`.
   3. A Wan transformer block returns one tensor
      ([transformer_wan.py:504](../../../../external/diffusers/src/diffusers/models/transformers/transformer_wan.py#L504-L504),
      diffusers 0.41.0.dev0). Its output name is `""`.

## 6. Deadlines

1. The default deadlines (TD100):

   | Deadline | Field of `harness.Deadlines` | A | B |
   |---|---|---|---|
   | `phase=loading` (RL50) | `loading` | 5 minutes | 10 minutes |
   | `phase=run` (RL60) | `run` | 10 minutes | 20 minutes |
   | `phase=after_run` (RL80) | `after_run` | 2 minutes | 2 minutes |
   | `phase=cleanup` (RL125) | `cleanup` | 2 minutes | 2 minutes |
   | Each call, from its starting status to its ending status (TD100.3) | `call` | 2 minutes | 4 minutes |
   | The time since the last record of the rank log, while no other deadline applies (TD100.4) | `since_last_record` | 5 minutes | 10 minutes |

2. `harness.Deadlines` is a frozen dataclass with the keyword-only fields of the table. Each field is a positive
   `datetime.timedelta`, or `None` (the default) for the default deadline of the instance.
3. The parameter `deadlines` of the configuration call gives the deadlines of A. `reference.deadlines` gives the
   deadlines of B. B does not take the values of A, because the defaults of B are different (TD100.2).
4. Checks during collection: the types, and positive values. In custom overrides, do not set `since_last_record`
   smaller than `call`, because during `phase=replay` ranks waiting at barriers after a failure status or at the end of
   `phase=replay` wait under `since_last_record` while peer ranks can still execute a call under `call`
   ([instance_a.md](instance_a.md), section 7).
5. [processes.md](processes.md) describes how the launcher enforces the deadlines (TD110, RL70). The call
   deadlines include the file operations of the call. This is a limitation of version 1 (TD100.3).

## 7. Configuration name

1. **Source** (TD60). The configuration name is the `name` field of the merged xDiT settings (section 3.1).
   1. With `yaml_path` and `entry`, the name is thus `entry` by default.
   2. `overrides={"name": ...}` sets another name. Example: two configurations that use the same entry with different
      parameters of B need different names (item 4).
   3. Without `yaml_path` and `entry`, `overrides` must set `name`.
2. **Use** (FD20, PI20.2.2, PI50).
   1. `<xdit_data_dir>/<name>/` is the configuration directory with the data files and the rank logs.
   2. `<xdit_metrics_dir>/<name>/` holds one metrics file for each case.
   3. Each test case ID starts with the name: `<name>/<case_part>`.

   `config_dir()`, `metrics_file_path()` and `tstcase_id()` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) make these names.
   [files.md](files.md) and [pytest_integration.md](pytest_integration.md) describe them. The class name is the second
   name of the configuration. Only the pytest node IDs contain it (TD10).
3. **Characters** (TD80). A name is a `str` with only `[a-zA-Z0-9_.-]` symbols and at most 200 characters. An empty
   name, the names `.` and `..`, and a name that starts with `.` or `-` are errors. `check_config_name()` of Appendix A
   checks these rules. Thus a name is a valid directory name and a valid part of a `-k` identifier without an encoding.
   The entry names in the CI benchmark files follow these rules.
4. **Unique names** (TD70). These checks run during collection:
   1. The decorator registers each configuration in one registry of the pytest session, with its name, its module and
      its class. It does this after all other checks (section 1.9.1). If the registry has the name already, the
      decorator raises an error that names both classes and both modules. Reason: two configurations with the same
      name would share their configuration directories. The harness plugin empties the registry in
      `pytest_configure`. Reason: the tests of the harness (HL140) can run pytest several times in one process. For
      example, `pytester` restores `sys.modules` after each run
      ([pytester.py:1117-1121](../../../../../venv/lib/python3.12/site-packages/_pytest/pytester.py#L1117-L1121)), so
      the next run imports the test modules again, and a registry of the process would report false errors.
   2. If the registry already has a class with the same module and the same qualified name, the decorator raises an
      error. Reason: Python keeps only the last of two classes with the same name in a module, so the first
      configuration would disappear without an error.
   3. `pytest_generate_tests()` raises an error if pytest collects the class in a module other than the module that
      defines it (`metafunc.module.__name__` differs from `metafunc.cls.__module__`), or under a name other than its
      own (`metafunc.definition.parent.name`, the name of the class node, differs from `metafunc.cls.__name__`).
      Reason: pytest collects an imported class again, and it collects a class once for each module attribute that
      refers to it, for example after `TestB = TestA`
      ([python.py:419-440](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L419-L440)). The cases
      of the class would then run a second time. The parent of `metafunc.definition` is the class node
      ([python.py:457](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L457-L457)).
   4. pytest imports all collected test modules before it runs a test, and it deselects tests, for example with `-k`,
      only after the import. Thus items 1 and 2 cover all configurations that the session collects, also the
      deselected configurations. They do not cover the test modules that the session does not import, and other
      sessions. There, the user is responsible for unique names.
   5. A separate check of the configuration fixture stops a configuration that starts a second time in one session
      ([pytest_integration.md](pytest_integration.md)).

## 8. Fidelity check override flags

1. Each case has one fidelity check override flag for A and one for B (IA50).
2. The parameter `fidelity_check_override` of the configuration call maps a component path to the flag of A. A path
   that is not a key has the flag `False`.
3. `reference.fidelity_check_override` maps a component path to the flag of B. A path that is not a key has the flag
   of A (IA50). With its own flag, B can require a passed fidelity check where A does not, because B generally uses other kernels with
   other determinism expectations (UC10).
4. Each key must be a key of `components`, and each value must be a `bool`. Other keys and values are errors during
   collection. Reason: after a typo in a path, the flag would have no effect, and nothing would show it.
5. **Effect.** A and B run the fidelity check of each call of their final replay lists also when the flag is set
   (RL80, RL90, RL100). The flag changes only the outcome. If the flag of an instance is set, FIDELITY_FAILED on a
   rank of that instance does not fail the case by itself, and
   the case fixture issues a warning (PM80). FIDELITY_READ_FAILED and FIDELITY_EXCEPTION still fail the case (IA50,
   IA60). [statuses.md](statuses.md) and [checks.md](checks.md) describe the outcomes.
