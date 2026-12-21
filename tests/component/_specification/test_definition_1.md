# Test definition

See [test_definition.md](test_definition.md)

## 1. Test modules and configuration classes

1. A test module covers many or all configurations of one xDiT model ([requirements_UC.md](requirements_UC.md): UC4, [requirements_PI.md](requirements_PI.md): PI60.1). This is a convention. The harness
   does not check it.
2. Test modules go directly into `xDiT/tests/component/`, as `test_c_<model>.py`. Reason: `tests/` and
   `tests/component/` have no `__init__.py`, so pytest imports a test module by its basename. A session that collects
   two test modules with the same basename stops with an error
   ([pathlib.py:597-610](../../../../../venv/lib/python3.12/site-packages/_pytest/pathlib.py#L597-L610)), and test
   modules such as [test_wan.py](../../unit/model_executor/runner_models/test_wan.py) already exist.
3. The harness package goes into `xDiT/tests/component/harness/`. `harness/__init__.py` exports its public names
   lazily (a PEP 562 module `__getattr__`), and imports no harness module, no torch, no xfuser and no pytest at module
   level ([instance_a_2_3.md](instance_a_2_3.md): 2.3.3).
   1. **How the package becomes importable.** The first statements of `xDiT/tests/component/conftest.py`, at module
      level, import the module `harness/pythonpath.py` and call its function `inject_self_to_pythonpath()` (item: 1.3.2). Then the conftest sets `collect_ignore = ["harness", "_prototypes"]` (item: 1.3.5 and
      [prototype_changes_new.md](prototype_changes_new.md)). pytest puts the directory of each `conftest.py` that it
      loads on `sys.path`, so the conftest and the test modules can import `harness`
      ([_facts/pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md): fact 2). In a session of the
      component tests, pytest loads this conftest before it imports a test module
      ([_facts/pytest-conftest-scope.md](_facts/pytest-conftest-scope.md): fact 1), so the helper runs before a test or a
      fixture starts a child process. A session that uses `harness/pytest.ini` ([harness_tests.md](harness_tests.md): 3.1) does not load this conftest; `harness/conftest.py` calls the helper there (harness_tests.md: 3.2).
   2. **The helper** `inject_self_to_pythonpath() -> str`. The module `harness/pythonpath.py` imports only `os`.
      1. The root is the parent directory of the package directory, from `os.path.abspath` of the path of the package. The helper does not resolve symbolic links. Reason: the root is then the path through which the process that calls the helper imported the package, also through a symbolic link. Thus its child processes import the package under the same paths, and an absolute first entry of `PYTHONPATH` through which the process imported the package counts as the root ([symlinked-cwd-import-paths.md](_facts/symlinked-cwd-import-paths.md)).
      2. If `PYTHONPATH` is unset or empty, the helper sets it to the root alone. Reason: an empty entry puts the
         working directory of each child process on `sys.path`
         ([_facts/pythonpath-child-processes.md](_facts/pythonpath-child-processes.md): fact 1).
      3. If the first entry of `PYTHONPATH` is an absolute path that is equal to the root after `os.path.normpath`,
         the helper changes nothing. Otherwise it puts the root first: the root, `os.pathsep` and the old value,
         unchanged. Reasons:
         1. A child process imports `harness` from the first entry that contains a package `harness`. Thus only the
            first position makes the children import the same copy of the package as the pytest process
            ([_facts/pythonpath-order-and-isolated.md](_facts/pythonpath-order-and-isolated.md): fact 1). A second entry
            of the root does no harm.
         2. A relative entry does not count, because each child process resolves it against its own working
            directory.
      4. The helper is idempotent. It changes only `os.environ`, not `sys.path`, and it returns the root.
   3. **Child processes.** Each process that the pytest process starts, directly or through other processes, inherits
      `PYTHONPATH` and thus imports `harness` from the root: the supervisor of `run_in_pty()` that starts the launcher
      ([processes.md](processes.md): 1.2), the launcher, torchrun, the ranks, and the child processes and the
      `pytester` sessions of the tests
      (_facts/pythonpath-child-processes.md: facts 2-4).
      1. The supervisor imports only the standard library. Thus it also works when it is started with `python -I`, as
         in the prototype. `-I` keeps `PYTHONPATH` in `os.environ`
         (_facts/pythonpath-order-and-isolated.md: fact 2).
      2. Each environment that the harness builds for a child process starts from `os.environ`.
      3. The launcher has no code for `PYTHONPATH` ([instance_a_2_2.md](instance_a_2_2.md): 2.2.5).
   4. **Commands.** In version 1, a pytest command of the component tests starts in `xDiT/tests/component/` and needs
      no extra options. harness_tests.md: 3-4 gives the commands of the harness
      tests and of the scripts that a user starts by hand.
   5. **Collection.** pytest does not collect `harness/` or its subdirectories:
      1. `collect_ignore` (item: 1.3.1) removes `harness/` from the collection of the directory `xDiT/tests/component`
         and of its parent directories. It does not remove an explicit path below `harness/`
         (_facts/pytest-conftest-scope.md: fact 6).
      2. No module below `harness/`, other than the test modules of `harness/harness_tests/`, has a name that matches
         `test_*.py` or `*_test.py`. Reason: pytest collects such a module as a test module when a command names
         `harness/` or a directory below it
         (_facts/pytest-sibling-package-import.md: fact 3, consequence 2).
   6. **Module names.** No module or subpackage of `harness` has the name of a public name that `harness/__init__.py`
      exports lazily. Reason: after the import of such a submodule, the attribute of the package is the submodule,
      and the module `__getattr__` does not run for that name. The decorator `harness.configuration()` is in
      `harness/config_decorator.py`. A test module uses `import harness` with `@harness.configuration(...)`, or
      `from harness import configuration`.
4. **Configuration class.** Each configuration is one class of the test module with one call of the decorator
   `harness.configuration()`: the configuration call ([requirements_TD.md](requirements_TD.md): TD10, test_definition.md: 2). The decorated object must be a class. The class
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
         `xdittest_` (item: 1.5), and it would replace a member of the user with the same name. The prefix `xdittest_` is
         reserved for the harness, so that a later version of the harness can add members without a conflict with the
         members of the user.

      The class can define all other members, for example helper methods, class attributes, other test functions,
      fixtures and `pytestmark`. The harness does not check them, and the user is responsible for their effects.
      Example: the check reads the names of the members, not the names of the fixtures, so a member that defines a
      fixture with `@pytest.fixture(name="xdittest_case")` passes the check.
   4. It is defined at the top level of the test module: `cls.__qualname__` is equal to `cls.__name__`. Thus a class
      that a function makes, or a class in another class, is an error. Reasons:
      1. All classes that one function makes have the same qualified name, so the check of [test_definition_7.md](test_definition_7.md): 7.4.2 cannot
         tell them apart.
      2. pytest collects a class in another class with a node ID that contains the outer class, which differs from the
         node ID of PI50.

   Reason for item: 1.4.2: the check of item: 1.4.3 reads only `cls.__dict__`, which does not contain inherited members. pytest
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
      functions of the class (item: 1.4.3).

   [pytest_integration.md](pytest_integration.md) describes what these members do. The node ID of a case is
   `<module path>::<class name>::test_c[<test case ID>]` (PI50).
6. **Generic tests** ([requirements_HL.md](requirements_HL.md): HL30). The members of item: 1.5 are the same for every configuration, so the tests do not depend on
   the details of a configuration. Configurations can share settings through plain Python values (UC4), for example
   one dictionary of components. The decorator copies these values ([test_definition_2_2.md](test_definition_2_2.md): 2.2.8).
   1. PI50 permits only the parametrization that the hook of item: 1.5.4 makes. These can add another parametrization to
      `test_c`:
      1. a `parametrize` marker on a configuration class or in a module-level `pytestmark`;
      2. a `pytest_generate_tests()` hook of the test module, of a `conftest.py` or of a plugin;
      3. a fixture with `params=` in the fixture closure of `test_c`, for example an `autouse` fixture or a
         fixture that a `usefixtures` marker names. The fixture can be a member of the configuration class (item: 1.4.3),
         of the test module or of a `conftest.py`.

      pytest checks each parametrized name of a test function against the fixture closure of that function (its
      arguments, the fixtures that these request, the `autouse` fixtures and the fixtures that a `usefixtures` marker
      names), and raises a collection error for a name that is not in it
      ([python.py:1515-1533](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L1515-L1533)). The
      decorator defines the arguments of `test_c`, so only the name of a fixture in its fixture closure can be
      parametrized. A `parametrize` marker on the configuration class applies to every test function of the class,
      also to `test_c`
      ([python.py:121-123](../../../../../venv/lib/python3.12/site-packages/_pytest/python.py#L121-L123)). A direct
      parametrization (not `indirect`) of the name of a fixture of item: 1.5, for example `xdittest_configuration`,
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
      1. the parameters of the configuration call and their types (test_definition_2_2.md: 2.2);
      2. the rules of the configuration class (item: 1.4);
      3. the merged xDiT settings: TD20, TD30, HL120 and HL160 ([test_definition_3_1.md](test_definition_3_1.md): 3.1). Among them: `name` is present,
         otherwise `ValueError`, and it is a `str`, otherwise `TypeError` (test_definition_3_1.md: 3.1.4.1);
      4. the parameters of B ([test_definition_4.md](test_definition_4.md): 4), the tolerances ([test_definition_5_1.md](test_definition_5_1.md): 5.1), the deadlines ([test_definition_6.md](test_definition_6.md): 6) and the fidelity check override flags ([test_definition_8.md](test_definition_8.md): 8);
      5. the configuration name (TD80, test_definition_7.md: 7.3): the decorator calls `check_config_name()` of Appendix A, and it
         chains the error of this function (item: 1.9.3.2);
      6. the path errors that need no model: a path that breaks the syntax of [requirements_CP.md](requirements_CP.md): CP30 or of CP50, and a call number that
         is not a non-negative integer or the call number 0 on the last element (CP60, CP140).
         [component_paths_2.md](component_paths_2.md): 2 gives the rules;
      7. the length of the basename of each metrics file ([requirements_FD.md](requirements_FD.md): FD40). The decorator calls
         `metrics_file_path(".", <configuration name>, <case identifier>)` of
         [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). The basename
         does not depend on the root directory, so any root gives the same check;
      8. the unique names (TD70, test_definition_7.md: 7.4.1-7.4.2). This check comes last, because it registers the
         configuration, and the registry must hold only configurations that passed all other checks.
   2. `pytest_generate_tests()` checks that pytest collects the class in the module that defines it, and under its own
      name (TD70, test_definition_7.md: 7.4.3).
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
      5. For a `TypeError` of the entry helper (test_definition_3_1.md: 3.1.1.3), the decorator raises a new `TypeError`, chained (item: 1.9.3.2). For each other `Exception` of the helper or of the read of the file (for example
         `ValueError`, `OSError`, `UnicodeDecodeError` or `yaml.YAMLError`), it raises a new `ValueError`, chained.
   4. An error in the decorator stops the import of the test module, so pytest collects no configuration of that
      module. An error in `pytest_generate_tests()` stops the collection of one configuration class.
   5. With an error during collection, pytest by default runs no test of the session
      ([main.py:386-389](../../../../../venv/lib/python3.12/site-packages/_pytest/main.py#L386-L389), pytest 9.0.3). The
      option `--continue-on-collection-errors` changes this.
      1. The benefit: the user sees the error at once, before any GPU run.
      2. The cost: one wrong configuration stops all configurations of the session until the user corrects it.
   6. The launcher finds the errors of the flags: it parses all flags before the ranks start, and an error ends it
      with a nonzero exit code (TD140, test_definition_3_1.md: 3.1.7). The ranks find the other errors, for example a path error that
      needs a model (CP140).
