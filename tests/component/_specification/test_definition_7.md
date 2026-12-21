# Test definition

See [test_definition.md](test_definition.md)

## 7. Configuration name

1. **Source** ([requirements_TD.md](requirements_TD.md): TD60). The configuration name is the `name` field of the merged xDiT settings ([test_definition_3_1.md](test_definition_3_1.md): 3.1).
   1. With `yaml_path` and `entry`, the name is thus `entry` by default.
   2. `overrides={"name": ...}` sets another name. Example: two configurations that use the same entry with different
      parameters of B need different names (item: 7.4).
   3. Without `yaml_path` and `entry`, `overrides` must set `name`.
2. **Use** ([requirements_FD.md](requirements_FD.md): FD20, [requirements_PI.md](requirements_PI.md): PI20.2.2, PI50).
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
      its class. It does this after all other checks ([test_definition_1.md](test_definition_1.md): 1.9.1). If the registry has the name already, the
      decorator raises an error that names both classes and both modules. Reason: two configurations with the same
      name would share their configuration directories. The harness plugin empties the registry in
      `pytest_configure`. Reason: the tests of the harness ([requirements_HL.md](requirements_HL.md): HL140) can run pytest several times in one process. For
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
      only after the import. Thus item: 7.4.1-7.4.2 cover all configurations that the session collects, also the
      deselected configurations. They do not cover the test modules that the session does not import, and other
      sessions. There, the user is responsible for unique names.
   5. A separate check of the configuration fixture stops a configuration that starts a second time in one session
      (pytest_integration.md).
