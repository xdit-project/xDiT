# Handover for the specification update

See [spec_update.md](spec_update.md)

## pytest_integration.md

Coverage: [requirements_TD.md](_specification/requirements_TD.md): TD10 (what the decorator gives the class), TD40, TD70 (the second start), TD85, TD115, [requirements_PI.md](_specification/requirements_PI.md): PI10, PI20, PI30 (who
appends the pass records), PI40, PI50, PI60, [requirements_CP.md](_specification/requirements_CP.md): CP150, [requirements_HL.md](_specification/requirements_HL.md): HL15, HL130 (live output), [requirements_UC.md](_specification/requirements_UC.md): UC7, UC8.

1. [pytest_integration.md](_specification/pytest_integration.md): 2-3: `make_test`, indirect parametrization and module scope. TD10 and TD40: a class-scoped
   configuration fixture, a function-scoped case fixture and the `pytest_generate_tests()` hook of the class (PI60.1).
   [test_definition_1.md](_specification/test_definition_1.md): 1.4-1.5 give the
   rules of the configuration class and the names of the members: `test_c`, `xdittest_configuration`,
   `xdittest_case` and `pytest_generate_tests()`. The prefix `xdittest_` is reserved for the members of the harness.
   The class can have other members, also other test functions, fixtures and `pytestmark`. The hook parametrizes only
   `test_c`.
2. pytest_integration.md: 3.4-3.6: the lock, the marker file, the state ABOUT_TO_START and the instance status CLEAN. Use PI60
   (run mode, deletion of the configuration directory), TD115 and [requirements_FD.md](_specification/requirements_FD.md): FD10 (no lock).
3. Add the options of PI20, the run modes (PI10, PI40, PI60.2) and PI30.
4. pytest_integration.md: 2.2, 7: the test case IDs follow PI50 (separator `/`, escapes `+XX`, pytest 7.0 or later).
   [component_paths_8.md](_specification/component_paths_8.md): 8 only refers to PI50 and to this file. Keep these facts: the `-k` identifier grammar
   `(\w|:|\+|-|\.|\[|\]|\\|/)+`
   ([expression.py:10](../../../../venv/lib/python3.12/site-packages/_pytest/mark/expression.py#L10-L10), pytest
   9.0.3); `-k` matches substrings (PI50); a case whose path has characters other than ASCII (CP30 permits any Python
   identifier) can be selected only by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`, and the raw
   text does not match (PI50).
5. pytest_integration.md: 7: `--ff`, `--nf`, `pytest-xdist` and random-order plugins (TD85); `-k` and reruns (HL15).
6. Collection: test_definition_1.md: 1.9 lists all errors during collection (among them
   TD20, TD30, HL120, TD70, TD80, CP60, CP140 and FD40), and [test_definition_7.md](_specification/test_definition_7.md): 7.4 describes the TD70 checks, also the checks in
   `pytest_generate_tests()` (the module and the name of the class node). Refer to these sections instead of a second
   list. The harness plugin empties the TD70 registry in `pytest_configure` (test_definition_7.md: 7.4.1).
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of [index.md](_specification/index.md): 3.
8. The configuration fixture makes the fields `expected_flags` and `expected_fields` of the rank input
   ([instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2, [instance_a_3_4.md](_specification/instance_a_3_4.md): 3.4.3) in the same code
   that applies the layers of [test_definition_3_2.md](_specification/test_definition_3_2.md): 3.2.2-3.2.3: `expected_flags` with the shared flag builder, from
   `--model <model>` and the keys that the layers of test_definition_3_2.md: 3.2.2-3.2.3 set; `expected_fields` with the argparse `dest` names of the
   settings that the layers of test_definition_3_2.md: 3.2.2-3.2.3 set or remove. It gives the launcher the xDiT settings of the instance, `expected_flags`,
   `expected_fields`, and in B the field `reference` ([su_processes.md](su_processes.md): 12).
9. The case fixture issues the warnings of [requirements_PM.md](_specification/requirements_PM.md): PM85 together with those of PM80: one warning for each instance of the
   configuration whose rank logs have the instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a
   rerun.
10. If the launcher exits with a nonzero code, the configuration fixture puts the reason that the launcher prints to
    stderr into the message of the error of PM10.1 (TD140).
11. `harness/__init__.py` exports its public names lazily and imports no harness module, no torch, no xfuser and no
    pytest at module level (test_definition_1.md: 1.3). The modules of the fixtures and of `test_c` can import
    pytest and torch at module level, because `harness/__init__.py` imports them only at the first access to a public
    name. The module of the decorator, and the modules that it imports at module level, import no torch and no xfuser,
    because the decorator runs during collection (test_definition_1.md: 1.8 and [test_definition_4.md](_specification/test_definition_4.md): 4). The decorator therefore
    attaches the fixtures and `test_c` without an import of torch at collection time, for example with functions that
    import the torch modules inside their bodies.
12. The case fixture issues the warnings of PM90 together with those of PM80 and PM85: one warning for each call,
    instance and warning text in the `warnings=` fields (FD30.6) of the records of the call, whatever the pytest
    outcome is, also in a rerun. The message names the call identifier, the instance, the ranks whose records have the
    text, and the text. It also issues the warnings of PM95: one warning for each instance whose rank logs have the record
    of audit issues outside of the captured calls.
