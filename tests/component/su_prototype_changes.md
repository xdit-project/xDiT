# Handover for the specification update

See [spec_update.md](spec_update.md)

## prototype_changes.md

Coverage: [requirements_HL.md](_specification/requirements_HL.md): HL130.

1. [prototype_changes.md](_specification/prototype_changes.md): 2.4 ("B only after a clean A"): [requirements_TD.md](_specification/requirements_TD.md): TD115.
2. prototype_changes.md: 2.2, 2.8: case states, marker file and lock. Use the rank logs and [requirements_PI.md](_specification/requirements_PI.md): PI60.
3. prototype_changes.md: 2.6: `make_test` and module scope. Use TD10 and TD40.
4. prototype_changes.md: 2.1, 2.3: the launcher and the deadlines follow TD110, TD140 and TD100.
5. HL130: the harness must not have weaker guarantees for the child processes and for the visibility of their console
   output than the prototype.
6. Verify every code link again at xDiT commit `cfaab4d`.
7. prototype_changes.md: 2.5.2 refers to [component_paths_6.md](_specification/component_paths_6.md): 6 for the case IDs. [component_paths_8.md](_specification/component_paths_8.md): 8 only refers to
   PI50 and [pytest_integration.md](_specification/pytest_integration.md): the test case ID is `<configuration_name>/<case_part>` (PI50).
