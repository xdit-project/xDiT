# Component paths

See [component_paths.md](component_paths.md)

## 8. Case identifiers and test case IDs

1. The case identifier is the path as the user wrote it, that is the key of `components` ([requirements_CP.md](requirements_CP.md): CP20). Each path is
   exactly one case.
2. The test case ID is `<configuration_name>/<case_part>`, where `<case_part>` is the path encoded with [requirements_PI.md](requirements_PI.md): PI50
   (CP150). [requirements_appendix_a.md](requirements_appendix_a.md): `tstcase_id()` makes it.
   1. A path with only ASCII characters does not change (PI50), so `-k` can select it as the path writes it.
   2. A path with other characters is selected by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`
      (PI50).

   [pytest_integration.md](pytest_integration.md): 2.2, 7 describes the test case IDs and the selection.
3. In file names, the case identifier and the call identifier are encoded with [requirements_FD.md](requirements_FD.md): FD40 (requirements_appendix_a.md: `path_id_to_file_part()`). A metrics file name longer than 255 bytes is an error during collection, and a data file name longer
   than 255 bytes makes the call UNSUPPORTED (FD40, [requirements_RL.md](requirements_RL.md): RL60). A character that is not ASCII takes 6 to 12 bytes in an
   encoded name.
