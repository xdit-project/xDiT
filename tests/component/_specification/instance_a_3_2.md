# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 3. phase=initialization

See [instance_a_3.md](instance_a_3.md)

### 3.2 Flags and parse

1. The rank writes the record `flags=<the runner flags>` ([requirements_HL.md](requirements_HL.md): HL80). The record comes before the parse, so the rank log
   shows the input of a parse that fails.
2. `parse_flags()` of `xdit_runner.py` parses the runner flags with the parser of the xDiT runner ([requirements_TD.md](requirements_TD.md): TD50,
   [test_definition_3_1.md](test_definition_3_1.md): 3.1.7):
   `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`, as
   `main()` does ([runner.py:198-199](../../../xfuser/runner.py#L198-L199)).
3. On an error, argparse prints its message to stderr and raises `SystemExit(2)`, because
   `FlexibleArgumentParser.parse_args()` calls the method of `argparse.ArgumentParser`
   ([args.py:54-69](../../../xfuser/config/args.py#L54-L69)). The rank ends as [instance_a_2_7.md](instance_a_2_7.md): 2.7 says, and the instance
   ends as a crash ([requirements_IA.md](requirements_IA.md): IA80). The launcher parses the flags before the ranks start (HL120), so this error is rare.
4. Directly after the parse and before `build_runner()`, the rank runs the **pre-build support check** ([instance_a_3_4.md](instance_a_3_4.md): 3.4.1).
   If it finds any reason, the rank writes the instance-level `status=UNSUPPORTED` record (instance_a_3_4.md: 3.4.4) and `main()`
   returns `1` without calling `build_runner()`.
