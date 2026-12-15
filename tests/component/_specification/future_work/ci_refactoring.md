# CI refactoring

This document describes the code of the CI benchmark runner `.ci/run.py` that the harness needs, and the refactoring
that lets CI and the harness share this code. The refactoring comes after version 1.

## 1. Version 1

1. **Duplicates.** The harness does not import `run.py`. It duplicates the code of section 2. Reasons:
   1. `run.py` is outside the xDiT repository.
   2. Its module-level imports need packages and a sibling module that the harness does not otherwise need: numpy,
      pandas, huggingface_hub and `miopen_driver_commands` ([run.py:20-24](../../../../../.ci/run.py#L20-L24)).
2. **Marks in the specification.** Each place of the specification that describes a duplicate has the mark
   "**Shared with CI**" and a link to its item in section 2.
3. **Marks in the code.** The docstring or a comment of each duplicate says that the code is shared with CI and is a
   subject of the CI refactoring. It names the counterpart in `run.py` and the item of section 2.
4. **One module.** The harness keeps the duplicates of sections 2.1-2.5 in one module: `harness/ci_shared.py`.
   The refactoring then replaces one module. The module holds only code that has a counterpart in `run.py`. Among this
   code:
   1. `read_entries(path)`, the counterpart of [run.py:617-623](../../../../../.ci/run.py#L617-L623) (section 2.2). It
      also raises `TypeError` if the top level of the file is not a list (section 1.5.1).
   2. The selector by name, the counterpart of `_filter_experiments_by_name()`
      ([run.py:201-208](../../../../../.ci/run.py#L201-L208), section 2.3). It returns a list. It selects an item only
      if the item is a mapping and `item.get("name") == entry`, and it checks no other item.

   The rules of the entry helper ([test_definition.md](../test_definition.md), section 3.1.1) that have no
   counterpart in `run.py` are in `harness/settings.py`: both `yaml_path` and `entry` are `None`; only one of them is
   set; no item has the name `entry`; several items have this name.
5. **Same results.** For each input that the harness accepts, a duplicate gives the same result as its counterpart in
   `run.py`, also where the behavior of CI is unusual, for example the flag `--<key> None` for a `None` value in an
   entry ([test_definition.md](../test_definition.md), section 3.1.6). Thus the refactoring does not change the
   results of the harness. The harness differs from CI in these points:
   1. It rejects more inputs: the checks of [test_definition.md](../test_definition.md), section 3.1.4, and a top
      level of the file that is not a list (`TypeError`). CI accepts an empty mapping as the top level and then
      finds no entry.
   2. It does not check the entries of a file that it does not select, also an item that is not a mapping. CI makes
      an `Experiment` from each entry of a file ([run.py:617-623](../../../../../.ci/run.py#L617-L623)), so one wrong
      entry stops CI.
   3. It uses one entry with the selected name. CI runs all entries that `_filter_experiments_by_name()` selects.

## 2. Shared code

1. **Fields of an entry.** The fields of the `Experiment` class ([run.py:84-93](../../../../../.ci/run.py#L84-L93)).
   The harness uses only the set of the field names, because TD30 permits only these fields
   ([test_definition.md](../test_definition.md), section 3.1.2). The harness does not make an `Experiment`
   object: `Experiment` requires the fields `name`, `tags`, `runner`, `model` and `args`, and the harness permits xDiT
   settings without `tags`, `runner` and `args` ([test_definition.md](../test_definition.md), section 3.1.4).
   The refactoring must give the harness the set of the field names, for example as a public constant.
2. **Entries of a YAML file.** `yaml.safe_load` of a file and the entries of its top-level list
   ([run.py:617-623](../../../../../.ci/run.py#L617-L623)). The harness reads the entries of one file
   ([test_definition.md](../test_definition.md), section 3.1.1). The refactoring makes a function that reads the
   entries of one file.
3. **Selection of an entry by name.** `_filter_experiments_by_name()`
   ([run.py:201-208](../../../../../.ci/run.py#L201-L208)). The harness needs one entry with a given name
   ([test_definition.md](../test_definition.md), section 3.1.1). The refactoring makes a public function that
   selects entries by name.
4. **Command-line flags.** The flag of the model and the flags of `args`
   ([run.py:581-606](../../../../../.ci/run.py#L581-L606)). Both the launcher (via section 2.5.1, taking the torchrun
   options out of them as `xdit` does and giving the other flags to the ranks, which parse them with the parser of the
   xDiT runner; TD50, HL120, [test_definition.md](../test_definition.md), section 3.1.5-3.1.7) and the configuration
   fixture (via section 2.4.3, without `num_gpus`, to build `expected_flags` of the rank input;
   [instance_a.md](../instance_a.md), section 2.2.3) call this flag builder.
   1. In `run.py`, this code is in `command()`, together with the start of the command for each runner
      ([run.py:540-580](../../../../../.ci/run.py#L540-L580)).
   2. `command()` changes its argument `e`: `e.runner` and `e.entrypoint`
      ([run.py:535-538](../../../../../.ci/run.py#L535-L538)), and `e.args` with `e.args.update(override_args)`
      ([run.py:583](../../../../../.ci/run.py#L583-L583)).
   3. The refactoring makes a pure function that takes the model and `args`, returns the flags, and changes none of its
      arguments. `command()` and the harness then call this function.
5. **Number of processes.** For the `xdit` runner, CI gives `num_gpus` to `xdit` as `--nproc_per_node`, before the
   flags of section 2.4 ([run.py:543-545](../../../../../.ci/run.py#L543-L545)). In `harness/ci_shared.py`, the function
   that gives the arguments of `xdit` puts this option before the flags of section 2.4, as CI does, so an `args` key
   `nproc_per_node` overrides `num_gpus`, as in `xdit`. Then the launcher gets N and the other torchrun options from
   these arguments as `xdit` does ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197); HL120,
   [processes.md](../processes.md)).
   1. The refactoring makes a second pure function that takes `num_gpus`, the model and `args`, and returns the
      arguments of `xdit`: this option, then the flags of the function of section 2.4.3. `command()` and the harness
      then call it, so that CI and the harness build the same arguments of `xdit`. A change of the meaning of `num_gpus`
      in CI must also change the harness.
   2. The launcher also copies the order of the steps of `main()` of `xfuser/cli.py`: the parse, the extraction of the
      torchrun options, the check of shortened options and the computation of N. The steps call functions of
      `cli.py`, but their order and their error exits (`parser.error()`, `sys.exit()`) are inline code of `main()`.
      This copy is a copy of code of xDiT, not of CI, so this document does not cover it.

## 3. Code that is not shared

The harness does not need the other code of `run.py`: the download and the cache of the models, the output directory
(`--output-directory`, [test_definition.md](../test_definition.md), section 3.1.6), the result files, the timings
and the MAD CSV, the logs of hipBLASLt and MIOpen, the report of the determinism check, and the option
`--override-args-json`. The `overrides` of a configuration (TD30) have other rules than `--override-args-json`: in
`overrides`, `None` removes a field or a key.
