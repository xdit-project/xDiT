# Test definition

See [test_definition.md](test_definition.md)

## 3. xDiT settings

See [test_definition.md](test_definition.md)

### 3.1 The merged xDiT settings

1. **The entry** ([requirements_TD.md](requirements_TD.md): TD20). A helper gives the entry from `yaml_path` and `entry`.
   1. If both are `None`, the entry is an empty mapping. The merged xDiT settings then come from `overrides` only.
   2. If both are set, the helper reads the file with `yaml.safe_load` and goes through the items of the top-level
      list ([run.py:617-623](../../../../.ci/run.py#L617-L623)). An item that is not a mapping has no `name`; the
      helper does not select it and does not check it ([future_work/ci_refactoring.md](future_work/ci_refactoring.md): 1.5.2). CI raises `TypeError` for such an item. The helper returns one entry whose `name` is equal to
      `entry`, as `_filter_experiments_by_name()` of CI selects entries
      ([run.py:201-208](../../../../.ci/run.py#L201-L208)). If several entries have this name, the helper may return
      any of them. The user is responsible for unique entry names in a YAML file. The helper does not check the other
      entries of the file. **Shared with CI**
      (future_work/ci_refactoring.md: 2.2-2.3).
   3. These are errors, each with its exception class:
      1. only one of `yaml_path` and `entry` is set: `ValueError`;
      2. the file cannot be read, cannot be decoded, or is not valid YAML: the exception of the read, which the
         decorator turns into a chained `ValueError` ([test_definition_1.md](test_definition_1.md): 1.9.3.5);
      3. the top level is not a list: `TypeError`;
      4. no mapping in the list has the `name` `entry`: `ValueError`.
2. **Fields** (TD30). The permitted fields of the entry and of `overrides` are the fields of the `Experiment` class of
   CI ([run.py:84-93](../../../../.ci/run.py#L84-L93)): `name`, `tags`, `runner`, `model`, `args`, `entrypoint`,
   `num_gpus` and `revision`. Another field in the entry or in `overrides` is an error, also with the value `None`. CI
   also rejects other fields of an entry, because `Experiment(**bench)`
   ([run.py:622](../../../../.ci/run.py#L622-L622)) raises `TypeError`. The harness keeps its own copy of this set of
   field names. **Shared with CI** (future_work/ci_refactoring.md: 2.1).
3. **Merge** (TD30). The merged xDiT settings are a `dict` with the fields of the entry, changed by `overrides` as
   below, then checked and copied (item: 3.1.4). A value that the merge replaces or removes is not checked or copied:
   1. `overrides` must be a mapping.
   2. Each field of `overrides` other than `args` replaces the field of the entry. The value `None` removes the field.
   3. `overrides["args"]` with the value `None` removes the field `args`. A mapping is merged key by key into the
      `args` of the entry, or into an empty mapping if the entry has no `args`. The `args` of the entry must then be
      absent or an exact `dict` (item: 3.1.4.7). Another value, also `None`, is a `TypeError`. A key with the value `None` is removed. Any
      other value replaces the value of the key as a whole, also a nested mapping. Another type of
      `overrides["args"]` is an error.
   4. The merge keeps the key order of a `dict` update: a replaced key keeps its position, and a new key goes to the
      end. Reason: the flags follow the order of `args` (item: 3.1.6), and argparse keeps the last of two spellings of one flag ([test_definition_3_2.md](test_definition_3_2.md): 3.2.4).
4. **Checks of the merged xDiT settings.**
   1. `name` is required and is a `str`. The decorator checks TD80 ([test_definition_7.md](test_definition_7.md): 7.3) at test_definition_1.md: 1.9.1.5.
   2. `model` is required and is a non-empty `str`.
   3. `args` is optional. If it is present, it is a mapping whose keys are non-empty strings. Each value, also each
      value in a list or in a `dict`, is `None`, a `bool`, an `int`, a finite `float` (`math.isfinite`), a `str`, a
      `list` or a `dict` with `str` keys. Another type is a `TypeError`, and a non-finite `float` is a `ValueError`.
      A value that contains itself, for example through a YAML alias, is a `ValueError`, as in `json.dumps` (User's
      decision; [yaml-cyclic-alias-values.md](_facts/yaml-cyclic-alias-values.md)). Reason: the settings go from the
      configuration fixture to the launcher, and the flags go from the launcher to the ranks, as strict JSON
      (`allow_nan=False`, [requirements_HL.md](requirements_HL.md): HL160), and strict JSON keeps only these types and finite floats, and no cycles (User's
      decision). All entries of the CI benchmark files follow this rule.
   4. `runner` is absent or `"xdit"`. Reason: the harness runs only the xDiT runner (HL20).
   5. `num_gpus` is absent, `None`, or a positive `int` that is not a `bool` (HL120). `None` means that the field is not
      set.
   6. The harness does not check the meaning of `tags`, `entrypoint` and `revision`. If such a field is present, its
      value follows the rules of item: 3.1.4.3 for a value of `args`: another type is a `TypeError`, and a non-finite `float`
      and a value that contains itself are a `ValueError`. Reason: the xDiT settings go to the launcher as strict JSON (HL160), and `yaml.safe_load()`
      can give values that strict JSON rejects or changes, for example an unquoted date
      ([yaml-values-strict-json.md](_facts/yaml-values-strict-json.md)). All entries of the CI benchmark files follow
      this rule.
   7. The checks compare exact types: an object of a subclass of a permitted type, for example a `numpy.float64`, a member of a `str` enum or an `OrderedDict`, is an error, also as a key. The mappings `overrides` and `overrides["args"]` can have another type ([test_definition_2_2.md](test_definition_2_2.md): 2.2.8). The merge converts these two mappings with `dict()` first. It then checks the types of the keys of the entry, of the converted `overrides` and of both `args` before it merges them, also if a value is `None`. If `overrides["args"]` is a mapping, the `args` of the entry must be absent or an exact `dict`, which the merge checks before it reads them. Reason: the encoder of [files_new_1.md](files_new_1.md): 1.4 accepts only the exact types, and the methods of a subclass can change a value or its copy ([deepcopy-other-value.md](_facts/deepcopy-other-value.md)). After the checks, the merge copies each field with `copy.deepcopy`. Two fields of the result thus share no `list` or `dict`, also if a YAML alias makes them one object in the entry, so that a change of `args` changes no other field ([layer-args-alias.md](_facts/layer-args-alias.md)). The limits of Python apply: a value whose nesting is too deep raises `RecursionError` ([json-depth-limits.md](_facts/json-depth-limits.md)).
   8. The message of an error names the location of the wrong value in backquotes, and the requirement ID of the rule in parentheses: `TD30`, `HL20`, `HL120` or `HL160`. The location is the field, followed by `[<repr() of the key>]` or `[<index>]` for each level inside it, for example `` `args['x'][0]` ``. For a wrong key, it is the location of the `dict` that has the key, and the message also gives the `repr()` of the key. For a wrong field, the message names the entry or `overrides`, and gives the `repr()` of the field. Exception: [known_limitations.md](known_limitations.md): 54.
5. **Use of the fields.**
   1. `name`: the configuration name (test_definition_7.md: 7).
   2. `model`: the flag `--model` (item: 3.1.6).
   3. `args`: the other flags (item: 3.1.6).
   4. `runner`: only the check of item: 3.1.4.4.
   5. `num_gpus`: the option `--nproc_per_node=<num_gpus>`, which the launcher puts before the flags of item: 3.1.6, as CI
      gives this field to `xdit` ([run.py:544-545](../../../../.ci/run.py#L544-L545)). The launcher gets N from the
      flags as `xdit` does (HL120, item: 3.1.6.4). [processes.md](processes.md) describes how. **Shared with CI**
      (future_work/ci_refactoring.md: 2.5).
   6. `tags`: no effect in version 1. The item "Hardware tags" of [future_work/index.md](future_work/index.md)
      describes a future use.
   7. `revision` and `entrypoint`: no effect. CI uses `revision` only to download the model
      ([run.py:257-263](../../../../.ci/run.py#L257-L263), [run.py:672-676](../../../../.ci/run.py#L672-L676)), and it
      does not use `entrypoint` with the `xdit` runner ([run.py:540-542](../../../../.ci/run.py#L540-L542)).
6. **Flags** (TD50). The launcher builds the command-line flags from the xDiT settings of the instance (test_definition_3_2.md: 3.2) with the rules of CI ([run.py:581-606](../../../../.ci/run.py#L581-L606)). **Shared with CI**
   (future_work/ci_refactoring.md: 2.4).
   1. `--model <model>` is the first flag. Only the option `--nproc_per_node` of item: 3.1.5.5 comes before it.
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
      ranks get only the other flags. processes.md describes these steps.
7. **Parse** (TD50). The rank parses the flags that the launcher gives it (item: 3.1.6.4) with the parser of the xDiT
   runner: `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`, as
   `xfuser.runner.main()` does
   ([runner.py:198-199](../../../xfuser/runner.py#L198-L199)). The launcher parses all flags first, as `xdit` does
   (HL120). Its parser has all options of the parser of the rank ([cli.py:93-111](../../../xfuser/cli.py#L93-L111)),
   so a flag error ends the launcher before a rank starts (TD140). If the parser of the rank still finds an error, it
   ends the rank, so the instance ends as a crash ([requirements_IA.md](requirements_IA.md): IA80). [instance_a.md](instance_a.md) describes the rank.
