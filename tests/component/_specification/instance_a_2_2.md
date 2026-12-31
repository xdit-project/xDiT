# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See [instance_a.md](instance_a.md)

### 2.2 Rank input and environment

1. **Owner.** This section owns the interface between the launcher and the rank. The launcher builds the rank input
   from its own input ([processes.md](processes.md)). The configuration fixture makes the fields `expected_flags`,
   `expected_fields` and `reference` ([pytest_integration.md](pytest_integration.md)). `RankInput` of
   `harness/rank_input.py` is the code of this interface ([instance_a_2_3.md](instance_a_2_3.md): 2.3). The launcher, the rank and the tests of the
   harness use it, so the field names and the check of item: 2.2.4 exist once.
   `RankInput` is a dataclass that is not frozen. Thus a field can change after the construction, and `to_json()`
   repeats the check of `reference` (item: 2.2.4). Its fields are keyword-only, because a positional call that swaps two of the lists of `str` would pass each check. `reference` has
   the default `None`.
2. **Transport.** The rank input is one JSON object encoded with strict JSON (`allow_nan=False`, [requirements_HL.md](requirements_HL.md): HL160, no float-string
   decoding), in one command-line argument. The encoder, the decoder and `ensure_ascii` are those of [files_new_1.md](files_new_1.md): 1.
   `to_json()` uses the default separators of `json.dumps()` and writes the keys in the order of the table of item: 2.2.3. A
   reader does not depend on this order. Because `torchrun` runs
   `string.Template.safe_substitute(local_rank=str(local_rank))`
   ([`macros.substitute()`](_facts/torchrun-macros-substitute.md)) on every worker CLI argument before spawning ranks,
   the launcher escapes every `$` in the serialized JSON string to `$$` when building the `torchrun` command line.
   `RankInput.to_json()` itself stays unescaped for direct invocations.
   Linux limits the length of one argument to `MAX_ARG_STRLEN`, which is 32 pages: 128 KiB with pages of 4 KiB. The
   launcher rejects a `$`-escaped rank input whose UTF-8 encoding has `os.sysconf("SC_PAGE_SIZE") * 32` bytes or more,
   as an error of the launcher ([requirements_TD.md](requirements_TD.md): TD140, processes.md). The limit then holds also if the kernel counts
   the terminating NUL byte. The rank inputs of the configurations of [index.md](index.md): 2.2.3, are much
   smaller.
3. **Fields.**

   | Field | Type | Content |
   |---|---|---|
   | `instance` | `"A"` or `"B"` | The instance of the rank. |
   | `config_dir` | `str` | The absolute path of the configuration directory in `--xdit_data_dir` ([requirements_FD.md](requirements_FD.md): FD20). It exists when the rank starts ([requirements_PI.md](requirements_PI.md): PI60.3). The rank log and the data files go into it ([requirements_RL.md](requirements_RL.md): RL10, TD75). |
   | `flags` | list of `str` | The runner flags: the command-line flags of the instance without the torchrun options (TD50, HL120; [test_definition_3_1.md](test_definition_3_1.md): 3.1.6.4). |
   | `expected_flags` | list of `str` | The flags of only the settings that the layers of [test_definition_3_2.md](test_definition_3_2.md): 3.2.2-3.2.3 set, built with the flag builder of test_definition_3_1.md: 3.1.6. Thus the first two items are `--model` and the model. The rank parses them for the check of [instance_a_3_4.md](instance_a_3_4.md): 3.4.3. |
   | `expected_fields` | list of `str` | The names of the settings that layers 2 and 3 set or remove, as the parser of the xDiT runner names them (the `dest` of the option, for example `use_torch_compile`). instance_a_3_4.md: 3.4.3 checks these fields. |
   | `cases` | list of `str` | The case identifiers of the selected cases, in the order of `components` ([test_definition_2_2.md](test_definition_2_2.md): 2.2.4). It is not empty. |
   | `reference` | `dict[str, object] \| None` | In B only: the parameters of B that the rank uses, for example the reference dtype ([requirements_IB.md](requirements_IB.md): IB10.1). [instance_b_new.md](instance_b_new.md): 3 defines its inner fields, and `InstanceB.__init__()` checks them. The JSON object of A has no `"reference"` key, and `RankInput.reference` is `None` in A. |

4. **Check.** `RankInput.__post_init__()` and `RankInput.to_json()` require `reference is None` for `"A"` (omitting
   the `"reference"` key from the serialized JSON) and `isinstance(reference, dict)` for `"B"`. `RankInput.from_json()`
   checks that the decoded JSON root is a `dict` with the exact permitted key set (no unknown keys; `"reference"`
   present if and only if `instance == "B"` and a `dict`), `instance in ("A", "B")`, `config_dir` is a non-empty
   absolute path (`os.path.isabs`), `flags`, `expected_flags`, `expected_fields` and `cases` are `list` objects whose
   elements are all `str`, and `cases` is non-empty with no empty strings and no duplicates. Each of these checks raises `ValueError` if it fails,
   also for a value of a wrong type, and so does the decoder (files_new_1.md: 1.5). Thus `main()` catches one exception type of
   `from_json()`. The message names the field or the key and the rule. `to_json()` also raises the exceptions of the encoder
   (files_new_1.md: 1.4). `main()` also checks that
   `len(sys.argv) == 2`, that `LOCAL_RANK` matches `0|[1-9][0-9]*` and `LOCAL_WORLD_SIZE` matches `[1-9][0-9]*`
   (canonical ASCII decimal integers), and that `W >= 1` and `0 <= rank < W` (HL120, RL10, RL30). An error in any of
   these checks is a defect of the harness: `main()` prints the reason to stderr and returns `1` ([instance_a_2_7.md](instance_a_2_7.md): 2.7) before
   it creates its rank log. The instance then ends as a crash (TD120.2), and the launcher creates the missing rank log
   (RL10).
5. **Environment.** torchrun sets these variables for each rank:
   1. `LOCAL_RANK`: the rank number in the name of the rank log (RL10);
   2. `LOCAL_WORLD_SIZE`: W of the record `started=true` (RL30);
   3. the variables that `torch.distributed` reads, for example `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and
      `MASTER_PORT`. With a non-empty `RANK`, the import of `xfuser.runner` does not change them
      ([runner.py:18-22](../../../xfuser/runner.py#L18-L22)).

   The rank imports `harness` through the `PYTHONPATH` that it inherits through the launcher and torchrun
   ([test_definition_1.md](test_definition_1.md): 1.3.3). The launcher has no code for this.
6. **Runner factory** (HL20, HL140). The environment variable `XDITTEST_RUNNER_FACTORY` names the factory of the
   runner as `<module>:<qualified name>`. When the variable is absent from `os.environ`, the factory is
   `xfuser.runner:xFuserModelRunner`. If the variable is present with an empty string `""`, it is treated as set to an
   invalid specification (not as unset), so the rank logs `runner_factory=""`, warns on rank 0, and fails in
   `load_factory()`. The tests of the harness set the variable to build a fake runner, which HL20 permits for them.
   1. **Contract.** `factory(args)` gets the `dict` of the parsed flags. It returns an object with the attributes
      `config` and `model` and the methods `print_args(args)`, `preprocess_args(args) -> dict`,
      `initialize(input_args)`, `run(input_args)` and `cleanup()`, which have the meaning of the members of
      `xFuserModelRunner` with these names.
      1. `config` has the fields of `xFuserArgs` that the support check reads (instance_a_3_4.md: 3.4). A fake runner can make
         it with `xFuserArgs.from_runner_args(args)`
         ([args.py:1806-1810](../../../xfuser/config/args.py#L1806-L1810)), as `xFuserModelRunner` does.
      2. `model` is the runner model object (index.md: 3.1.1).
      3. When `initialize()` returns, the default process group of `torch.distributed` is initialized, because the
         later phases use collectives (RL80, RL100). A runner on a GPU also sets the device of the rank. A runner on
         CPU initializes the default process group with the backend `gloo` and sets no device. The rank program then
         runs in CPU mode ([instance_a_2_8.md](instance_a_2_8.md): 2.8).
      4. The flags of a configuration with a fake runner are flags of the xDiT runner, because the launcher parses
         them with the parser of `xdit` before the ranks start (HL120).
   2. **Resolution.** `instance_rank.py` reads the variable only as `os.environ.get("XDITTEST_RUNNER_FACTORY")`
      ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.1). `load_factory(spec: str | None)` of `xdit_runner.py` returns `xFuserModelRunner` from
      `xfuser.runner` when `spec is None`. Otherwise it raises `ValueError` if `spec` does not have exactly one `:` (also for `""`), or if the module name is empty or relative, or if the qualified name is empty. Then it imports the module, walks `.split(".")` of the qualified name with `getattr()`,
      and raises `TypeError` if the result is not callable. An exception of the import or of `getattr()` leaves the function unchanged. The rank calls `load_factory()` after `process_setup()`, because the default
      factory module `xfuser.runner` imports torch (instance_a_2_3.md: 2.3.3). `build_runner(namespace, factory=None)` defaults to
      `xFuserModelRunner` when `factory is None` ([instance_a_3_3.md](instance_a_3_3.md): 3.3), so the API that benchmarks use (HL100) does not read
      the variable.
   3. **Reason for an environment variable.** It reaches the ranks through pytest, the launcher and torchrun, and the
      configuration call (test_definition_2_2.md: 2.2) and the pytest options (PI20) need no
      parameter for it.
   4. **Guard.** A variable that stays set by mistake replaces the xDiT runner in a real run. Thus the rank writes the
      record `runner_factory=<value>` when the variable is present in `os.environ`, and rank 0 (`int(LOCAL_RANK) == 0`)
      prints a warning to stderr (instance_a_2_6.md: 2.6.1.3).
