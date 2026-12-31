# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See instance_a.md

### 2.3 Modules

All modules are in the harness package ([test_definition_1.md](test_definition_1.md): 1.3).

| Module | Content | Dependencies |
|---|---|---|
| `harness/instance_rank.py` | The rank program: `main()`, `RankLogHolder`, the order of the phases, the read of `XDITTEST_RUNNER_FACTORY` ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6.2), and the top level of [instance_a_2_7.md](instance_a_2_7.md): 2.7. | All other modules of this table except `rank_log_model.py`. Also `torch` and `torch.distributed`. It imports the modules that import torch or xfuser only inside functions, after `process_setup()` (item: 2.3.3). |
| `harness/rank_input.py` | `RankInput`: the fields of instance_a_2_2.md: 2.2, `to_json()` and `from_json()` with strict JSON (`allow_nan=False`, [requirements_HL.md](requirements_HL.md): HL160), and the check of instance_a_2_2.md: 2.2.4. | `json_codec.py`. No torch, no xfuser and no pytest. |
| `harness/json_codec.py` | The encoder and the decoder of strict JSON ([files_new_1.md](files_new_1.md): 1). | None: no torch, no xfuser, no rank log and no pytest. It is not a part of `data_files.py`, because that module imports torch. |
| `harness/extension_points.py` | `ExtensionPoints`: one method for each extension point ([instance_a_2_4.md](instance_a_2_4.md): 2.4), and `AuditIssues`: the texts of the audit issues of B (instance_a_2_4.md: 2.4.4). | `rank_input.py`, `replay_lists.py` (`ListsOfA`, [instance_a_6_4.md](instance_a_6_4.md): 6.4.6), and `support.py` (`SupportFacts`, [instance_a_3_4.md](instance_a_3_4.md): 3.4). No torch and no xfuser at module level. |
| `harness/instance_b.py` | `InstanceB(ExtensionPoints)`: the steps of B ([instance_b_new.md](instance_b_new.md)). | `rank_input.py`, `reference_dtype.py`, `extension_points.py`, `replay_lists.py`, `support.py`, `data_files.py` (`rebuild_inputs()`; imported inside `cast_inputs_of_a()`, which runs after `process_setup()`), `rank_log.py` (`exception_texts()`), `rank_log_reader.py` (`read_records()`), and `rank_log_name()` of [requirements_appendix_a.md](requirements_appendix_a.md) (instance_a_6_4.md: 6.4). No torch and no xfuser at module level. |
| `harness/reference_dtype.py` | The permitted names of the reference dtype, `make_reference()` and `read_reference()` for the field `reference` of the rank input, and `cast_target()`, the mantissa rule (instance_b_new.md: 3-4). | None at module level: no torch, no xfuser, no rank log and no pytest. `cast_target()` imports torch inside the function. The configuration decorator and the configuration fixture also use the module. |
| `harness/rank_log.py` | The writer of the rank log, `record_line()`, `format_timestamp()`, `parse_timestamp()` and `record_time()` ([instance_a_2_5.md](instance_a_2_5.md): 2.5), `end_rank()`, `end_with_exception()`, `exception_texts()`, `Problem` and `problem_fields()` (instance_a_2_7.md: 2.7). | `json_codec.py` and the names of requirements_appendix_a.md. No torch, no xfuser and no pytest. |
| `harness/rank_log_reader.py` | `read_records()` and `append_records()`: the read of a rank log and the append after its rank ended ([files_new_4.md](files_new_4.md): 4). | `json_codec.py` and `rank_log.py` (`record_line()`, `format_timestamp()`, `parse_timestamp()` and `record_time()`). No torch, no xfuser and no pytest. |
| `harness/rank_log_model.py` | The record model of a rank log: `call_class()`, `RankLog` with its parts, `read_rank_log()` and `read_rank_logs()` ([files_new_5.md](files_new_5.md): 5). The launcher and the pytest part use it, and the ranks do not. | `rank_log_reader.py`, `rank_log.py` (`parse_timestamp()` and `record_time()`) and `rank_log_name()` of requirements_appendix_a.md. No torch, no xfuser and no pytest. |
| `harness/device.py` | The steps that depend on the device, and CPU mode ([instance_a_2_8.md](instance_a_2_8.md): 2.8). | torch. No rank log, no pytest and no xfuser. |
| `harness/xdit_runner.py` | `setup_logging()`, `parse_flags()`, `load_factory()`, `build_runner()`, `support_facts()`, `pre_build_support_facts()` and `load_model()`, and the calls of `setup_logging()` and `print_args()` of the xDiT runner (instance_a_2_2.md: 2.2, [instance_a_3.md](instance_a_3.md): 3, [instance_a_4.md](instance_a_4.md): 4). | `xfuser` and `support.py` (`SupportFacts` and `BackendFacts`). It uses neither the rank log nor pytest. |
| `harness/support.py` | `SupportFacts` with `BackendFacts`, `pre_build_unsupported_reasons()` and `unsupported_reasons()`: the pre-build and post-build support checks of instance_a_3_4.md: 3.4. Pure functions of parsed flags, `runner.config`, `SupportFacts`, and `expected_fields`. | None: no torch, no xfuser, no rank log and no pytest. |
| `harness/capture.py` | `run_phase()` and `Capture`, the steps of phase=run ([instance_a_5.md](instance_a_5.md): 5). | `call_tracking.py` ([component_paths_1.md](component_paths_1.md): 1.4), `data_files.py`, `device.py`, `extension_points.py`, `json_codec.py` (`encode_json()`), `rank_log.py` (the writer, `exception_texts()`, `Problem`, `problem_fields()` and `end_with_exception()`), and `data_file_name()` and `check_basename_length()` of requirements_appendix_a.md. No pytest. |
| `harness/data_files.py` | The data files of a call ([requirements_FD.md](requirements_FD.md): FD30): `UnsupportedData`, `ReadInputs`, `save_inputs()` and `save_outputs()` ([instance_a_5_3.md](instance_a_5_3.md): 5.3, [instance_a_5_4.md](instance_a_5_4.md): 5.4), `is_supported_tensor()` (instance_a_5_4.md: 5.4.1), `read_inputs()` and `read_outputs()` ([instance_a_7_4.md](instance_a_7_4.md): 7.4), `alignment_warnings()` ([instance_a_7_5.md](instance_a_7_5.md): 7.5), `compare_outputs()` ([instance_a_7_7.md](instance_a_7_7.md): 7.7), `input_tensors()` and `rebuild_inputs()` (instance_a_5_3.md: 5.3.5.3, 5.3.7), `flatten_outputs()` (instance_a_5_4.md: 5.4.1), and the content identifiers ([requirements_TD.md](requirements_TD.md): TD75.4). [files_new_3.md](files_new_3.md): 3 gives the names and the content of the files. The rules of the containers are in these three functions only. All other code that walks or copies the inputs or the outputs calls them. | torch, NumPy, PIL, `device.py` (`RngStates` of instance_a_2_8.md: 2.8.3.1, and the alignments of instance_a_2_8.md: 2.8.3.7) and `weights_only_env.py`. No rank log, no pytest and no xfuser. |
| `harness/after_run.py` | `after_run_phase()`, the steps of phase=after_run ([instance_a_6_1.md](instance_a_6_1.md): 6.1). | `replay_lists.py`, `capture.py`, `extension_points.py`, `rank_log.py` (the writer) and `torch.distributed`. No pytest. |
| `harness/replay_lists.py` | The pure functions of [requirements_RL.md](requirements_RL.md): RL80: `compare_replay_lists()` with `Comparison` and `Mark` ([instance_a_6_2.md](instance_a_6_2.md): 6.2), and `calls_of_a()` and `calls_not_found()` with `ListsOfA` (instance_a_6_4.md: 6.4). | None: no torch, no xfuser, no rank log and no pytest (instance_a_6_2.md: 6.2). |
| `harness/replay.py` | `replay_phase()`, the steps of phase=replay ([instance_a_7.md](instance_a_7.md): 7). | `data_files.py`, `device.py`, `rank_log.py` (the writer, `exception_texts()`, `Problem`, `problem_fields()` and `end_with_exception()`), `extension_points.py`, `capture.py` (the call-to-case map and `dumped_paths()`, [instance_a_5_8.md](instance_a_5_8.md): 5.8), `call_tracking.py` (`replay_target()`, [component_paths_5.md](component_paths_5.md): 5.7), `torch.distributed`, and `data_file_name()` of requirements_appendix_a.md. No pytest. |
| `harness/weights_only_env.py` | `forced_weights_only_value()` (instance_a_7_4.md: 7.4.5). | None: no torch, no xfuser, no rank log and no pytest. The launcher also uses it ([processes.md](processes.md)). |

1. Only `instance_rank.py` knows the order of the phases. It calls the modules of the phases and gives them their
   inputs.
2. No module imports `instance_rank.py`. Reason: `python -m harness.instance_rank` runs the file as the module
   `__main__`. An import of `harness.instance_rank` would run the file a second time as another module, with other
   class objects. For this reason, the base class of `InstanceB` is in `extension_points.py`.
3. **Imports before `process_setup()`** ([requirements_IB.md](requirements_IB.md): IB10.4). The rank program imports no torch and no xfuser before it calls
   `process_setup()`. B's `process_setup()` imports torch itself, after it blocks the vendor packages (IB10.4). Thus `harness/__init__.py`, which the start of `harness.instance_rank` imports first,
   `instance_rank.py`, `rank_input.py`, `extension_points.py`, `instance_b.py`, `reference_dtype.py`, `rank_log.py`, `rank_log_reader.py`, `support.py`,
   `replay_lists.py`, and the modules that they import at module level do not import torch or xfuser. test_definition_1.md: 1.3 states the rule for `harness/__init__.py`. `xfuser.runner` imports torch at module level
   ([runner.py:3](../../../xfuser/runner.py#L3-L3)), so the rank imports `xdit_runner.py`, `device.py`,
   `call_tracking.py`, `capture.py`, `data_files.py`, `after_run.py` and `replay.py` only after `process_setup()`.
   `instance_rank.py` imports `instance_b.py` at module level, also in A. Reason: `instance_b.py` follows the same rule, so an import only in B has no advantage.
   1. Reason for the rule for torch: `import torch` loads the device backends that installed packages register as
      entry points of the group `torch.backends`
      ([__init__.py:3017-3054](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3017-L3054),
      [__init__.py:3076-3077](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3076-L3077),
      torch 2.13). Thus torch can import other packages before `process_setup()` blocks them.
4. **Benchmarks** (HL100). `xdit_runner.py`, `support.py`, `data_files.py`, `device.py`, and `weights_only_env.py`,
   like `component_paths.py` and `call_tracking.py` (component_paths_1.md: 1.4), use
   neither the rank log nor pytest. Benchmark scripts can use them. `harness/__init__.py` imports no harness module and
   no pytest at module level (test_definition_1.md: 1.3), so an import of these modules
   imports no pytest.
