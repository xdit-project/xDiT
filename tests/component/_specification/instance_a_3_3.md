# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 3. phase=initialization

See [instance_a_3.md](instance_a_3.md)

### 3.3 Build of the runner

1. `build_runner(namespace, factory=None)` of `xdit_runner.py` defaults `factory` to `xFuserModelRunner` when `factory`
   is `None`, and calls `factory(vars(namespace))` with the factory of [instance_a_3_1.md](instance_a_3_1.md): 3.1.3, as `main()` calls
   `xFuserModelRunner(args)` ([runner.py:200-201](../../../xfuser/runner.py#L200-L201)). Then it calls
   `runner.print_args(vars(namespace))`, as `main()` does ([runner.py:202](../../../xfuser/runner.py#L202-L202)).
   `print_args()` logs only from the last rank
   ([runner_utils.py:25-48](../../../xfuser/core/utils/runner_utils.py#L25-L48)).
2. `xFuserModelRunner.__init__()` ([runner.py:85-98](../../../xfuser/runner.py#L85-L98)) does these steps:
   1. it loads the runtime of xDiT (`_model_registry()`);
   2. it makes the `xFuserArgs` object with `from_runner_args()`. `__post_init__()`
      ([args.py:411](../../../xfuser/config/args.py#L411-L411)) sets derived settings, for example `cache_method`
      ([args.py:468-482](../../../xfuser/config/args.py#L468-L482));
   3. it calls `create_config()`, which initializes the distributed environment if it is not initialized, and takes
      the world size from `torch.distributed` ([args.py:1899-1902](../../../xfuser/config/args.py#L1899-L1902));
   4. it builds the runner model object. The constructor applies the defaults of the model to the `xFuserArgs`
      object, for example the default attention backend
      ([base_model.py:456](../../../xfuser/model_executor/models/runner_models/base_model.py#L456-L456),
      [base_model.py:792-803](../../../xfuser/model_executor/models/runner_models/base_model.py#L792-L803)), and
      validates the configuration
      ([base_model.py:457](../../../xfuser/model_executor/models/runner_models/base_model.py#L457-L457)). It does not
      load the weights. `initialize()` loads them ([instance_a_4.md](instance_a_4.md): 4).
3. **N** ([requirements_HL.md](requirements_HL.md): HL120). xDiT checks that N matches the parallel degrees. `add_runner_args()` does not expose
   `--dit_parallel_size` (which is registered only in `add_cli_args()`,
   [args.py:766](../../../xfuser/config/args.py#L766-L766)), so `dit_parallel_size` keeps its dataclass default `0`
   ([args.py:258](../../../xfuser/config/args.py#L258-L258)) and `create_config()` sets it to `world_size`
   ([args.py:1904-1905](../../../xfuser/config/args.py#L1904-L1905)). Then the parallel configurations check their
   degrees against it: `DataParallelConfig` ([config.py:140-145](../../../xfuser/config/config.py#L140-L145)),
   `TensorParallelConfig` ([config.py:183](../../../xfuser/config/config.py#L183-L183)), `FullyShardConfig`
   ([config.py:194-196](../../../xfuser/config/config.py#L194-L196)), `PipeFusionParallelConfig`
   ([config.py:217-218](../../../xfuser/config/config.py#L217-L218)), and `ParallelConfig`, which requires that the
   product of the degrees is equal to the world size ([config.py:254-264](../../../xfuser/config/config.py#L254-L264)).
   The `AssertionError` or `ValueError` ends the rank ([instance_a_2_7.md](instance_a_2_7.md): 2.7), so the instance ends as a crash ([requirements_IA.md](requirements_IA.md): IA80). The
   harness has no check of its own (HL120).
   1. **`PYTHONOPTIMIZE`.** Most of these checks are `assert` statements. Python removes them when `PYTHONOPTIMIZE`
      has a non-empty value other than an integer equal to `0` (`__debug__` stays `True` for `""` and `"0"`). torchrun
      gives the environment to the ranks. Thus the launcher stops with an error of the launcher ([requirements_TD.md](requirements_TD.md): TD140) when
      `PYTHONOPTIMIZE` is set to a non-empty value that does not parse as integer `0` (mirroring the `PET_*` and
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD` runtime rules), and the message names the variable and these checks
      ([processes.md](processes.md)). The option `-O` of the launcher needs no check: torchrun starts the ranks
      without it.
4. **Reason for the two-stage support check around the build in phase=initialization**.
   1. **Why a pre-build check is needed before `build_runner()`:** `xFuserModelRunner.__init__()` runs
      `xFuserModel._validate_config()` ([base_model.py:457](../../../xfuser/model_executor/models/runner_models/base_model.py#L457-L458)).
      In instance B, `process_setup()` blocks vendor packages such as `aiter` before `build_runner()`. If a hyphenated
      user key defeats layer 2 or layer 3 (for example `gemm-quantization: low=fp4,high=fp6` or `use-fp8-comms: true`),
      or if the user selects `Reference(self_attention_backend="aiter_fp8")` on MiniMax-H3 (whose `_validate_config()`
      imports `aiter` at [minimax_h3.py:779-784](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L779-L784)),
      running `build_runner()` first crashes inside `_validate_config()` instead of reporting `UNSUPPORTED` as required
      by [test_definition_3_2.md](test_definition_3_2.md): 3.2.4, and [requirements_IB.md](requirements_IB.md): IB80. Checking expected settings, explicit IB80
      backends, and explicit unsupported flags right after `parse_flags()` returns `UNSUPPORTED` cleanly and avoids
      the construction of the runner and the initialization of `torch.distributed` for those configurations. The functions that read the backend facts still import parts of the xDiT runtime.
   2. **Why a post-build check is still needed after `build_runner()`:** Some unsupported conditions depend on defaults
      or derived settings that only `xFuserArgs.__post_init__()` or the model constructor populates (item: 3.3.2.4) — for
      example `hybrid_gemm_schedule` loaded from a `gemm_config` file
      ([args.py:651-662](../../../xfuser/config/args.py#L651-L662)), FastH3 setting the default attention backend
      `TRITON_VSA_H3` which declares `Sparsity.H3`
      ([minimax_h3.py:1102](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)), or a model
      setting `cross_attention_backend` in its constructor. xDiT separates the build
      ([runner.py:85-98](../../../xfuser/runner.py#L85-L98)) from weight loading in `initialize()`
      ([runner.py:107-120](../../../xfuser/runner.py#L107-L120)).
   3. **Remaining build-failure cost:** A configuration whose unsupported setting comes only from inside `gemm_config`
      (or an invalid configuration that xDiT itself rejects in `_validate_config()`) can still fail inside
      `build_runner()`, ending the instance as a crash (IA80) rather than UNSUPPORTED. The user is responsible for a
      configuration that xDiT itself rejects (TD200).
