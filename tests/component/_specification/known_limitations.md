# Known limitations

This file lists known limitations that aren't listed as a future work item in `./future_work/index_new.md` or `./future_work/index.md`.

## 1 The cosine metric is reported but never checked

The harness reports the cosine similarity but does not check it against a tolerance.

Backlinks:
1. [requirements_TM.md](requirements_TM.md): TM10

## 2 The output comparison ignores several tensor and container properties

The comparison does not look at strides, memory format, storage offset, device, conj and neg bits, tensor versus `Parameter`, `requires_grad`, container types or empty containers. It also does not see that one output is a NumPy array or a PIL image and the other is a tensor with the same dtype, sizes and bytes, and it does not see the color table of an image with a palette or the mode of an image, for example RGB against YCbCr with the same bytes, because the harness converts arrays and images to tensors before the comparison ([component-argument-types.md](_facts/component-argument-types.md): fact 10). These differences alone do not cause a fidelity mismatch if the output names and the compared leaves stay the same. Equal boolean values can have different bytes: the tensor of an image of the mode `1` has the byte 255 for a true value, and other boolean tensors normally have the byte 1, so the fidelity check, which compares the bytes, finds a difference between them ([save-implicit-state.md](_facts/save-implicit-state.md): fact 4). The alignment check also skips 0-element tensors and tensors that B's cast creates, so an alignment change on them is not reported.

Backlinks:
1. [instance_a_7_7.md](instance_a_7_7.md): 7.7.3
2. [instance_a_7_5.md](instance_a_7_5.md): 7.5.2
3. [test_definition_5_2.md](test_definition_5_2.md): 5.2.2.1

## 3 Calls with unsupported argument or output types are UNSUPPORTED

If a call has an input or an output of a type that the harness does not permit, the rank has no data of this call to compare. The call gets UNSUPPORTED, or CALL_EXCEPTION if the call or the device synchronization directly after it raises an exception ([requirements_RL.md](requirements_RL.md): RL60, RL65.1). The case of this component then cannot pass: it gets an error if no pair of ranks has data of the case, and otherwise it fails ([requirements_PM.md](requirements_PM.md): PM20, PM40.4, PM50). If only a replay returns such an output, the fidelity check gives FIDELITY_FAILED, and the replay of the inputs of A gives REPLAY_WRITE_FAILED.

1. Inputs and outputs can contain exact `torch.Tensor` and `torch.nn.Parameter` objects (strided, not nested, on CPU or CUDA), and `float`, `int`, `bool`, `str` and `None` values.
2. Only inputs can also contain `torch.Generator` objects. The containers of the inputs are exact `tuple`, `list`, `dict`, `OrderedDict` and `defaultdict` objects, named tuples and dataclass instances that are not mappings.
3. Inputs can contain PIL images, but no NumPy arrays. Outputs can contain both, except an array or an image that torch cannot represent (for example an array of strings or of objects, or an image of the mode `I;16B`) and an instance of a subclass of `numpy.ndarray`, for example a masked array. The containers of the outputs are tuples, lists, mappings and dataclass instances, also subclasses.
4. Examples of values that are not permitted: `nn.Module` inputs; sparse, nested, `meta`, `DTensor` and `FakeTensor` tensors; mappings with keys that are not `str`; a `set` or a `frozenset`; a `BaseOutput` as an input; cyclic containers; dataclass fields that raise `AttributeError`; `torch.dtype` and `torch.device` objects.
5. Known arguments of xDiT and diffusers components that are not permitted (component-argument-types.md: facts 1, 6, 8; [set-timesteps-encoder-types.md](_facts/set-timesteps-encoder-types.md): fact 1): `torch.dtype` and `torch.device` arguments of some embedding modules, a `torch.device` and, in some pipelines, a NumPy array in `set_timesteps()` of a scheduler, the `torch.device` of `encode_prompt()` and the `torch.dtype` and `torch.device` of `prepare_latents()` in the Wan I2V pipeline, a `torch.Size` in an upsampling block of the diffusers UNet, `QwenImage21KVCache` of the Qwen-Image-2.1 transformer, `BlockMask` of flex attention, and `MiniMaxH3VSAMetadata`.
6. The walk over the inputs does not look inside a permitted value that is not a container, and of a mapping it sees only the items. A tensor in one of these places gets no check, and B does not cast it: the `info` dictionary of a PIL image, an attribute of an instance of a subclass of `float`, `int` or `str`, an attribute of an `OrderedDict`, and the `default_factory` of a `defaultdict`. The copy of an `OrderedDict` for the cast or for a clone also does not have the attributes of the original. No xDiT or diffusers component with such an input is known.
7. Known outputs of diffusers and transformers components that are not permitted (set-timesteps-encoder-types.md: facts 2-3): the `DiagonalGaussianDistribution` that `encode()` of `AutoencoderKL` and of `AutoencoderKLWan` returns, and the `DynamicCache` that some text encoders return with their default arguments, for example the tested Qwen3 and Mistral models.

Backlinks:
1. test_definition_5_2.md: 5.2.2
2. TM10, TM40
3. RL60
4. [requirements_FD.md](requirements_FD.md): FD30.3
5. [files_new.md](files_new.md): 3.3-3.4
6. [instance_a_5_3.md](instance_a_5_3.md): 5.3.2.2, 5.3.7
7. [instance_a_5_4.md](instance_a_5_4.md): 5.4.1

## 4 Tensors with unsupported dtypes or flags are UNSUPPORTED

Input tensors with a dtype outside the permitted list (for example `torch.complex32`, quantized dtypes, `bits*` dtypes, integer dtypes narrower than 8 bits), tensors with the neg bit, and tensors of a dtype of instance_a_5_3.md: 5.3.2.5 whose storage size is not divisible by the element size make the call UNSUPPORTED. The harness also rejects output tensors that are quantized or have a sub-byte integer dtype, the dtype `torch.float4_e2m1fn_x2` or a `bits*` dtype, so a call that returns them is UNSUPPORTED. No part of the harness supports quantized tensors.

Backlinks:
1. instance_a_5_3.md: 5.3.2.4-5.3.2.5, 5.3.3
2. instance_a_5_4.md: 5.4.1.3-5.4.1.4

## 5 Data and metrics file names longer than 255 bytes are not supported

The encoded call identifier is not shortened. A data file name over `NAME_MAX` (255 bytes) makes the call UNSUPPORTED, so it is neither dumped nor replayed. A metrics file name over 255 bytes raises `ValueError` during collection, so that case cannot be collected. Each non-ASCII character takes 6 to 12 bytes in an encoded name, so long or non-ASCII paths hit the limit sooner. The 255-byte limit is documented only for ext4, XFS, Btrfs and tmpfs.

Backlinks:
1. [component_paths_8.md](component_paths_8.md): 8.3
2. FD40
3. [requirements_appendix_a.md](requirements_appendix_a.md): `NAME_MAX`
4. requirements_appendix_a.md: `check_basename_length()`
5. requirements_appendix_a.md: `metrics_file_path()`
6. instance_a_5_3.md: 5.3.2.1
7. [instance_a_5_5.md](instance_a_5_5.md): 5.5.1

## 6 Restricted alphabets for configuration names and content identifiers

Configuration names must match the form of [requirements_TD.md](requirements_TD.md): TD80 (ASCII letters, digits, `_`, `.`, `-`; not starting with `.` or `-`; at most 200 characters), and content identifiers must match `[A-Za-z0-9.-]+`. Other values raise `ValueError`. The appendix does not say how a configuration with such a name is reported, or which layer guarantees the content identifier alphabet for callers. The claim that the encoded case identifier is safe for pytest's `-k` grammar is shown only for pytest 7.0 and later.

Backlinks:
1. requirements_appendix_a.md: `CONFIG_NAME_MAX`
2. requirements_appendix_a.md: `_TEST_ID_CODEC`
3. requirements_appendix_a.md: `check_config_name()`
4. requirements_appendix_a.md: `_CONTENT_ID_RE`
5. requirements_appendix_a.md: `data_file_name()`, `parse_data_file_name()`

## 7 The data root and the metrics root must be separate directories

`check_roots` rejects equal roots and roots that contain each other, because a fresh run deletes configuration directories under the data root and the metrics files must never be deleted. A metrics directory cannot be placed inside the data root.

Backlinks:
1. requirements_appendix_a.md: `check_roots()`

## 8 Diffusers attention processors cannot be tested

The attention module passes itself (an `nn.Module`) as the argument `attn` to the processor, and the input check FD30.3 does not permit it. The same holds for any component whose call inputs contain a non-permitted object (item: 3). Some processors of diffusers are modules with their own `__call__()`, which does not run the module hooks, for example `IPAdapterAttnProcessor2_0`. The harness does not see their calls, so their case gets NOT_REACHED ([processor-misses-hooks.md](_facts/processor-misses-hooks.md): facts 1-2). No xDiT code loads these processors.

Backlinks:
1. [component_paths_1.md](component_paths_1.md): 1.1

## 9 The harness does not check that tracked components run on all ranks

Components that run on only some ranks are not supported in version 1. The user must choose components that run on all ranks. A violation shows only after the run, as CASE_CALLS_MISMATCH when ranks dump different calls, or as NOT_REACHED when a rank has no call, so the report does not name the cause. A crash, a hang or a difference between the replay lists of ranks can also be attributed to the wrong case.

Backlinks:
1. component_paths_1.md: 1.2
2. [requirements_HL.md](requirements_HL.md): HL10
3. HL50
4. RL80
5. [index.md](index.md): 2.2.1
6. index.md: 2.3.6

## 10 Equal call lists across ranks do not prove that the same code ran

The harness compares only call identifiers across ranks. Equal lists do not show that the same code ran in the calls. A case without a problem of its own can get CASE_CALLS_MISMATCH when another rank's current call in the same step belongs to another case (example: rank 0 with `[a1, a2, b1]`, rank 1 with `[a1, b1]`, where case b cannot pass).

Backlinks:
1. [instance_a_6_5.md](instance_a_6_5.md): 6.5.1-6.5.2
2. RL80

## 11 Container modules and non-indexable mappings cannot be listed as components

An `nn.ModuleList` or `nn.ModuleDict` is callable but has no `forward`, so a path that ends at it usually gets NOT_REACHED without a diagnostic. A path can index only an `nn.ModuleDict` with `[key]`; other mappings (for example a `dict` with string keys) are path errors, so components behind them cannot be listed. Elements that end with an index and cannot be intercepted (for example `funcs[0]` holding a plain function) are path errors.

Backlinks:
1. [component_paths_3.md](component_paths_3.md): 3.1.3.2
2. [component_paths_4.md](component_paths_4.md): 4.2.2.3
3. [requirements_CP.md](requirements_CP.md): CP15

## 12 Path validity depends on the selected cases and can differ between A and B

Stages 2 and 3 of the path checks see only the selected cases, so a path that is valid alone can get a path error when an earlier selected path also matches. A stage 1 path error in an earlier path can change which later paths are valid, and A and B check their paths separately, so the result can differ between them. The affected cases then fail. The specification calls this a limitation of version 1 and gives no fix.

Backlinks:
1. component_paths_4.md: 4.1.4-4.1.5
2. component_paths_4.md: 4.3.8
3. CP80.5

## 13 Path errors that need a model are found only after A is initialized

The model load cost is paid before such errors appear. The requirements accept this cost. Any collection error stops all tests of the pytest session unless `--continue-on-collection-errors` is given, so one wrong configuration blocks the others.

Backlinks:
1. CP140
2. [test_definition_1.md](test_definition_1.md): 1.9.6

## 14 Calls that bypass the interception are not counted

A direct `m.forward(...)`, a call through a reference saved before the interception (for example xDiT's `original_decode`) and a call through the class are real calls, but the harness does not capture them. The call counts and call identifiers therefore do not cover every call that the component receives. The attribute rule captures only calls that read the element from its attribute on the owner object.

Backlinks:
1. component_paths_3.md: 3.2.1 "Object rule", 3.2.2 "Attribute rule"
2. [component_paths_5.md](component_paths_5.md): 5.4.4
3. [component_paths_7.md](component_paths_7.md): 7.5
4. CP15

## 15 Interception of non-module objects uses monkey patches

Class swaps and attribute wrappers can make code that checks the exact class of an object take another branch than in production. The A-to-B comparison does not reveal this. The requirements accept it.

Backlinks:
1. CP85

## 16 Call counters and hook pairing assume one thread and nested calls

The counters have no lock, and the forward-hook stack pairing relies on properly nested calls in one thread. The assumption that xDiT calls components from one thread is not verified. If it fails, counts and hook pairing can break without a detected error.

Backlinks:
1. component_paths_5.md: 5.1.6
2. component_paths_5.md: 5.2.3

## 17 Wrong output records after re-raised exceptions and failing pre-hooks

If a module re-raises the exception that its caller is handling, the forward hook sees the same exception before and after the call and records the output as None. An earlier failing pre-hook in a recursive call, or an unpopped stack entry left by a caught non-`Exception` `BaseException`, can make the forward hook pop the wrong entry. No check detects these wrong records.

Backlinks:
1. component_paths_5.md: 5.2.6

## 18 A caught `BaseException` leaves a call open

A `BaseException` that is not an `Exception` (for example `KeyboardInterrupt`) skips `call_ended()`. This usually ends the rank, but if code catches it, the call stays open and the case cannot pass.

Backlinks:
1. component_paths_5.md: 5.5.6

## 19 Hook registration of module components is not tested

A torch error during hook registration ends the rank as a crash ([requirements_IA.md](requirements_IA.md): IA80) with no per-case diagnostic, because CP15 has no hook test.

Backlinks:
1. component_paths_4.md: 4.2.4.1
2. component_paths_5.md: 5.1.5

## 20 A rerun checks stored data, not the current model execution

A rerun uses the files of an earlier fresh run and starts neither A nor B. The user can change the tolerances. A request for a rerun is correct only if the fresh run ran to its end and covered the selected cases, and if nothing changed that affects a fresh run. The harness does not check that the stored data match the request. Without `--xdit_allow_rerun`, the harness does a fresh run.

Backlinks:
1. [requirements_PI.md](requirements_PI.md): PI10, PI40
2. [requirements_UC.md](requirements_UC.md): UC7
3. HL15
4. TM70.2
5. PI60.2.2-PI60.2.3

## 21 A fresh run deletes the data of unselected cases

A fresh run deletes the data of all cases of each configuration that has cases to run, including cases that the pytest selection excludes. The user must make sure that no wanted data is lost.

Backlinks:
1. PI60.2.3

## 22 Parallel sessions are not prevented

The harness has no configuration lock. If a new session starts while processes of an earlier session still write to the same data directory, the new session can delete their files. The harness does not prevent two sessions on the same data or metrics directory; the exclusive `"x"` open catches only a name collision. Configuration name uniqueness is checked only among modules imported by one session.

Backlinks:
1. PI60.2.3
2. FD10
3. TD70
4. [test_definition_7.md](test_definition_7.md): 7.4.4
5. [instance_a_2_5.md](instance_a_2_5.md): 2.5.1.1

## 23 A fidelity-check override flag turns a failure into a warning

When the flag is set, FIDELITY_FAILED on that instance does not fail the case. If B does not set the flag, B uses A's flag. A fidelity mismatch in such a configuration does not fail the test. The specification accepts this weakness.

Backlinks:
1. index.md: 3.4.5
2. index.md: 4.6
3. [test_definition_8.md](test_definition_8.md): 8.5

## 24 Silent memory corruption shows up in a later case

The synchronization and barrier at the end of each case attribute asynchronous GPU faults to the right case, but a fault that silently damages memory shows only in a later call, which then gets the status. The specification gives no way to attribute the fault, and accepts this.

Backlinks:
1. [processes.md](processes.md): 5.4
2. RL100
3. [instance_a_7_8.md](instance_a_7_8.md): 7.8.3

## 25 Deadlines include file operations and dumps

Call deadlines include the file operations of the call. `duration_excluded` of a save reaches the launcher only with the next record, so until then the save counts toward the `run` deadline, and it does not fully remove dumps in progress or nested calls. A slow dump can end the instance as HANGED without a real hang.

Backlinks:
1. [test_definition_6.md](test_definition_6.md): 6.5
2. TD100.3
3. RL70
4. [instance_a_5_7.md](instance_a_5_7.md): 5.7.3.2

## 26 Device synchronization does not wait for out-of-stream peer copies

The synchronization waits for communication kernels but not for data that peers copy outside the device streams (for example SDMA transport). Point-to-point communication that starts in different orders across ranks can reach a deadline and be reported as HANGED. A save may read data before such a copy completes (not verified by a run).

Backlinks:
1. RL65
2. [instance_a_5_6.md](instance_a_5_6.md): 5.6.1

## 27 A failure on some ranks in a collective call hangs the others

After a failed replay call in B, other ranks continue only if the failure occurs on all ranks or the call uses no collectives. Otherwise they wait in the collective until the `call` deadline ends the instance as HANGED, and cases with pending calls get FAILED_TO_START.

Backlinks:
1. RL100
2. instance_a_7_8.md: 7.8.1

## 28 The default NCCL timeout can abort ranks before the `run` deadline

xDiT passes no `timeout=` to the default NCCL process group, so PyTorch uses 10 minutes, and `ProcessGroupNCCL::barrier()` ignores `BarrierOptions.timeout`. Ranks that wait longer in the barrier before `after_run` (possible in B under its 20-minute `run` deadline, or in A when `duration_excluded` extends the run) are aborted as a crash before `Deadlines.run` expires. The specification says future work tracks this, but `future_work/index.md` has no entry containing "nccl" or "timeout".

Backlinks:
1. [instance_a_6.md](instance_a_6.md): 6
2. instance_a_6_5.md: 6.5.3

## 29 `since_last_record` smaller than `call` is not rejected

The rule is not checked during collection. If a user violates it, ranks waiting at barriers can time out while a peer still runs a call.

Backlinks:
1. test_definition_6.md: 6.4

## 30 A crash or hang in `phase=cleanup` gives no case outcome

Only a warning (PM85) is issued.

Backlinks:
1. RL125

## 31 Device synchronizations change the asynchronous timing of A

The synchronizations before and after each captured call (RL65.1, RL65.3) mean that a race or timing effect that appears only without them stays invisible.

Backlinks:
1. [instance_a_1.md](instance_a_1.md): 1.3.2

## 32 Unsupported xDiT settings: profile, CPU offload, multi-node

Configurations with `profile`, sparse-attention head balancing (a permutation), `enable_group_cpu_offload` or `enable_sequential_cpu_offload` are UNSUPPORTED (rejected by the pre-build check). Multi-node runs are not supported; an instance runs on one node, and multi-node settings fail as launcher errors. Some unsupported settings are visible only inside `gemm_config`, or xDiT rejects them only in `_validate_config()` during `build_runner()`; such a configuration ends as a crash (IA80) instead of UNSUPPORTED.

Backlinks:
1. [instance_a_2_1.md](instance_a_2_1.md): 2.1.3.5
2. [instance_a_3_4.md](instance_a_3_4.md): 3.4.1-3.4.2
3. HL120
4. TD200
5. index.md: 2.2.6
6. index.md: 2.3.7

## 33 `--use_fp8_comms` without `--fp8_comms_scale` can hit the loading deadline

Calibration runs a full eager pipeline pass inside `phase=loading`, under the `loading` deadline (5 minutes by default in A). Such configurations may need the scale flag or a larger deadline.

Backlinks:
1. [test_definition_3_2.md](test_definition_3_2.md): 3.2.5
2. [instance_a_4.md](instance_a_4.md): 4.2.1

## 34 Rank input of 128 KiB or more is rejected by the launcher

The launcher rejects a `$`-escaped rank input of 32 pages (128 KiB with 4 KiB pages) or more, because Linux limits one argument to `MAX_ARG_STRLEN`. Configurations whose rank input reaches this size cannot run.

Backlinks:
1. [instance_a_2_2.md](instance_a_2_2.md): 2.2.2

## 35 Replays lose storage sharing and can change alignment

A replay stores copies of inputs, so sharing with parameters, buffers, caches or caller tensors is lost, and a replay that depends on it can give FIDELITY_FAILED. Tensors that share storage with different dtypes, or with overlapping distinct storages, also lose the sharing (a warning only). A replayed input can have another data-pointer alignment (FD30.4). The alignment check is skipped for tensors created by the cast in RL100.2.

Backlinks:
1. index.md: 3.4.3
2. index.md: 3.5.6
3. FD30
4. instance_a_7_8.md: 7.8.2

## 36 The replay does not restore autograd or inference mode changes

Code inside `run()` can change the autograd mode around a call. Tensors loaded under `torch.inference_mode()` are inference tensors that cannot be modified in place or given `requires_grad` during replay, even if the component enters `torch.inference_mode(False)`.

Backlinks:
1. [instance_a_2_6.md](instance_a_2_6.md): 2.6.1.4
2. instance_a_7_8.md: 7.8.4

## 37 Warnings from a failed `save_inputs()` are dropped

When `save_inputs()` raises, warnings it already found (for example storage overlaps) are not kept; the record gives only the problem.

Backlinks:
1. instance_a_5_3.md: 5.3

## 38 Data files of undumped calls stay until a fresh run

Files of a call that never reached DUMPED (after CALL_EXCEPTION or a failed output save) stay in the configuration directory. RL120 and TD150 delete only B's DUMPED files.

Backlinks:
1. [instance_a_5_8.md](instance_a_5_8.md): 5.8.3

## 39 Rank log durability and writer checks are weak

The rank log is not `fsync`'d, so a machine crash can lose records, and the harness does not handle a machine crash. The writer does not check the rules of [requirements_HLS.md](requirements_HLS.md): HLS30; only harness tests check them. `os._exit()` does not flush C or C++ `stdio` buffers, so native output can be lost. Apple MPS (where xDiT uses `gloo`) is not supported and the specification does not say what happens there.

Backlinks:
1. instance_a_2_5.md: 2.5.3
2. instance_a_2_5.md: 2.5.5
3. [instance_a_2_7.md](instance_a_2_7.md): 2.7.1.1
4. [instance_a_2_8.md](instance_a_2_8.md): 2.8.2.3

## 40 The dtype audit of B is partial

The audit sees only the inputs and outputs of each `aten` operation, so a kernel that computes in lower precision inside one operation is not reported. Three cases widen this gap. Under `torch.inference_mode()`, in which B runs, a composite operation (for example `aten::linear`, `layer_norm` or `scaled_dot_product_attention`) reaches the audit as one operation, so the operations inside it are not seen. A kernel that bypasses the PyTorch dispatcher (for example a Triton kernel launched from Python, or an extension without a registered torch operator) is not seen at all. Operations that the code under test runs in its own threads are not seen, because the audit is thread-local. It only prints warnings (not recorded, only during B runs) and never fails a test.

Backlinks:
1. [instance_b.md](instance_b.md): 2.4.4-2.4.5
2. [requirements_IB.md](requirements_IB.md): IB30
3. [plan/step_04.md](plan/step_04.md): 5.5
4. [_facts/dispatch-mode-composite-ops.md](_facts/dispatch-mode-composite-ops.md)
5. [_facts/dispatch-mode-thread-local.md](_facts/dispatch-mode-thread-local.md)

## 41 B excludes known lossy features only, and several paths have no higher-precision reference

B runs without quantization, FP8 communication, custom all-to-all transport and backend-specific attention options, so those paths are checked only against A. B is protected only from known lossy features (sparse attention, caching); a new lossy feature can make B inexact without detection.

Backlinks:
1. IB10.2-IB10.6, IB15

## 42 Step and iteration overrides can make cases unreachable or hide behavior

With few steps, a selected call can be absent from the run, so the case gets NOT_REACHED and cannot pass. The harness forces no warmup and one iteration, so behavior that appears only in warmup or later iterations is not tested. The 5-step override of the production 40 steps is "expected to be small" in effect but not verified.

Backlinks:
1. [test_definition_3_3.md](test_definition_3_3.md): 3.3.5
2. index.md: 2.2.2
3. index.md: 2.2.3
4. index.md: 2.2.3

## 43 Collection and selection restrictions of pytest

1. A plain `pytest` run (and the root `pytest.ini`, which lacks `tests/component` in `testpaths`) does not collect the component tests, so a suite can look passed when it never ran.
2. A command that names both harness tests and component tests can fail collection with "import file mismatch" for same-named files in `cpu/` and `gpu/`; nothing prevents it.
3. The prototype module `harness.py` and the package `harness/` share a name, so one session must not collect both; `tests/component/conftest.py` excludes `_prototypes`, and prototype tests run only by hand from `_prototypes/pytest_integration/`.
4. `--ff`, `--nf`, `pytest-xdist` and random-order plugins are not supported: a configuration's cases can run in two parts, the fixture then starts twice, and the second part gets "error".
5. The cases of a configuration class must run together. A second start of the configuration fixture in one session gives an error (TD70, TD85).
6. Selection by a node ID with nested brackets is not verified, `-k` matches substrings (so `-k gfx950` selects every matching configuration), does not distinguish case-only differences, and non-ASCII paths must be given in encoded form.

Backlinks:
1. [pytest_integration.md](pytest_integration.md): 1.4-1.5
2. pytest_integration.md: 3.1.3
3. pytest_integration.md: 3.2
4. pytest_integration.md: 7.2-7.4
5. [prototype_changes.md](prototype_changes.md): 2.12-2.13
6. [prototype_changes_new.md](prototype_changes_new.md): 1-2
7. [harness_tests.md](harness_tests.md): 1
8. harness_tests.md: 2.3
9. harness_tests.md: 3.4.1-3.4.3
10. TD85
11. PI50
12. index.md: 2.3.10

## 44 Gaps in the harness's own tests and scripts

1. The harness tests are not collected by broad component runs, so harness regressions surface only when the explicit commands run.
2. The import-check tests skip `harness/conftest.py`, so a regression in its side effects (for example `inject_self_to_pythonpath()`) is not detected.
3. The temporary scripts are CLI-only and not importable, so their command-line behavior is not covered by tests.
4. Scripts do not check free disk space; no script deletes data directories (`spike/`, `milestones/`, `m3/` are removed by hand); the M3 root must be a new directory because the launcher fails when rank logs exist.
5. Unit tests run on CPU unless a step adds a GPU test, so device-specific faults in harness code can stay hidden.
6. Milestones M1 and M2 verify only the best case, and before Step 61 no launcher enforces deadlines.
7. Code shared with CI is duplicated from `/app/.ci/run.py` in `harness/ci_shared.py` and, like the copy of the permitted field names, can diverge without a check.

Backlinks:
1. harness_tests.md: 1
2. harness_tests.md: 3.2
3. harness_tests.md: 4.3
4. harness_tests.md: 4.5-4.6
5. [plan.md](plan.md): Introduction
6. plan.md: 1.1.4
7. plan.md: 2.3-2.4
9. [test_definition_3_1.md](test_definition_3_1.md): 3.1.2

## 45 Test definitions are validated only partly

1. Covering the configurations of one model per module is a convention, not checked.
2. Only the names of configuration class members are checked; a member can define a fixture under a name the decorator uses.
3. Extra parametrizations of `test_c` are not checked, and a direct parametrization of `xdittest_configuration` replaces that fixture without an error.
4. Python's `TypeError` for a missing or unknown `harness.configuration()` parameter does not name the class.
5. A duplicate key in a `components` dictionary literal keeps the last value, undetected.
6. The YAML entry lookup does not check other entries; duplicate `entry` names may return any, and non-mapping items are skipped.
7. The meaning of `entrypoint` and `revision` is not checked; only their values must be strict-JSON values (test_definition_3_1.md: 3.1.4.6). They have no effect.
8. Backend names are not checked against xDiT, so a wrong name shows only in B after A ran; a set cross-attention backend name makes B crash for models without a separate one.
9. A tolerance of 0 is accepted and never passes.
10. The syntax of output names is not checked, so a non-matching name fails only at run time.

Backlinks:
1. test_definition_1.md: 1.1
2. test_definition_1.md: 1.4.3
3. test_definition_1.md: 1.6.1
4. test_definition_1.md: 1.9.3.3
5. [test_definition_2_2.md](test_definition_2_2.md): 2.2.4
6. test_definition_3_1.md: 3.1.1.2
7. test_definition_3_1.md: 3.1.4.6
8. test_definition_3_1.md: 3.1.5.7
9. [test_definition_4.md](test_definition_4.md): 4
10. [test_definition_5_1.md](test_definition_5_1.md): 5.1.4
11. test_definition_5_1.md: 5.1.7

## 46 The harness depends on internal pytest API, a terminal and Linux

`global_and_fixture_disabled()` (`CaptureManager`) is internal to pytest; the prototype was tested only with pytest 9.0.3, and an upgrade can break live output. The program always runs in a pseudo-terminal shared by all ranks, so progress bars can mix their `\r` updates. Only Linux is supported. If the supervisor gets SIGKILL, descendants that left the pytest process group survive and may keep GPU memory (not verified).

Backlinks:
1. prototype_changes.md: 3.1-3.4
2. pytest_integration.md: 6.1-6.3
3. [plan/step_73.md](plan/step_73.md): 4.1.1

## 47 Pickling of intercepted objects can fail

While the interceptions are installed, which is until the rank ends (component_paths_5.md: 5.1.4), the default pickling of `pickle.dumps()` and `torch.save()` fails for an intercepted object, also inside other data: for a module with the hooks of the tracker (component_paths_5.md: 5.2), because the hooks are local functions; for an object whose class the tracker swapped (component_paths_5.md: 5.3), because pickle finds the original class under the name of the subclass; for the owner object of an attribute wrapper (component_paths_5.md: 5.4), because pickle cannot save the wrapper by its name. A class that defines its own pickling, for example with `__reduce__`, `__reduce_ex__` or `__getstate__`, avoids these errors only if the result leaves out the hooks, the wrapper and the subclass; a `__reduce__` that returns `type(self)` names the subclass and fails. Code under test that pickles such an object fails. The save of the outputs does not pickle the containers of the outputs, because the outputs file holds only their leaves (files_new.md: 3.2.2). It fails only if a leaf refers to such an object, for example in an attribute of an instance of a subclass of `str`. The save of the inputs pickles the dataclass instances of the inputs (FD30.3) themselves. The walk before it visits the fields and the instance dictionary of such an instance (instance_a_5_3.md: 5.3.7.2) and rejects a value that is not permitted, for example an attribute wrapper in its instance dictionary. For a dataclass instance whose class the tracker swapped, the walk finds no problem, and `torch.save()` fails. In both cases, the status of the call follows instance_a_5_5.md: 5.5: UNSUPPORTED if the call returns, and CALL_EXCEPTION if it raises.

Backlinks:
1. component_paths_5.md: 5.2.1, 5.3.2.2, 5.4.2
2. instance_a_5_3.md: 5.3.8.2, instance_a_5_5.md: 5.5
3. [_facts/class-swap-breaks-pickle.md](_facts/class-swap-breaks-pickle.md)
4. [_facts/attr-wrapper-breaks-pickle.md](_facts/attr-wrapper-breaks-pickle.md)
5. [_facts/hooked-module-breaks-pickle.md](_facts/hooked-module-breaks-pickle.md)
6. files_new.md: 3.2, instance_a_5_3.md: 5.3.7.2

## 48 Other hooks of a module run outside the capture

The tracker gets the arguments, the result and the exception of a module call at its own hooks (component_paths_5.md: 5.2.2). The global forward pre-hooks of torch and a pre-hook that code registers later with `prepend=True` run before its pre-hook, and a forward hook that code registers later on the module with the default order runs after its forward hook. The deviations from the requirements below are accepted for version 1 (HL70). Such a pre-hook that changes the arguments changes the saved inputs, and the replay `m(...)` (RL100) runs it again on inputs that already hold its change, if the pre-hook is still registered then. Such a pre-hook that raises ends the call before the pre-hook of the tracker runs: the call has no start, so the counter of the module does not count it and the counters of its descendants are not reset (CP80.2, CP80.4), the next call of the module gets its call number, and the call gets no CALL_EXCEPTION record (RL60). A case can then capture another call than the one that its call number names, or get NOT_REACHED. Such a forward hook that replaces the result makes the saved output differ from the value that the caller gets, so the comparison does not see the value that the pipeline uses. Such a forward hook that raises after the forward hook of the tracker ended the call gives DUMPED, or UNSUPPORTED if the save of the outputs fails ([plan/step_25.md](plan/step_25.md): 6.4.4), instead of CALL_EXCEPTION (RL60), while the caller gets the exception. The synchronization of the tracker after the call (RL65.1) also comes before such a forward hook, so an asynchronous device error of the hook shows only at a later synchronization. Example: with classifier-free guidance on two ranks and a guidance scale above 1, the xDiT Chroma pipeline registers a temporary forward hook on the transformer that gathers the predictions of both ranks and combines them ([pipeline_chroma.py:79-90](../../../xfuser/model_executor/pipelines/pipeline_chroma.py#L79-L90)), so a capture of the transformer holds the prediction of one rank.

Backlinks:
1. CP85.1.1
2. component_paths_5.md: 5.2.2
3. component_paths_5.md: 5.2.3
4. component_paths_5.md: 5.5.2-5.5.3
5. [_facts/torch-hook-order-capture.md](_facts/torch-hook-order-capture.md)

## 49 Limits of the class swap: binding errors and signatures

No xDiT or diffusers object with these limits is known; a search found no `__call__` that is not a plain function ([_facts/class-swap-call-descriptors.md](_facts/class-swap-call-descriptors.md): fact 6), and no code that replaces the `__call__` of a class.

1. The override binds the original `__call__` (component_paths_5.md: 5.3.3) before the call starts. If this binding raises, for example in the `__get__` of a descriptor, the caller gets the exception as without the class swap, but the call has no start: no counter counts it, with the consequences that item: 48 gives for a module call whose pre-hook raises.
2. The original `__call__` is a plain function, and code later replaces it on the class with one that has another signature: the object of the class swap calls the new one but keeps the metadata of the old one, so `inspect.signature` can give the old signature.
3. The original `__call__` is not a plain function, and `inspect.signature(obj)` binds it in another way than Python does. Examples: a metaclass hides the `__get__` of its type, or the `__call__` is a class whose metaclass has a `__get__`. Without the class swap, `inspect.signature(obj)` and `inspect.signature(obj.__call__)` can then differ. After it, `inspect.signature(obj)` can give the signature of `obj.__call__` ([_facts/call-signature-lookup.md](_facts/call-signature-lookup.md)).
4. The original `__call__` is a plain function with `__signature__ = None`: after the class swap, `inspect.signature(obj.__call__)` can give `(*args, **kwargs)` and not the signature of the function. The same applies to `inspect.signature(obj)`.

In the cases of item: 49.2-49.4, code that passes a keyword argument only if the signature names it can make another call than without the harness, in A and in B alike.

Backlinks:
1. component_paths_5.md: 5.3.2.4, 5.3.3
2. _facts/class-swap-call-descriptors.md: facts 1-6
3. _facts/call-signature-lookup.md: facts 1-3

## 50 Owners whose instance dictionary the path checks cannot find or verify

The attribute test (component_paths_4.md: 4.2.4.3) writes a test wrapper into the instance dictionary of the owner object and undoes this write. No xDiT path with these limits is known:

1. The class of the owner defines its own `__dict__`: the path gets a path error, although a wrapper could work.
2. A C extension type has a `__dict__` descriptor that gives another dictionary than the one into which Python writes: the path gets a path error, and the test wrapper can stay on the owner.
3. The read through the path runs a property or a `__getattr__` of the model: the undo does not restore other changes that this code makes.
4. The object of an element is a class: Python 3.12 can add the key `__annotations__` to it, and the undo does not remove this key.
5. The path ends with `__new__` of a class that inherits `__new__` from `object`: after the undo, calls of the class or of its subclasses with arguments can raise `TypeError`.
6. The instance dictionary has a key with its own `__eq__` and with the hash of the attribute name, for example an object of a `str` subclass: Python can run this `__eq__` when it looks up or writes the attribute name. The test wrapper can then stay on the owner, or the original value can be lost, and the undo raises an exception only in some of these cases.

Backlinks:
1. component_paths_4.md: 4.2.4.3.5
2. [_facts/own-class-attribute-swap.md](_facts/own-class-attribute-swap.md): fact 4
3. [_facts/instance-dict-without-vars.md](_facts/instance-dict-without-vars.md)
4. [_facts/class-new-undo-breaks-init.md](_facts/class-new-undo-breaks-init.md)
5. component_paths_4.md: 4.2.4.3.1
6. [_facts/dict-key-equality.md](_facts/dict-key-equality.md)

## 51 Paths through a class, and functions that hold each other

No xDiT path of these kinds is known. In item: 51.1-51.4, the path is `a.c.s`, where `c` holds the class `C`:

1. Calls of `s` through objects of `C` and through subclasses of `C` also count, although CP15.2 counts only the reads on `C`.
2. `s` is a class method: a call through a subclass, also with `super()`, gets `C` as `cls`, without an exception. The same applies to a method that the metaclass of `C` defines.
3. `C.s(obj, x)` and `obj.s(x)` can differ, for example for `functools.singledispatchmethod`: a call through an object can raise or give another result.
4. `C` does not permit a class swap, so `c` also gets an attribute wrapper: `isinstance(x, a.c)` raises `TypeError`, and class methods and inherited attributes without their own wrapper fail through `a.c`.
5. Two functions hold each other (`f.g = g`, `g.f = f`): some calls miss their wrapper in every installation order.

Backlinks:
1. component_paths_4.md: 4.2.4.3
2. component_paths_5.md: 5.4.2
3. [_facts/attr-wrapper-accepted-misses.md](_facts/attr-wrapper-accepted-misses.md): fact 3
4. [_facts/class-owner-wrapper-binding.md](_facts/class-owner-wrapper-binding.md)
5. [_facts/class-owner-c-classmethod.md](_facts/class-owner-c-classmethod.md)
6. component_paths_5.md: 5.1.1
7. [_facts/class-owner-dispatch-binding.md](_facts/class-owner-dispatch-binding.md)

## 52 Valid paths with one identity share the first original value

Two paths with the same owner object and attribute name reach the same tracked element (component_paths_3.md: 3.3.2). Its original value is the object that the first of these paths without a path error of stage 1 gave. If a later path gives another object, for example because a property returns different methods of one object, the wrapper and the replay (component_paths_5.md: 5.7.3) still use the first object. The calls of the later path then run another function than without the harness. The first path has this effect also if stage 2 or 3 gives it a path error. No xDiT class with such a property is known.

Backlinks:
1. component_paths_4.md: 4.2
2. component_paths_5.md: 5.4.1

## 53 An attribute wrapper does not have all attributes of the original value

An attribute wrapper is a function made with `functools.wraps(<original value>)` (component_paths_5.md: 5.4.2). It has the `__dict__` of the original value, and its `__wrapped__` is the original value. No xDiT or diffusers code that reads `__wrapped__` of a component is known:

1. The original value `f` is a decorated function around `inner`: `a.f.__wrapped__(x)` calls `f` and not `inner`, without an exception. For a decorated method, `obj.f.__wrapped__(obj, x)` passes `obj` two times: it raises `TypeError`, or, if the method accepts one more argument, for example `decode(self, z, return_dict=True)`, it runs with shifted arguments, without an exception.
2. The path `a.f.__wrapped__` has no path error, but if `a.f` gets an attribute wrapper, calls through the path do not reach the wrapper of the last element. The case misses calls or gets NOT_REACHED.
3. Attributes that are not in the `__dict__` of the original value are missing, for example `__self__` of a bound method or `args` of a `functools.partial` object: a read raises `AttributeError`.

Backlinks:
1. component_paths_5.md: 5.4.2
2. [_facts/attr-wrapper-own-attributes.md](_facts/attr-wrapper-own-attributes.md)

## 54 The text of a wrong setting cannot be made, or making it changes data

The messages of the checks of the merged xDiT settings (test_definition_3_1.md: 3.1.4) use the text of a wrong key and the name of a wrong type. If Python cannot make this text, the caller gets the exception of this step and not the `TypeError` or `ValueError` that names the rule. No configuration with this limit is known. Examples:

1. an `args` key of a wrong type whose `__repr__` raises;
2. a wrong value whose metaclass raises at a read of `__name__`;
3. an `args` key that is an `int` with more digits than the limit of Python for the conversion of an `int` to text (4300 by default): the exception is a `ValueError` about this limit.

The text of a wrong key comes from its `__repr__`. If this method changes other data, for example a list that the caller also uses in `overrides`, the caller gets the correct exception, but the data stays changed. No such key type is known.

Backlinks:
1. test_definition_3_1.md: 3.1.4

## 55 A failed rank-log write at the recursion limit may not end the rank

If a write of a rank-log record fails when the stack is at the recursion limit of Python, the call of `end_rank()` can raise `RecursionError` ([finally-exit-recursion-limit.md](_facts/finally-exit-recursion-limit.md)). If a caller catches it, the rank continues without the record. No xDiT code with this behavior is known.

Backlinks:
1. instance_a_2_5.md: 2.5.6

## 56 A replay can miss an attribute of a dataclass input that is not a field

The harness copies the containers of the inputs when it replaces tensors in them: for the clones of the save (instance_a_5_3.md: 5.3.5.3) and for the cast of B (IB18). The copy of a dataclass instance has the fields and the attributes of the instance dictionary. An attribute that is not a field can be missing in the replay in two cases. No xDiT or diffusers dataclass of these cases is known.

1. A base class declares the attribute only in a hand-written `__slots__`. The walk does not visit it, so the checks of the inputs do not see a tensor in it, and the copy does not have it. A read of the attribute on the copy raises `AttributeError` ([dataclass-copy-attributes.md](_facts/dataclass-copy-attributes.md): fact 4), so a replay that uses the attribute ends with FIDELITY_EXCEPTION or REPLAY_EXCEPTION. If the dataclass is frozen and has no `slots=True`, the read of the inputs file can already raise `FrozenInstanceError` ([dataclass-shallow-copy.md](_facts/dataclass-shallow-copy.md): facts 1-2), which gives FIDELITY_READ_FAILED or REPLAY_READ_FAILED.
2. The dataclass is frozen and has `slots=True`. `torch.save()` then writes only the fields ([save-payload-boundaries.md](_facts/save-payload-boundaries.md): fact 4), so the file has neither an attribute of item: 56.1 nor an attribute of an instance dictionary that a base class gives. The save raises no error.

Backlinks:
1. instance_a_5_3.md: 5.3.5.3.5, 5.3.7.2

## 57 Two tensors can get the same name

The harness keeps one tensor for each name. If two tensors have the same name, one of them is lost without an error. No xDiT or diffusers code with one of these cases is known.

1. Inputs: the name of an attribute of a dataclass instance is `.` and the name of the attribute (instance_a_5_3.md: 5.3.7.3). An attribute that is not a field can have a name with a dot or with brackets, for example after `setattr(x, "a.b", tensor)` or `setattr(x, "items[0]", tensor)`. The tensor `x.a.b` or `x.items[0]` then has the same name. One of the two tensors can miss the checks of the save, the cast of B and the alignment check.
2. Inputs and outputs: two different keys of one mapping can have the same JSON text, if one key has a character outside the Basic Multilingual Plane and the other has the two surrogates of this character ([json-key-collision.md](_facts/json-key-collision.md)). One of two outputs with such keys is not compared.

Backlinks:
1. instance_a_5_3.md: 5.3.7.3
2. test_definition_5_2.md: 5.2.2.3

## 58 The save of an input image decodes it before the call

An image that `PIL.Image.open()` returns reads its pixels from the file only when code needs them. The save of the inputs needs them, so the component gets an image that is already decoded. A component that needs an image before the decoding, for example to call `draft()` on a JPEG image, can then give another result than without the harness. The fidelity check does not show this, because the replay also gets a decoded image. No xDiT or diffusers component that calls `draft()` is known.

Backlinks:
1. files_new.md: 3.3.2

## 59 A replay does not keep the identity of a default generator

If an argument of a call is a default generator of the process, for example `torch.default_generator`, the replay gets another generator with the same state (_facts/save-payload-boundaries.md: fact 5). In the call, draws through the argument and implicit draws from that same default generator use one sequence of random numbers. In the replay, they use two sequences that start with the same state. A component that draws in both ways can thus fail its fidelity check. The calibration of the fast attention of xDiT passes the default CPU generator to the pipeline, with `generator=torch.manual_seed(seed)` ([utils.py:183-191](../../../xfuser/core/fast_attention/utils.py#L183-L191)). It is not known if a component of this path draws in both ways.

Backlinks:
1. files_new.md: 3.3.2

## 60 The copy of a named tuple calls its constructor

When the harness replaces tensors in the inputs, it copies a named tuple with `type(obj)(*items)` (instance_a_5_3.md: 5.3.5.3.4). If a subclass of a named tuple has its own `__new__()` or `__init__()` that changes the items or needs other arguments, the copy has other values, or the copy raises. The copy also does not have attributes that are not items. No named tuple of xDiT or diffusers with such a constructor is known.

Backlinks:
1. instance_a_5_3.md: 5.3.5.3.4

## 61 An output image that cannot be read can end the rank

The conversion of an output image to a tensor reads its pixels. For an image that `PIL.Image.open()` returned and whose file is damaged, this raises `OSError`. In the run, the call then gets UNSUPPORTED with a traceback, and in a replay of the inputs of A it gets REPLAY_WRITE_FAILED. In the comparison of a fidelity check, the exception leaves `compare_outputs()` and ends the rank ([instance_a_7_3.md](instance_a_7_3.md): 7.3.5). This needs a call that returned a readable image in the run and an unreadable image in the fidelity check. No xDiT or diffusers component that returns an image without decoding it is known.

Backlinks:
1. test_definition_5_2.md: 5.2.2.1.1

## 62 Some fields of a dataclass input can change in the replay

No xDiT or diffusers dataclass with one of these fields is known.

1. The value of a field is in the class and not in the instance, for example for a `field(init=False)` with a tensor as its default. The walk over the inputs finds the tensor, but the inputs file does not hold it (_facts/save-implicit-state.md: fact 1). The replay reads the value that the class then has, and if another argument is this tensor too, the replay has two different tensor objects.
2. The field is a descriptor with its own `__set__()`. The copy of the instance (instance_a_5_3.md: 5.3.5.3.5) calls `__set__()` with the value that it read. If `__set__()` changes its value, the copy has another value than the input, also for a tensor that needs no cast (_facts/save-implicit-state.md: fact 2).

Backlinks:
1. instance_a_5_3.md: 5.3.5.3.5, 5.3.7.2

## 63 Tensors without data do not keep a shared storage

If two input tensors share one storage of 0 bytes, they have separate storages after the read, also with one dtype (_facts/save-implicit-state.md: fact 3). This is an exception to FD30.1. A tensor object that the inputs contain two times stays one object. No component that compares the storages of empty tensors is known.

Backlinks:
1. instance_a_5_3.md: 5.3.5.1
