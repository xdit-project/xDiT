# Known limitations

This file lists known limitations that aren't listed as a future work item in `./future_work/index_new.md` or `./future_work/index.md`.

## 1 The cosine metric is reported but never checked

The harness computes `cosine` for each tensor output and writes it to the metrics file, but the pass or fail result depends only on `max_abs` and `rel_l2`. The outcome field of `cosine` is `reported`, never `passed` or `failed`. A deviation that only a cosine check would show (for example a norm change with the same direction) cannot fail a case.

Backlinks:
1. [checks.md:89-90](checks.md#L89-L90)
2. [files.md:141](files.md#L141)
3. [requirements.md:257](requirements.md#L257)

## 2 The output comparison ignores several tensor and container properties

The comparison does not look at strides, memory format, storage offset, device, conj and neg bits, tensor versus `Parameter`, `requires_grad`, container types or empty containers. Two outputs that differ only in these properties compare equal. The alignment check also skips 0-element tensors and tensors that B's cast creates, so an alignment change on them is not reported.

Backlinks:
1. [instance_a.md:1579-1585](instance_a.md#L1579-L1585)
2. [instance_a.md:1520-1525](instance_a.md#L1520-L1525)

## 3 Calls with unsupported argument or output types are UNSUPPORTED

Only exact `torch.Tensor` and `torch.nn.Parameter` objects (strided, not nested, on CPU or CUDA), numbers, booleans, `None`, strings and nested lists, tuples, mappings and plain dataclass instances can cross the file boundary. A call with any other input or output is UNSUPPORTED and is not compared. Examples: `nn.Module` inputs, sparse, nested, `meta`, `DTensor` and `FakeTensor` tensors, mappings with non-`str` keys, `set` or `frozenset` containing tensors, `BaseOutput`, cyclic containers, dataclass fields that raise `AttributeError`. Coverage can therefore shrink for components with such arguments, and the report shows only UNSUPPORTED.

Backlinks:
1. [unsupported.md:30-31](unsupported.md#L30-L31)
2. [files.md:100-104](files.md#L100-L104)
3. [test_definition.md:554-562](test_definition.md#L554-L562)
4. [requirements.md:270](requirements.md#L270)
5. [requirements.md:470](requirements.md#L470)
6. [requirements.md:631](requirements.md#L631)
7. [instance_a.md:756-759](instance_a.md#L756-L759)
8. [instance_a.md:846-848](instance_a.md#L846-L848)
9. [instance_a.md:870-889](instance_a.md#L870-L889)

## 4 Tensors with unsupported dtypes or flags are UNSUPPORTED

Input tensors with a dtype outside the permitted list (for example `torch.complex32`, quantized dtypes, `bits*` dtypes, integer dtypes narrower than 8 bits), tensors with the neg bit, and tensors whose storage size is not divisible by the element size make the call UNSUPPORTED. Quantized tensors, sub-byte integer dtypes and `torch.float4_e2m1fn_x2` cannot be saved or compared as outputs, so a call that returns them is UNSUPPORTED. No part of the harness supports quantized tensors.

Backlinks:
1. [instance_a.md:761-778](instance_a.md#L761-L778)
2. [instance_a.md:891-907](instance_a.md#L891-L907)

## 5 Data and metrics file names longer than 255 bytes are not supported

The encoded call identifier is not shortened. A data file name over `NAME_MAX` (255 bytes) makes the call UNSUPPORTED, so it is neither dumped nor replayed. A metrics file name over 255 bytes raises `ValueError` during collection, so that case cannot be collected. Each non-ASCII character takes 6 to 12 bytes in an encoded name, so long or non-ASCII paths hit the limit sooner. The 255-byte limit is documented only for ext4, XFS, Btrfs and tmpfs.

Backlinks:
1. [component_paths.md:653-656](component_paths.md#L653-L656)
2. [requirements.md:644](requirements.md#L644)
3. [requirements_appendix_a.md:28-29](requirements_appendix_a.md#L28-L29)
4. [requirements_appendix_a.md:121-125](requirements_appendix_a.md#L121-L125)
5. [requirements_appendix_a.md:245-248](requirements_appendix_a.md#L245-L248)
6. [instance_a.md:751-755](instance_a.md#L751-L755)
7. [instance_a.md:927](instance_a.md#L927)

## 6 Restricted alphabets for configuration names and content identifiers

Configuration names must match the TD80 form (ASCII letters, digits, `_`, `.`, `-`; not starting with `.` or `-`; at most 200 characters), and content identifiers must match `[A-Za-z0-9.-]+`. Other values raise `ValueError`. The appendix does not say how a configuration with such a name is reported, or which layer guarantees the content identifier alphabet for callers. The claim that the encoded case identifier is safe for pytest's `-k` grammar is shown only for pytest 7.0 and later.

Backlinks:
1. [requirements_appendix_a.md:31-32](requirements_appendix_a.md#L31-L32)
2. [requirements_appendix_a.md:105-106](requirements_appendix_a.md#L105-L106)
3. [requirements_appendix_a.md:131-148](requirements_appendix_a.md#L131-L148)
4. [requirements_appendix_a.md:176-177](requirements_appendix_a.md#L176-L177)
5. [requirements_appendix_a.md:225-232](requirements_appendix_a.md#L225-L232)

## 7 The data root and the metrics root must be separate directories

`check_roots` rejects equal roots and roots that contain each other, because a fresh run deletes configuration directories under the data root and the metrics files must never be deleted. A metrics directory cannot be placed inside the data root.

Backlinks:
1. [requirements_appendix_a.md:188-196](requirements_appendix_a.md#L188-L196)

## 8 Diffusers attention processors cannot be tracked

The attention module passes itself (an `nn.Module`) as the argument `attn` to the processor, and the input check FD30.3 does not permit it. Every processor call is UNSUPPORTED in version 1. The same holds for any component whose call inputs contain a non-permitted object.

Backlinks:
1. [component_paths.md:16-20](component_paths.md#L16-L20)

## 9 The harness does not check that tracked components run on all ranks

Components that run on only some ranks are not supported in version 1. The user must choose components that run on all ranks. A violation shows only after the run, as CASE_CALLS_MISMATCH when ranks dump different calls, or as NOT_REACHED when a rank has no call, so the report does not name the cause. A crash, a hang or a difference between the replay lists of ranks can also be attributed to the wrong case.

Backlinks:
1. [component_paths.md:21-25](component_paths.md#L21-L25)
2. [requirements.md:49](requirements.md#L49)
3. [requirements.md:62](requirements.md#L62)
4. [requirements.md:500](requirements.md#L500)
5. [requirements.md:506](requirements.md#L506)
6. [index.md:33](index.md#L33)
7. [index.md:72](index.md#L72)

## 10 Equal call lists across ranks do not prove that the same code ran

The harness compares only call identifiers across ranks. Equal lists do not show that the same code ran in the calls. A case without a problem of its own can get CASE_CALLS_MISMATCH when another rank's current call in the same step belongs to another case (example: rank 0 with `[a1, a2, b1]`, rank 1 with `[a1, b1]`, where case b cannot pass).

Backlinks:
1. [instance_a.md:1263-1269](instance_a.md#L1263-L1269)
2. [requirements.md:506](requirements.md#L506)

## 11 Container modules and non-indexable mappings cannot be listed as components

An `nn.ModuleList` or `nn.ModuleDict` is callable but has no `forward`, so a path that ends at it usually gets NOT_REACHED without a diagnostic. A path can index only an `nn.ModuleDict` with `[key]`; other mappings (for example a `dict` with string keys) are path errors, so components behind them cannot be listed. Elements that end with an index and cannot be intercepted (for example `funcs[0]` holding a plain function) are path errors.

Backlinks:
1. [component_paths.md:118-120](component_paths.md#L118-L120)
2. [component_paths.md:250-252](component_paths.md#L250-L252)
3. [requirements.md:296-300](requirements.md#L296-L300)

## 12 Path validity depends on the selected cases and can differ between A and B

Stages 2 and 3 of the path checks see only the selected cases, so a path that is valid alone can get a path error when an earlier selected path also matches. A stage 1 path error in an earlier path can change which later paths are valid, and A and B check their paths separately, so the result can differ between them. The affected cases then fail. The specification calls this a limitation of version 1 and gives no fix.

Backlinks:
1. [component_paths.md:227-229](component_paths.md#L227-L229)
2. [component_paths.md:314-315](component_paths.md#L314-L315)
3. [requirements.md:337](requirements.md#L337)

## 13 Path errors that need a model are found only after A is initialized

The model load cost is paid before such errors appear. The requirements accept this cost. Any collection error stops all tests of the pytest session unless `--continue-on-collection-errors` is given, so one wrong configuration blocks the others.

Backlinks:
1. [requirements.md:377](requirements.md#L377)
2. [test_definition.md:189-192](test_definition.md#L189-L192)

## 14 Calls that bypass the interception are not counted

A direct `m.forward(...)`, a call through a reference saved before the interception (for example xDiT's `original_decode`) and a call through the class are real calls, but the harness does not capture them. The call counts and call identifiers therefore do not cover every call that the component receives. The attribute rule captures only calls that read the element from its attribute on the owner object.

Backlinks:
1. [component_paths.md:130-134](component_paths.md#L130-L134)
2. [component_paths.md:470-473](component_paths.md#L470-L473)
3. [component_paths.md:630-631](component_paths.md#L630-L631)
4. [requirements.md:296-300](requirements.md#L296-L300)

## 15 Interception of non-module objects uses monkey patches

Class swaps and attribute wrappers can make code that checks the exact class of an object take another branch than in production. The A-to-B comparison does not reveal this. The requirements accept it.

Backlinks:
1. [requirements.md:355](requirements.md#L355)

## 16 Call counters and hook pairing assume one thread and nested calls

The counters have no lock, and the forward-hook stack pairing relies on properly nested calls in one thread. The assumption that xDiT calls components from one thread is not verified. If it fails, counts and hook pairing can break without a detected error.

Backlinks:
1. [component_paths.md:369-373](component_paths.md#L369-L373)
2. [component_paths.md:396-397](component_paths.md#L396-L397)

## 17 Wrong output records after re-raised exceptions and failing pre-hooks

If a module re-raises the exception that its caller is handling, the forward hook sees the same exception before and after the call and records the output as None. An earlier failing pre-hook in a recursive call, or an unpopped stack entry left by a caught non-`Exception` `BaseException`, can make the forward hook pop the wrong entry. No check detects these wrong records.

Backlinks:
1. [component_paths.md:406-410](component_paths.md#L406-L410)

## 18 A caught `BaseException` leaves a call open

A `BaseException` that is not an `Exception` (for example `KeyboardInterrupt`) skips `call_ended()`. This usually ends the rank, but if code catches it, the call stays open and the case cannot pass.

Backlinks:
1. [component_paths.md:501-503](component_paths.md#L501-L503)

## 19 Hook registration of module components is not tested

A torch error during hook registration ends the rank as a crash (IA80) with no per-case diagnostic, because CP15 has no hook test.

Backlinks:
1. [component_paths.md:256](component_paths.md#L256)
2. [component_paths.md:367-368](component_paths.md#L367-L368)

## 20 Reuse runs check stored data, not the current code or settings

When a configuration directory holds unfinished states, the fixture prints a warning and runs neither A nor B. Changes to the xDiT code or settings since the stored run are not tested, and there is no fingerprint check, so the user must clean the directory by hand. The harness does not track run scope: the user must not request a rerun after changing the `-k` selection or node ID, or the code or configuration.

Backlinks:
1. [files.md:66-71](files.md#L66-L71)
2. [requirements.md:29](requirements.md#L29)
3. [requirements.md:51](requirements.md#L51)
4. [requirements.md:278](requirements.md#L278)
5. [requirements.md:580](requirements.md#L580)

## 21 A fresh run deletes the data of unselected cases

A fresh run deletes the data of all cases of each configuration that has cases to run, including cases that the pytest selection excludes. The user must make sure that no wanted data is lost.

Backlinks:
1. [requirements.md:581](requirements.md#L581)

## 22 Parallel sessions are not prevented

The configuration lock is held only by the pytest process, not by the supervisor, launchers or workers. If pytest dies, the lock is released at once while surviving processes can keep writing for up to the grace period (indefinitely after SIGKILL of the supervisor), and a new session can clean the directory meanwhile. The harness does not prevent two sessions on the same data or metrics directory; the exclusive `"x"` open catches only a name collision. Configuration name uniqueness is checked only among modules imported by one session.

Backlinks:
1. [files.md:89-94](files.md#L89-L94)
2. [requirements.md:623](requirements.md#L623)
3. [requirements.md:202](requirements.md#L202)
4. [test_definition.md:646-649](test_definition.md#L646-L649)
5. [instance_a.md:246-247](instance_a.md#L246-L247)

## 23 A fidelity-check override flag turns a failure into a warning

When the flag is set, FIDELITY_FAILED on that instance does not fail the case. If B does not set the flag, B uses A's flag. A fidelity mismatch in such a configuration does not fail the test. The specification accepts this weakness.

Backlinks:
1. [index.md:167-169](index.md#L167-L169)
2. [index.md:262](index.md#L262)
3. [test_definition.md:662-666](test_definition.md#L662-L666)

## 24 Silent memory corruption shows up in a later case

The synchronization and barrier at the end of each case attribute asynchronous GPU faults to the right case, but a fault that silently damages memory shows only in a later call, which then gets the status. The specification gives no way to attribute the fault, and accepts this.

Backlinks:
1. [processes.md:61-63](processes.md#L61-L63)
2. [requirements.md:542](requirements.md#L542)
3. [instance_a.md:1607-1608](instance_a.md#L1607-L1608)

## 25 Deadlines include file operations and dumps

Call deadlines include the file operations of the call. `duration_excluded` of a save reaches the launcher only with the next record, so until then the save counts toward the `run` deadline, and it does not fully remove dumps in progress or nested calls. A slow dump can end the instance as HANGED without a real hang.

Backlinks:
1. [test_definition.md:602-603](test_definition.md#L602-L603)
2. [requirements.md:224](requirements.md#L224)
3. [requirements.md:488](requirements.md#L488)
4. [instance_a.md:1006-1009](instance_a.md#L1006-L1009)

## 26 Device synchronization does not wait for out-of-stream peer copies

The synchronization waits for communication kernels but not for data that peers copy outside the device streams (for example SDMA transport). Point-to-point communication that starts in different orders across ranks can reach a deadline and be reported as HANGED. A save may read data before such a copy completes (not verified by a run).

Backlinks:
1. [requirements.md:484](requirements.md#L484)
2. [instance_a.md:970-972](instance_a.md#L970-L972)

## 27 A failure on some ranks in a collective call hangs the others

After a failed replay call in B, other ranks continue only if the failure occurs on all ranks or the call uses no collectives. Otherwise they wait in the collective until the `call` deadline ends the instance as HANGED, and cases with pending calls get FAILED_TO_START.

Backlinks:
1. [requirements.md:540](requirements.md#L540)
2. [instance_a.md:1602-1603](instance_a.md#L1602-L1603)

## 28 The default NCCL timeout can abort ranks before the `run` deadline

xDiT passes no `timeout=` to the default NCCL process group, so PyTorch uses 10 minutes, and `ProcessGroupNCCL::barrier()` ignores `BarrierOptions.timeout`. Ranks that wait longer in the barrier before `after_run` (possible in B under its 20-minute `run` deadline, or in A when `duration_excluded` extends the run) are aborted as a crash before `Deadlines.run` expires. The specification says future work tracks this, but `future_work/index.md` has no entry containing "nccl" or "timeout".

Backlinks:
1. [instance_a.md:1029-1030](instance_a.md#L1029-L1030)
2. [instance_a.md:1270-1276](instance_a.md#L1270-L1276)

## 29 `since_last_record` smaller than `call` is not rejected

The rule is not checked during collection. If a user violates it, ranks waiting at barriers can time out while a peer still runs a call.

Backlinks:
1. [test_definition.md:598-601](test_definition.md#L598-L601)

## 30 A crash or hang in `phase=cleanup` gives no case outcome

Only a warning (PM85) is issued.

Backlinks:
1. [requirements.md:546](requirements.md#L546)

## 31 Device synchronizations change the asynchronous timing of A

The synchronizations before and after each captured call (RL65.1, RL65.3) mean that a race or timing effect that appears only without them stays invisible.

Backlinks:
1. [instance_a.md:20-22](instance_a.md#L20-L22)

## 32 Unsupported xDiT settings: profile, CPU offload, multi-node

Configurations with `profile`, sparse-attention head balancing (a permutation), `enable_group_cpu_offload` or `enable_sequential_cpu_offload` are UNSUPPORTED (rejected by the pre-build check). Multi-node runs are not supported; an instance runs on one node, and multi-node settings fail as launcher errors. Some unsupported settings are visible only inside `gemm_config`, or xDiT rejects them only in `_validate_config()` during `build_runner()`; such a configuration ends as a crash (IA80) instead of UNSUPPORTED.

Backlinks:
1. [instance_a.md:65](instance_a.md#L65)
2. [instance_a.md:512-530](instance_a.md#L512-L530)
3. [requirements.md:85](requirements.md#L85)
4. [requirements.md:249](requirements.md#L249)
5. [index.md:57](index.md#L57)
6. [index.md:73](index.md#L73)

## 33 `--use_fp8_comms` without `--fp8_comms_scale` can hit the loading deadline

Calibration runs a full eager pipeline pass inside `phase=loading`, under the `loading` deadline (5 minutes by default in A). Such configurations may need the scale flag or a larger deadline.

Backlinks:
1. [test_definition.md:435-440](test_definition.md#L435-L440)
2. [instance_a.md:584-587](instance_a.md#L584-L587)

## 34 Rank input of 128 KiB or more is rejected by the launcher

The launcher rejects a `$`-escaped rank input of 32 pages (128 KiB with 4 KiB pages) or more, because Linux limits one argument to `MAX_ARG_STRLEN`. Configurations whose rank input reaches this size cannot run.

Backlinks:
1. [instance_a.md:89-91](instance_a.md#L89-L91)

## 35 Replays lose storage sharing and can change alignment

A replay stores copies of inputs, so sharing with parameters, buffers, caches or caller tensors is lost, and a replay that depends on it can give FIDELITY_FAILED. Tensors that share storage with different dtypes, or with overlapping distinct storages, also lose the sharing (a warning only). A replayed input can have another data-pointer alignment (FD30.4). The alignment check is skipped for tensors created by the cast in RL100.2.

Backlinks:
1. [index.md:161-162](index.md#L161-L162)
2. [index.md:182-183](index.md#L182-L183)
3. [requirements.md:629-635](requirements.md#L629-L635)
4. [instance_a.md:1604-1606](instance_a.md#L1604-L1606)

## 36 The replay does not restore autograd or inference mode changes

Code inside `run()` can change the autograd mode around a call. Tensors loaded under `torch.inference_mode()` are inference tensors that cannot be modified in place or given `requires_grad` during replay, even if the component enters `torch.inference_mode(False)`.

Backlinks:
1. [instance_a.md:301-302](instance_a.md#L301-L302)
2. [instance_a.md:1609-1612](instance_a.md#L1609-L1612)

## 37 Warnings from a failed `save_inputs()` are dropped

When `save_inputs()` raises, warnings it already found (for example storage overlaps) are not kept; the record gives only the problem.

Backlinks:
1. [instance_a.md:736-738](instance_a.md#L736-L738)

## 38 Data files of undumped calls stay until a fresh run

Files of a call that never reached DUMPED (after CALL_EXCEPTION or a failed output save) stay in the configuration directory. RL120 and TD150 delete only B's DUMPED files.

Backlinks:
1. [instance_a.md:1022-1024](instance_a.md#L1022-L1024)

## 39 Rank log durability and writer checks are weak

The rank log is not `fsync`'d, so a machine crash can lose records, and the harness does not handle a machine crash. The writer does not check the HLS30 rules; only harness tests check them. `os._exit()` does not flush C or C++ `stdio` buffers, so native output can be lost. Apple MPS (where xDiT uses `gloo`) is not supported and the specification does not say what happens there.

Backlinks:
1. [instance_a.md:261-263](instance_a.md#L261-L263)
2. [instance_a.md:272-273](instance_a.md#L272-L273)
3. [instance_a.md:332-333](instance_a.md#L332-L333)
4. [instance_a.md:377-378](instance_a.md#L377-L378)

## 40 The dtype audit of B is partial

The audit sees only the inputs and outputs of each `aten` operation, so a kernel that computes in lower precision inside one operation is not reported. Three cases widen this gap. Under `torch.inference_mode()`, in which B runs, a composite operation (for example `aten::linear`, `layer_norm` or `scaled_dot_product_attention`) reaches the audit as one operation, so the operations inside it are not seen. A kernel that bypasses the PyTorch dispatcher (for example a Triton kernel launched from Python, or an extension without a registered torch operator) is not seen at all. Operations that the code under test runs in its own threads are not seen, because the audit is thread-local. It only prints warnings (not recorded, only during B runs) and never fails a test.

Backlinks:
1. [instance_b.md:56-58](instance_b.md#L56-L58)
2. [requirements.md:431](requirements.md#L431)
3. [plan/step_04.md:32-38](plan/step_04.md#L32-L38)
4. [_facts/dispatch-mode-composite-ops.md](_facts/dispatch-mode-composite-ops.md)
5. [_facts/dispatch-mode-thread-local.md](_facts/dispatch-mode-thread-local.md)

## 41 B excludes known lossy features only, and several paths have no higher-precision reference

B runs without quantization, FP8 communication, custom all-to-all transport and backend-specific attention options, so those paths are checked only against A. B is protected only from known lossy features (sparse attention, caching); a new lossy feature can make B inexact without detection.

Backlinks:
1. [requirements.md:419-425](requirements.md#L419-L425)

## 42 Step and iteration overrides can make cases unreachable or hide behavior

With few steps, a selected call can be absent from the run, so the case gets NOT_REACHED and cannot pass. The harness forces no warmup and one iteration, so behavior that appears only in warmup or later iterations is not tested. The 5-step override of the production 40 steps is "expected to be small" in effect but not verified.

Backlinks:
1. [test_definition.md:474-476](test_definition.md#L474-L476)
2. [index.md:35-36](index.md#L35-L36)
3. [index.md:41](index.md#L41)
4. [index.md:50-51](index.md#L50-L51)

## 43 Collection and selection restrictions of pytest

1. A plain `pytest` run (and the root `pytest.ini`, which lacks `tests/component` in `testpaths`) does not collect the component tests, so a suite can look passed when it never ran.
2. A command that names both harness tests and component tests can fail collection with "import file mismatch" for same-named files in `cpu/` and `gpu/`; nothing prevents it.
3. The prototype module `harness.py` and the package `harness/` share a name, so one session must not collect both; `tests/component/conftest.py` excludes `_prototypes`, and prototype tests run only by hand from `_prototypes/pytest_integration/`.
4. `--ff`, `--nf`, `pytest-xdist` and random-order plugins are not supported: a configuration's cases can run in two parts, the fixture then starts twice, and the second part gets "error".
5. `make_test` must list pairs grouped by configuration, with the same failure if not; the document does not say that `make_test` enforces it.
6. Selection by a node ID with nested brackets is not verified, `-k` matches substrings (so `-k gfx950` selects every matching configuration), does not distinguish case-only differences, and non-ASCII paths must be given in encoded form.

Backlinks:
1. [pytest_integration.md:14-21](pytest_integration.md#L14-L21)
2. [pytest_integration.md:44-47](pytest_integration.md#L44-L47)
3. [pytest_integration.md:54](pytest_integration.md#L54)
4. [pytest_integration.md:100-107](pytest_integration.md#L100-L107)
5. [prototype_changes.md:77-82](prototype_changes.md#L77-L82)
6. [prototype_changes_new.md:7-17](prototype_changes_new.md#L7-L17)
7. [harness_tests.md:13-14](harness_tests.md#L13-L14)
8. [harness_tests.md:23](harness_tests.md#L23)
9. [harness_tests.md:79-89](harness_tests.md#L79-L89)
10. [requirements.md:216](requirements.md#L216)
11. [requirements.md:572-574](requirements.md#L572-L574)
12. [index.md:76](index.md#L76)

## 44 Gaps in the harness's own tests and scripts

1. The harness tests are not collected by broad component runs, so harness regressions surface only when the explicit commands run.
2. The import-check tests skip `harness/conftest.py`, so a regression in its side effects (for example `inject_self_to_pythonpath()`) is not detected.
3. The temporary scripts are CLI-only and not importable, so their command-line behavior is not covered by tests.
4. Scripts do not check free disk space; no script deletes data directories (`spike/`, `milestones/`, `m3/` are removed by hand); the M3 root must be a new directory because the launcher fails when rank logs exist.
5. Unit tests run on CPU unless a step adds a GPU test, so device-specific faults in harness code can stay hidden.
6. Milestones M1 and M2 verify only the best case, and before Step 61 no launcher enforces deadlines.
7. Code shared with CI is duplicated from `/app/.ci/run.py` in `harness/ci_shared.py` and, like the copy of the permitted field names, can diverge without a check.

Backlinks:
1. [harness_tests.md:13-14](harness_tests.md#L13-L14)
2. [harness_tests.md:63-71](harness_tests.md#L63-L71)
3. [harness_tests.md:101-103](harness_tests.md#L101-L103)
4. [harness_tests.md:122-126](harness_tests.md#L122-L126)
5. [plan.md:10](plan.md#L10)
6. [plan.md:23](plan.md#L23)
7. [plan.md:75-84](plan.md#L75-L84)
8. [plan.md:193-194](plan.md#L193-L194)
9. [test_definition.md:313-314](test_definition.md#L313-L314)

## 45 Test definitions are validated only partly

1. Covering the configurations of one model per module is a convention, not checked.
2. Only the names of configuration class members are checked; a member can define a fixture under a name the decorator uses.
3. Extra parametrizations of `test_c` are not checked, and a direct parametrization of `xdittest_configuration` replaces that fixture without an error.
4. Python's `TypeError` for a missing or unknown `harness.configuration()` parameter does not name the class.
5. A duplicate key in a `components` dictionary literal keeps the last value, undetected.
6. The YAML entry lookup does not check other entries; duplicate `entry` names may return any, and non-mapping items are skipped.
7. The meaning of `entrypoint` and `revision` is not checked; only their values must be strict-JSON values (test_definition.md section 3.1.4.6). They have no effect.
8. Backend names are not checked against xDiT, so a wrong name shows only in B after A ran; a set cross-attention backend name makes B crash for models without a separate one.
9. A tolerance of 0 is accepted and never passes.
10. The syntax of output names is not checked, so a non-matching name fails only at run time.

Backlinks:
1. [test_definition.md:10-11](test_definition.md#L10-L11)
2. [test_definition.md:91-93](test_definition.md#L91-L93)
3. [test_definition.md:121-141](test_definition.md#L121-L141)
4. [test_definition.md:175-176](test_definition.md#L175-L176)
5. [test_definition.md:266-267](test_definition.md#L266-L267)
6. [test_definition.md:297-302](test_definition.md#L297-L302)
7. [test_definition.md:341-346](test_definition.md#L341-L346)
8. [test_definition.md:358-360](test_definition.md#L358-L360)
9. [test_definition.md:493-508](test_definition.md#L493-L508)
10. [test_definition.md:526-529](test_definition.md#L526-L529)
11. [test_definition.md:538-541](test_definition.md#L538-L541)

## 46 The harness depends on internal pytest API, a terminal and Linux

`global_and_fixture_disabled()` (`CaptureManager`) is internal to pytest; the prototype was tested only with pytest 9.0.3, and an upgrade can break live output. The program always runs in a pseudo-terminal shared by all ranks, so progress bars can mix their `\r` updates. Only Linux is supported. If the supervisor gets SIGKILL, descendants that left the pytest process group survive and may keep GPU memory (not verified).

Backlinks:
1. [prototype_changes.md:86-91](prototype_changes.md#L86-L91)
2. [pytest_integration.md:89-94](pytest_integration.md#L89-L94)
3. [plan/step_73.md:22-26](plan/step_73.md#L22-L26)

## 47 Pickling of intercepted objects can fail

While the interceptions are installed, which is until the rank ends ([component_paths.md](component_paths.md), section 5.1.4), the default pickling of `pickle.dumps()` and `torch.save()` fails for an intercepted object, also inside other data: for a module with the hooks of the tracker ([component_paths.md](component_paths.md), section 5.2), because the hooks are local functions; for an object whose class the tracker swapped (section 5.3), because pickle finds the original class under the name of the subclass; for the owner object of an attribute wrapper (section 5.4), because pickle cannot save the wrapper by its name. A class that defines its own pickling, for example with `__reduce__`, `__reduce_ex__` or `__getstate__`, avoids these errors only if the result leaves out the hooks, the wrapper and the subclass; a `__reduce__` that returns `type(self)` names the subclass and fails. Code under test that pickles such an object fails. A save of the harness fails in the same way if the data that it pickles still holds such an object, for example a non-mapping dataclass (FD30.3, TM40) whose instance dictionary holds an attribute wrapper. Whether the saves pickle such a dataclass itself or only its field values is open ([plan/step_17.md](plan/step_17.md), E17.2 and E17.5). The status of the call then follows [instance_a.md](instance_a.md), section 5.5: UNSUPPORTED if the call returns, CALL_EXCEPTION if it raises, and REPLAY_WRITE_FAILED for the save of the outputs in the replay of B (section 5.4.4).

Backlinks:
1. [component_paths.md](component_paths.md), sections 5.2.1, 5.3.2.2 and 5.4.2
2. [instance_a.md](instance_a.md), sections 5.3.8.2, 5.4.3, 5.4.4 and 5.5
3. [_facts/class-swap-breaks-pickle.md](_facts/class-swap-breaks-pickle.md)
4. [_facts/attr-wrapper-breaks-pickle.md](_facts/attr-wrapper-breaks-pickle.md)
5. [_facts/hooked-module-breaks-pickle.md](_facts/hooked-module-breaks-pickle.md)
6. [plan/step_17.md](plan/step_17.md), E17.2 and E17.5

## 48 Other hooks of a module run outside the capture

The tracker gets the arguments, the result and the exception of a module call at its own hooks ([component_paths.md](component_paths.md), section 5.2.2). The global forward pre-hooks of torch and a pre-hook that code registers later with `prepend=True` run before its pre-hook, and a forward hook that code registers later on the module with the default order runs after its forward hook. The deviations from the requirements below are accepted for version 1 (HL70). Such a pre-hook that changes the arguments changes the saved inputs, and the replay `m(...)` (RL100) runs it again on inputs that already hold its change, if the pre-hook is still registered then. Such a pre-hook that raises ends the call before the pre-hook of the tracker runs: the call has no start, so the counter of the module does not count it and the counters of its descendants are not reset (CP80.2, CP80.4), the next call of the module gets its call number, and the call gets no CALL_EXCEPTION record (RL60). A case can then capture another call than the one that its call number names, or get NOT_REACHED. Such a forward hook that replaces the result makes the saved output differ from the value that the caller gets, so the comparison does not see the value that the pipeline uses. Such a forward hook that raises after the forward hook of the tracker ended the call gives DUMPED, or UNSUPPORTED if the save of the outputs fails ([plan/step_25.md](plan/step_25.md), item 6.4.4), instead of CALL_EXCEPTION (RL60), while the caller gets the exception. The synchronization of the tracker after the call (RL65.1) also comes before such a forward hook, so an asynchronous device error of the hook shows only at a later synchronization. Example: with classifier-free guidance on two ranks and a guidance scale above 1, the xDiT Chroma pipeline registers a temporary forward hook on the transformer that gathers the predictions of both ranks and combines them ([pipeline_chroma.py:79-90](../../../xfuser/model_executor/pipelines/pipeline_chroma.py#L79-L90)), so a capture of the transformer holds the prediction of one rank.

Backlinks:
1. [requirements.md:342](requirements.md#L342)
2. [component_paths.md:380-388](component_paths.md#L380-L388)
3. [component_paths.md:392-395](component_paths.md#L392-L395)
4. [component_paths.md:489-495](component_paths.md#L489-L495)
5. [_facts/torch-hook-order-capture.md](_facts/torch-hook-order-capture.md)

## 49 Limits of the class swap: binding errors and a replaced `__call__`

The override of the class swap for a `__call__` that is not a plain function ([component_paths.md](component_paths.md), section 5.3.2.4) binds the original `__call__` when code reads `__call__` on the object, which a call `obj(...)` also does, before the call starts. If this binding raises, for example in the `__get__` of a descriptor, the caller gets the exception as without the class swap, but the call has no start: no counter counts it, with the consequences that limitation 48 gives for a module call whose pre-hook raises. The class swap also keeps the declaration of `__call__` that the original class had when the tracker made the subclass. If code later replaces `__call__` on the original class, an object of the class swap whose old `__call__` is not a plain function still calls the old declaration, and an object whose old `__call__` is a plain function gets the object as an extra argument if the new `__call__` is not a plain function, so the call usually raises `TypeError`. Version 1 thus assumes that the classes of the tracked objects keep their `__call__` during the run (HL70). A search of xDiT and diffusers found no `__call__` that is not a plain function ([_facts/class-swap-call-descriptors.md](_facts/class-swap-call-descriptors.md), fact 6).

Backlinks:
1. [component_paths.md:434-448](component_paths.md#L434-L448)
2. [_facts/class-swap-call-descriptors.md](_facts/class-swap-call-descriptors.md)
