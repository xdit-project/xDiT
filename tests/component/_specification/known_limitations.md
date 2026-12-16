# Known limitations

This file lists known limitations that aren't listed as a future work item in `./future_work/index.md`.

## 1. The cosine metric is reported but never checked

The harness computes `cosine` for each tensor output and writes it to the metrics file, but the pass or fail result depends only on `max_abs` and `rel_l2`. The outcome field of `cosine` is `reported`, never `passed` or `failed`. A deviation that only a cosine check would show (for example a norm change with the same direction) cannot fail a case.

Backlinks:
1. [checks.md:89-90](checks.md#L89-L90)
2. [files.md:141](files.md#L141)
3. [requirements.md:257](requirements.md#L257)

## 2. A shape mismatch between A and B skips the metrics of that output

If a tensor output has a different shape in A and in B, the harness does not compute metrics for it, so its values are never compared numerically. The other outputs of the call are still checked. The specification requires equal shapes but does not say whether a shape mismatch alone fails the case.

Backlinks:
1. [checks.md:70-71](checks.md#L70-L71)

## 3. The output comparison ignores several tensor and container properties

The comparison does not look at strides, memory format, storage offset, device, conj and neg bits, tensor versus `Parameter`, `requires_grad`, container types or empty containers. Two outputs that differ only in these properties compare equal. The alignment check also skips 0-element tensors and tensors that B's cast creates, so an alignment change on them is not reported.

Backlinks:
1. [instance_a.md:1579-1585](instance_a.md#L1579-L1585)
2. [instance_a.md:1520-1525](instance_a.md#L1520-L1525)

## 4. Calls with unsupported argument or output types are UNSUPPORTED

Only exact `torch.Tensor` and `torch.nn.Parameter` objects (strided, not nested, on CPU or CUDA), numbers, booleans, `None`, strings and nested lists, tuples, mappings and plain dataclass instances can cross the file boundary. A call with any other input or output is UNSUPPORTED and is not compared. Examples: `nn.Module` inputs, sparse, nested, `meta`, `DTensor` and `FakeTensor` tensors, mappings with non-`str` keys, `set` or `frozenset` containing tensors, `BaseOutput`, cyclic containers, dataclass fields that raise `AttributeError`. Coverage can therefore shrink for components with such arguments, and the report shows only UNSUPPORTED.

Backlinks:
1. [unsupported.md:30-31](unsupported.md#L30-L31)
2. [files.md:100-104](files.md#L100-L104)
3. [test_definition.md:548-556](test_definition.md#L548-L556)
4. [requirements.md:270](requirements.md#L270)
5. [requirements.md:470](requirements.md#L470)
6. [requirements.md:631](requirements.md#L631)
7. [instance_a.md:756-759](instance_a.md#L756-L759)
8. [instance_a.md:846-848](instance_a.md#L846-L848)
9. [instance_a.md:870-889](instance_a.md#L870-L889)

## 5. Tensors with unsupported dtypes or flags are UNSUPPORTED

Input tensors with a dtype outside the permitted list (for example `torch.complex32`, quantized dtypes, `bits*` dtypes, integer dtypes narrower than 8 bits), tensors with the neg bit, and tensors whose storage size is not divisible by the element size make the call UNSUPPORTED. Quantized tensors, sub-byte integer dtypes and `torch.float4_e2m1fn_x2` cannot be saved or compared as outputs, so a call that returns them is UNSUPPORTED. No part of the harness supports quantized tensors.

Backlinks:
1. [instance_a.md:761-778](instance_a.md#L761-L778)
2. [instance_a.md:891-907](instance_a.md#L891-L907)

## 6. Data and metrics file names longer than 255 bytes are not supported

The encoded call identifier is not shortened. A data file name over `NAME_MAX` (255 bytes) makes the call UNSUPPORTED, so it is neither dumped nor replayed. A metrics file name over 255 bytes raises `ValueError` during collection, so that case cannot be collected. Each non-ASCII character takes 6 to 12 bytes in an encoded name, so long or non-ASCII paths hit the limit sooner. The 255-byte limit is documented only for ext4, XFS, Btrfs and tmpfs.

Backlinks:
1. [component_paths.md:614-617](component_paths.md#L614-L617)
2. [requirements.md:644](requirements.md#L644)
3. [requirements_appendix_a.md:28-29](requirements_appendix_a.md#L28-L29)
4. [requirements_appendix_a.md:121-125](requirements_appendix_a.md#L121-L125)
5. [requirements_appendix_a.md:245-248](requirements_appendix_a.md#L245-L248)
6. [instance_a.md:751-755](instance_a.md#L751-L755)
7. [instance_a.md:927](instance_a.md#L927)

## 7. Restricted alphabets for configuration names and content identifiers

Configuration names must match the TD80 form (ASCII letters, digits, `_`, `.`, `-`; not starting with `.` or `-`; at most 200 characters), and content identifiers must match `[A-Za-z0-9.-]+`. Other values raise `ValueError`. The appendix does not say how a configuration with such a name is reported, or which layer guarantees the content identifier alphabet for callers. The claim that the encoded case identifier is safe for pytest's `-k` grammar is shown only for pytest 7.0 and later.

Backlinks:
1. [requirements_appendix_a.md:31-32](requirements_appendix_a.md#L31-L32)
2. [requirements_appendix_a.md:105-106](requirements_appendix_a.md#L105-L106)
3. [requirements_appendix_a.md:131-148](requirements_appendix_a.md#L131-L148)
4. [requirements_appendix_a.md:176-177](requirements_appendix_a.md#L176-L177)
5. [requirements_appendix_a.md:225-232](requirements_appendix_a.md#L225-L232)

## 8. The data root and the metrics root must be separate directories

`check_roots` rejects equal roots and roots that contain each other, because a fresh run deletes configuration directories under the data root and the metrics files must never be deleted. A metrics directory cannot be placed inside the data root.

Backlinks:
1. [requirements_appendix_a.md:188-196](requirements_appendix_a.md#L188-L196)

## 9. Diffusers attention processors cannot be tracked

The attention module passes itself (an `nn.Module`) as the argument `attn` to the processor, and the input check FD30.3 does not permit it. Every processor call is UNSUPPORTED in version 1. The same holds for any component whose call inputs contain a non-permitted object.

Backlinks:
1. [component_paths.md:16-20](component_paths.md#L16-L20)

## 10. The harness does not check that tracked components run on all ranks

Components that run on only some ranks are not supported in version 1. The user must choose components that run on all ranks. A violation shows only after the run, as CASE_CALLS_MISMATCH when ranks dump different calls, or as NOT_REACHED when a rank has no call, so the report does not name the cause. A crash, a hang or a difference between the replay lists of ranks can also be attributed to the wrong case.

Backlinks:
1. [component_paths.md:21-25](component_paths.md#L21-L25)
2. [requirements.md:49](requirements.md#L49)
3. [requirements.md:62](requirements.md#L62)
4. [requirements.md:500](requirements.md#L500)
5. [requirements.md:506](requirements.md#L506)
6. [index.md:33](index.md#L33)
7. [index.md:72](index.md#L72)

## 11. Equal call lists across ranks do not prove that the same code ran

The harness compares only call identifiers across ranks. Equal lists do not show that the same code ran in the calls. A case without a problem of its own can get CASE_CALLS_MISMATCH when another rank's current call in the same step belongs to another case (example: rank 0 with `[a1, a2, b1]`, rank 1 with `[a1, b1]`, where case b cannot pass).

Backlinks:
1. [instance_a.md:1263-1269](instance_a.md#L1263-L1269)
2. [requirements.md:506](requirements.md#L506)

## 12. Container modules and non-indexable mappings cannot be listed as components

An `nn.ModuleList` or `nn.ModuleDict` is callable but has no `forward`, so a path that ends at it usually gets NOT_REACHED without a diagnostic. A path can index only an `nn.ModuleDict` with `[key]`; other mappings (for example a `dict` with string keys) are path errors, so components behind them cannot be listed. Elements that end with an index and cannot be intercepted (for example `funcs[0]` holding a plain function) are path errors.

Backlinks:
1. [component_paths.md:115-117](component_paths.md#L115-L117)
2. [component_paths.md:247-249](component_paths.md#L247-L249)
3. [requirements.md:296-300](requirements.md#L296-L300)

## 13. Path validity depends on the selected cases and can differ between A and B

Stages 2 and 3 of the path checks see only the selected cases, so a path that is valid alone can get a path error when an earlier selected path also matches. A stage 1 path error in an earlier path can change which later paths are valid, and A and B check their paths separately, so the result can differ between them. The affected cases then fail. The specification calls this a limitation of version 1 and gives no fix.

Backlinks:
1. [component_paths.md:224-226](component_paths.md#L224-L226)
2. [component_paths.md:310-311](component_paths.md#L310-L311)
3. [requirements.md:337](requirements.md#L337)

## 14. Path errors that need a model are found only after A is initialized

The model load cost is paid before such errors appear. The requirements accept this cost. Any collection error stops all tests of the pytest session unless `--continue-on-collection-errors` is given, so one wrong configuration blocks the others.

Backlinks:
1. [requirements.md:377](requirements.md#L377)
2. [test_definition.md:189-192](test_definition.md#L189-L192)

## 15. Calls that bypass the interception are not counted

A direct `m.forward(...)`, a call through a reference saved before the interception (for example xDiT's `original_decode`) and a call through the class are real calls, but the harness does not capture them. The call counts and call identifiers therefore do not cover every call that the component receives. The attribute rule captures only calls that read the element from its attribute on the owner object.

Backlinks:
1. [component_paths.md:127-131](component_paths.md#L127-L131)
2. [component_paths.md:432-435](component_paths.md#L432-L435)
3. [component_paths.md:591-592](component_paths.md#L591-L592)
4. [requirements.md:296-300](requirements.md#L296-L300)

## 16. Interception of non-module objects uses monkey patches

Class swaps and attribute wrappers can make code that checks the exact class of an object take another branch than in production. The A-to-B comparison does not reveal this. The requirements accept it.

Backlinks:
1. [requirements.md:355](requirements.md#L355)

## 17. Call counters and hook pairing assume one thread and nested calls

The counters have no lock, and the forward-hook stack pairing relies on properly nested calls in one thread. The assumption that xDiT calls components from one thread is not verified. If it fails, counts and hook pairing can break without a detected error.

Backlinks:
1. [component_paths.md:365-369](component_paths.md#L365-L369)
2. [component_paths.md:385-386](component_paths.md#L385-L386)

## 18. Wrong output records after re-raised exceptions and failing pre-hooks

If a module re-raises the exception that its caller is handling, the forward hook sees the same exception before and after the call and records the output as None. An earlier failing pre-hook in a recursive call, or an unpopped stack entry left by a caught non-`Exception` `BaseException`, can make the forward hook pop the wrong entry. No check detects these wrong records.

Backlinks:
1. [component_paths.md:395-399](component_paths.md#L395-L399)

## 19. A caught `BaseException` leaves a call open

A `BaseException` that is not an `Exception` (for example `KeyboardInterrupt`) skips `call_ended()`. This usually ends the rank, but if code catches it, the call stays open and the case cannot pass.

Backlinks:
1. [component_paths.md:462-464](component_paths.md#L462-L464)

## 20. Hook registration of module components is not tested

A torch error during hook registration ends the rank as a crash (IA80) with no per-case diagnostic, because CP15 has no hook test.

Backlinks:
1. [component_paths.md:253](component_paths.md#L253)
2. [component_paths.md:363-364](component_paths.md#L363-L364)

## 21. Reuse runs check stored data, not the current code or settings

When a configuration directory holds unfinished states, the fixture prints a warning and runs neither A nor B. Changes to the xDiT code or settings since the stored run are not tested, and there is no fingerprint check, so the user must clean the directory by hand. The harness does not track run scope: the user must not request a rerun after changing the `-k` selection or node ID, or the code or configuration.

Backlinks:
1. [files.md:66-71](files.md#L66-L71)
2. [requirements.md:29](requirements.md#L29)
3. [requirements.md:51](requirements.md#L51)
4. [requirements.md:278](requirements.md#L278)
5. [requirements.md:580](requirements.md#L580)

## 22. Reuse runs cannot retry a case or add cases, and interrupted runs block reuse

A stored status without data (for example FAILED_TO_START) is returned again unchanged, and a case that was not in the original run raises an error. A case left in ABOUT_TO_START makes every later reuse run fail until the user removes the directory by hand; no recovery path exists for a run that stopped without a launcher status.

Backlinks:
1. [statuses.md:11](statuses.md#L11)
2. [statuses.md:36-39](statuses.md#L36-L39)

## 23. A fresh run deletes the data of unselected cases

A fresh run deletes the data of all cases of each configuration that has cases to run, including cases that the pytest selection excludes. The user must make sure that no wanted data is lost.

Backlinks:
1. [requirements.md:581](requirements.md#L581)

## 24. Parallel sessions are not prevented

The configuration lock is held only by the pytest process, not by the supervisor, launchers or workers. If pytest dies, the lock is released at once while surviving processes can keep writing for up to the grace period (indefinitely after SIGKILL of the supervisor), and a new session can clean the directory meanwhile. The harness does not prevent two sessions on the same data or metrics directory; the exclusive `"x"` open catches only a name collision. Configuration name uniqueness is checked only among modules imported by one session.

Backlinks:
1. [files.md:89-94](files.md#L89-L94)
2. [requirements.md:623](requirements.md#L623)
3. [requirements.md:202](requirements.md#L202)
4. [test_definition.md:639-642](test_definition.md#L639-L642)
5. [instance_a.md:246-247](instance_a.md#L246-L247)

## 25. Permitted nondeterminism only gives a warning

Under a determinism policy that permits nondeterminism, NON_DETERMINISTIC is a warning, so a case with nondeterministic outputs can still pass.

Backlinks:
1. [statuses.md:17](statuses.md#L17)
2. [statuses.md:53](statuses.md#L53)

## 26. Stored data of REPLAY_MISMATCH and NOT_REACHED_IN_B is of limited use

REPLAY_MISMATCH data is marked "not trusted", and NOT_REACHED_IN_B data is only partly usable. Both fail at once without running the comparisons, and the document does not say which parts support diagnosis.

Backlinks:
1. [statuses.md:18-19](statuses.md#L18-L19)

## 27. A fidelity-check override flag turns a failure into a warning

When the flag is set, FIDELITY_FAILED on that instance does not fail the case. If B does not set the flag, B uses A's flag. A fidelity mismatch in such a configuration does not fail the test. The specification accepts this weakness.

Backlinks:
1. [index.md:167-169](index.md#L167-L169)
2. [index.md:262](index.md#L262)
3. [test_definition.md:657-660](test_definition.md#L657-L660)

## 28. Silent memory corruption shows up in a later case

The synchronization and barrier at the end of each case attribute asynchronous GPU faults to the right case, but a fault that silently damages memory shows only in a later call, which then gets the status. The specification gives no way to attribute the fault, and accepts this.

Backlinks:
1. [processes.md:61-63](processes.md#L61-L63)
2. [requirements.md:542](requirements.md#L542)
3. [instance_a.md:1607-1608](instance_a.md#L1607-L1608)

## 29. Unverified assumptions about worker shutdown and deadlines

The claim that torchrun stops all workers when one fails is marked "medium confidence; not verified with a run"; if false, surviving ranks run until a launcher deadline. The per-call deadlines (2 minutes for A, 8 minutes for B) are assumed shorter than the 10-minute process-group watchdog (also medium confidence). If the watchdog fires first, a hang is recorded as a crash instead of HUNG.

Backlinks:
1. [processes.md:70-71](processes.md#L70-L71)
2. [processes.md:44-46](processes.md#L44-L46)

## 30. Deadlines include file operations and dumps

Call deadlines include the file operations of the call. `duration_excluded` of a save reaches the launcher only with the next record, so until then the save counts toward the `run` deadline, and it does not fully remove dumps in progress or nested calls. A slow dump can end the instance as HANGED without a real hang.

Backlinks:
1. [test_definition.md:597](test_definition.md#L597)
2. [requirements.md:224](requirements.md#L224)
3. [requirements.md:488](requirements.md#L488)
4. [instance_a.md:1006-1009](instance_a.md#L1006-L1009)

## 31. Device synchronization does not wait for out-of-stream peer copies

The synchronization waits for communication kernels but not for data that peers copy outside the device streams (for example SDMA transport). Point-to-point communication that starts in different orders across ranks can reach a deadline and be reported as HANGED. A save may read data before such a copy completes (not verified by a run).

Backlinks:
1. [requirements.md:484](requirements.md#L484)
2. [instance_a.md:970-972](instance_a.md#L970-L972)

## 32. A failure on some ranks in a collective call hangs the others

After a failed replay call in B, other ranks continue only if the failure occurs on all ranks or the call uses no collectives. Otherwise they wait in the collective until the `call` deadline ends the instance as HANGED, and cases with pending calls get FAILED_TO_START.

Backlinks:
1. [requirements.md:540](requirements.md#L540)
2. [instance_a.md:1602-1603](instance_a.md#L1602-L1603)

## 33. The default NCCL timeout can abort ranks before the `run` deadline

xDiT passes no `timeout=` to the default NCCL process group, so PyTorch uses 10 minutes, and `ProcessGroupNCCL::barrier()` ignores `BarrierOptions.timeout`. Ranks that wait longer in the barrier before `after_run` (possible in B under its 20-minute `run` deadline, or in A when `duration_excluded` extends the run) are aborted as a crash before `Deadlines.run` expires. The specification says future work tracks this, but `future_work/index.md` has no entry containing "nccl" or "timeout".

Backlinks:
1. [instance_a.md:1029-1030](instance_a.md#L1029-L1030)
2. [instance_a.md:1270-1276](instance_a.md#L1270-L1276)

## 34. `since_last_record` smaller than `call` is not rejected

The rule is not checked during collection. If a user violates it, ranks waiting at barriers can time out while a peer still runs a call.

Backlinks:
1. [test_definition.md:592-595](test_definition.md#L592-L595)

## 35. A crash or hang in `phase=cleanup` gives no case outcome

Only a warning (PM85) is issued.

Backlinks:
1. [requirements.md:546](requirements.md#L546)

## 36. Device synchronizations change the asynchronous timing of A

The synchronizations before and after each captured call (RL65.1, RL65.3) mean that a race or timing effect that appears only without them stays invisible.

Backlinks:
1. [instance_a.md:20-22](instance_a.md#L20-L22)

## 37. Unsupported xDiT settings: profile, CPU offload, multi-node

Configurations with `profile`, sparse-attention head balancing (a permutation), `enable_group_cpu_offload` or `enable_sequential_cpu_offload` are UNSUPPORTED (rejected by the pre-build check). Multi-node runs are not supported; an instance runs on one node, and multi-node settings fail as launcher errors. Some unsupported settings are visible only inside `gemm_config`, or xDiT rejects them only in `_validate_config()` during `build_runner()`; such a configuration ends as a crash (IA80) instead of UNSUPPORTED.

Backlinks:
1. [instance_a.md:65](instance_a.md#L65)
2. [instance_a.md:512-530](instance_a.md#L512-L530)
3. [requirements.md:85](requirements.md#L85)
4. [requirements.md:249](requirements.md#L249)
5. [index.md:57](index.md#L57)
6. [index.md:73](index.md#L73)

## 38. `--use_fp8_comms` without `--fp8_comms_scale` can hit the loading deadline

Calibration runs a full eager pipeline pass inside `phase=loading`, under the `loading` deadline (5 minutes by default in A). Such configurations may need the scale flag or a larger deadline.

Backlinks:
1. [test_definition.md:428-433](test_definition.md#L428-L433)
2. [instance_a.md:584-587](instance_a.md#L584-L587)

## 39. Rank input of 128 KiB or more is rejected by the launcher

The launcher rejects a `$`-escaped rank input of 32 pages (128 KiB with 4 KiB pages) or more, because Linux limits one argument to `MAX_ARG_STRLEN`. Configurations whose rank input reaches this size cannot run.

Backlinks:
1. [instance_a.md:89-91](instance_a.md#L89-L91)

## 40. Replays lose storage sharing and can change alignment

A replay stores copies of inputs, so sharing with parameters, buffers, caches or caller tensors is lost, and a replay that depends on it can give FIDELITY_FAILED. Tensors that share storage with different dtypes, or with overlapping distinct storages, also lose the sharing (a warning only). A replayed input can have another data-pointer alignment (FD30.4). The alignment check is skipped for tensors created by the cast in RL100 step 2.

Backlinks:
1. [index.md:161-162](index.md#L161-L162)
2. [index.md:182-183](index.md#L182-L183)
3. [requirements.md:629-635](requirements.md#L629-L635)
4. [instance_a.md:1604-1606](instance_a.md#L1604-L1606)

## 41. The replay does not restore autograd or inference mode changes

Code inside `run()` can change the autograd mode around a call. Tensors loaded under `torch.inference_mode()` are inference tensors that cannot be modified in place or given `requires_grad` during replay, even if the component enters `torch.inference_mode(False)`.

Backlinks:
1. [instance_a.md:301-302](instance_a.md#L301-L302)
2. [instance_a.md:1609-1612](instance_a.md#L1609-L1612)

## 42. Warnings from a failed `save_inputs()` are dropped

When `save_inputs()` raises, warnings it already found (for example storage overlaps) are not kept; the record gives only the problem.

Backlinks:
1. [instance_a.md:736-738](instance_a.md#L736-L738)

## 43. Data files of undumped calls stay until a fresh run

Files of a call that never reached DUMPED (after CALL_EXCEPTION or a failed output save) stay in the configuration directory. RL120 and TD150 delete only B's DUMPED files.

Backlinks:
1. [instance_a.md:1022-1024](instance_a.md#L1022-L1024)

## 44. Rank log durability and writer checks are weak

The rank log is not `fsync`'d, so a machine crash can lose records, and the harness does not handle a machine crash. The writer does not check the HLS30 rules; only harness tests check them. `os._exit()` does not flush C or C++ `stdio` buffers, so native output can be lost. Apple MPS (where xDiT uses `gloo`) is not supported and the specification does not say what happens there.

Backlinks:
1. [instance_a.md:261-263](instance_a.md#L261-L263)
2. [instance_a.md:272-273](instance_a.md#L272-L273)
3. [instance_a.md:332-333](instance_a.md#L332-L333)
4. [instance_a.md:377-378](instance_a.md#L377-L378)

## 45. Vendor packages are blocked in B, which can make B fail to start

If xDiT cannot start with the vendor kernel packages blocked, B ends with ERROR_B. The fix would be an xDiT change that the harness reports but does not make. It is not known whether this case occurs or how many configurations it affects. A backend that needs a blocked package cannot serve as B's reference.

Backlinks:
1. [instance_b.md:25-26](instance_b.md#L25-L26)
2. [instance_b.md:72](instance_b.md#L72)
3. [xdit_changes.md:12-13](xdit_changes.md#L12-L13)

## 46. The dtype audit of B is partial

The audit sees only the inputs and outputs of each `aten` operation, so a kernel that computes in lower precision inside one operation is not reported. Three cases widen this gap. Under `torch.inference_mode()`, in which B runs, a composite operation (for example `aten::linear`, `layer_norm` or `scaled_dot_product_attention`) reaches the audit as one operation, so the operations inside it are not seen. A kernel that bypasses the PyTorch dispatcher (for example a Triton kernel launched from Python, or an extension without a registered torch operator) is not seen at all. Operations that the code under test runs in its own threads are not seen, because the audit is thread-local. It only prints warnings (not recorded, only during B runs) and never fails a test.

Backlinks:
1. [instance_b.md:56-58](instance_b.md#L56-L58)
2. [requirements.md:431](requirements.md#L431)
3. [plan/step_04.md:32-38](plan/step_04.md#L32-L38)
4. [_facts/dispatch-mode-composite-ops.md](_facts/dispatch-mode-composite-ops.md)
5. [_facts/dispatch-mode-thread-local.md](_facts/dispatch-mode-thread-local.md)

## 47. The in-place dtype conversion of B is verified narrowly

`tensor.data = tensor.data.to(reference_dtype)` was probed only for parameters created under `torch.inference_mode()` and only on one torch version. Other creation paths and torch versions are not verified.

Backlinks:
1. [instance_b.md:108-109](instance_b.md#L108-L109)

## 48. The weight rounding error is part of B's reference

B upcasts the bf16 checkpoint and never loads an fp32 checkpoint, so the error from the bf16 rounding is part of the reference and is not measured.

Backlinks:
1. [instance_b.md:101-102](instance_b.md#L101-L102)
2. [instance_b.md:110](instance_b.md#L110)

## 49. The memory fit of B in fp32 is not verified

The estimate covers only fp32 weights (about 138 GB per rank). Activation memory at 720p, especially in the VAE decode, is not measured, so the claim that B fits on MI300X (192 GB) is not verified for a full run.

Backlinks:
1. [instance_b.md:152-153](instance_b.md#L152-L153)

## 50. B excludes known lossy features only, and several paths have no higher-precision reference

B runs without quantization, FP8 communication, custom all-to-all transport and backend-specific attention options, so those paths are checked only against A. B is protected only from known lossy features (sparse attention, caching); a new lossy feature can make B inexact without detection.

Backlinks:
1. [requirements.md:419-425](requirements.md#L419-L425)

## 51. The harness is coupled to xDiT internals

The harness depends on the runner argument parser and flags, the runner constructor and lifecycle methods, runner model attributes, the run loop, the attention backend registry and its name parser, and run-argument names. A change to any of them needs a harness change, and no check detects such a change.

Backlinks:
1. [xdit_changes.md:19-33](xdit_changes.md#L19-L33)

## 52. Step and iteration overrides can make cases unreachable or hide behavior

With few steps, a selected call can be absent from the run, so the case gets NOT_REACHED and cannot pass. The harness forces no warmup and one iteration, so behavior that appears only in warmup or later iterations is not tested. The 5-step override of the production 40 steps is "expected to be small" in effect but not verified.

Backlinks:
1. [test_definition.md:468-470](test_definition.md#L468-L470)
2. [index.md:35-36](index.md#L35-L36)
3. [index.md:41](index.md#L41)
4. [index.md:50-51](index.md#L50-L51)

## 53. Collection and selection restrictions of pytest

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

## 54. The harness depends on internal pytest API, a terminal and Linux

`global_and_fixture_disabled()` (`CaptureManager`) is internal to pytest; the prototype was tested only with pytest 9.0.3, and an upgrade can break live output. The program always runs in a pseudo-terminal shared by all ranks, so progress bars can mix their `\r` updates. Only Linux is supported. If the supervisor gets SIGKILL, descendants that left the pytest process group survive and may keep GPU memory (not verified).

Backlinks:
1. [prototype_changes.md:86-91](prototype_changes.md#L86-L91)
2. [pytest_integration.md:89-94](pytest_integration.md#L89-L94)

## 55. Gaps in the harness's own tests and scripts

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
9. [test_definition.md:314-315](test_definition.md#L314-L315)

## 56. Test definitions are validated only partly

1. Covering the configurations of one model per module is a convention, not checked.
2. Only the names of configuration class members are checked; a member can define a fixture under a name the decorator uses.
3. Extra parametrizations of `test_c` are not checked, and a direct parametrization of `xdittest_configuration` replaces that fixture without an error.
4. Python's `TypeError` for a missing or unknown `harness.configuration()` parameter does not name the class.
5. A duplicate key in a `components` dictionary literal keeps the last value, undetected.
6. The YAML entry lookup does not check other entries; duplicate `entry` names may return any, and non-mapping items are skipped.
7. `entrypoint` and `revision` are not checked and have no effect.
8. Backend names are not checked against xDiT, so a wrong name shows only in B after A ran; a set cross-attention backend name makes B crash for models without a separate one.
9. A tolerance of 0 is accepted and never passes.
10. The syntax of output names is not checked, so a non-matching name fails only at run time.

Backlinks:
1. [test_definition.md:10-11](test_definition.md#L10-L11)
2. [test_definition.md:91-94](test_definition.md#L91-L94)
3. [test_definition.md:121-141](test_definition.md#L121-L141)
4. [test_definition.md:176-177](test_definition.md#L176-L177)
5. [test_definition.md:267-268](test_definition.md#L267-L268)
6. [test_definition.md:297-302](test_definition.md#L297-L302)
7. [test_definition.md:340](test_definition.md#L340)
8. [test_definition.md:352-354](test_definition.md#L352-L354)
9. [test_definition.md:487-502](test_definition.md#L487-L502)
10. [test_definition.md:522-523](test_definition.md#L522-L523)
11. [test_definition.md:534-535](test_definition.md#L534-L535)
