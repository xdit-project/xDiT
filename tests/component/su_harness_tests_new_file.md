# Handover for the specification update

See [spec_update.md](spec_update.md)

## harness_tests.md (new file)

Coverage: [requirements_HL.md](_specification/requirements_HL.md): HL140, and the exception of HL20 for the tests of the harness.

1. The file lists the tests of the harness itself and the fake runner that they need (user decision, 2026-12-01).
2. HL140 names the most important tests: a random rank fails a fidelity check, crashes or hangs, and the pytest
   outcomes of all cases of the configuration are correct; every permutation of logged statuses gives the correct
   pytest outcomes.
3. [bugs.md](bugs.md): 0 asks for an explicit list of tests for the behavior across
   ranks.
4. (Empty.)
5. HL20 permits the tests of the harness to build components themselves.
6. Ignore the CI layout check ([tests/component/AGENTS.md](AGENTS.md)).
7. (Empty.)
8. Tests for the errors during collection of
   [test_definition_1.md](_specification/test_definition_1.md): 1.9. These tests run
   pytest several times in one process, for example with `pytester`, so they depend on the reset of the [requirements_TD.md](_specification/requirements_TD.md): TD70 registry
   in `pytest_configure` ([test_definition_7.md](_specification/test_definition_7.md): 7.4.1).
9. Tests of the path code of
   [component_paths.md](_specification/component_paths.md). They need no model: fake
   objects are enough.
   1. The parser ([component_paths_2.md](_specification/component_paths_2.md): 2): every error during collection, also names that are not identifiers, names that are not
      in NFKC form, digits other than ASCII, and the call number 0 on the last element.
   2. The path checks ([component_paths_4.md](_specification/component_paths_4.md): 4): each path error of component_paths_4.md: 4.5; the order of the paths and the rule that a path
      with a parent error fixes no parent (component_paths_4.md: 4.3); the parent none, and one element two times in one path
      (component_paths_4.md: 4.3.3); disjoint and overlapping paths (component_paths_4.md: 4.4); the text in brackets on an `nn.ModuleDict`
      with keys that have only digits; the attribute test with an owner that has `__slots__`, with a property that has
      a setter, and with an owner whose `__setattr__` raises (component_paths_4.md: 4.2.4.3).
   3. The interception ([component_paths_5.md](_specification/component_paths_5.md): 5): hooks with nested calls and exceptions, also a call during the handling of another
      exception, an unmatched forward hook after an earlier pre-hook fails (empty-stack guard, component_paths_5.md: 5.2.3), and the
      limitations of component_paths_5.md: 5.2.6; the class swap, also of an object of a class with `__slots__` and of a class with a
      metaclass; the attribute wrapper, also for a method that a wrapper with `__getattr__` forwards, a classmethod,
      and a bound method stored on another object than its `__self__`; the undo of each test; counting off during replays; the contract of
      component_paths_5.md: 5.5.
   4. Counters, selection and call identifiers ([component_paths_6.md](_specification/component_paths_6.md): 6): the resets of the children, `:0` on an element that the
      run never calls, calls from outside the call of the parent, and unique identifiers.
   5. Names that are not ASCII: the round trips of `tstcase_id()` and `path_id_to_file_part()`, selection with `-k` by
      the encoded form, and the limit of 255 bytes with CJK names.
10. Tests of the pure functions of [requirements_RL.md](_specification/requirements_RL.md): RL80 ([instance_a_6_2.md](_specification/instance_a_6_2.md): 6.2, [instance_a_6_4.md](_specification/instance_a_6_4.md): 6.4.2: `compare_replay_lists()`,
    `calls_of_a()` and `calls_not_found()`), without ranks: the order of the marks of a rank, and `reason=` only on the
    mark of its current call ([instance_a_6_3.md](_specification/instance_a_6_3.md): 6.3); interleaved items of multiple cases marked in one mismatch
    step on a rank (verifying `lists[i]` order rather than case-grouped order); a matching call appended to `final`
    after a mismatch step; equal lists; a call that one rank does not have; a call that only one rank has; two calls in
    different orders on two ranks; a rank with an empty list; all-empty replay lists; single-rank input (`W == 1`);
    empty `lists` to `compare_replay_lists()`, empty `a_rank_calls` to `calls_of_a()`, and duplicate `call_id`s raising
    `ValueError`; a case that gets CASE_CALLS_MISMATCH only because of the current call of another rank (HL50); the
    marks of the later calls of the cases of a step, and the calls of these cases that are already in the final replay
    list and keep their place. In B: the list of A's calls when some rank of A did not dump a call or marked it
    CASE_CALLS_MISMATCH (User's decision); CALL_A_NOT_FOUND for a call that A dumped (including one with
    CASE_CALLS_MISMATCH in A) and B did not make, and no CALL_A_NOT_FOUND for a call that is open in B
    (component_paths_5.md: 5.5.6) or for a call of a case with a case-level status in B. In B also: the calls of
    the final replay list that are not in the list of A's calls, with the ranks of A without DUMPED and/or with
    CASE_CALLS_MISMATCH (RL100, [requirements_HLS.md](_specification/requirements_HLS.md): HLS17.27).
11. The runner factory and its contract
    ([instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2.6). The fake runner
    ([harness_tests.md](_specification/harness_tests.md): 6) follows this contract.
12. Tests of the rank program with the fake runner: pre-launch rejection of pre-existing rank logs (TD140, RL10) and
    direct-rank `open(path, "x")` failure ([instance_a_2_5.md](_specification/instance_a_2_5.md): 2.5.1.1); `$`/`$$`/`$local_rank`/`${local_rank}`
    round-trip through `torchrun` (instance_a_2_2.md: 2.2.2); an exception in each phase (the record `exception=`,
    exit code 1); no record `exception=` for the end after the instance-level UNSUPPORTED and for the end after
    `finished=true` ([instance_a_2_7.md](_specification/instance_a_2_7.md): 2.7); a forced setting spelled with `-` in place of `_` caught pre-build
    (UNSUPPORTED, [instance_a_3_4.md](_specification/instance_a_3_4.md): 3.4.1); `profile: true` (UNSUPPORTED, TD200); `help: true` in `args`, for a
    rank that the test starts directly, without the launcher, because the launcher rejects it first (item: 13); the
    record `runner_factory=`; a fake runner that fails to initialize `torch.distributed` or initializes it with rank
    numbers other than `LOCAL_RANK` or world size other than W ([instance_a_4.md](_specification/instance_a_4.md): 4.3: `exception=` with
    `RuntimeError`, exit code 1); and verifying `model_execution_context()` / `pause_audit()` exclude harness ops from
    [requirements_IB.md](_specification/requirements_IB.md): IB30.
13. Tests of the launcher steps of HL120 ([su_processes.md](su_processes.md): 9): `nproc_per_node` in `args` together with
    `num_gpus` (the value in `args` wins); `nproc_per_node: auto`; `nnodes: 2`; `node_rank: 1`; a shortened option, for
    example `nnode`; a flag error; and `help: true`. Each error is a launcher failure (TD140).
14. CALL_A_NOT_APPROPRIATE (HLS17.27) in the tests of item: 10 and in the tests of the launcher (both missing DUMPED
    and CASE_CALLS_MISMATCH in A). A crash in phase=replay of B before the fidelity check of such a call gives
    FAILED_TO_START to its case when no call of the case has CRASHED or HANGED, because the DUMPED of the call is
    pending (TD120.2.3). A call that already has CALL_A_NOT_APPROPRIATE stays settled.
15. A crash and a hang in phase=cleanup give the instance-level CRASHED or HANGED (and call-level status only for an
    open call from a caught non-`Exception` `BaseException`, [instance_a_8.md](_specification/instance_a_8.md): 8.4.2; TD120.2), also when the rank
    that crashes is the first to pass the barrier at the end of phase=replay and another rank is the last to log its
    last status of phase=replay. Each case of the configuration gets the warning of [requirements_PM.md](_specification/requirements_PM.md): PM85 and no outcome from the crash.
16. The tests run on CPU only, unless the tested behavior needs a GPU (HL140). The fake runner (harness_tests.md: 6) initializes
    the default process group with `gloo` in `initialize()` and sets no device, so the rank program runs in CPU mode
    (instance_a_2_2.md: 2.2.6, [instance_a_2_8.md](_specification/instance_a_2_8.md): 2.8). Name the tests that need a GPU and the reason for each.
17. The imports of the rank program: in a new interpreter, `import harness.instance_rank`, then check that
    `sys.modules` has no `torch` and no `xfuser` module and none of their submodules ([instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3.3). In
    another new interpreter, `import harness.support` and `import harness.rank_input`, then check that `sys.modules`
    has no `pytest` module (instance_a_2_3.md: 2.3.4; test_definition_1.md: 1.3).
18. `PYTHONOPTIMIZE`: an empty value and integer `0` are allowed, while non-zero or non-integer values are launcher
    failures (TD140; su_processes.md: 11.1). `PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS`: the value
    `1` and a value that `int()` rejects are launcher failures, and `0` is not (su_processes.md: 17).
    `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: the values `1`, `Y`, `yes` and `TRUE` are launcher failures, and `0` and an empty
    value are not (su_processes.md: 24).
19. The check of the expected settings (instance_a_3_4.md: 3.4.3): an `args` key with `-` in place of `_`,
    and an abbreviation of the flag of a forced setting, give UNSUPPORTED. In B, `gemm_quantization` `none` and a
    removed `cross_attention_backend` match, and an `args` key `cross-attention-backend` with another backend than the cross-attention backend of B gives UNSUPPORTED.
20. The warnings of PM85: one warning for each instance with an instance-level CRASHED or HANGED, also when the cases
    fail, and also in a rerun.
21. Tests of [requirements_FD.md](_specification/requirements_FD.md): FD30 (the module of the data files; [instance_a_5_3.md](_specification/instance_a_5_3.md): 5.3, [instance_a_7_5.md](_specification/instance_a_7_5.md): 7.5; [instance_b_new.md](_specification/instance_b_new.md): 7):
    1. Round trips of inputs with a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view
       of the same storage and a conj view: the same dtype, device, sizes, strides, storage offset, storage size and
       storage bytes, one shared storage after the read, and one object for each tensor, container, generator and PIL image that the inputs contain two
       times. The generator has its state from the save, and the image has its content from the save.
    2. Views of one storage with two dtypes: no exception of `torch.save()`, one warning, and the tensors of each dtype
       on their own shared storage. Two storages that overlap (a slice of an `UntypedStorage`), and two storages that
       start at the same address with different dtypes: warnings, and separate storages after the read.
    3. The alignment warning for a storage whose data pointer has another remainder than after the read, and no
       alignment check for tensors with 0 elements and no overlap for storages of 0 bytes. The test of the alignment of 512 bytes
       needs a GPU.
    4. Each kind of value that FD30.3 does not permit: UNSUPPORTED.
    5. The cast of B with the layouts of item: 21.1: the sizes, strides, storage offsets and sharing in elements, and no
       alignment check for the tensors that the cast makes.
    6. FD30.6: two warnings of one call in one record, no warning in the next record of the call, and the warnings of
       PM90.
22. Tests of the capture ([instance_a_5.md](_specification/instance_a_5.md): 5):
    1. nested calls with an exception: a CALL_EXCEPTION record for each open call ([instance_a_5_5.md](_specification/instance_a_5_5.md): 5.5.4);
    2. a problem in RL60.2 and then an exception of the call: one CALL_EXCEPTION whose reason names both
       (instance_a_5_5.md: 5.5.3);
    3. an exception of the synchronization of RL65.1 after a return: CALL_EXCEPTION, and the caller gets the
       exception ([instance_a_5_6.md](_specification/instance_a_5_6.md): 5.6.3). The test replaces the synchronization as item: 22.6 says;
    4. outputs that make a call UNSUPPORTED: a mapping with a key that is not a `str`, and another object ([requirements_TM.md](_specification/requirements_TM.md): TM40);
    5. an exception that the pipeline does not handle: the record `exception=`, exit code 1, and the call keeps
       CALL_EXCEPTION (instance_a_5_5.md: 5.5.5);
    6. an exception of the synchronization of RL65.2 and of RL65.3: the record `exception=` and exit code 1; for RL65.3,
       no ABOUT_TO_START of the call, and the `traceback=` of the record `exception=` has the note with the call
       identifier and the case identifier (instance_a_5_6.md: 5.6.2). The tests replace the synchronization of `device.py`,
       because in CPU mode it does nothing (HL140). The replacement must happen in the rank process, for example in
       the module of the fake runner factory (instance_a_2_2.md: 2.2.6), which the rank imports in
       phase=initialization. `capture.py` and `replay.py` call the functions of `device.py` through the module
       (instance_a_2_8.md: 2.8.3), so the replacement takes effect for RL65.1-RL65.4 in both capture and
       phase=replay (item: 24);
    7. ABOUT_TO_START and DUMPED with the same `files=`, and the warnings in the record that ends the call ([instance_a_5_2.md](_specification/instance_a_5_2.md): 5.2.4);
    8. UNSUPPORTED for a basename longer than 255 bytes, for an input dtype that is not permitted (including
       `torch.complex32`), for any input with `t.is_neg()`, for an input with `nbytes % element_size != 0` and a dtype of instance_a_5_3.md: 5.3.2.5, for cyclic
       containers and uninitialized dataclass fields, for an output tensor that fails `is_supported_tensor()` (a
       quantized dtype, sub-byte integer `torch.int1`, sparse/nested/`meta` tensor, or a `torch.Tensor` subclass other
       than `torch.nn.Parameter`), for `torch.float4_e2m1fn_x2` or `bits*` outputs, and for a data file that exists
       already (instance_a_5_5.md: 5.5.1);
    9. the order of the UNRESOLVABLE_PATH records and the [requirements_CP.md](_specification/requirements_CP.md): CP85.6 records, and no record for a call that no case
       selects ([instance_a_5_1.md](_specification/instance_a_5_1.md): 5.1, instance_a_5_2.md: 5.2.2);
    10. `duration_excluded` grows only by the saves ([instance_a_5_7.md](_specification/instance_a_5_7.md): 5.7);
    11. the clones of instance_a_5_3.md: 5.3.5.2 for views of one storage with different dtypes: an input with the conj bit (the
        read gives the conj bit and the values of the input), and an input of the type `torch.nn.Parameter` (the read
        gives this type and `requires_grad` of the input).
23. Tests of phase=after_run with a fake runner, `gloo` and 2 ranks
    ([instance_a_6.md](_specification/instance_a_6.md): 6): replay lists that differ
    between the ranks give the CASE_CALLS_MISMATCH records of instance_a_6_3.md: 6.3 on each rank, with `reason=` only on the mark
    of the current call; NOT_REACHED comes before them; in B, CALL_A_NOT_FOUND comes after all other records of the
    phase; with the deadlines of the configuration made short for the test, a rank that ends `runner.run()` later than
    the deadline `after_run` after the other rank does not end the instance as a hang (the pre-`after_run` barrier of
    instance_a_6.md: 6); and a rank that finishes `after_run_phase()` early waits in the end-of-`after_run` barrier before
    writing `phase=replay` (RL80, RL90).
24. Tests of phase=replay with a fake runner, `gloo` and 2 ranks
    ([instance_a_7.md](_specification/instance_a_7.md): 7):
    1. HL140: a random rank fails a fidelity check, raises in a replay, or hangs in a replay, and the pytest outcomes
       of all cases of the configuration are correct. A failure on one rank in a call without collectives keeps the
       lock step: the other rank continues with the next call ([instance_a_7_3.md](_specification/instance_a_7_3.md): 7.3.3.4);
    2. the failures of instance_a_7_3.md: 7.3.1: a missing file, a file that `torch.load()` rejects, an exception of `cast_inputs_of_a()`, and an exception of
       `save_outputs()`. Each gives its failure status with `reason=` and `traceback=` (with the stack in `traceback=` also if `traceback.format_exception()` raises, instance_a_2_7.md: 2.7.2.1); a failure in [instance_a_7_2.md](_specification/instance_a_7_2.md): 7.2.2 skips instance_a_7_2.md: 7.2.4, and the barriers of instance_a_7_2.md: 7.2.3, 7.2.5 still run;
    3. the random-number states after the procedure are the states before it, also after an exception of the call
       ([instance_a_7_6.md](_specification/instance_a_7_6.md): 7.6);
    4. the order of the records: in B, all fidelity checks come before the first PRE_REPLAY; CALL_A_NOT_APPROPRIATE
       comes directly after the record that ends the fidelity check of its call; `dumped_call_settled()` runs after
       REPLAYED, after RL65.2 synchronization on replay failures of the inputs of A, and after CALL_A_NOT_APPROPRIATE,
       and not after a status of a fidelity check ([instance_a_7_1.md](_specification/instance_a_7_1.md): 7.1, instance_a_7_3.md: 7.3.3);
    5. `compare_outputs()` without ranks ([instance_a_7_7.md](_specification/instance_a_7_7.md): 7.7): the same NaN payload is equal, distinct NaN `float` payloads
       differ and include their hex bytes, and 0.0 and -0.0 differ, as tensors, Python `float`s, and `numpy.float64`s;
       other strides, a conj view, another device, `torch.nn.Parameter` vs plain `torch.Tensor`, and another
       `requires_grad` are equal; another dtype, other sizes, other leaf types, a missing or an extra name (in
       deterministic order), a value that the walk of TM40 rejects (including a mapping with a non-`str` key, cyclic
       containers, and uninitialized dataclass fields), and a tensor in `result` that fails `is_supported_tensor()`
       (sparse, nested, `meta`, quantized, sub-byte integer, or a `torch.Tensor` subclass other than
       `torch.nn.Parameter`) are differences, and none crashes the process; a NumPy array and a PIL image in `result` are equal to the tensors of their conversion in `expected`, and an array that torch cannot represent is a difference; a one-element tensor with a stride other than 1 is compared without an exception; a device tensor in `expected` is moved to CPU and compared cleanly; a
       `list` in place of a `tuple` and an extra empty container that changes no output name are equal under leaf-only TM40 flattening;
    6. the warnings of the alignment check (instance_a_7_5.md: 7.5; item: 21.3 tests the check itself) are in the record that ends
       the procedure, and PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have none (instance_a_7_2.md: 7.2.8);
    7. a read with `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in the environment of ranks that the test starts with torchrun, without the launcher: the
       `reason=` of the failure status names the variable and the error of `torch.load()` ([instance_a_7_4.md](_specification/instance_a_7_4.md): 7.4.4). The inputs
       file of the test must hold a type that the weights-only unpickler rejects, for example a `torch.Generator`: a
       file with only tensors and values of the built-in types loads also with `weights_only=True`
       ([weights-only-env-override.md](_specification/_facts/weights-only-env-override.md));
    8. an exception of the synchronization of instance_a_7_2.md: 7.2.3, 7.2.5: the record `exception=` with the note of instance_a_7_3.md: 7.3.4 in `traceback=`, and exit code 1. The tests replace the synchronization as item: 22.6 says;
    9. A writes no PRE_REPLAY and no CALL_A_NOT_APPROPRIATE (instance_a_7_1.md: 7.1.4).
