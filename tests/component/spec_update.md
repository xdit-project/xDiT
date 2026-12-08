# Handover for the specification update

One section for each file in [xDiT/tests/component/_specification/](../../../xDiT/tests/component/_specification/).
"Coverage" is an estimate of the requirement IDs that the file must cover in detail.

## index.md

These items wait for a condition. Keep each item until its condition is true.

1. When `harness_tests.md` exists: add it to the document map (section 6), and link it from the scope item for HL140
   (section 2.2.9).
2. When the update of another file changes what that file covers: update the line of that file in the document map
   (section 6).
3. When an update adds, renames or removes a term that several files use: update the terms (section 3).

## component_paths.md

Coverage: CP10-CP150, HL10 (the kinds of components), UC5, UC9.

## instance_a.md

### Split of the work into sessions

Four sessions update instance_a.md, one after another: S1, S2, S3 and S4. The rules have the labels R1-R5. These
labels are not numbers, so that a reference such as "item 14" always means an item of the subsection "Coverage and
items".

**R1. Handover between the sessions.** Each session does only the work of its entry. At its end, it deletes its entry
and the items of the subsection "Coverage and items" that it addressed. For an item that it addressed in part, it
deletes only that part. The other items keep their numbers. If another section of this document refers to a deleted
item, the session changes the reference to the section of instance_a.md that now has the content. These references
exist: item 14 (the instance_b.md section, item 12.1) and item 14.5 (the harness_tests.md section, item 10). A session
that deletes its entry also changes the references to that entry: S3.3.8 and S4.3.10 refer to S2.3.7, so S2 replaces
these references with the name of the extension point of RL120 and its place in the table of instance_a.md section
2.4. S4.3.1 refers to S3.3.6, so S3 writes the content of S3.3.6 into S4.3.1. S4 also deletes the subsection "Split of the work into sessions", and changes the references to
R2 (the instance_b.md section, item 13) to instance_a.md section 2.4. S2.3.11 has references from S4.3.13, the
instance_b.md section (items 17 and 19), the files.md section (item 12) and the harness_tests.md section (item 21).
S4.3.13 has references from the instance_b.md section (item 19.5) and the harness_tests.md section (item 21). S2 and
S4 change these references to the sections of instance_a.md that then have the content.

**R2. One rank program for A and B** (user decision, 2026-12-03). instance_a.md describes the rank program that A and
B share, wherever a shared description is possible. This includes the variant of B of the comparison of the replay
lists (RL80) and the replay of the inputs of A (RL100). instance_b.md describes only what B adds or changes, at the
extension points of instance_a.md. An extension point is a named place in the rank program where B adds or changes a
step. Reasons: the same script serves the ranks of A and of B; RL80 and RL100 each define one procedure for both
instances, and one description cannot diverge from a second one. Each session writes the extension points of its part
into the instance_b.md section of this document.

**R3. Old and new text** (user decision, 2026-12-03). S1 writes the section structure of the whole file. Until a later
session writes a section, the section keeps the old text that the new text will replace, with this first line:
"Outdated: session S<n> rewrites this section (spec_update.md, instance_a.md section)." Reasons: the old text is a
hint for the later sessions, and the section numbers do not change after S1.

**R4. Questions to the user.** The recommendations in the entries are Not confirmed. A session asks the user before it
uses one of them, and before it changes a file that is up to date: index.md, test_definition.md, component_paths.md,
requirements.md and requirements_appendix_a.md.

**R5. Code links.** The links follow index.md section 5.5. Each session verifies the links of the sections that it
writes. S4 verifies the whole file (item 10).

**S2. phase=run and the capture.**

1. Requirements: RL60, RL65, RL70, IA20, IA30 (the pipeline run), CP85 (the use of the interface of
   component_paths.md), CP90, FD30 (the save of the data of a call, FD30.3, FD30.5 and FD30.6), and the UNSUPPORTED
   calls of TM40, FD30.3 and FD40.
2. Items: 5, 6, 13 (all but `replay_target()`), 14.1; item 8 for CALL_EXCEPTION, RL65 and RL70.
3. Content:
   1. The start of phase=run: `resolve_paths()` with the selected cases in the order of `components`, the
      UNRESOLVABLE_PATH records, `CallTracker`, the CP85.6 records (rank 0 also prints them), and `counting()` around
      `runner.run()` only (component_paths.md sections 4.1, 5.1 and 5.6).
   2. The capture as the `CallObserver` of component_paths.md section 5.5: the steps of RL60, the unseen cases set,
      the call-to-case map (item 14.1), the replay list and the field `files=`.
   3. UNSUPPORTED and CALL_EXCEPTION, also for nested calls and for a problem found in step 2 of RL60.
   4. RL65.1 in `call_ended()`, and RL65.2 with the end of the rank at once (decision S2.4.3). The synchronizations
      go through `harness/device.py` (instance_a.md section 2.8).
   5. The random-number states (IA20), through `harness/device.py` (instance_a.md section 2.8). In CPU mode, only the
      CPU state exists (HL140).
   6. What the counter `duration_excluded` counts (RL70).
   7. The extension point for RL120: B deletes the data files of a DUMPED call after a settled status. S2 defines it.
      No DUMPED call settles in phase=run (HLS17 rows 5 and 20), so S3 and S4 call it (S3.3.8, S4.3.10).
   8. Use what instance_a.md sections 2-4 define: the writer of the rank log with `start_phase()`,
      `duration_excluded` and `excluded()` (section 2.5; the writer accepts only the types of HL160, and an error of a
      write ends the rank), the end of the rank with `end_rank(1)` (section 2.7, also for RL65.2), the context manager
      of `run_to_replay_context()` that the rank enters directly after the record `phase=run` (section 2.4), and
      `input_args` of phase=loading for `runner.run(input_args)` (section 4). Write the extension points of S2 into
      the table of instance_a.md section 2.4 and into the instance_b.md section of this document (R2).
   9. An exception of a call that the pipeline does not handle. After CALL_EXCEPTION, the rank raises the exception
      again (RL60), so it leaves `runner.run()` and ends the rank through instance_a.md section 2.7: the record
      `exception=`, then a crash (IA80). The call keeps CALL_EXCEPTION, which is settled, so TD120.2.2 appends nothing
      to it. Nested calls that the exception passes have their own CALL_EXCEPTION records (RL60).
   10. Fill the dependencies of `harness/capture.py` in the table of instance_a.md section 2.3.
   11. The save of the inputs (FD30), through the module of the data files (decision S2.4.1):
       1. The inputs of the call go into one `torch.save()` call. Reason: `torch.save()` deduplicates the storages
          with a map that exists only during one call (`id_map` in `torch/serialization.py`, torch 2.13), so the
          storage sharing among the inputs survives only within one call. The random-number states go into the same
          file. Reason (recommendation, Not confirmed): RL60.1 lists them with the inputs as the data that starts the
          call, and one file for this data is the simplest form.
       2. Before the save, the rank checks the types of FD30.3 (the files.md section, item 13). A type that FD30.3
          does not permit makes the call UNSUPPORTED, with a reason that names the input.
       3. Different storages that overlap in memory (FD30.5). The storages are distinct as `torch.save()` counts
          them: by the storage behind the Python object (`storage._cdata`,
          [serialization.py:1234](../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1234-L1234)), not by the Python object, because
          `Tensor.untyped_storage()` returns a new Python object at each call. For each device, the rank sorts the
          byte ranges of these storages by their start addresses and skips the storages of 0 bytes. It goes through
          the ranges in this order and keeps the largest end so far: a range that starts below that end joins the
          current group, and another range starts a new group. A comparison of neighbors only is not enough: for the
          ranges [0, 100), [10, 20) and [30, 40), it misses the overlap of [0, 100) and [30, 40). For each group of two
          or more storages, the rank adds one warning that names the inputs. The save keeps these storages as
          separate storages. The check runs on the storages of the run, before S2.3.11.4, so it also finds the overlap
          of the storages that S2.3.11.4 clones.
       4. Views of one storage with different dtypes (FD30.5): `torch.save()` raises `RuntimeError` "Cannot save
          multiple tensors or storages that view the same data as different types" for them
          ([serialization.py:1224-1230](../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1224-L1230),
          torch 2.13). Its check keys the storages by the data pointer of the storage and skips the data pointer 0, so
          it also raises for different storages that start at the same address. The rank groups the input tensors in
          the same way. In a group with several dtypes, the tensors of the dtype of the first tensor of the group, in
          the order of the walk, keep their storages. For each other dtype, the rank clones each storage of the
          tensors of that dtype once (`UntypedStorage.clone()`, which keeps the device,
          [storage.py:253-255](../../../../venv/lib/python3.12/site-packages/torch/storage.py#L253-L255)) and makes new tensors on the clone, for
          example `torch.empty(0, dtype=t.dtype, device=t.device).set_(clone, t.storage_offset(), t.size(),
          t.stride())`. The new tensors replace these tensors in a copy of the input structure that only the save
          uses. The inputs of the call stay unchanged, because the component runs on them in RL60 step 3. A memo keyed
          by `id()` makes one new tensor for a tensor that the inputs contain several times (FD30.1). Thus the tensors
          of one dtype still share one storage. The rank adds a warning that names the inputs. If a clone fails, for
          example for lack of device memory, the call is UNSUPPORTED (RL60). A probe with torch 2.13 on the CPU, with
          two `bfloat16` views and one `int16` view of one storage, showed the save without an error, and after the
          read the `bfloat16` views on one shared storage and the `int16` view on its own storage, with equal values.
       5. The data pointer of each input tensor of the run, saved with the inputs, for the alignment check of FD30.4
          in the replays (S4.3.13).
       6. The warnings of the call (FD30.6): the rank writes the list into the next status record of the call, in
          phase=run the DUMPED, UNSUPPORTED or CALL_EXCEPTION record at the return of the call, and then empties the
          list.
       7. The work of S2.3.11.1-S2.3.11.5 runs inside `excluded()` (RL70).
4. Decisions:
   1. The interface that the capture needs from the module of the data files (FD30, files.md): the save of the inputs
      with the random-number states (S2.3.11), the save of the outputs, the errors that make a call UNSUPPORTED, the
      warnings of FD30.5, and the content identifiers (TD75.4). See the files.md section, items 12 and 13. Add the
      module to the table of instance_a.md section 2.3. Reason for one module: the capture, the replays and the cast
      of B (the instance_b.md section, item 19) use the same walk over the inputs (FD30.3) and the same file format,
      and benchmark scripts can use it later (HL100). Recommendation, Not confirmed: a reason or a warning names an
      input with the syntax of the output names of TM40 (test_definition.md section 5.2) relative to the arguments,
      for example `args[0]` or `kwargs["hidden_states"]`. Reason: the warnings reach the user through PM90.
   2. A save that fails for another reason than the data, for example a full disk. Recommendation: UNSUPPORTED with
      the reason. Reasons: HLS17 row 3 says "The rank cannot dump the inputs of the call ... or its outputs", and
      `call_started()` and `call_ended()` must not raise for it (component_paths.md section 5.5).
   3. The end "at once" of RL65.2: `end_rank(1)` of instance_a.md section 2.7, which flushes and closes the rank log
      and calls `os._exit()`. Reasons for the end at once: pipeline code can catch an exception, and the normal exit
      path can use the broken device again.
   4. Old section 3.5 (item 6). Recommendation: delete it. Reason: no requirement needs records of the calls that no
      case selects. RL60 writes records only for selected calls, and PM40.4 uses only the calls that have records.
   5. The dtypes that make a call UNSUPPORTED as quantized (RL60). The dtype cannot show MX data that is packed into
      `uint8` (future_work/index.md section 2.14).
5. Work for other sections of this document: files.md (decisions S2.4.1 and S2.4.5); unsupported.md (item 3 of its
   section); processes.md (what `duration_excluded` excludes); harness_tests.md (tests of the capture: nested calls
   with exceptions, a problem in step 2 followed by an exception in step 3, an exception of the stream
   synchronization, outputs that make a call UNSUPPORTED, an exception that the pipeline does not handle); instance_b.md
   (S2.3.7).

**S3. phase=after_run: NOT_REACHED and the comparison of the replay lists.**

1. Requirements: RL80 (also the variant of B), HL50, IA30 (NOT_REACHED), HLS17 rows 19, 20 and 26.
2. Items: 14.2, 14.4 and 14.5; item 8 for NOT_REACHED.
3. Content:
   1. NOT_REACHED for each case of the unseen cases set (RL80).
   2. The one `all_gather_object()` call and what each rank shares, in A and in B (RL80).
   3. The pure function of item 14.5: its inputs, and its outputs (the final replay list and the marks of each rank,
      with `reason=` only on the mark of the current call), also for B (the call identifiers with DUMPED in the rank
      log of rank r of A, and the list of A's calls).
   4. The CASE_CALLS_MISMATCH records of the rank (item 14.2), and the CALL_A_NOT_FOUND records of B (RL80, HLS17 row
      26; decision S3.4.1).
   5. The limitations (item 14.4).
   6. In B, the pure function of item 14.5 also returns the calls of the final replay list that are not in the list of
      A's calls, each with the ranks of A that have no DUMPED for it. phase=replay needs them for CALL_A_NOT_DUMPED
      (RL100, HLS17 row 27).
   7. Write the extension points of S3 into the table of instance_a.md section 2.4 and into the instance_b.md section
      of this document (R2). They include the variant of B of RL80 (instance_a.md section 2.4, item 1).
   8. In B, the call of the extension point of RL120 (S2.3.7) after each CASE_CALLS_MISMATCH of a DUMPED call.
   9. Fill the dependencies of `harness/replay_lists.py` in the table of instance_a.md section 2.3, and name the
      module of the pure function of decision S3.4.1.
4. Decisions:
   1. CALL_A_NOT_FOUND as a second pure function. Its inputs: the DUMPED records of rank r of A, the call identifiers
      that have a record in the rank log of rank r of B, and the cases with a case-level status on that rank.
      Recommendation: yes, so that the tests of the harness_tests.md section, item 10, need no ranks.
5. Work for other sections of this document: instance_b.md (items 12.1, 12.2, 12.4 and 12.6 of its section change to
   say what instance_b.md refers to in instance_a.md, R2); harness_tests.md (item 10 of its section: the
   reference, and the tests of decision S3.4.1); the Coverage lines of this section and of the instance_b.md section
   (R2).

**S4. phase=replay: the fidelity check and the lock step.**

1. Requirements: RL90, RL100 (also the replay of the inputs of A in B), RL65 (in the replays), IA40, IA50 and IA60
   (the flag changes only the outcome, not the run), CP85.5, HLS17 (the statuses that a rank writes), FD30.1, FD30.2,
   FD30.4 and FD30.6 (the read of the data of a call and the warnings of the replays).
2. Items: 2, 3, 13 (`replay_target()`), 14.3; item 4 for Old section 6; item 10 for the whole file.
3. Content:
   1. The procedure of RL100 for a list of calls, in the lock step: steps 1-7, the failure statuses, the
      synchronizations and the barriers also after a failure, and RL65.2. It runs the fidelity checks over the final
      replay list (RL90) and, in B, the replay of the inputs of A over the list of A's calls (R2). The cast to the
      reference dtype in step 2 is an extension point (IB18). In B, when the fidelity check of a call that is not in
      the list of A's calls ends, the rank writes CALL_A_NOT_DUMPED (RL100, HLS17 row 27; S3.3.6 gives the calls and
      the ranks of A for `reason=`).
   2. The random-number states: save, restore, and restore again also after a failure (RL100 step 4). They and the
      synchronizations of steps 3 and 5 and of RL65 go through `harness/device.py` (instance_a.md section 2.8). In CPU
      mode, only the CPU state exists, and the synchronizations do nothing (HL140).
   3. The inputs as new tensors with the memory layout of the run (FD30.1): `torch.load()` with `weights_only=False`
      (the data files are not a security boundary, FD30) and without `map_location`, so each tensor gets the device of
      the run (instance_a.md section 2.8, item 3). A replay never refills old tensors (Old section 4.1, item 1;
      `MaskMetaCache` still matches by identity,
      [attention_mask.py:75](../../../xDiT/xfuser/model_executor/layers/attention_mask.py#L75-L75)). The call goes
      through `replay_target()` (component_paths.md section 5.7) with counting off (CP80.1). Decide what the harness
      does about the environment variable `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: it makes `torch.load()` use
      `weights_only=True` also when the call passes `weights_only=False`
      ([serialization.py:1480-1494](../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1480-L1494),
      torch 2.13), and then the read of a file with a type that the weights-only unpickler rejects fails with
      FIDELITY_READ_FAILED or REPLAY_READ_FAILED.
   4. The bitwise comparison (Old section 4.2; decision S4.4.1).
   5. The outputs that the test compares (Old section 5), in instance_a.md section 9. checks.md describes the checks.
   6. The statuses that a rank writes, as a list that refers to HLS17 (Old section 6, item 4), in instance_a.md
      section 10.
   7. Delete Old sections 4.3 and 4.4 (item 2).
   8. The replays, with the reads and the casts of RL100 step 2, run inside the `torch.inference_mode()` block of
      instance_a.md section 2.6, item 1.4 (RL90).
   9. Write the extension points of S4 into the table of instance_a.md section 2.4 and into the instance_b.md section
      of this document (R2). They include the variant of B of RL100 (instance_a.md section 2.4, item 1).
   10. In B, the call of the extension point of RL120 (S2.3.7) after REPLAYED, after each failure status of the replay
       of the inputs of A, and after CALL_A_NOT_DUMPED.
   11. The barrier at the end of phase=replay (instance_a.md section 8, item 1) comes after the last record of
       phase=replay of the rank, also after the deletions of RL120 in B. Keep section 7 consistent with it.
   12. Fill the dependencies of `harness/replay.py` in the table of instance_a.md section 2.3.
   13. The alignment check of FD30.4, after the read of step 2, and in the replay of the inputs of A, after the
       cast: for each input tensor with at least one element, the rank compares the remainders of the data pointer of
       the run (S2.3.11.5) and of the restored tensor modulo the alignment of the device of the tensor (instance_a.md
       section 2.8, item 3.4). The check skips tensors with 0 elements, because a kernel reads no memory through them,
       and the tensors that the cast of B makes (FD30.4). A difference adds a warning that names the input, both remainders and the alignment. The
       warnings of a replay go into the next status record of the call: the status of step 6 or 7, or the failure
       status of RL100 (FD30.6).
4. Decisions:
   1. A difference of the strides or of the memory format of a tensor output. Recommendation: not a FIDELITY_FAILED,
      because RL100 step 6 compares "each of the elements" of the output, and FD30.2 keeps only the dtype, the sizes
      and the values of an output.
5. Work for other sections of this document: future_work/index.md (items 3 and 7 of its section: Old section 4.3, and
   the limitation of RL100); checks.md (the output file of the replay in B, and the captured output of A); statuses.md
   (the statuses that a rank writes); instance_b.md (item 12.3 of its section refers to S4.3.1, and item 12.5 to the
   CALL_A_NOT_DUMPED records of S4.3.1; the Coverage line, R2); harness_tests.md (HL140: a random rank fails a fidelity check, raises in a replay or hangs in a replay); the
   index.md section, item 2: ask the user about the line of instance_a.md in index.md section 6.4 (R4).

### Coverage and items

Coverage: IA10-IA40, IA80, HL20, HL80, HL100 (the modules), HL120 (the check of N), HL140 (CPU mode), TD50 (the
parsing), TD200, CP90, RL10 (what the rank writes), RL20, RL30, RL40, RL50, RL60, RL65, RL70, RL80, RL90 (the fidelity
check), RL100, RL125, RL130, FD30 (the save and the read of the data of a call).

2. Old section 4.3: two replays, with NON_DETERMINISTIC_A and REPLAY_MISMATCH_A. IA40 and RL100: one fidelity check
   replay, which gives FIDELITY_PASSED or FIDELITY_FAILED. The flag of IA50 changes only the outcome.
3. Old section 2, item 7: the synchronization at the end of each case. RL100: lock step for each call, with a stream
   synchronization and a barrier before and after each replay.
4. Old section 6: the old statuses. Use the statuses of HLS17.
5. Old section 3.4: UNSUPPORTED stops the capture for the case. RL60: UNSUPPORTED applies to one call, and the rank
   writes it when the call returns.
6. Old section 3.5: the capture records the calls that the selection does not include. The requirements do not need
   this: PM40.4 uses only the calls that have records. Remove it or justify it.
8. Add CALL_EXCEPTION (RL60), RL65 (the synchronizations and the device that is not usable), RL80 (NOT_REACHED; item
   14 gives the comparison of the replay lists), and RL70 (`duration_excluded`).
10. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3 (rank log, call
    identifier, fidelity check override flag).
13. [component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) sections 4 and 5 give the
    API that the rank uses in phase=run: `resolve_paths()` with the selected cases in the order of `components`,
    `status=UNRESOLVABLE_PATH` for each entry of `PathResolution.errors`, `CallTracker` with the capture as the
    `CallObserver`, the CP85.6 records of `interception_records()` (rank 0 also prints them), `counting()` around the
    run of the runner only, and `replay_target()` for the replays. The capture follows the contract of
    component_paths.md section 5.5: `call_started()` must not raise; `call_ended()` must not raise when the call
    raised, and after a return it raises the exception of the stream synchronization (RL60, RL65.1). The links to
    component_paths.md change: the path checks are in section 4 (the overlap in section 4.4), the interception in
    section 5, and the selection in section 6.2.
14. RL60.1, RL80 and RL100.
    1. The rank keeps the call-to-case map (RL60.1).
    2. phase=after_run: after the NOT_REACHED records, the ranks compare their replay lists with one
       `all_gather_object()` call. Each shared item is a call identifier with its case identifier. The steps with the
       current call of each rank build the final replay list (RL80; index.md section 3.4.2). A rank logs only the
       marks of its own calls. Only the mark of its own current call has `reason=`, which names the call identifiers
       of the current calls of all ranks and the ranks without a current call. The marks of the other calls of the
       cases of the step have no `reason=`. CASE_CALLS_MISMATCH is a call-level settled status (HLS16, HLS17 row 20).
    3. phase=replay: the fidelity checks run over the final replay list, in its order and in the lock step of RL100.
    4. The limitations of RL80 and HL50: the same calls do not guarantee the same code in the calls, and a case can get
       CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call in the same step.
    5. Make the comparison a pure function of the shared lists that returns the final replay list and the marks of
       each rank, with the variant of B of the instance_b.md section, item 12. Reason: the comparison has many edge
       cases, and a pure function lets the tests of the harness check them without ranks and without
       `torch.distributed` (harness_tests.md section, item 10).

## instance_b.md

Coverage: IB10-IB80, HL40, RL80 (the comparison in B, the list of A's calls, CALL_A_NOT_FOUND), RL90 and RL100 (the
replays of the inputs of A), RL120, FD30.1 and FD30.4 (the cast of the inputs of A).

1. Default backends: IB80 makes `sdpa_efficient` the default self-attention backend of B. If
   the user sets the cross-attention backend of B, B passes it to xDiT. Otherwise B removes `cross_attention_backend`
   from its xDiT settings, also when the entry of A sets it, so xDiT uses the self-attention backend of B also for
   cross-attention. Section 3.2 (open question) and section 3.3 (`sdpa_math` for cross-attention) change. The memory
   estimate in [bugs.md](../../../xDiT/tests/component/bugs.md) item 20 is for `SDPA_MATH`, so it does not apply to
   this default.
2. Section 3.1.4: a validation failure ends B with ERROR_B. IB80: a backend that declares a fallback or needs a
   blocked vendor package makes B UNSUPPORTED (RL40). For a model without a separate cross-attention backend, xDiT
   rejects a cross-attention backend
   ([base_model.py:884-897](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L884-L897)), so B
   ends as a crash (IA80). The requirements do not make this an error of their own.
3. Section 4.8: the fidelity check with the two-replay algorithm of A. IA40 and RL100: one replay.
4. Section 4.9: B replays the inputs of A at least two times and compares the replays. RL100: one replay for
   each call, with PRE_REPLAY, REPLAYED and the failure statuses REPLAY_READ_FAILED, REPLAY_CAST_FAILED,
   REPLAY_EXCEPTION and REPLAY_WRITE_FAILED.
5. Sections 4.2 and 4.5: the load dtype and the conversion follow IB18 (the mantissa rule) and IB20 (bf16, or the
   dtype of A if it is more precise).
6. Section 2.4.4: the case state records the warnings of the dtype audit. IB30: B only prints them. That they
   are not recorded is a limitation of version 1.
7. Section 5 (NOT_REACHED_IN_B): IB10.6, PM40.4 and item 12.
8. Add RL120 (B deletes the data files of a DUMPED call after a settled status) and TD150 (the launcher deletes the
   remaining ones).
9. Section 2.2: [bugs.md](../../../xDiT/tests/component/bugs.md) item 5 (B keeps `gemm_config` and the advanced
   precision targets while it sets `gemm_quantization` to `none`).
10. Verify every code link again at xDiT commit `cfaab4d`. Use the statuses of HLS17 and the terms of index.md
    section 3.
11. The parameters of B are the fields of `harness.Reference`
    ([test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 4): `dtype`,
    `self_attention_backend`, `cross_attention_backend`, `fidelity_check_override` and `deadlines`. The configuration
    fixture applies the settings of B as the third layer of test_definition.md section 3.2. The check after the parse
    (test_definition.md section 3.2, item 4.3) covers all settings of this layer: list each setting of B (IB10), and
    whether layer 3 sets it or removes it. The configuration fixture gives these settings to the rank in the fields
    `expected_flags` and `expected_fields` of the rank input (instance_a.md sections 2.2 and 3.4, item 3). The rank
    compares two parses with the same parser, so a setting whose parser converts its value needs no rule of its own,
    for example `gemm_quantization` `none`, which the parser converts to a `GemmQuantizationSpec`
    ([args.py:175](../../../xDiT/xfuser/config/args.py#L175-L175),
    [gemm.py:187-190](../../../xDiT/xfuser/config/gemm.py#L187-L190)). The rank input of B also has the field
    `reference` (instance_a.md section 2.2): define its fields, which are only the parameters of B that the rank uses.
    They include the reference dtype.
12. RL80, RL90 and RL100 in B.
    1. B runs the comparison of the instance_a.md section, item 14, on its own replay lists. Its fidelity checks use its
       final replay list.
    2. In the same `all_gather_object()` call, rank r of B also shares the call identifiers that have `status=DUMPED`
       in the rank log of rank r of A. Thus rank r of B reads that log in phase=after_run.
    3. The list of A's calls (index.md section 3.4.2.2) is the same on all ranks of B. B replays the inputs of A in its
       order, in the lock step of RL100.
    4. CALL_A_NOT_FOUND (HLS17 row 26): rank r of B writes it after all other records of phase=after_run, for each call
       that has DUMPED in the rank log of rank r of A and has no record in the rank log of rank r of B, unless the case
       has a case-level status (RL80). The rank adds each call that it starts to its call-to-case map (RL60.1), and
       each record of a call follows its ABOUT_TO_START (HLS17), so a call without a record is a call identifier that
       is not a key of the map. `case=` comes from the DUMPED record of A, because the map has no entry for the call.
       The A in the name is not an instance suffix (HLS20).
    5. A call of the final replay list of B that some rank of A did not dump is not in the list of A's calls. When its
       fidelity check ends, it gets CALL_A_NOT_DUMPED (RL100, HLS17 row 27), so its case cannot pass (IB10.6).
    6. RL80 uses the DUMPED records of A, so the list of A's calls can contain a call that A later marked with
       CASE_CALLS_MISMATCH. B replays the inputs of A also for such a call. Its case cannot pass, but the test function
       can compute its metrics.
13. B shares the rank program of A (instance_a.md, R2). Its steps are at the extension points of instance_a.md section
    2.4, in `InstanceB(ExtensionPoints)` of `harness/instance_b.py`, which imports no torch and no xfuser at module
    level (instance_a.md section 2.3, item 3):
    1. `process_setup()`: the blocked vendor packages (IB10.4) and the matmul precision of IB10.1;
    2. `support_reasons(config)`: the reasons of IB80, for example a backend that declares a fallback or needs a
       blocked vendor package (item 2);
    3. `after_load(runner)`: the cast of IB20;
    4. `run_to_replay_context()`: the dtype audit of IB30, from the record `phase=run` to the last record of
       phase=replay, before the barrier of instance_a.md section 8, item 1.
14. The load dtype (item 5). B builds and loads the model with the code of A (instance_a.md sections 3.3 and 4), so
    the weights load in the dtypes that the runner model uses. Example: the Wan runner loads its transformers with
    `load_transformer()` without a dtype
    ([wan.py:403-406](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L403-L406)), so they get its
    default `torch.bfloat16`
    ([transformer_load.py:153](../../../xDiT/xfuser/model_executor/models/runner_models/loading/transformer_load.py#L153-L153)).
    The other components of the pipeline get `torch_dtype=torch.bfloat16`
    ([wan.py:410](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L410-L410)). instance_a.md has no
    extension point in the load. If IB20 needs another load dtype, add one, and write it into the table of
    instance_a.md section 2.4.
15. Open question for the user: xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward
    pass and restores it afterwards
    ([linear_branch.py:173-178](../../../xDiT/xfuser/model_executor/models/transformers/vdn_minimax_h3/linear_branch.py#L173-L178)).
    In B, this breaks the full fp32 matrix precision of IB10.1 for that component.
16. The checks of IB80 run on `runner.config` after the build of the runner (instance_a.md section 3.4). The build
    checks the attention backends against the list of the model
    (`_validate_supported_attn_backends()`,
    [base_model.py:826-857](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L826-L857)).
    The build does not check whether the vendor package of a backend is available. `initialize()` checks it after the
    load of the weights: `initialize_runtime_state()`
    ([base_model.py:545](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L545-L545)) builds the
    runtime state, which sets the attention backend
    ([runtime_state.py:146](../../../xDiT/xfuser/core/distributed/runtime_state.py#L146-L146)) and raises
    `RuntimeError` for a backend that is not available
    ([runtime_state.py:287-290](../../../xDiT/xfuser/core/distributed/runtime_state.py#L287-L290)). Thus in B, a
    backend that needs a blocked vendor package ends B as a crash in phase=loading (IA80), not as UNSUPPORTED (IB80),
    unless the check of IB80 finds it in phase=initialization (instance_a.md section 3.4). A fallback can also be
    inside the implementation of a backend:
    `TRITON_VSA_H3` runs the FlexAttention path when its kernel cannot run
    ([kernel.py:36-45](../../../xDiT/xfuser/core/attention/backends/vsa_h3/kernel.py#L36-L45)), and its `Spec` has no
    `fallback` ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)). A check of
    `Spec.fallback` alone does not find such a fallback.
17. The audit of IB30 runs inside `run_to_replay_context()`, so it also sees the torch operations of the harness: the
    copies of the capture, the clones of the capture (the instance_a.md section, S2.3.11.4), the reads with
    `torch.load()`, the cast of RL100 step 2 (item 19), the comparisons of the replays, and the tensors of
    `all_gather_object()` in phase=after_run: the `uint8` tensors into which it packs the shared objects (`_object_to_tensor()` of
    `torch.distributed.distributed_c10d`, torch 2.13), and the `int64` tensors of the sizes of these objects. Decide how the audit leaves them out, for example with a pause during these blocks.
18. The links at instance_b.md:100 (instance_a.md section 2, item 1) change to instance_a.md sections 3 and 4. The link
    at instance_b.md:117 (instance_a.md section 4.3, the algorithm of the fidelity check) changes to instance_a.md
    section 7. Section 7 keeps Old section 4.3 until S4 rewrites it, and RL100 has one fidelity check replay (item 3).
19. The cast of RL100 step 2 (IB18) keeps the sizes, the strides, the storage offsets and the storage sharing of the
    inputs, counted in elements (FD30.1). Write it in instance_b.md section 4, item 9.2.
    1. `Tensor.to()` for each tensor does not keep them. A probe with torch 2.13 on the CPU showed that
       `.to(torch.float32)` of a slice with the strides (8, 1) at the storage offset 10 gives the strides (4, 1) at the
       offset 0, and of an expanded tensor with the strides (0, 1) gives the strides (8, 1). Each call also makes its
       own storage, so the sharing is lost.
    2. Recommendation: for each storage of the restored inputs whose dtype the mantissa rule casts, cast the whole
       storage once (a 1-D view of `nbytes // element_size` elements, then `.to(reference_dtype)`), and rebuild each
       view of that storage on the result with `Tensor.set_()`, with the same storage offset, sizes and strides. A
       probe with torch 2.13 on the CPU kept the offset 10 and the strides (8, 1) of the slice, the strides (0, 1) of
       the expanded tensor, and the shared storage. After the read, each storage has one dtype, because the save puts
       the views of other dtypes on clones (the instance_a.md section, S2.3.11.4).
    3. The walk keeps one object for an object that the inputs contain several times (FD30.1), for example with a memo
       keyed by `id()`.
    4. The cast of a storage that has only a small view uses the device memory of the whole storage and of its cast
       copy. An out-of-memory error gives REPLAY_CAST_FAILED (RL100).
    5. The tensors that the cast makes have no alignment check (FD30.4; the instance_a.md section, S4.3.13).
    6. Ask the user about complex dtypes: IB18 does not say how B casts them. The mantissa rule casts
       `torch.complex32` (10 bits of mantissa) to the reference dtype fp32, which drops the imaginary part, and a new
       tensor that `Tensor.set_()` makes on the cast storage does not get the conj and neg bits of the restored view.
       `torch.complex64` has the mantissa of fp32, so the rule does not cast it. A change of IB18 also affects the
       cast of the model (IB20).

## checks.md

Coverage: TM10, TM20 (the check), TM30, TM35, PM40.5-PM40.6, PM50, PM60, HL150, TM60 and TM70 (what the test
function writes).

1. Section 3.7 refers to `index.md` section 6, which does not exist. TD10 and IA50 define the flags.
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 8 describes them.
2. Sections 2 and 3: the determinism policy, NON_DETERMINISTIC, REPLAY_MISMATCH and NOT_REACHED_IN_B. Use the
   fidelity check override flags (IA50, IA60, PM40.4, PM80). For a call that A dumped and B did not make, the
   requirements have CALL_A_NOT_FOUND (HLS17 row 26). For a call of B that some rank of A did not dump, they have
   CALL_A_NOT_DUMPED (HLS17 row 27). For a call whose replay of the inputs of A is missing after a crash or a hang,
   they have HLS17 row 6 (the instance_b.md section, item 12).
3. Section 1: the case state. The test function gets the results of the configuration fixture and the rank logs
   (TD40, PM20).
4. Section 2.6 and section 6.2: TM60 writes one record for each run of the test function that computed at
   least one metric value. A case without metric values writes nothing. TM70 gives the fields. There is one metrics
   file for each case (PI20.2.2).
5. Section 7: the states PASSED and FAILED. PI30: the `case=<case_id> pass=true` records and the deletion of the data
   files, but not with `--xdit_no_cache_passed`.
6. Section 4.2.2: the check of the names covers every output, also the non-tensor outputs
   (TM20). The names follow TM40.
7. Section 6.1: `record_property` is not in the requirements. Keep it or remove it.
8. Verify every code link again. Use the terms of index.md section 3 ("call identifier" instead of "call address";
   HANGED, not HUNG).
9. `harness.Tolerance` has the fields `abs` and `rel` (TM50, test_definition.md section 5.1);
   section 4.2.6 uses `tolerance.max_abs` and `tolerance.rel_l2`. A Python `float` output is compared as a
   0-dimensional floating-point tensor (TM10). The output names follow TM40: only dataclass instances that are not
   mappings have attribute names (test_definition.md section 5.2).
10. The comparison of a metric with its tolerance is strictly less: a metric passes only if it is below its tolerance
    (TM70, user decision 2026-12-01). Reason: a comparison with NaN is false, so a NaN metric fails. Do not use a negated
    comparison such as `not (metric > tolerance)`, which is true for NaN. A tolerance of 0 thus never passes; the user
    is responsible for it (test_definition.md section 5.1, item 4).

## statuses.md

Coverage: HLS10-HLS40, PM10-PM50, PM70, PM80, PM85, PM90, IA60, HL50, HL60, UC2.

1. Section 1: replace the statuses with those of HLS15-HLS17. The name is HANGED, not HUNG. ERROR,
   NON_DETERMINISTIC, REPLAY_MISMATCH, NOT_REACHED_IN_B, DATA_COMPLETE, PASSED, FAILED and CLEAN do not exist.
2. Section 4: the outcomes follow PM10-PM50. In version 1, an UNSUPPORTED case gets the outcome error through PM20
   (no pair of ranks with DUMPED_A and REPLAYED_B), not skipped (PM30.1). A skip comes only from `pass=true`
   records in a rerun (PM30.2).
3. Section 1: "Users do not see status identifiers" contradicts PM70 (the message lists every rank with its status)
   and HLS10.
4. Section 2 (reuse run): rerun (PI10, PI60.2, PM30.2).
5. Section 3 (statuses of an instance): HLS15.3 (UNSUPPORTED, CRASHED, HANGED). B starts by TD115, not by an
   instance status.
6. Add the warnings of PM80.
7. CASE_CALLS_MISMATCH is a call-level status, settled in A and in B (HLS15.1,
   HLS16, HLS17 row 20). CALL_A_NOT_FOUND is a call-level settled status of B (HLS17 row 26); the A in its name is not
   an instance suffix (HLS20). The case-level statuses are HLS17 rows 18, 19, 21 and 22 (PM40.2). HL50 also accepts a
   wrong attribution of a failure that comes from the comparison of the replay lists (RL80).
8. CALL_A_NOT_DUMPED is a call-level settled status of B (HLS16, HLS17 row 27). The A in its name is not an instance
   suffix (HLS20). A rank writes it directly after the status of the fidelity check of the call, which is pending in B
   (HLS16.3). CALL_A_NOT_DUMPED settles the call.
9. phase=cleanup (RL125) comes after phase=replay and after a barrier of all ranks. When phase=replay ends normally, no
   call is open or pending, and the barrier makes sure that each rank logged its last status of phase=replay. Thus a
   crash or a hang in phase=cleanup adds only the instance-level CRASHED or HANGED (TD120.2; instance_a.md section 8).
   It gives no outcome, and PM85 gives a warning.
10. Add the warnings of PM85: one warning for each instance of the configuration whose rank logs have the
    instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a rerun. The message names the instance,
    the status, its reason, and the last `phase=` record of each rank.
11. Add the warnings of PM90. The rank writes the warnings of a call (FD30.4, FD30.5) into the field `warnings=` of the
    next status record of the call (FD30.6). A warning gives no status and no outcome. The warnings that a rank has not
    written when it ends early are lost, because the next record of the call is then a record of the launcher
    (TD120).

## processes.md

Coverage: HL120, HL130 (the child processes), TD100 (the enforcement), TD110, TD120, TD125, TD130, TD140, TD150, RL10
(what the launcher does with the rank logs), RL70 (how the launcher computes the duration).

1. Section 1.4: N and the torchrun options follow HL120 (item 9). The xDiT guard handles a mismatch of N with the
   parallel degrees (instance_a.md section 3.3, item 3).
2. Section 3.1: `conftest.py` sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION`. TD130: the launcher sets it when it is
   not defined. For B, the launcher also sets `PYTORCH_ALLOC_CONF=expandable_segments:True` when none of
   `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` is defined.
3. Section 4: the deadlines follow TD100 (phases, calls, time since the last record) and `duration_excluded` (RL70).
4. Section 5: progress files. Use the rank logs (RL10, RL20).
5. Section 6: every exception ends the instance as ERROR. IA80, RL60 and RL65: an exception of a call is a status of
   the call. Other exceptions end the instance as a crash. instance_a.md section 2.7 describes the exceptions and the
   exit codes of a rank; section 6 refers to it.
6. Sections 2 and 7: the attribution follows TD120 and TD125. The processing after the end follows RL10 (world sizes,
   created logs, `started=false`), TD140 and TD150.
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
8. `harness.Deadlines` ([test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md)
   section 6) has the fields `loading`, `run`, `after_run`, `cleanup`, `call` and `since_last_record`, with separate
   values for A and B. The decorator checks `num_gpus` during collection (test_definition.md section 3.1, item 4.5), so
   the launcher gets it absent, `None`, or a positive `int`. Mark the option `--nproc_per_node=<num_gpus>` as **Shared
   with CI** ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
   section 2, item 5).
9. The launcher steps of HL120 (test_definition.md section 3.1, items 4.3, 5.5, 6 and 7):
   1. The xDiT settings of an instance go from the configuration fixture to the launcher as JSON (HL160). The decorator
      permits only JSON types in `args` (test_definition.md section 3.1, item 4.3).
   2. The launcher builds the arguments of `xdit` with the shared flag builder: `--nproc_per_node=<num_gpus>` if the
      field is set, then the flags of TD50. Mark the flag builder **Shared with CI**
      ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
      section 2, items 4 and 5).
   3. Then it runs the steps of `main()` of `xfuser/cli.py`
      ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) with the functions of `cli.py`:
      `_launcher_parser().parse_args()`, `extract_torchrun_args()`, `_shortened_launcher_flag()`, and
      `get_nproc_per_node()` if no argument sets `--nproc_per_node`. `extract_torchrun_args()` keeps the last value
      of an option ([cli.py:114-141](../../../xDiT/xfuser/cli.py#L114-L141)), so an `args` key `nproc_per_node`
      overrides `num_gpus`.
   4. Mark these lines of the launcher as a copy of the order of the steps of `main()`. The refactor of `cli.py`
      removes the copy (the future_work/index.md section, item 12).
   5. The checks of the harness (HL120): N is `int()` of the last value of `--nproc_per_node` and is at least 1,
      `int()` of the value of `--nnodes` is 1, and `int()` of the value of `--node_rank` is 0.
      The strings that torchrun maps to a device count, for example `auto`, `cpu`, `gpu` and `xpu`
      (`determine_local_world_size()` of `torch.distributed.run`, torch 2.13), are errors.
   6. Every error of these steps is a launcher failure (TD140), also the `SystemExit` of a parse error, and the
      `SystemExit(0)` of `help: true` in `args`. Its message must reach the user.
   7. The torchrun options go to torchrun as `main()` gives them
      ([cli.py:202-213](../../../xDiT/xfuser/cli.py#L202-L213)). The runner flags go to the ranks in the rank input
      (instance_a.md section 2.2).
10. TD120.2.3: condition (a) names only NOT_REACHED and UNRESOLVABLE_PATH.
    CASE_CALLS_MISMATCH is a call-level status, so one case can have calls with CASE_CALLS_MISMATCH and pending calls
    at the same time. After a crash or a hang, such a case gets FAILED_TO_START when conditions (b) and (c) hold.
11. The command of the ranks: `[sys.executable, "-m", "torch.distributed.run", <the torchrun options as in
    cli.py:206-210>, "-m", "harness.instance_rank", <the rank input>]` (instance_a.md sections 2.2 and 2.3). The
    package `harness` must be importable in the ranks, from the working directory or from `PYTHONPATH`. The launcher
    prints the command.
    1. If `PYTHONOPTIMIZE` has a non-empty value in the environment of the launcher, the launcher fails (TD140) with a
       message that names the variable. Reason: the variable reaches the ranks through torchrun and removes the
       `assert` statements with which xDiT checks N (instance_a.md section 3.3, item 3.1). The launcher does not remove
       the variable (user decision, 2026-12-07). Python ignores an empty value and the value `0`, but the launcher
       rejects every non-empty value, also `0`, because one rule is simpler.
    2. A `-O` option of the Python of the launcher needs no check: torchrun starts each rank with
       `os.getenv("PYTHON_EXEC", sys.executable)` and without the options of its own interpreter
       (`torch.distributed.run`, torch 2.13).
12. The launcher builds the rank input (instance_a.md section 2.2) with `RankInput.to_json()` of
    `harness/rank_input.py` (instance_a.md section 2.3). Define the input of the launcher: the instance, `config_dir`,
    the xDiT settings of the instance, `expected_flags`, `expected_fields`, the selected cases, the deadlines, and in
    B the field `reference`.
13. The exit codes. The launcher sees only the exit code of torchrun, and torchrun stops the other ranks when one rank
    fails. If the rank log exists already, the rank exits with code 1 and writes nothing, and the launcher appends its
    records of TD120 to that file (instance_a.md sections 2.5 and 2.7).
14. The end of an instance:
    1. TD120.3: if each of the N rank logs has `finished=true`, the instance ended normally, also when a rank then
       exits with a nonzero code or the launcher kills it.
    2. A rank that does not exit after `finished=true` is killed after the deadline of TD100.4.
    3. The deadline `cleanup` applies to phase=cleanup (RL125, instance_a.md section 8).
    4. A phase deadline of TD100.1 and TD100.2 ends at the next `phase=` record or at `finished=true`. After
       `finished=true`, only TD100.4 applies (TD100).
    5. The barrier at the end of phase=replay (RL125, instance_a.md section 8, item 1) comes before the record
       `phase=cleanup`, so TD100.4 applies while a rank waits in it.
15. After a kill, the last line of a rank log can have no `\n`. The launcher starts its own records on a new line, and
    it does not read a line without `\n` as a record.
16. The variable `XDITTEST_RUNNER_FACTORY` goes through the launcher and torchrun to the ranks without a change
    (instance_a.md section 2.2, item 6).
17. torchrun reads its options also from the environment variables `PET_<option>` (the actions `env` and `check_env`
    of `torch.distributed.argparse_util`, torch 2.13). Two of them change behavior that the harness relies on:
    1. `PET_MAX_RESTARTS` greater than 0 makes torchrun restart the ranks after a failure, in place of stopping them
       (instance_a.md section 2.7, item 4);
    2. `PET_VIRTUAL_LOCAL_RANK` sets `LOCAL_RANK` to 0 on each rank, so all ranks use the same rank log name
       (instance_a.md section 2.2, item 5).

    Recommendation, as for `PYTHONOPTIMIZE` (item 11.1): the launcher fails (TD140) if one of these variables is set.
    Ask the user.
18. The launcher checks the size of the rank input: encoded as UTF-8, with its terminating NUL byte, it must not be
    longer than `MAX_ARG_STRLEN` (instance_a.md section 2.2, item 2). A longer rank input is a launcher failure
    (TD140), because the start of the rank would fail with `E2BIG`.
19. N of A and of B. IB10 and HL120 require the same N for A and B. Each launcher computes N from the flags of its own
    instance, and B changes only the settings of layer 3 (test_definition.md section 3.2). Recommendation: the
    launcher of B compares its N with the `world_size` of rank 0 of A, and a difference is a launcher failure
    (TD140). Ask the user.
20. xDiT initializes the default process group without a `timeout`
    ([parallel_state.py:278-283](../../../xDiT/xfuser/core/distributed/parallel_state.py#L278-L283)), so the default
    timeout of torch applies. Check whether the watchdog of the backend can abort a collective that hangs before a
    deadline of TD100 ends the instance (not verified). The instance then ends as CRASHED, not as HANGED.
21. When no argument sets `--master_port`, the launcher gives torchrun the default port 29500 of `xdit`
    ([cli.py:23](../../../xDiT/xfuser/cli.py#L23-L23)). Two instances on one node at the same time collide, and
    torchrun fails. This is the responsibility of the user, as for other parallel sessions (FD10; user decision,
    2026-12-07). Document it.
22. The launcher prints the reason of a nonzero exit to stderr (TD140). The configuration fixture puts it into the
    message of the error of PM10 rule 1 (the pytest_integration.md section, item 10).

## pytest_integration.md

Coverage: TD10 (what the decorator gives the class), TD40, TD70 (the second start), TD85, TD115, PI10, PI20, PI30 (who
appends the pass records), PI40, PI50, PI60, CP150, HL15, HL130 (live output), UC7, UC8.

1. Sections 2 and 3: `make_test`, indirect parametrization and module scope. TD10 and TD40: a class-scoped
   configuration fixture, a function-scoped case fixture and the `pytest_generate_tests()` hook of the class (PI60.1).
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) sections 1.4-1.5 give the
   rules of the configuration class and the names of the members: `test_c`, `xdittest_configuration`,
   `xdittest_case` and `pytest_generate_tests()`. The prefix `xdittest_` is reserved for the members of the harness.
   The class can have other members, also other test functions, fixtures and `pytestmark`. The hook parametrizes only
   `test_c`.
2. Sections 3.4-3.6: the lock, the marker file, the state ABOUT_TO_START and the instance status CLEAN. Use PI60
   (run mode, deletion of the configuration directory), TD115 and FD10 (no lock).
3. Add the options of PI20, the run modes (PI10, PI40, PI60.2) and PI30.
4. Section 2.2 and section 7: the test case IDs follow PI50 (separator `/`, escapes `+XX`, pytest 7.0 or later).
   component_paths.md section 8 only refers to PI50 and to this file. Keep these facts: the `-k` identifier grammar
   `(\w|:|\+|-|\.|\[|\]|\\|/)+`
   ([expression.py:10](../../../../venv/lib/python3.12/site-packages/_pytest/mark/expression.py#L10-L10), pytest
   9.0.3); `-k` matches substrings (PI50); a case whose path has characters other than ASCII (CP30 permits any Python
   identifier) can be selected only by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`, and the raw
   text does not match (PI50).
5. Section 7: `--ff`, `--nf`, `pytest-xdist` and random-order plugins (TD85); `-k` and reruns (HL15).
6. Collection: test_definition.md section 1.9 lists all errors during collection (among them
   TD20, TD30, HL120, TD70, TD80, CP60, CP140 and FD40), and section 7.4 describes the TD70 checks, also the checks in
   `pytest_generate_tests()` (the module and the name of the class node). Refer to these sections instead of a second
   list. The harness plugin empties the TD70 registry in `pytest_configure` (test_definition.md section 7, item 4.1).
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
8. The configuration fixture makes the fields `expected_flags` and `expected_fields` of the rank input
   ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) sections 2.2 and 3.4, item 3) in the
   same code that applies layers 2 and 3 of test_definition.md section 3.2: `expected_flags` with the shared flag
   builder, from `--model <model>` and the keys that layers 2 and 3 set; `expected_fields` with the names of the keys
   that layers 2 and 3 set or remove. It gives the launcher the xDiT settings of the instance, `expected_flags`,
   `expected_fields`, and in B the field `reference` (the processes.md section, item 12).
9. The case fixture issues the warnings of PM85 together with those of PM80: one warning for each instance of the
   configuration whose rank logs have the instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a
   rerun.
10. If the launcher exits with a nonzero code, the configuration fixture puts the reason that the launcher prints to
    stderr into the message of the error of PM10 rule 1 (TD140).
11. `harness/__init__.py` exports its public names lazily and imports no harness module, no torch, no xfuser and no
    pytest at module level (test_definition.md section 1.3). The modules of the fixtures and of `test_c` can import
    pytest and torch at module level, because `harness/__init__.py` imports them only at the first access to a public
    name. The module of the decorator, and the modules that it imports at module level, import no torch and no xfuser,
    because the decorator runs during collection (test_definition.md sections 1.8 and 4). The decorator therefore
    attaches the fixtures and `test_c` without an import of torch at collection time, for example with functions that
    import the torch modules inside their bodies.
12. The case fixture issues the warnings of PM90 together with those of PM80 and PM85: one warning for each call,
    instance and warning text in the `warnings=` fields (FD30.6) of the records of the call, whatever the pytest
    outcome is, also in a rerun. The message names the call identifier, the instance, the ranks whose records have the
    text, and the text.

## files.md

Coverage: FD10-FD40, TD75, RL10 (file names and record fields), HLS30, HL80, HL160, PI20.2, PI30 (the records
and the deletion), PI60.3 (the deletion of the configuration directory), TM60 and TM70 (the file and the record
format), UC6.

1. Section 1: `_data/`, `_metrics/` and `_locks/` next to the test module. PI20 and FD10: `--xdit_data_dir` and
   `--xdit_metrics_dir`, relative to `os.getcwd()`. There is no lock: FD10 says that no code prevents parallel
   sessions.
2. Sections 2 and 6: the requirements do not mention a marker file. Ask the user whether it stays.
3. Sections 2-4: state files. Use the rank logs (RL10, HLS30). The data file names follow TD75, FD40 and Appendix A.
4. Section 5: fresh run and reuse run. Use PI60.2 and PI60.3.
5. Section 7: the data files follow FD30: `torch.save()` and `torch.load()` with `weights_only=False`, without
   safetensors and without JSON. HL160 does not apply to the data files, because they are not JSON.
6. Section 8: the files that stay follow PI30, RL120 and TD150.
7. Section 9: one metrics file for each case at `<xdit_metrics_dir>/<configuration_name>/<F(case_id)>.jsonl`, with
   one record for each run of the test function that computed a metric value (TM60, TM70, PI20.2.2).
8. Use the terms of index.md section 3 ("call identifier", "rerun", "rank log").
9. TM40:
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 5.2 gives the order
   of the walk over a value: a leaf (tensor, `float`, `int`, `bool`, `str`, `None`), then `tuple` and `list`, then a
   mapping, then a dataclass instance that is not a mapping. Any other value makes the call UNSUPPORTED. The outputs
   file must keep this structure, and FD30.2 needs only the dtype, the sizes and the values of each output. Decide
   between two forms:
   1. The output object itself. `torch.load()` restores a dataclass instance through pickle, which imports the module
      of its class at the read. `torch.save()` fails for a class that pickle cannot reach by its qualified name, for
      example a class defined in a function. The `__reduce__()` of the diffusers `BaseOutput` calls the class again, so
      `__post_init__()` runs at the read
      ([outputs.py:123-128](../../../external/diffusers/src/diffusers/utils/outputs.py#L123-L128)).
   2. The flat mapping from the output names to the leaves. It needs no class at the read. The leaves keep their exact
      type, for example `numpy.float64`; the containers, for example a named tuple, are not kept.

   Recommendation: item 9.2, because the checks use only the names and the leaves (TM10, TM20). With item 9.2, the
   fidelity check (RL100 step 6) does not see a difference of the container types, for example a `list` in place of
   a `tuple`.
10. Component paths can contain characters other than ASCII: a name is any Python identifier in NFKC form (CP30), so
    the `case=` and `call=` fields and the `element=` and `cases=` fields of the CP85.6 records can contain them. Say
    how the records are written: with `ensure_ascii=True` (the default of `json.dumps`, as in the example of HL160),
    a `grep` for the raw text in a rank log finds nothing; with `ensure_ascii=False`, the files must be opened with
    `encoding="utf-8"`. The fields with free text can also contain such characters: `flags`, `exception`, `traceback`,
    `reason` and `runner_factory` (instance_a.md section 2.6, item 2).
11. HL160 reads the strings `NaN` and `Infinity` back as floats. CP140 and TD80 reject them as a first name of a path
    and as a configuration name. Check that no other record field can hold such a string alone. Example: section
    9.3, item 2.5, proposes a field `yaml_entry` for the metrics records. If `overrides` changes `name`, the YAML
    entry can have the name `NaN`, and the reader then gets a float. The strings of the record `flags=` and of the
    field `expected_flags` of the rank input cannot be `NaN`, `Infinity` or `-Infinity`, because test_definition.md
    section 3.1, items 4.2 (`model`) and 4.3 (`args`), rejects such strings, and test_definition.md section 4 rejects them
    in the backend names of B.
12. TD75 and RL100 step 1: in B, the rank logs one field `file=` for the outputs of a replay of the inputs of A. Thus
    the outputs of one call are one data file, although TD75.4 permits several files for one call identifier. Choose
    the content identifiers so that the outputs of a call are one file. The inputs and the random-number states of a
    call are one other file (the instance_a.md section, S2.3.11.1, gives the reasons).
13. FD30.3: list the types that the inputs can contain. `torch.save()` must be able to save each type, and the cast of
    B must be able to find each tensor in it (the instance_b.md section, item 19).
    1. The check of a tensor uses the exact type, `type(value) in (torch.Tensor, torch.nn.Parameter)`, because
       `isinstance()` accepts every subclass. It also checks `value.layout == torch.strided`, `not value.is_nested`
       and `value.device.type in ("cpu", "cuda")`. A probe with torch 2.13 showed that a nested tensor made with
       `layout=torch.strided` has the layout `torch.strided`, so the layout check alone does not reject it.
    2. Decide whether the list has `PIL.Image.Image` and `torch.Generator` values. A probe with torch 2.13 showed a
       round trip of a CPU `torch.Generator` through `torch.save()` and `torch.load()` with the same state. The Wan
       runner calls the pipeline with `image=`, the input image that `diffusers.utils.load_image()` loads as a
       `PIL.Image.Image`, and with `generator=`, a `torch.Generator`
       ([wan.py:279-290](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L279-L290),
       [base_model.py:1627-1631](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L1627-L1631),
       [loading_utils.py:14-16](../../../external/diffusers/src/diffusers/utils/loading_utils.py#L14-L16)). Without
       these types, each call of the Wan pipeline that a case selects, for example with the path `pipe`, gets
       UNSUPPORTED (RL60).
14. The records of the rank program (instance_a.md section 2.6, item 2) use these fields: `started`, `world_size`,
    `runner_factory`, `phase`, `flags`, the instance-level `status` and `reason`, `exception`, `traceback`, `finished`,
    and `duration_excluded` (instance_a.md section 2.5, item 4). Name the field of the timestamp (RL10). One encoding
    function serves the rank, the launcher and the pytest part. The rank input uses the same encoding (HL160):
    `RankInput.to_json()` and `RankInput.from_json()` of `harness/rank_input.py` (instance_a.md sections 2.2 and
    2.3). The writer of the rank log accepts only the types of HL160 (instance_a.md section 2.5). The module of the
    encoding imports no torch at module level (instance_a.md section 2.3, item 3), so it is not the module of the
    serializer of FD30.
15. The link at files.md:104 (instance_a.md section 3, for an object that the serializer cannot save) changes to
    instance_a.md section 5, where the capture is.
16. After a kill, the last line of a rank log can have no `\n`, and the launcher starts its records on a new line (the
    processes.md section, item 15). The line of the rank then ends with `\n` but is not a valid record. Define how each
    reader treats it: the launcher, the pytest part, and rank r of B, which reads the log of rank r of A in
    phase=after_run (the instance_b.md section, item 12.2). Example: the launcher writes a record that names the line
    it ended, and a reader skips only that line.
17. The field `warnings=` (FD30.6): a list of `str` on a status record of a call. Add it to the fields of the records.
    Recommendation, Not confirmed: a record without warnings has no field `warnings=`, so that most records stay
    short.

## unsupported.md

Coverage: TD200, IB80 (the backends of B), RL40, RL60 (UNSUPPORTED calls), FD30.3 (the types of the inputs), FD40
(data file names longer than 255 bytes), TM40 (mappings with keys that are not strings).

1. Section 1: TD200 lists step caching, hybrid schedules and the profiler (`profile`). VSA, PipeFusion and FSDP stay
   UNSUPPORTED, but only in the specification (user decision, 2026-12-01). Do not add them to the requirements: the requirements are not the
   place for information that is specific to an implementation version.
2. Section 1: the rank detects an unsupported configuration in phase=initialization, after the build of the xDiT
   runner (RL40, TD200; instance_a.md sections 3.3 and 3.4). It writes the instance-level UNSUPPORTED and exits, and the launcher appends the case statuses (TD120.1). In version 1, these cases get the outcome error (PM20), not skipped. B does not start, because A has no DUMPED
   call (TD115).
3. Section 2: UNSUPPORTED applies to one call, not to one case (RL60). This includes a data
   file name longer than 255 bytes (FD40) and an output mapping with a key that is not a string (TM40). It also
   includes an output value that is not a leaf, a tuple, a list, a mapping or a dataclass instance (TM40;
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 5.2).
4. Section 2, item 2: a call is UNSUPPORTED when its inputs contain a value that FD30.3 does not permit (the files.md
   section, item 13), for example an `nn.Module` (a diffusers attention processor gets one, component_paths.md section
   1.1), a tensor subclass other than `nn.Parameter`, a sparse or a nested tensor, or a tensor on a device other than
   `cpu` and `cuda`. The item has no future-work entry yet
   ([bugs.md:51](../../../xDiT/tests/component/bugs.md#L51-L51)); the future_work/index.md section, item 7, adds it.
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 1: an instance is also UNSUPPORTED when a forced setting of TD90, or in B a setting of B (IB10, IB80), does
   not take effect after the parse, for example because of an `args` key with `-` in place of `_` (test_definition.md
   section 3.2, item 4; RL40).
7. Section 1: the detection reads `runner.config` after the build of the runner (instance_a.md sections 3.3 and 3.4),
   not the `argparse.Namespace` that the parse of test_definition.md section 3.1, item 7, gives. Three steps of xDiT
   change the settings after the parse:
   1. `xFuserArgs.__post_init__()` ([args.py:411](../../../xDiT/xfuser/config/args.py#L411-L411)) sets `cache_method`
      from `use_fbcache` and `use_teacache` ([args.py:468-482](../../../xDiT/xfuser/config/args.py#L468-L482)).
   2. Through `_resolve_gemm_quantization()` ([args.py:466](../../../xDiT/xfuser/config/args.py#L466-L466)), it also
      sets `use_hybrid_gemm_schedule` from the `hybrid_gemm_schedule` of a `gemm_config` file
      ([args.py:651-662](../../../xDiT/xfuser/config/args.py#L651-L662)).
   3. The constructor of the runner model applies the defaults of the model, for example the default attention backend
      ([base_model.py:792-803](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L792-L803)).

   The link to args.py:552-561 in section 1 is outdated.
8. Section 1: the condition `profile` is `runner.config.profile` set to true (TD200).
9. Section 1: `TRITON_VSA_H3`, the default attention backend of FastH3
   ([minimax_h3.py:1102](../../../xDiT/xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)), declares
   `Sparsity.H3`, not `Sparsity.VSA`
   ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)). A condition for VSA alone
   does not find it. Decide whether this backend is UNSUPPORTED.
10. The condition for VSA needs the `Spec` of each selected attention backend (section 1), and the attention registry
    imports torch. `unsupported_reasons()` of `support.py` is a pure function without xDiT (instance_a.md section
    2.3), so `xdit_runner.py` gives it these facts, for example the sparsity that each selected backend declares
    (instance_a.md section 3.4). For each condition, list the field of `runner.config` or the fact of `xdit_runner.py`
    that shows it.
11. The build of the runner can reject a configuration of TD200 before the support check: `_validate_config()` raises
    `ValueError` for step caching on a model without that capability
    ([base_model.py:899-901](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L899-L901)). Such
    a configuration ends as a crash (IA80), not as UNSUPPORTED. This is the responsibility of the user (user decision,
    2026-12-07; instance_a.md section 3.3, item 4).

## xdit_changes.md

Coverage: HL90, the xDiT interfaces that the harness uses.

1. Section 1.1: "It adds hooks and instance-attribute wrappers". CP85 also swaps the class of single objects
   (CP85.2) and replaces attributes with wrappers (CP85.3).
2. Section 1.2: the open question is closed. IB80 makes `sdpa_efficient` the default
   self-attention backend of B. Without a cross-attention backend parameter of B, B removes `cross_attention_backend`
   from its xDiT settings, so xDiT uses the self-attention backend of B also for cross-attention.
3. Section 1.3: ERROR_B does not exist. B ends as a crash (IA80, TD120) or is UNSUPPORTED (IB80).
4. Section 2: add `get_nproc_per_node()`, `extract_torchrun_args()` and `TORCHRUN_ARGS` of `cli.py` (HL120), and the
   checks of the parallel configurations that `create_config()` builds, which reject an N that does not match the
   parallel degrees: the sub-configurations of `ParallelConfig` and `ParallelConfig` itself (instance_a.md section 3.3,
   item 3). Item 6 gives the private functions of `cli.py`.
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 2: the launcher of the harness uses the private functions `_launcher_parser()` and
   `_shortened_launcher_flag()` of `xfuser/cli.py` (HL120; test_definition.md section 3.1, items 5.5 and 6.4). In
   version 1, the steps of `main()` ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) stay in `main()` (HL90),
   and the launcher copies their order (the future_work/index.md section, item 12).
7. Section 2: the interfaces of xDiT that the rank program uses (instance_a.md sections 2.2, 3 and 4):
   `setup_logging()` of `xfuser/runner.py`, `FlexibleArgumentParser`, `xFuserArgs.add_runner_args()`,
   `xFuserModelRunner` with `config`, `model`, `print_args()`, `preprocess_args()`, `initialize()`, `run()` and
   `cleanup()`, and the fields of `xFuserArgs` that the support check reads (unsupported.md).

## prototype_changes.md

Coverage: HL130.

1. Section 2.4 ("B only after a clean A"): TD115.
2. Sections 2.2 and 2.8: case states, marker file and lock. Use the rank logs and PI60.
3. Section 2.6: `make_test` and module scope. Use TD10 and TD40.
4. Sections 2.1 and 2.3: the launcher and the deadlines follow TD110, TD140 and TD100.
5. HL130: the harness must not have weaker guarantees for the child processes and for the visibility of their console
   output than the prototype.
6. Verify every code link again at xDiT commit `cfaab4d`.
7. Section 2.5.2 refers to component_paths.md section 6 for the case IDs. component_paths.md section 8 only refers to
   PI50 and pytest_integration.md: the test case ID is `<configuration_name>/<case_part>` (PI50).

## future_work/index.md

Coverage: UC11, HL100 (the harness code that benchmarks will use), the limitations of version 1 that the
requirements accept.

1. Section 1.1 refers to `../index.md` section 3.1. The building principle is now in section 2.1.
2. Section 2.5: "After a failure of A, B does not start". TD115: B runs when at least one call on any rank of A has
   DUMPED.
3. Section 2.7: the determinism policy and `instance_a.md` section 4.3. Use the fidelity check override flag (IA50).
4. Section 2.16: the safety guards of files.md section 6, and the cleaning "only when every recorded case passed".
   Use PI40 and PI60. There is no lock (FD10).
5. Section 2.19: ERROR_B does not exist. An exception during the initialization ends B as a crash (IA80, TD120).
6. Section 2.4: B has the default `sdpa_efficient` (IB80). Check the motivation of the item again.
7. Add items for the limitations that have no item yet: components that run on some ranks only (HL10), several nodes
   (HL120), the same replay lists that do not guarantee the same code in the calls (RL80), a case that gets
   CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call (RL80, HL50),
   general protection of B against lossy features (IB15),
   recorded warnings of the dtype audit (IB30), deadlines that include file operations (TD100.3, RL70),
   failures on some ranks during the replays (RL100), the storage sharing between the inputs and objects that are not
   inputs (FD30.7), the restore of objects of the model by reference, for example the module that a diffusers attention
   processor gets as `attn` (FD30.3), the other types of the inputs that FD30.3 does not permit (unsupported.md section
   2), an exact restore of the memory sharing of FD30.5 (views of one storage with different dtypes, and storages that
   overlap), and the module that raises again the exception that its caller
   handles ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 5.2, item
   6). A possible solution for the last one: the pre-hook also stores the `__traceback__` of the exception. A probe
   with torch 2.13 and Python 3.12 showed that a raise inside the module replaces this object, and that a module that
   returns keeps it. This changes CP85.1.2. Check each against the existing items first. index.md section 2.3.12 says that this file lists the future work for the limitations of version 1.
8. Section 2.20: name the harness code that benchmarks will use (HL100), for example the model build (TD50, HL20),
   the path resolution and interception (CP10-CP140), and the serialization of data files (FD30). The path code is in
   the modules `harness/component_paths.py` and `harness/call_tracking.py`
   ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 1.4). The model build
   is in `harness/xdit_runner.py`, and the support check in `harness/support.py`
   ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 2.3, item 4).
9. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
10. Add an item for the CI refactoring that links
    [ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md). The limitation:
    in version 1, the harness duplicates code of `.ci/run.py`.
11. Version 1 compares the replay lists of the ranks and replays only the final
    replay list (RL80). If the file describes this comparison or a synchronization of the replay lists as future work,
    change that item: only the limitations of item 7 stay.
12. Add an item for a refactor of `xfuser/cli.py`: a public function for the steps of `main()`
    ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) that raises exceptions in place of `parser.error()` and
    `sys.exit()`, and that `xdit` and the launcher of the harness both call. The limitation: in version 1, the launcher
    copies the order of these steps (HL90, HL120;
    [processes.md](../../../xDiT/tests/component/_specification/processes.md)). The function must also handle the
    exits of `argparse.ArgumentParser.parse_args()` itself: in Python 3.12, it ends with `SystemExit(2)` for an
    unrecognized argument and with `SystemExit(0)` for `--help`, also with `exit_on_error=False`.
13. The link at future_work/index.md:88 (`../instance_a.md` section 4.3, the fidelity check) changes to instance_a.md
    section 7. Item 3 covers the text of future_work/index.md section 2.7 around this link.

## future_work/compiled_mode.md

1. Section 4.6.2: the determinism check does not exist (IA40).
2. Section 4.1.4: version 1 can list attention processors (CP85.2).
3. Verify every code link again at xDiT commit `cfaab4d`.

## future_work/multiple_input_sets.md

1. Section 3.5: the test case IDs follow PI50 (escapes `+XX`). Refer to PI50 and pytest_integration.md instead of
   component_paths.md section 6. component_paths.md section 8 has no rules of its own about test case IDs.
2. Section 3.6: "reuse runs" are reruns (PI10, PI60).
3. Verify every code link again at xDiT commit `cfaab4d`.

## harness_tests.md (new file)

Coverage: HL140, and the exception of HL20 for the tests of the harness.

1. Create the file (user decision, 2026-12-01). It lists the tests of the harness itself, the fake runner that they
   need, and the location of the tests.
2. HL140 names the most important tests: a random rank fails a fidelity check, crashes or hangs, and the pytest
   outcomes of all cases of the configuration are correct; every permutation of logged statuses gives the correct
   pytest outcomes.
3. [bugs.md](../../../xDiT/tests/component/bugs.md) item 0 asks for an explicit list of tests for the behavior across
   ranks.
4. future_work/index.md section 2.15.3.5 describes a fake runner: two pipelines with a shared module, a pipeline
   that the runner calls two times, and a direct call by the runner.
5. HL20 permits the tests of the harness to build components themselves.
6. Ignore the CI layout check ([tests/component/AGENTS.md](../../../xDiT/tests/component/AGENTS.md)).
7. After you create the file, do item 1 of the index.md section.
8. Tests for the errors during collection of
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 1.9. These tests run
   pytest several times in one process, for example with `pytester`, so they depend on the reset of the TD70 registry
   in `pytest_configure` (test_definition.md section 7, item 4.1).
9. Tests of the path code of
   [component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md). They need no model: fake
   objects are enough.
   1. The parser (section 2): every error during collection, also names that are not identifiers, names that are not
      in NFKC form, the first names `NaN` and `Infinity`, digits other than ASCII, and the call number 0 on the last
      element.
   2. The path checks (section 4): each path error of section 4.5; the order of the paths and the rule that a path
      with a parent error fixes no parent (section 4.3); the parent none, and one element two times in one path
      (section 4.3, item 3); disjoint and overlapping paths (section 4.4); the text in brackets on an `nn.ModuleDict`
      with keys that have only digits; the attribute test with an owner that has `__slots__`, with a property that has
      a setter, and with an owner whose `__setattr__` raises (section 4.2, item 4.3).
   3. The interception (section 5): hooks with nested calls and exceptions, also a call during the handling of another
      exception, and the limitation of section 5.2, item 6; the class swap, also of an object of a class with
      `__slots__` and of a class with a metaclass; the attribute wrapper, also for a method that a wrapper with
      `__getattr__` forwards, a classmethod, and a bound method stored under another name; the undo of each test;
      counting off during replays; the contract of section 5.5.
   4. Counters, selection and call identifiers (section 6): the resets of the children, `:0` on an element that the
      run never calls, calls from outside the call of the parent, and unique identifiers.
   5. Names that are not ASCII: the round trips of `tstcase_id()` and `path_id_to_file_part()`, selection with `-k` by
      the encoded form, and the limit of 255 bytes with CJK names.
10. Tests of the comparison of RL80 (the instance_a.md section, item 14.5), without
    ranks: equal lists; a call that one rank does not have; a call that only one rank has; two calls in different
    orders on two ranks; a rank with an empty list; a case that gets CASE_CALLS_MISMATCH only because of the current
    call of another rank (HL50); the marks of the later calls of the cases of a step, and the calls of these cases that
    are already in the final replay list and keep their place. In B: the list of A's calls when some rank of A did not
    dump a call; CALL_A_NOT_FOUND for a call that B did not make, and no CALL_A_NOT_FOUND for a call that is open in B
    (component_paths.md section 5.5, item 6) or for a call of a case with a case-level status in B. In B also: the calls of
    the final replay list that are not in the list of A's calls, with the ranks of A that did not dump them (RL100,
    HLS17 row 27).
11. The runner factory and its contract
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 2.2, item 6). The fake runner
    of item 4 follows this contract.
12. Tests of the rank program with the fake runner: a rank log that exists already (instance_a.md section 2.5, item
    1.1); an exception in each phase (the record `exception=`, exit code 1); no record `exception=` for the end after
    the instance-level UNSUPPORTED and for the end after `finished=true` (instance_a.md section 2.7); a forced setting
    spelled with `-` in place of `_` (UNSUPPORTED, instance_a.md section 3.4, item 3); `profile: true` (UNSUPPORTED,
    TD200); `help: true` in `args`, for a rank that the test starts directly, without the launcher, because the
    launcher rejects it first (item 13); the record `runner_factory=`.
13. Tests of the launcher steps of HL120 (the processes.md section, item 9): `nproc_per_node` in `args` together with
    `num_gpus` (the value in `args` wins); `nproc_per_node: auto`; `nnodes: 2`; `node_rank: 1`; a shortened option, for
    example `nnode`; a flag error; and `help: true`. Each error is a launcher failure (TD140).
14. CALL_A_NOT_DUMPED (HLS17 row 27) in the tests of item 10 and in the tests of the launcher. A crash in phase=replay
    of B before the fidelity check of such a call gives FAILED_TO_START to its case when no call of the
    case has CRASHED or HANGED, because the DUMPED of the call is pending (TD120.2.3). A call that already has CALL_A_NOT_DUMPED stays settled.
15. A crash and a hang in phase=cleanup give only the instance-level CRASHED or HANGED (instance_a.md section 8, item
    4; TD120.2), also when the rank that crashes is the first to pass the barrier at the end of phase=replay and
    another rank is the last to log its last status of phase=replay. Each case of the configuration gets the warning
    of PM85 and no outcome from the crash.
16. The tests run on CPU only, unless the tested behavior needs a GPU (HL140). The fake runner of item 4 initializes
    the default process group with `gloo` in `initialize()` and sets no device, so the rank program runs in CPU mode
    (instance_a.md sections 2.2, item 6, and 2.8). Name the tests that need a GPU and the reason for each.
17. The imports of the rank program: in a new interpreter, `import harness.instance_rank`, then check that
    `sys.modules` has no `torch` and no `xfuser` module and none of their submodules (instance_a.md section 2.3, item
    3). In another new interpreter, `import harness.support` and `import harness.rank_input`, then check that
    `sys.modules` has no `pytest` module (instance_a.md section 2.3, item 4; test_definition.md section 1.3).
18. `PYTHONOPTIMIZE`: a non-empty value, also `0`, is a launcher failure (TD140), and an empty value is not (the
    processes.md section, item 11.1).
19. The check of the expected settings (instance_a.md section 3.4, item 3): an `args` key with `-` in place of `_`,
    and an abbreviation of the flag of a forced setting, give UNSUPPORTED. In B, `gemm_quantization` `none` and a
    removed `cross_attention_backend` match, and an `args` key `cross-attention-backend` gives UNSUPPORTED.
20. The warnings of PM85: one warning for each instance with an instance-level CRASHED or HANGED, also when the cases
    fail, and also in a rerun.
21. Tests of FD30 (the module of the data files; the instance_a.md section, S2.3.11 and S4.3.13; the instance_b.md
    section, item 19):
    1. Round trips of inputs with a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view
       of the same storage and a conj view: the same dtype, device, sizes, strides, storage offset, storage size and
       storage bytes, one shared storage after the read, and one object for an object that the inputs contain two
       times.
    2. Views of one storage with two dtypes: no exception of `torch.save()`, one warning, and the tensors of each dtype
       on their own shared storage. Two storages that overlap (a slice of an `UntypedStorage`), and two storages that
       start at the same address with different dtypes: warnings, and separate storages after the read.
    3. The alignment warning for a storage whose data pointer has another remainder than after the read, and no
       alignment check for tensors with 0 elements and no overlap for storages of 0 bytes. The test of the alignment of 512 bytes
       needs a GPU.
    4. Each kind of value that FD30.3 does not permit: UNSUPPORTED.
    5. The cast of B with the layouts of item 21.1: the sizes, strides, storage offsets and sharing in elements, and no
       alignment check for the tensors that the cast makes.
    6. FD30.6: two warnings of one call in one record, no warning in the next record of the call, and the warnings of
       PM90.
