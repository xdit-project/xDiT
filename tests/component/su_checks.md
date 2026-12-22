# Handover for the specification update

See [spec_update.md](spec_update.md)

## checks.md

Coverage: [requirements_TM.md](_specification/requirements_TM.md): TM10, TM20 (the check), TM30, TM35, [requirements_PM.md](_specification/requirements_PM.md): PM40.5-PM40.6, PM50, PM60, [requirements_HL.md](_specification/requirements_HL.md): HL150, TM60 and TM70 (what the test
function writes).

1. [checks.md](_specification/checks.md): 3.7 refers to `index.md` section 6, which does not exist. [requirements_TD.md](_specification/requirements_TD.md): TD10 and [requirements_IA.md](_specification/requirements_IA.md): IA50 define the flags.
   [test_definition_8.md](_specification/test_definition_8.md): 8 describes them.
2. checks.md: 2-3: the determinism policy, NON_DETERMINISTIC, REPLAY_MISMATCH and NOT_REACHED_IN_B. Use the
   fidelity check override flags (IA50, IA60, PM40.4, PM80). For a call that A dumped and B did not make, the
   requirements have CALL_A_NOT_FOUND ([requirements_HLS.md](_specification/requirements_HLS.md): HLS17 row 26). For a call of B's final replay list that some rank of A did not
   dump or marked CASE_CALLS_MISMATCH, they have CALL_A_NOT_APPROPRIATE (HLS17 row 27). For a call whose replay of the
   inputs of A is missing after a crash or a hang, they have HLS17 row 6 ([su_instance_b.md](su_instance_b.md): 12).
3. checks.md: 1: the case state. The test function gets the results of the configuration fixture and the rank logs
   (TD40, PM20).
4. checks.md: 2.6, 6.2: TM60 writes one record for each run of the test function that computed at
   least one metric value. A case without metric values writes nothing. TM70 gives the fields. There is one metrics
   file for each case ([requirements_PI.md](_specification/requirements_PI.md): PI20.2.2).
5. checks.md: 7: the states PASSED and FAILED. PI30: the `case=<case_id> pass=true` records and the deletion of the data
   files, but not with `--xdit_no_cache_passed`.
6. checks.md: 4.2.2: the check of the names covers every output, also the non-tensor outputs
   (TM20). The names follow TM40.
7. checks.md: 6.1: `record_property` is not in the requirements. Keep it or remove it.
8. Verify every code link again. Use the terms of [index.md](_specification/index.md): 3 ("call identifier" instead of "call address";
   HANGED, not HUNG).
9. `harness.Tolerance` has the fields `abs` and `rel` (TM50, [test_definition_5_1.md](_specification/test_definition_5_1.md): 5.1);
   checks.md: 4.2.6 uses `tolerance.max_abs` and `tolerance.rel_l2`. A Python `float` output is compared as a
   0-dimensional floating-point tensor (TM10). The output names follow TM40: only dataclass instances that are not
   mappings have attribute names ([test_definition_5_2.md](_specification/test_definition_5_2.md): 5.2).
10. The comparison of a metric with its tolerance is strictly less: a metric passes only if it is below its tolerance
    (TM70, user decision 2026-12-01). Reason: a comparison with NaN is false, so a NaN metric fails. Do not use a negated
    comparison such as `not (metric > tolerance)`, which is true for NaN. A tolerance of 0 thus never passes; the user
    is responsible for it (test_definition_5_1.md: 5.1.4).
11. Output tensors are restricted by `is_supported_tensor()` ([instance_a_5_4.md](_specification/instance_a_5_4.md): 5.4.1) to exact `torch.Tensor` or
    `torch.nn.Parameter` that are strided, not nested, on `cpu` or `cuda`, not quantized, and not sub-byte integer
    dtypes (`int1`-`int7` and `uint1`-`uint7`), and `save_outputs()` also rejects `torch.float4_e2m1fn_x2` and `bits*`
    dtypes (User's decision). An output can still have a `float8` dtype. TM30 computes the metrics in float64. Say how
    the test function converts `float8` outputs, or what it does if a conversion fails.
12. The outputs that the test function compares
    ([instance_a_9.md](_specification/instance_a_9.md): 9): for each call and rank r,
    the outputs file of the capture of rank r of A (the second list of `files=` of its DUMPED record) and the outputs
    file of the replay of the inputs of A on rank r of B (`file=` of its REPLAYED record). The test function reads both
    with `read_outputs()` of `harness/data_files.py` ([instance_a_7_4.md](_specification/instance_a_7_4.md): 7.4.2), which gives a `dict` from the
    output names of TM40 to the leaves, on the CPU. This mapping does not keep container types or empty containers
    (`()`, `[]`, `{}`), so the structure of TM35 is the set of the output names, as in the fidelity check
    ([instance_a_7_7.md](_specification/instance_a_7_7.md): 7.7.3; User's decision). A read that fails while `TORCH_FORCE_WEIGHTS_ONLY_LOAD` has a value
    that torch reads as true raises an error that names the variable (instance_a_7_4.md: 7.4.4). Say what the test
    function does when a read fails.
