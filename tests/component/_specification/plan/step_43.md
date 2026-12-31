# Step 43: Support checks, their calls in the rank program, and [requirements_IB.md](../requirements_IB.md): IB80

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Add the pre-build and the post-build support check to `harness/support.py`, which
   Step 24 created with the classes `BackendFacts` and `SupportFacts`. Add the two functions of `harness/xdit_runner.py` that build
   `SupportFacts`, the calls of both checks at the two places that Step 28 holds in `harness/instance_rank.py`,
   and the two IB80 methods of `InstanceB`. After this step, a rank of A or B whose pre-build or post-build check finds a reason
   ends with the instance-level record `status=UNSUPPORTED` and the exit code 1 ([requirements_RL.md](../requirements_RL.md): RL40, [requirements_TD.md](../requirements_TD.md): TD200, IB80).
2. **Prerequisites.** Step 21 (`xdit_runner.py` with `parse_flags()` and `build_runner()`). Step 22 (the fake runner
   for the tests). Step 24 (`ExtensionPoints` with `pre_build_support_reasons()` and `support_reasons()`, and
   `support.py` with `BackendFacts` and `SupportFacts`). Step 28 (`instance_rank.py` with the two places of the support check). Step 34
   (`InstanceB`). Step 05 (the shared flag builder, for the test of
   item: 8.2). Step 30 (its test runs again in item: 8.7). Step 01 (gate: E01.1 and E01.2, for the tests of item: 8.5
   that start a rank with a factory of the test module). Step 17 (gate: E17.8, for the same tests). Step 23 (gate:
   E23.2). Step 42 (gate: E42.1-E42.5; Q43.1 and Q43.2 answered).
3. **Target files.**
   1. `xDiT/tests/component/harness/support.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/xdit_runner.py` (mandated: instance_a_2_3.md: 2.3).
   3. `xDiT/tests/component/harness/instance_rank.py` (mandated: instance_a_2_3.md: 2.3).
   4. `xDiT/tests/component/harness/instance_b.py` (mandated: instance_a_2_3.md: 2.3).
   5. `<harness tests>/test_support.py` (suggested; location from Step 01).
   6. `<harness tests>/test_support_facts.py` (suggested; location from Step 01).
   7. `<harness tests>/test_support_rank.py` (suggested; location from Step 01).
   8. `xDiT/tests/component/harness/extension_points.py` (mandated: instance_a_2_3.md: 2.3), only the docstrings of item: 6.14.
   9. `xDiT/tests/component/harness/settings.py` (mandated: [instance_b_new.md](../instance_b_new.md): 1.6), only the docstring of item: 6.14.
4. **Authoritative references.**
   1. Requirements: RL40, TD90, TD200, IB80, [requirements_IA.md](../requirements_IA.md): IA80, [requirements_HL.md](../requirements_HL.md): HL100, HL140.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.3, instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1, [instance_a_2_6.md](../instance_a_2_6.md): 2.6.2, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.1, 2.7.3, [instance_a_3_2.md](../instance_a_3_2.md): 3.2.4, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.4, [instance_a_3_4.md](../instance_a_3_4.md): 3.4; [test_definition_3_2.md](../test_definition_3_2.md): 3.2.4 and [test_definition_4.md](../test_definition_4.md): 4; the definitions that
      the location tables name for E42.1-E42.5 (Step 42) and E23.2 (Step 23).
   3. Handover notes: [su_unsupported.md](../../su_unsupported.md): 1-2, 6-11; [su_instance_b.md](../../su_instance_b.md): 2, 13.2, 16; [su_xdit_changes.md](../../su_xdit_changes.md): 7; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 12, 17, 19.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q43.1: The functions hold `None` for the backend. If no check stops the instance, the build of xDiT rejects the name (instance_a_3_4.md: 3.4.2.2.2).
   2. Q43.2: `self_attention_backend` is `None`, and no check gives a reason for it (instance_a_3_4.md: 3.4.2.2.2).
6. **Scope and key invariants.**
   1. `support.py` holds `SupportFacts`, `pre_build_unsupported_reasons()` and `unsupported_reasons()`. The two
      functions are pure functions of the parsed flags, `runner.config`, `SupportFacts` and `expected_fields`. The
      module has no dependency: no torch, no xfuser, no rank log and no pytest
      (instance_a_2_3.md: 2.3). The rank imports it before `process_setup()`
      (instance_a_2_3.md: 2.3.3).
   2. Step 24 created `support.py` with the classes `BackendFacts` and `SupportFacts`. This step adds the
      two functions to the file. It does not change the classes, and
      it does not change the signatures of the extension points (plan.md: 3.4.1). If a check of
      this step needs a field that the classes do not have, the agent stops and reports it to the user
      (plan.md: 3.4.2).
   3. `pre_build_unsupported_reasons(actual, pre_facts, expected, expected_fields)` checks
      (instance_a_3_4.md: 3.4.1, 3.4.3):
      1. the expected settings: for each name in `expected_fields`, the field with that name in `actual` must be
         equal (`==`) to the field with that name in `expected`. A field that is missing in one of the two parses
         does not match. The reason names the field and both values;
      2. each flag condition of instance_a_3_4.md: 3.4.1.2, with the predicates of E42.3;
      3. the sparsity `Sparsity.VSA` or `Sparsity.H3` of each attention backend that the flags name, from
         `pre_facts`.
   4. `unsupported_reasons(config, facts)` checks the conditions of E42.2 on `runner.config` and `facts`
      (instance_a_3_4.md: 3.4.2).
   5. Each function returns all reasons that it finds, not only the first one
      (instance_a_3_4.md: 3.4.4: one record with all reasons). The texts follow E42.4.
   6. `pre_build_support_facts(actual)` and `support_facts(config)` of `xdit_runner.py` build `SupportFacts`. They
      read only `actual` or `config` and `xfuser.core.attention.registry`, and no private attribute of
      `xFuserModelRunner`, so they work with a fake runner (instance_a_2_2.md: 2.2.6.1.1, instance_a_3_4.md: 3.4.2.2). `xdit_runner.py` uses neither the rank log nor pytest (HL100;
      instance_a_2_3.md: 2.3.4). Q43.1 and Q43.2 give the results for a name that xDiT does
      not know and for a backend that is not set. The import of the registry and the calls of
      `Spec.unavailable()` can have effects in the process, also a CUDA call: what the two functions do about them in a rank that runs in CPU mode follows the location of
      E42.1.1.7.
   7. `main()` of `instance_rank.py` holds the two places of the support check from Step 28. Each place has a
      list of reasons that is empty there, the record of item: 6.9 and the return code 1. This step fills the two
      lists and changes no other line of `main()`, except the comments of item: 6.14. The pre-build stage, directly after the parse of the runner
      flags and before `build_runner()` (instance_a_3_2.md: 3.2.4, instance_a_3_4.md: 3.4.1):
      1. `actual` is `vars()` of the parse of the runner flags. `expected` is `vars()` of the parse of
         `expected_flags` with `parse_flags()`. `expected_fields` comes from the rank input;
      2. the rank calls `pre_build_support_facts(actual)`, then `pre_build_unsupported_reasons(actual, pre_facts,
         expected, expected_fields)`, and appends the result of `points.pre_build_support_reasons(actual,
         pre_facts)`.
   8. The post-build stage, directly after `build_runner()` (instance_a_3_4.md: 3.4.2): the
      rank calls `support_facts(runner.config)`, then `unsupported_reasons(runner.config, facts)`, and appends the
      result of `points.support_reasons(runner.config, facts)`.
   9. If a stage finds at least one reason, the rank writes one instance-level record
      `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and `main()` returns 1. After a reason
      of the pre-build stage, the rank does not call `build_runner()` (instance_a_3_2.md: 3.2.4, instance_a_3_4.md: 3.4.4). This end is an intended end: the rank writes no record `exception=`
      (instance_a_2_7.md: 2.7.1, 2.7.3.1).
   10. `InstanceB.pre_build_support_reasons(actual, facts)` and `InstanceB.support_reasons(config, facts)`
       return the reasons of IB80 as E42.5 defines them: for each backend
       whose `sparsity`, `fallback` or `unavailable` is not `None` (instance_a_3_4.md: 3.4.2.3). They read `SupportFacts` only
       (instance_a_2_4.md: 2.4.1; su_instance_b.md: 13.2, 16). `instance_b.py` still imports no torch and no xfuser at module level
       (instance_a_2_3.md: 2.3.3). In A, both extension points return `[]` (Step 24).
   11. An exception of a step of this check ends the rank through the top level, with the record `exception=`
       (instance_a_2_4.md: 2.4.2, instance_a_2_7.md: 2.7.2). Example: the parse of `expected_flags` raises
       `SystemExit(2)` for a flag that the parser does not know (instance_a_3_2.md: 3.2.3).
   12. Limitation that Step 84 documents: a configuration whose unsupported setting comes only from the inside of a
       `gemm_config` file, or that xDiT itself rejects, can fail in `build_runner()`. The instance then ends as a
       crash (IA80), not as UNSUPPORTED, and the user is responsible (TD200;
       instance_a_3_3.md: 3.3.4.3; su_unsupported.md: 11).
   13. Not in this step: the block of the vendor packages (Step 34); the layer-3 settings of B with
       `expected_flags` and `expected_fields` (Step 33); the case statuses that the launcher appends for an
       UNSUPPORTED instance (TD120.1; Step 57); the pytest outcome (Step 67); the tests on several ranks (Steps 48
       and 49).
   14. **Descriptions of the support checks.** The docstrings of `pre_build_support_reasons()` and `support_reasons()` ([extension_points.py:78-95](../../harness/extension_points.py#L78-L95)) describe their calls, and the docstring of `support.py` ([support.py:1-7](../../harness/support.py#L1-L7)) describes how `xdit_runner.py` makes its objects. These calls exist only after this step. The step compares the docstrings with the calls that it adds, and corrects each difference. It also removes the sentence "No check exists yet." from the two comments in `main()` ([instance_rank.py:87-99](../../harness/instance_rank.py#L87-L100)), and the sentence "No check exists yet, so a direct run gives no error for such a key." from the docstring of `instance_settings_b()` in `settings.py`.
7. **Estimated production code lines.** About 165: the two functions of `support.py` about 95, the two functions of
   `xdit_runner.py` about 30, the calls in `instance_rank.py` about 20, the two methods of `InstanceB` about 20.
   The step is above the target of about 150 lines (plan.md: 2.7), because the check, its
   facts and its two call sites are one procedure of instance_a_3_4.md: 3.4.
8. **Required tests.**
   1. `support.py` without xDiT: expected settings with equal values, with one different value (the reason names the
      field and both values), with a field that is missing in `actual` and with a field that is missing in
      `expected`; each flag condition alone; the sparsity condition of item: 6.3.3 with `Sparsity.VSA` and with
      `Sparsity.H3`, for the `self` backend and for the `cross` backend, from `SupportFacts` objects that the test
      makes; several conditions together (all reasons come back); a supported configuration (`[]`); the post-build
      conditions of E42.2.
   2. The expected settings with the parser of xDiT (su_harness_tests_new_file.md: 19; test_definition_3_2.md: 3.2.4). The test makes
      `flags` and `expected_flags` with the shared flag builder (Step 05) from `args` mappings, parses both with
      `parse_flags()`, and gives the results to `pre_build_unsupported_reasons()`:
      1. an `args` key with `-` in place of `_`, for example `use-torch-compile: true`: a reason;
      2. an abbreviation of the flag of a forced setting: a reason;
      3. for B: `gemm_quantization` `none` in both lists: no reason, although the parser converts the value to an
         object (instance_a_3_4.md: 3.4.3.1.1); `cross_attention_backend` in
         `expected_fields` and in no flag list: no reason; an `args` key `cross-attention-backend` with another backend than the cross-attention backend of B: a reason.
   3. `pre_build_support_facts()` and `support_facts()` with the registry of xDiT: a dense backend without a
      fallback (`sdpa_efficient`,
      [spec.py:30-37](../../../../xfuser/core/attention/backends/sdpa/spec.py#L30-L37)); a backend that declares a
      fallback (`cudnn`, [spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)); a
      backend with `Sparsity.H3`; a name in lower case and in upper case; `cross` set and not set; the cases of
      Q43.1 and Q43.2. A result of `Spec.unavailable()` that is not `None` is tested with a registry that the test
      installs with `registry.using()`
      ([registry.py:125-146](../../../../xfuser/core/attention/registry.py#L125-L146)). Reason: the result for a
      backend of xDiT depends on the installed packages and on the device, and the tests run on CPU (HL140).
   4. `InstanceB.pre_build_support_reasons()` and `InstanceB.support_reasons()` with `SupportFacts` objects that the
      test makes: a fallback; an `unavailable` text; both together; `sparsity="BSA"` with `fallback=None` and
      `unavailable=None`; and a backend without a reason. Each of these cases runs for `self_attention_backend` and for `cross_attention_backend`, with the other field `None`. If both backends have a reason, the result has the reasons of both. A field that is `None` gives no reason.
   5. The rank program with one rank and the fake runner, started as the tests of Step 28 start it, with the
      master address, the master port and the environment of E17.8. What a test asserts about CUDA calls in the
      rank follows the location of E42.1.1.7:
      1. a reason of the pre-build stage, for a forced setting with `-` in place of `_` in an `args` key, for
         `profile: true`, and for both together: one record `status=UNSUPPORTED` with all reasons joined by `; `,
         the exit code 1, no record `exception=`, no record `phase=loading`, and no call of the factory of the
         runner (su_harness_tests_new_file.md: 12);
      2. a reason of the post-build stage only: the same, and the factory ran. The test uses a factory of its own
         test module: a subclass of the fake runner of Step 22 whose constructor changes a field of `config` to a
         value that a condition of E42.2 rejects. `XDITTEST_RUNNER_FACTORY` names this factory, and the rank
         imports its module as the location of E01.1 says ([harness_tests.md](../harness_tests.md): 2.5.4 gives the form of the name). The test does not change the fake runner. Reason: the
         control of the faults of the fake runner is E46.1, and Step 47 implements it after Step 46;
      3. a supported configuration: no UNSUPPORTED record, and `finished=true`.
   6. Imports: the tests of Steps 24, 28 and 34 that import `harness.support` (no `torch`, no `xfuser`, no `pytest`),
      `harness.instance_rank` and `harness.instance_b` (no `torch`, no `xfuser`) in a separate interpreter pass with the
      code of this step (su_harness_tests_new_file.md: 17;
      instance_a_2_3.md: 2.3.3-2.3.4). If one of these tests does not exist, this step adds
      it.
   7. The test files of Steps 21, 24, 28, 30 and 34 pass with the code of this step. Reason: this step changes
      `xdit_runner.py`, `support.py`, `instance_rank.py` and `instance_b.py`. A test of these steps that fails
      shows a change of the behavior of an earlier step: the agent stops and reports it to the user
      (plan.md: 3.4.2).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_support.py <harness tests>/test_support_facts.py
      <harness tests>/test_support_rank.py`, with the packaging of Step 01. Then the test files of Steps 21, 24,
      28, 30 and 34 (item: 8.7).
   2. Checklist:
      1. the classes `BackendFacts` and `SupportFacts` are unchanged; the conditions, the predicates and the texts are those of the
         locations of the table of Step 42, and the answers to Q43.1 and Q43.2 are in the code;
      2. `support.py` imports nothing outside the standard library; `instance_b.py` has no lookup in the attention
         registry;
      3. each function returns all reasons; the rank writes one record for a stage, and no record `exception=`;
      4. the pre-build stage ends the rank before `build_runner()`;
      5. the facts functions read no private attribute of the runner;
      6. no test asserts a result that depends on the installed vendor packages or on a GPU, and the assertions
         about CUDA calls are those of the location of E42.1.1.7;
      7. the tests of item: 8.5 do not change the fake runner;
      8. the docstrings and the comments of item: 6.14 agree with the calls.
