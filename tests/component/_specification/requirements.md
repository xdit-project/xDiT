# Requirements and use cases of the component test harness

This document describes the use cases and the requirements for the xDiT component testing harness.

The document consists of 2 parts: this file is the main part. [requirements_appendix_a.md](requirements_appendix_a.md) file contains Appendix A; refer to it only when necessary.

## Use cases

**UC1. Check that a component works correctly.** A developer asks: "Does this component of this model
configuration work correctly?" The harness runs the component as production runs it (instance A) and as an
eager reference in potentially extended precision (instance B). It then compares the outputs against tolerances.
*Rationale:* some operations of xDiT diffusion models can be flaky (produce wrong numerics, or cause hangs or
crashes). Component-wise testing could help with QA of the implementation.

**UC2. Find flaky kernels.** A test shows a deviation beyond the tolerance, nondeterminism, a crash or a hang. The report names the instance and the case. At least for a deviation or nondeterminism, it also names the calls.

**UC3. Test the configurations of the CI benchmark files.** Tests run on selected components
of a model that is configured by an entry in a CI benchmark YAML file, or directly.
*Rationale:* the user specifies model configurations in the same way as the benchmark configurations.

**UC4. Cover many configurations of one model in one test module.**
*Rationale:* there are hundreds of configurations in total, and most of them are very similar.

**UC5. Test sub-components and selected calls.** Examples are a transformer block, an attention module, the
VAE decode method, and one specific call of a transformer.

**UC6. Tune tolerances over time.** A test reports its metrics in each run. The metrics history shows how the deviations change while the implementation changes.

**UC7. Run the tests again after failures.** By default, each run starts from the beginning and runs A and B again. On the user's request, a new run compares the stored data again, for example with new tolerances, and does not run A and B again. Also with such a request, after all cases pass, the next run starts from the beginning automatically. This behavior, however, can be modified if test functions executions on the same data without rerunning A and B is needed. The user is responsible for ensuring the dumped data from a fresh run is consistent with a rerun request (i.e. the fresh run executed successfully till the end, no relevant code or configuration affecting a fresh run has changed between reruns).

**UC8. Select single cases.** The user selects cases with pytest, for example with `-k` or a node ID. 

**UC9. Keep the tests valid while xDiT changes.**
*Rationale:* xDiT changes fast, and its components get new augmentations all the time. Hard-coded tests become
obsolete.

**UC10. Accept nondeterminism that is valid.** A fidelity check override flag of one test changes the result of nondeterminism in that test from a failure to a warning. The fidelity checks of all other tests stay active. B should have its own flag.
*Rationale:* some operations are validly nondeterministic. A model can have one nondeterministic component
among many, and that component must be testable. Instance B generally uses different kernels that might have
other determinism expectations.

**UC11. Later use cases.** Compiled mode, a reference at world size 1 (B1), several input sets, MI300X and other than this machine hardware, and benchmark and determinism scripts that use the foundation of the harness.

## Requirements

### High-level requirements

**HL10.** The harness tests individual components of xDiT diffusion models, for example a VAE, a transformer, a transformer block, an attention module, a text encoder, or a method such as the VAE decode. It uses exactly the configuration and the weights that the xDiT runner uses for a model configuration.
Version 1 of the harness only supports components that run on all ranks simultaneously. Rank-specific components support is the future work.

**HL15.** Support for pytest `-k` argument is limited. The user is responsible to not request a rerun (`--xdit_allow_rerun`, PI20) after they change `-k` value (including removing it) or node ID to a selection that wasn't covered by previous fresh run. The harness doesn't track scope of different runs and doesn't warn if certain promised behavior may not work correctly due to an incompatible value of `-k` in a new run/rerun.

**HL20.** The harness takes each component from the model that the xDiT runner builds. It does not extract, hard-code or build a component itself.
Tests for the harness itself are an exception from this requirement.
*Rationale:* the setup of a component depends on the model configuration. For example, the VAE of Wan2.2 can be the VAE of `diffusers`, a DistVAE, or something else. Also, xDiT changes fast (UC9).

**HL30.** The details of a configuration are private to the configuration: Ulysses, ring, classifier-free guidance, quantized GEMMs and others. The tests do not depend on them. The tests are generic, so that they can run every configuration.

**HL40.** The reference is the same xDiT component, built by the xDiT runner, run potentially
with an extended precision (fp32 by default). It is not a `diffusers` implementation.

**HL50.** One test answers one question: "Does this component, in this regime, with these inputs, work correctly?" A failed check belongs to one test, so only that test fails. A misattribution of failure due to a crash, a hang, or a difference of the "replay lists" between ranks (RL80) is an accepted limitation of version 1.

**HL60.** A test fails for a deviation beyond its tolerance, a crash, a hang, nondeterminism, or any other detectable issue. Nondeterminism that a fidelity check override flag accepts (UC10, IA50) gives a warning instead. "Flaky" includes a crash and a hang.

**HL70.** **Working tests first.** Test coverage has priority over correct reports, for example a correct call identifier. A wrong report is acceptable as a documented limitation, possibly with a corresponding future-work item. A deviation from some requirements that a working test needs is permitted with a due documentation.

**HL80.** **Traceability and debuggability.** Each rank executing a model or its components should save a structured log of all events and situations related to execution decisions and defined by this document.

**HL90.** Where possible, xDiT gets a refactor that makes components testable, instead of a hack around hidden
coupling. Examples: compile code only compiles, and the warmup is not part of the compile function.
In version 1, xDiT changes only where a few first tested configurations needs a change.

**HL100.** Tests and benchmarks are separate from the entry point on. Benchmark scripts and determinism-check scripts come later. They use the same foundation that the tests use to load and build a model and to get its components. Version 1 plans nothing for benchmarks, but it identifies the code that benchmarks will use.

**HL110.** One model load and initialization serves the tests of many, preferably all, components.
An N-rank process that loads and initializes a model, and dumps components execution data for testing later
is called "an instance". There are two instances: an instance A works with the model to test, and
an instance B works with the same model as A, but configured to perform computations in a higher
precision to obtain reference values to compare against.
*Rationale:* it may take several minutes to fully load and initialize a model, so we have to perform
test data acquisition in batches: one batch gathers data to test (A), and the other batch gather
reference data (B).

**HL120.** Multi-node model execution isn't supported, but single node multi-GPU is supported, hence a term "rank" is an alias to "local rank". A term "worker" is an alias to "local rank" too. An instance has N ranks with the numbers 0 to N-1. N is the number of processes that torchrun starts for the instance. The launcher starts torchrun as CI does with the `xdit` runner. The `num_gpus` field of the merged xDiT settings (TD30) is a positive `int` (not a `bool`) or `None`; `None` means that the field is not set, and every other value is an error. The launcher builds the arguments of `xdit` as CI does: `--nproc_per_node=<num_gpus>` if the field is set, then the flags of TD50. Then it does with them what `xdit` does ([cli.py:181-197](../../../xfuser/cli.py#L181-L197)): it takes the torchrun options `--nproc_per_node`, `--nnodes`, `--node_rank`, `--master_addr` and `--master_port` out of them and gives these options to torchrun. N is the value of `--nproc_per_node`, so an `args` key `nproc_per_node` overrides `num_gpus`, as in CI. If no argument sets `--nproc_per_node`, the launcher computes N with the launch rule of xDiT itself, the `get_nproc_per_node()` function of [cli.py:62-81](../../../xfuser/cli.py#L62-L81), and with no other formula. When an argument sets `--nproc_per_node`, N is `int()` of its last value. N must be at least 1, and a value that `int()` rejects, for example `auto` or `gpu`, is an error. `int()` of the value of `--nnodes` must be 1, and `int()` of the value of `--node_rank` must be 0. An error in the build of the arguments of `xdit`, in the steps of `xdit` or in these checks is an error of the launcher (TD140). An exit of the argument parser is such an error, also the exit with code 0 that `--help` causes. N is the same for A and B (IB10). Each rank reports N in its `started=true` record (RL30), and the launcher checks the reported values (RL10). The pytest part does not compute N: for it, also in rerun mode, N of an instance is the `world_size` value in the log of rank 0 of that instance. If this log does not exist or has no `world_size` value, the instance has no records for the pytest part. Every part of the harness takes the set of ranks from N and never infers it from the files that exist. For the pytest part, a rank log that does not exist is a log without records.
*Rationale for `num_gpus`:* CI gives it to the runner as `--nproc_per_node` ([run.py:544-545](../../../../.ci/run.py#L544-L545)), before the flags of `args`. The ranks do not get the torchrun options, because the parser of the xDiT runner does not know them. xDiT rejects an N that does not match the parallel degrees ([config.py:262-264](../../../xfuser/config/config.py#L262-L264)), so the harness has no check of its own.

**HL130.** The pytest prototype integration in [_prototypes/pytest_integration/](../_prototypes/pytest_integration/) shows how a set of tests can share two expensive processes, select single cases, show live output, and leave no processes behind. The harness takes the parts that fit and changes them as this document requires to adapt to the requirements. The prototype is an implementation hint, not a binding rule, but the final implementation must have no weaker child process handling guarantees and child process console output visibility, than the prototype.

**HL140.** The harness itself must have a test set, ensuring the harness adheres to the requirements. Most important tests are (not exhaustive list):
- random rank fails fidelity check, or crashes, or hangs - the tests must ensure the harness causes correct pytest outcomes in any of these events, for all cases of the configuration.
- whichever permutation of logged statues for cases and calls could appear in rank log files, they are correctly reflected by pytest outcomes

The tests of the harness run on CPU only, unless the tested behavior needs a GPU. On CPU, the steps that use the device (the device synchronizations of RL65 and RL100, and the CUDA random-number states of IA20 and RL100) do nothing.

**HL150.** Comparison of floating-point values should be guarded against `NaN`s that could make them produce wrong results. Separate checks for `NaN`s are needed where it matters; generally, there should be no `NaN`s anywhere.

**HL160.** Whenever the document talks about serializing data into JSON, JSON strict mode (`allow_nan=False`) must be used. Encoding non-finite floating-point values (`NaN`, `Infinity`, `-Infinity`) into predefined strings on write and converting those strings back to floating-point values on read applies only to float-typed fields that can hold non-finite values — specifically metric value fields in the metrics file (TM70) — never to string fields or to JSON files without non-finite floats (such as rank logs, rank inputs, or xDiT settings JSON). For such float-typed fields:

```py
import json, math

def encode_float(x: float):
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("Infinity" if x > 0 else "-Infinity")
    return x

def decode_float(x):
    if isinstance(x, str):
        if x == "NaN":
            return float("nan")
        if x == "Infinity":
            return float("inf")
        if x == "-Infinity":
            return float("-inf")
    return x

line = json.dumps(record, allow_nan=False)  # allow_nan=False is a guard
```

#### Statuses

**HLS10.** A component path in the list of components to test for a configuration (TD10) identifies a single component, for which a test case is created, and the component must be executed (called by the model) at least once during a model/pipeline execution. Statues are written in CAPITAL_LETTERS and carry information necessary for proper conversion of behavior observed during an attempt to run instances into pytest outcomes, while giving a user enough information for debugging.

**HLS15.** Statuses are the nodes of exactly one directed acyclic graph. The graph describes how the knowledge about a call, a case, or an instance grows. HLS17 is the normative list of the statuses and of the permitted transitions. A status has one of three scopes:
1. a component call on a rank: ABOUT_TO_START, DUMPED, UNSUPPORTED, CALL_EXCEPTION, CASE_CALLS_MISMATCH, CALL_A_NOT_FOUND (in B only), CALL_A_NOT_APPROPRIATE (in B only), PRE_FIDELITY, FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION, PRE_REPLAY, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED, REPLAYED, and CRASHED or HANGED if the instance ended while the call was open (HLS16);
2. a case on a rank: UNRESOLVABLE_PATH, NOT_REACHED, FAILED_TO_START, UNSUPPORTED;
3. an instance, as one rank log shows it: UNSUPPORTED, CRASHED, HANGED. An instance-level status says only that the event happened. It never attributes the event to a case or a call, and it never gives a pytest outcome by itself. It is the reason for the case statuses that the launcher derives from it (TD120).

**TODO for an agent:** ALWAYS verify consistency of HLS15 with the other parts of the document!

**HLS16.** The last status of a call in a rank log puts the call into exactly one class:
1. *open*: ABOUT_TO_START, PRE_FIDELITY, PRE_REPLAY. The component can be executing.
2. *settled*: no step of the call is due. In A and in B: UNSUPPORTED, CALL_EXCEPTION, CASE_CALLS_MISMATCH, CRASHED, HANGED. In A only: FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION. In B only: CALL_A_NOT_FOUND, CALL_A_NOT_APPROPRIATE, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED, REPLAYED.
3. *pending*: every other last status, that is DUMPED in A and in B, and FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED or FIDELITY_EXCEPTION in B. A step of the call is due and has not started.

*Rationale for separate failure statuses of the fidelity check and of the replay of A's inputs:* in B, the replay of A's inputs follows the fidelity check also when the fidelity check fails (RL90). One status for the failures of both stages would make a cycle in the graph (HLS15), and its class would depend on the previous status.

**HLS17.** The table below is the normative list of the statuses and of the permitted transitions. "Previous" is the last status of the same call, or the records of the same case, before the new record. "Class" is the HLS16 class.

| # | Status | Scope | Writer | Written when | Previous | Class | Contribution to the outcome of the case |
|---|---|---|---|---|---|---|---|
| 1 | ABOUT_TO_START | call | rank | phase=run, the hook fires (RL60.1) | none | open | Cannot be the last status after TD120. If it is, the case cannot pass |
| 2 | DUMPED | call | rank | phase=run, inputs and outputs are saved (RL60.5) | ABOUT_TO_START | pending | Counts for TD115 and PM20. As the last status: the case cannot pass; row 21, or a CRASHED or HANGED call of the same case on the rank (rows 16 and 17), gives the reason |
| 3 | UNSUPPORTED | call | rank | The rank cannot dump the inputs of the call (RL60.2, before the call) or its outputs (RL60.4, after the call). The rank writes the record when the call returns. If the call raises an exception, row 4 applies instead | ABOUT_TO_START | settled | The case cannot pass |
| 4 | CALL_EXCEPTION | call | rank | phase=run, the call raised an exception (RL60, RL65.1) | ABOUT_TO_START | settled | The case cannot pass |
| 5 | PRE_FIDELITY | call | rank | Fidelity stage (RL100 step 1) | DUMPED | open | As row 1 |
| 6 | FIDELITY_PASSED | call | rank | RL100 step 6 | PRE_FIDELITY | A: settled, B: pending | As the last status in A: does not cause a failure from A. As the last status in B: the case cannot pass, because the replay of A's inputs is missing; row 21, or a CRASHED or HANGED call of the same case on the rank (rows 16 and 17), gives the reason |
| 7 | FIDELITY_FAILED | call | rank | RL100 step 6 | PRE_FIDELITY | A: settled, B: pending | If the fidelity check override flag of the instance is not set (IA50): the case cannot pass (IA60), in A and in B, also when REPLAYED follows in B. If the flag is set: this status does not cause a failure by itself, and the case fixture issues a PM80 warning; as the last status in B, it contributes as row 6 |
| 8 | FIDELITY_READ_FAILED | call | rank | Fidelity stage, the rank cannot read the data of the call (RL100 step 2) | PRE_FIDELITY | A: settled, B: pending | The case cannot pass, also when the fidelity check override flag of the instance is set (IA50) |
| 9 | FIDELITY_EXCEPTION | call | rank | Fidelity stage, the call raised an exception (RL100 step 4, RL65.1) | PRE_FIDELITY | A: settled, B: pending | As row 8 |
| 10 | PRE_REPLAY | call | rank of B | Replay of A's inputs (RL100 step 1) | FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION | open | As row 1 |
| 11 | REPLAY_READ_FAILED | call | rank of B | Replay of A's inputs, the rank cannot read the data of the call (RL100 step 2) | PRE_REPLAY | settled | The case cannot pass |
| 12 | REPLAY_CAST_FAILED | call | rank of B | Replay of A's inputs, the cast of the inputs to the reference dtype raised an exception (RL100 step 2) | PRE_REPLAY | settled | The case cannot pass |
| 13 | REPLAY_EXCEPTION | call | rank of B | Replay of A's inputs, the call raised an exception (RL100 step 4, RL65.1) | PRE_REPLAY | settled | The case cannot pass |
| 14 | REPLAY_WRITE_FAILED | call | rank of B | Replay of A's inputs, the rank cannot save the outputs of the call (RL100 step 4) | PRE_REPLAY | settled | The case cannot pass |
| 15 | REPLAYED | call | rank of B | RL100 step 7 | PRE_REPLAY | settled | As the last status in B: does not cause a failure from B, if the call has FIDELITY_PASSED, or has FIDELITY_FAILED and the fidelity check override flag of B is set (PM40) |
| 16 | CRASHED | call | launcher | TD120.2.2, the instance crashed | ABOUT_TO_START, PRE_FIDELITY, PRE_REPLAY | settled | The case cannot pass |
| 17 | HANGED | call | launcher | TD120.2.2, the launcher killed the instance for a missed deadline | as row 16 | settled | The case cannot pass |
| 18 | UNRESOLVABLE_PATH | case | rank | Start of phase=run, path resolution (RL60, CP15, CP80.5, CP120, CP140) | none | - | The case has no call on this rank, so the case cannot pass |
| 19 | NOT_REACHED | case | rank | The pipeline run ended and the case had no call (RL80) | none | - | As row 18 |
| 20 | CASE_CALLS_MISMATCH | call | rank | phase=after_run, list comparison (RL80) | DUMPED | settled | The case cannot pass |
| 21 | FAILED_TO_START | case | launcher | TD120.2.3 | no record, or call records | - | The case cannot pass |
| 22 | UNSUPPORTED | case | launcher, in all rank logs | TD120.1 | none | - | The case cannot pass |
| 23 | UNSUPPORTED | instance | rank | phase=initialization (RL40) | - | - | None directly. Cause of row 22 |
| 24 | CRASHED | instance | launcher, in all rank logs | TD120.2.1 | - | - | None directly. Reason for rows 16 and 21 |
| 25 | HANGED | instance | launcher, in all rank logs | TD120.2.1 | - | - | None directly. Reason for rows 17 and 21 |
| 26 | CALL_A_NOT_FOUND | call | rank of B | phase=after_run, the call has DUMPED in A, but has no record in B (RL80) | none; the case has no case-level status | settled | The case cannot pass |
| 27 | CALL_A_NOT_APPROPRIATE | call | rank of B | phase=replay, when the fidelity check of the call ends: the call is in the final replay list of B, but not in the list of A's calls, because on some rank of A it has no DUMPED record or has a CASE_CALLS_MISMATCH record (RL80, RL100) | FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION | settled | The case cannot pass (IB10.6) |

The last column says only what a status contributes. PM10-PM50 give the outcome of a case from all ranks of A and B and from the tolerance checks. "The case cannot pass" means failed (PM50), or error where PM20 applies. A record sequence that the table does not permit is a harness defect, and PM50 makes such a case fail.

**HLS20.** This document follows a convention: if a certain status X has _A or _B suffix, that only means that status X applies to a rank of instance A or B correspondingly. There are no distinct statuses X_A or X_B, there's only a status X and a rank of instance A or B on which it appears. It's always known to which instance a rank belongs, so instance specific statuses aren't generally needed. The A in CALL_A_NOT_FOUND (HLS17 row 26) and in CALL_A_NOT_APPROPRIATE (HLS17 row 27) is not this suffix and not an instance marker: both statuses appear only in the logs of B. CALL_A_NOT_FOUND says that a rank of B did not make a call that the rank of A dumped. CALL_A_NOT_APPROPRIATE says that a call of the final replay list of B cannot be replayed with A's inputs because on some rank of A it has no DUMPED record or has a CASE_CALLS_MISMATCH record.

**HLS30.** Status is written to the rank's log file immediately when it happens as `status=X` record (the record should have other fields providing additional information). In the rank's log, a `status=` record has one of three scopes. With `case=` and `call=`, the status applies to that call of that case. With `case=` and without `call=`, it applies to the case. Without `case=`, it applies to the instance (HLS15.3). A `call=` field without a `case=` field is an error. It's an error to have a `case=` field without `status=` or `pass=` fields (PI30), or `case=` and `call=` fields without `status=`.

**HLS40.** When the harness processes data obtained from instances A and B, it loads individual case data
from each of the instances and by aggregating statuses from all ranks decides how it's going
to handle case testing. During that, rank statuses might trigger standard pytest
states: error (an exception is thrown from setup/teardown or fixture code),
failure (an exception is thrown from a test function), test skip or test pass. If an exception
is raised, it's message contain all important information to explain the reason for that.

### Tests definition

**TD10.** The definition is in Python. One call of the configuration decorator on a test class defines one configuration: its xDiT settings, its list of components to test, the tolerances for each output of each component, special parameters of B instance, per component path fidelity check override flags of A and B (IA50), deadlines and other things the requirements mandate to be user-overridable. The decorator gives the class the configuration fixture and the case fixture (TD40), the test function of the cases, and the `pytest_generate_tests()` hook (PI60.1).
Each entry (a component path) of the list of components defines a separate test case, selectable with `-k` pytest parameter. Each configuration is a separate class with a separate decorator call. The class name starts with `Test`, because by default pytest collects only such classes. The class name is a second name of the configuration: pytest node IDs contain it (PI50), and everything else uses the configuration name (TD60).

**TD20.** The xDiT settings usually come from an entry of a CI benchmark YAML file. The `yaml_path` configuration (TD10) parameter defines path to the file (in the same format as the benchmark configurations; relative path is resolved from `os.getcwd()`), and the `entry` field defines name of the entry in the file. There's a helper that reads an entry from a file.  If both `yaml_path` and `entry` are `None` (default), helper returns an empty dictionary. If `yaml_path` can be read and it has an entry with `name` field equal to the `entry`, - the helper returns the read dictionary of xDiT settings. Otherwise the helper raise an exception.

**TD30.** Test configuration call (TD10) can override every field of the xDiT settings, and overrides can be sufficient to define these settings alone, without a YAML file. `overrides` is a dictionary with the structure of a YAML entry. The permitted fields are only those of the `Experiment` class of CI; other fields are an error. After the helper of TD20 returns a dictionary read from `yaml_path` and `entry`, the `overrides` is used to override some fields: `args` key is a dictionary and it is merged key by key: if a key's value is `None`, the key is remove from final dictionary, otherwise its value replaces the value in the final xDiT settings dictionary. Similarly, other fields replace the value of the entry, and `None` removes the field.

**TD40.** The resulting xDiT settings dictionary of TD30 apply both to A and to B. Each configuration has its own configuration fixture, a class-scoped fixture of the configuration class (TD10). It applies instance-specific overrides (TD90, IB10, IB70) to the xDiT settings, launches instances A and B, and processes results. Then, for each case, the case fixture (a function-scoped fixture of the class) and the test function of the case run. The configuration fixture gives its results to the case fixtures through its return value.
*Rationale:* pytest makes a new instance of the class for each test, so values on `self` are not shared between tests, and class attributes keep the data of a configuration in memory after its tests end.

**TD50.** After the configuration fixture (TD40) prepares instance-specific xDiT settings, it passes them to the launcher of the instance (TD110). The launcher uses these settings to build the command-line flags as CI does, puts the option `--nproc_per_node` of HL120 before them if `num_gpus` is set, and gives the torchrun options among these arguments to torchrun (HL120). Each rank parses the other flags with the parser of the xDiT runner.

*Rationale:* the xDiT parser applies its defaults and conversions, for example to `gemm_quantization: low=fp4,high=fp6`, so it must not be skipped.

**TD60.** The configuration call has no explicit `name` parameter. The configuration name is the `name` field of the merged xDiT settings (TD30). Hence, if `yaml_path` and `entry` aren't used (i.e. have default `None` value), the `overrides` parameter must have a valid `name` value. The `name` value of the merged xDiT settings (TD30) becomes the configuration name. The configuration name is the name of the configuration's subdirectory in `--xdit_data_dir` and in `--xdit_metrics_dir` (FD20), and the first part of the names of the configuration's test cases (PI50). By convention, a configuration name also let identify the xDiT model to which it applies.

**TD70.** Configuration names are unique. The harness raises an error for two configurations with the same name. The check runs during collection, and it also covers the configurations that `-k` deselects. Two configuration classes with the same name in one test module are also an error, and so is a configuration class that pytest collects in a module other than the module that defines it, for example after an import. These checks also run during collection. A separate check in the configuration fixture stops a configuration that starts a second time in one session. Unique names across sessions are the responsibility of the user.
*Rationale:* Python keeps only the last of two classes with the same name in a module, so the first configuration would disappear without an error. pytest collects an imported class again, so its instances would run a second time.

**TD75.** During the test session, tests of the same configuration write files (data files with dumped data and rank log files) to the configuration's subdirectory of `--xdit_data_dir` (FD20). This directory may persist between tests execution sessions (see PI10). Rank log files naming is described in RL10. Data files have basenames according to the `<instance>_<rank>_<call_part>_<content_id>` scheme, where:
1. `<instance>` is `A` for instance A, or `B` otherwise;
2. `<rank>` is the LOCAL_RANK value of the rank that writes the file, in decimal without leading zeros;
3. `<call_part>` is the call identifier (CP100) encoded for file names (FD40);
4. `<content_id>` uniquely identifies the content of the file among all files that a rank writes for one call identifier, and includes the file extension. It contains only `[a-zA-Z0-9.-]` symbols (no `_`). The exact set of content identifiers depends on the implementation (for example, one file with all inputs/outputs, or many standalone files); it must be consistent and documented.

`<instance>`, `<rank>` and `<content_id>` contain no `_`, so the first two `_` and the last `_` of a basename split it into its parts in exactly one way, also when `<call_part>` contains `_`. `data_file_name()` and `parse_data_file_name()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) implement this scheme.

**TD80.** A configuration name contains only `[a-zA-Z0-9_.-]` symbols, i.e. ASCII letters, digits, `_`, `.` and `-`, and has at most 200 characters. An empty name, the names `.` and `..`, and names that start with `.` or `-` are errors. The harness checks the names during collection, together with the TD70 check (`check_config_name()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases)).
*Rationale:* such a name is a valid directory name (FD20) and a valid part of a `-k` identifier (PI50) without any encoding.

**TD85.** The `--ff` and `--nf` options of pytest, `pytest-xdist` and random-order pytest plugins are not supported.
*Rationale:* the configuration fixture (TD40) runs once only if the selected cases of its class run one after another: pytest tears down a class-scoped fixture when the next test is in another class, and sets it up again for a later test of the class. The default order of pytest keeps the cases of a class together. `--ff` and `--nf` move some tests to the front. These options and plugins can interleave the cases of different classes, and then pytest sets up the configuration fixture again (TD70 stops it). A parametrization of the test function of a configuration class (TD10) other than the one of PI50 can have the same effect: pytest groups the tests by the values of parameters with module, package or session scope, which interleaves the classes, and it sets up the configuration fixture once for each value of a class-scoped parameter that the fixture uses. PI50 excludes such parametrizations.

**TD90.** The harness forces these settings in A and B: no warmup calls, one execution ("iteration" in terms of xDiT runner), and `use_torch_compile` off.

**TD100.** Deadlines have default values, and a configuration (TD10) can override them. The defaults are:
1. A: 5 minutes for the `phase=loading` (RL50), 10 minutes for the `phase=run`, 2 minutes for `phase=after_run` (RL60-RL80), 2 minutes for `phase=cleanup` (RL125).
2. B: 10 minutes for the `phase=loading` (RL50), 20 minutes for the `phase=run`, 2 minutes for `phase=after_run` (RL60-RL80), 2 minutes for `phase=cleanup` (RL125).
3. each individual call as measured between the call's starting status (ABOUT_TO_START for RL60; PRE_FIDELITY or PRE_REPLAY for RL100) and ending status (DUMPED, UNSUPPORTED or CALL_EXCEPTION for RL60; FIDELITY_FAILED, FIDELITY_PASSED, REPLAYED, or a failure status of RL100): 2 minutes in A and 4 minutes in B. It's a limitation of version 1 that these timeouts include file operations.
4. while no deadline of items 1-3 applies (for example in `phase=initialization`, in `phase=replay` between the call intervals of item 3, before the first `phase=` record, and so on): 5 (for A) or 10 (for B) minutes since the last record in the log file. Before the log file is created by the rank, launcher uses a timestamp of the instance start moment as the timestamp of the last record.

A phase deadline of items 1 and 2 ends at the next `phase=` record or at `finished=true`. After `finished=true`, only item 4 applies.

**TD110.** **Deadlines enforcement.** For the cases of the configuration that pytest selected to run (with `-k`, a node ID, or another pytest selection; without a selection, all cases), the configuration fixture (TD40) runs each instance sequentially (TD115) using a supplementary launcher process that actually launches the instance with torchrun. The launcher takes care of deadlines, child processes cleanup and statuses of instance's case in some cases. Each rank of the instance writes its deadline -related progress and timestamps to a certain rank-specific log file known to the launcher. The launcher then periodically reads these files and uses progress records and timestamps to enforce deadlines. A missed deadline leads to a warning message and killing the instance and all its descendant processes.

**TD115.** The configuration fixture first launches instance A with the launcher. If at least one call on any rank of A reached `status=DUMPED`, the fixture then runs instance B for the same test cases that A used.

**TD120.** Only the launcher knows of a missed deadline, a crash, or another premature exit. After the instance ends, for whatever reason, the launcher reads all rank logs and appends records as follows. It never appends a status to a call that is not open, so each call that already ran keeps its status.
1. *Unsupported instance:* at least one rank log has the instance-level record `status=UNSUPPORTED` (RL40). The launcher appends `status=UNSUPPORTED case=<case_id> reason=<the same reason>` for each case of the instance to each rank log, and nothing else.
2. *Crash or hang:* the instance ended in another abnormal way. The status X is HANGED if the launcher killed the instance for a missed deadline (TD110), and CRASHED otherwise. To each rank log the launcher appends:
   1. the instance-level record `status=X reason=<why>`. For HANGED the reason names the missed deadline of TD100. For CRASHED it gives the exit code or the signal;
   2. `status=X case=<case_id> call=<call_id>` for each open call (HLS16). Several calls can be open, because listed components can be nested;
   3. `status=FAILED_TO_START case=<case_id>` for each case of the instance that (a) has no NOT_REACHED or UNRESOLVABLE_PATH record, (b) has no call with CRASHED or HANGED, and (c) has no call record, or has at least one pending call (HLS16).
3. *Normal end:* each of the N rank logs has `finished=true`. The launcher then appends nothing. After a rank writes `finished=true`, its exit code and a kill by the launcher (TD100.4) are not a crash or a hang of the instance, and the instance still ended normally.

**TD125.** *Sanity check* The launcher knows which cases the instance should run, so after completing the above it validates that each case is mentioned at least once in the log of each of the N ranks (HL120). It's a harness bug if the launcher detects cases that are still absent.

**TD130.** At the launcher start, if `HSA_DISABLE_COREDUMP_ON_EXCEPTION` environment variable isn't defined for the launcher process, it must set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` for self and all child processes it runs. For instance B only (to reduce memory pressure), if none of `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` environment variables are defined, the launcher sets `PYTORCH_ALLOC_CONF=expandable_segments:True` for self and all child processes it runs.

**TD140.** The launcher exits with 0 when it worked; the detailed statuses and other run information go through rank log files. A nonzero launcher exit means that the launcher failed, detected pre-existing rank log files for the instance in the configuration directory before starting torchrun (RL10), or rejected the arguments of the instance (HL120), and not enough data for tests exists, so every case of the configuration fails triggering a pytest error. The launcher prints the reason of a nonzero exit to stderr, and the message of this pytest error includes the reason.

**TD150.** After the launcher finished with running instance B (no matter if B ended properly, or crashed, or hanged), it also implements that same cleanup as RL120: for each call on each rank of B that reached status=DUMPED, the launcher deletes data files produced by the DUMPED status.

**TD200.** Configurations with step caching, per-step stateful schedules or permutations (such as hybrid schedules, `solattn_beta_schedule`, and sparse-attention head balancing), or the profiler (`profile`) aren't supported. The ranks check this after xDiT arguments parser completes and applies all its defaults, and writes an instance-level record `status=UNSUPPORTED reason=<what is not supported>`, if found. A configuration that the build of the xDiT runner rejects before this check ends as a crash (IA80). The user is responsible for it.

### Tolerances and metrics

**TM10.** Each output of each component path on a rank of instance A is compared to that of instance B taken as a reference (see "Instance A" and "Instance B" below; ranks are matched by their LOCAL_RANK value, reflect in rank log file names). Two comparison metrics are computed and asserted:
1. maximum absolute deviation (requires absolute tolerance value, default is `1e-10`) and
2. the relative L2 deviation (requires relative tolerance value, default is `1e-10`), relative to B. Zero in the denominator gives metric value of zero if the nominator is also zero, otherwise Inf.

For tensors, the cosine similarity is also computed but reported without an assertion. Int, bool, string or None values compared exactly. A Python float is compared as a 0-dimensional floating-point tensor.

**TM20.** Each output of each component path must be named in the configuration, and may have
a tolerance override. An output of a component that doesn't have a set name is an error, so
is a name that is not an output. The test function checks the names for each call when it loads the outputs of A and of B. A mismatch fails the test (PM50). The message lists, for each call, the outputs without a name and the names without an output. The check runs in pytest, so it has no status.
*Rationale:* there must be a guarantee that the test itself has no mistake and that it tests each output.

**TM30.** The metrics are computed on the CPU in float64, separately for each rank and call. The test always
reports its metric values, also when it passes.

**TM35.** Outputs structure must be the same on A and B. Different output structure, or NaNs or Infs in any of A or B trigger the test case failure.

**TM40.** Output names use the path notation relative to the return value: `[0]` for an item of a tuple or a list, `.name` for
an attribute, `["key"]` for the item of a mapping with the string key `key`, and an empty name for a return value that is a leaf (TM10), for example a bare tensor. In `["key"]`, the key is written as `json.dumps(key)` with its default arguments writes it, so each string key has exactly one name, for example `["sample"]`. Nested containers flatten to their leaves, and the name of a leaf joins the parts, for example `[0]["sample"]`. A mapping with a key that is not a string has no output names, so a call with such an output is UNSUPPORTED (RL60). Only dataclass instances that are not mappings have attribute names: one `.name` for each field of `dataclasses.fields()`, in that order. Any object that is not a leaf of TM10, a tuple, a list, a mapping or such a dataclass instance makes the call UNSUPPORTED (RL60).

**TM50.** The proposed way to specify a list of component paths, outputs and tolerances, to a configuration call (TD10) is as a python dictionary where keys are components paths and values are dictionaries mapping component output names to a named tuple (abs, rel) of tolerance overrides to apply.

**TM60.** For all calls of each test case, all computed metrics, thresholds and comparison results are logged to a permanent structured log file called "a metrics file". The file is meant to preserve a history of values and comparisons obtained for the test case calls and the harness never deletes that file; only creates it if absent and appends a record to it. Each record stores all information from a single test function run that was able to compute at least one metric value. The metrics file isn't updated otherwise.

**TM70.** Each metrics file record has these fields:
1. a UTC timestamp field with value in ISO 8601 `YYYY-MM-DDThh:mm:ssZ` format, and a schema version number.
2. the xDiT commit, and whether the working tree had uncommitted changes; For reruns, the user is responsible to ensure the commit corresponds to the version that created data on which the rerun worked.
3. the GPU architecture;
4. run mode (fresh, or rerun)
5. list of calls made, where each element (a call) has:
   1. a call identifier
   2. a dictionary mapping `<instance><rank_id>` (where `<instance>` is the usual A or B, and the `<rank_id>` is the usual decimal rank number) to a flag is fidelity check passed
   3. list of outputs, where each element (an output) has:
      1. output name
      2. metrics dictionary mapping a metric name to:
         - a dictionary that maps rank id to a metric value (if the metric doesn't have tolerance assigned, such as cosine similarity)
         - a tuple of tolerance value and a dictionary that maps rank id to a tuple of metric value and a flag if it is below the tolerance (if the metric has tolerance)

### Components, paths and calls

**CP10.** The harness tests only components mentioned in an explicit list of component path strings. Each path string defines a component to test and is the path from the runner model object to the callable component or a method. Only the listed components are captured. A listed component must run at least once during pipeline run. A callable component/element is a Python object `obj` such that `True == callable(obj)` (the implementation must use this test). Note that an object whose type has no `__call__` but that has a `forward` attribute isn't considered callable even if PyTorch might use it in a forward pass. Use a path that includes `.forward` as the last element to hook the method itself.

**CP15.** **Calls.** A call of a tracked callable element follows one of two rules:
1. *Object rule:* a call is an invocation `obj(...)` of the object of the element, through any reference. For example, for an `nn.Module` `m`, a direct call `m.forward(...)` is not a call of `m`. A path whose last element is `forward` captures such calls (CP10).
2. *Attribute rule:* a call is a call that reads the attribute of the element on its owner object, for example `vae.decode(...)`. The owner object is `obj.__self__` for a bound method `obj`, the runner model object for the first element, and otherwise the object of the element that precedes it in the path. A call through a reference that code saved earlier, or through the class (for example `Cls.forward(self, ...)`), is not a call of the element.

The object rule applies whenever the harness can intercept every invocation of the object (CP85.1 and CP85.2). Otherwise the attribute rule applies, for example to plain functions, bound methods, builtin functions and `functools.partial` objects. The attribute rule needs an attribute read as the last step of the element, so it does not apply to an element that ends with an index, for example `funcs[0]`. It also does not apply if the owner object refuses the assignment of the wrapper (CP85.3), or if a read of the attribute on the object that precedes the element in the path (the runner model object for the first element) then does not return the wrapper. A path that has a tracked callable element to which neither rule applies is a path error (CP140). The rank tests this during the path checks (RL60): for CP85.2 and CP85.3, it tries the change and undoes it at once, so that only the elements of the paths without a path error get an interception.
*Rationale for the attribute rule:* the harness cannot intercept every invocation of an object of these kinds, because their classes cannot be changed and they have no hook API. It can intercept only the calls that read the object from the attribute.
*Rationale for calls through the class:* to intercept them, the harness would have to patch the function on the class. That changes the behavior of all instances of the class, and the result is generally unpredictable.
*Rationale for the read through the path:* if the read through the path does not return the wrapper, the wrapper is not where the path leads, and calls that read the attribute as the path names it do not reach the wrapper. A read on the owner object cannot show this: for a bound method whose `__self__` is a class, it returns the wrapper that replaced the method on the class; for a bound method that code stored under another name or on another object than its `__self__`, it returns the wrapper from an attribute that no call reads.

**CP20.** The list is known before the run. The harness makes the test cases from the list only (without a
model) and list's items (component paths) serve as test case identifiers, so there is an exact 1-to-1 relationship between a component path and a test case.

**CP30.** Component path syntax: dots separate the path elements, and `[i]` indexes a container, for example `pipe.transformer.blocks[0].attn1` and `pipe.transformer.blocks[-1]`. A path has no leading dot. A name is a `str` for which `str.isidentifier()` is true and that is in NFKC form (`unicodedata.is_normalized("NFKC", name)`). The text in brackets is not empty, and each of its characters is `-` or a character `c` for which `("_" + c).isidentifier()` is true, for example `[0]`, `[-1]` and `[2-1]`. `[key]` selects an item of an `nn.ModuleDict`. An element is a name with all its indexes, for example `blocks[0]`. A container that an index selects from is not an element, so it has no counter and no call number.
*Rationale for the NFKC form:* Python converts each identifier in source code to the NFKC form, and `getattr` does not convert its argument, so a name in another form cannot reach an attribute that source code defines. The keys of an `nn.ModuleDict` are strings, which Python does not convert, so the text in brackets has no such rule.

**CP40.** The first element names an attribute of the runner model object, for example `pipe`, `second_pipe` or
`refiner_pipe`. The harness does not check that the attribute holds a pipeline. An attribute that holds `None`
is a path error.

**CP50.** A call number follows the element after a colon, for example `pipe.transformer:3.blocks[0]:3`. A path without a call number selects all calls, and its one case checks every call. The case fails if one call fails, and the message names the failing calls. A path whose last element is non-callable is a path error (CP140). A path that puts a call number on a non-callable element is a path error.

**CP60.** Call numbers are not negative. The call number 0 is valid: the counter of an element is 0 while the element was not called since the last call of its nearest tracked ancestor (CP80.3). For example, `pipe.vae:0.decode` selects the `decode` calls made while the counter of `vae` is 0. A call number 0 on the last element of a path never matches, because the counter is incremented before the check (CP80.2). It is an error during collection.
*Rationale for non-negative call numbers:* then the harness can save the tensors of a call at once.

**CP70.** A path only tells how to reach the component. It does not describe the call stack, and the harness
never uses it to recover the call stack. Each path addresses only one component: the component that the path
reaches with its call numbers stripped. Call numbers only select calls of that component.

**CP80.** Each callable element of each listed path gets one global (i.e. same for different
component paths) call counter and a set of references to counters of direct callable descendants
(i.e. callable components that directly follow the element in any
path without a path error, ignoring non-callable components in between). The harness knows at path resolution which elements
are callable and what their path descendants are.
1. The counter is 0 before the pipeline starts and can only be modified during pipeline run (replays are excluded).
2. The element call handler first increments the counter, then walks over its own direct descendant set and
   invokes "reset_counter()" for each of the descendants. Upon getting a "reset_counter()" request, a counter
   sets own call number to 0 and invokes "reset_counter()" on each of counters of its own descendants, so
   counter resetting propagates to each indirect descendant of the original element that started the reset
   chain. Once all descendant counters reset, i.e. counter reset chain finishes, the element makes all other
   checks, for example whether to save the call.
3. So the first call has the number 1. A counter value of 0 means that the element was never called
   since the last call of its parent in some path that was called chronologically the last.
4. Every call (CP15) of the element counts, whatever code makes it.
5. Each tracked element has one parent: the nearest tracked callable element before it in a path, or none if no element before it in the path is callable, for example for the first element. The rank checks the paths of the cases that it runs (RL60) in the order of the list (TM50), after the checks of CP15, CP30-CP50 and CP140 and before the check of CP120. The first path that contains an element (CP85.4) fixes its parent, also if CP120 later gives that path a path error. A path with a path error of this check fixes no parent. A later path that contains the element with another parent is a path error (CP140). The reason names the element and the earlier path, and says that another configuration can test the path. A path error of CP15, CP30-CP50 or CP140 of an earlier path can thus change which later path is valid, also differently in A and in B; the affected cases then fail (CP140, IB10.6). This is a limitation of version 1.
   *Rationale:* with one parent for each element, a call of an element resets only counters that follow it on the same paths. The counters along a path thus only grow in lexicographic order, and each call identifier is unique (CP100). With two parents, a call outside a path could reset a counter of the path, and a later call would repeat a call identifier.

**CP85.** **Interception of calls.** After the path checks at the start of phase=run (RL60), the rank intercepts the calls (CP15) of each tracked element of the paths without a path error. It ignores the calls of the replays (CP80.1).
1. An `nn.Module` object (object rule): a forward pre-hook registered with `prepend=True, with_kwargs=True`, and a forward hook registered with `with_kwargs=True, always_call=True`.
   1. The pre-hook thus runs before the pre-hooks that were registered earlier, and saves the inputs as the caller passed them.
   2. The pre-hook stores the exception that `sys.exc_info()` returns at that time, usually none. When the call raises, torch calls the forward hook without the exception object, inside an `except` block. The forward hook thus decides that the call raised only if `sys.exc_info()` returns another exception than the stored one, because code can also call a module while it handles another exception.
   3. When the call raised, the forward hook must not raise, because torch turns an exception of the hook into a warning. When the call returned, the forward hook raises the exception of the device synchronization again, if there is one (RL60, RL65.1).
2. Another object to which the object rule applies, for example a pipeline or an attention processor: the rank sets the class of this one object to a subclass of its class (`obj.__class__ = <subclass>`).
   1. The subclass overrides only `__call__`. The override keeps the signature of the original `__call__` for `inspect.signature`, for example with `functools.wraps`.
   2. The subclass has the `__name__`, `__qualname__` and `__module__` of the original class, defines `__slots__ = ()` so that its instances keep the memory layout of the original class, and is made once for each original class.
   3. If the assignment fails, the object rule does not apply to the object (CP15).
3. An object to which the attribute rule applies: the rank replaces the attribute of the owner object (CP15) with a wrapper that calls the original value. The wrapper keeps the signature of the original value for `inspect.signature`, for example with `functools.wraps`. The rank writes the wrapper only into the instance dictionary of the owner object (`vars(owner)`). The owner object refuses the assignment (CP15) if it has no instance dictionary, or if its class defines the attribute with `__set__` or `__delete__`, for example as a property or a slot.
   *Rationale:* the test of CP15 must undo its change exactly. An assignment to a property or a slot runs code of the class or bypasses the instance dictionary, and the undo can then lose the original value or raise.
4. The identity of an element is its interception point: the object for items 1 and 2, and the pair of the owner object and the attribute name for item 3. Paths that reach the same identity reach the same element, with one counter (CP80), and the same component (CP120). The rank keys its tables by `id()` of the object or of the owner, and keeps a strong reference to that object in the same table entry, so that the number cannot be reused. It does not use the object as a key, because a class can override `__hash__` and `__eq__`.
5. A replay (RL100) calls `m(...)` for item 1, `obj(...)` for item 2, and the original value that the wrapper calls for item 3.
6. For each intercepted element, the rank writes one record to its rank log: `call_rule=<object|attribute> mechanism=<hooks|class_swap|attribute_wrapper> element=<element> cases=<case identifiers>`, where `<element>` is the path up to the element, without call numbers, in the first path without a path error that contains it. The record has no `case=` field (HLS30), because one element can serve several cases. Rank 0 also prints this information to the console.

*Rationale:* item 1 uses the public API of torch and does not change the type of the object. A pre-hook can replace the arguments, and the replay `m(...)` runs the pre-hooks again, so the inputs must be saved before them. Item 2 is the only way to intercept every invocation of one object that is not a module, because Python looks up `__call__` on the type of the object; torch FSDP2 uses the same mechanism. The signature matters, because diffusers passes some keyword arguments only if `inspect.signature` names them, for example to an attention processor or to `scheduler.step`. The class names stay, because code can look up a class by its name string. Modules do not get item 2: code that checks the exact class, or that uses the class as a key, could then take another branch than in production, in A and in B alike, and the comparison of A with B would not show it. Item 3 is what the attribute rule requires. For item 3, the identity cannot be the object, because a bound method is a new object at each attribute read. The rank intercepts after loading, because xDiT sets the classes of some pipelines and installs some wrappers during loading. Items 2 and 3 are monkey patches; they are accepted.

**CP90.** `:i` refers to the global counter of its element. Example: `a.b:2.c.d[2]:3` selects a call of `d[2]`
when its counter is 3 and the counter of `b` is 2. During the run of pipelines in A or B, the harness
writes the inputs of each selected call, random-number states and the outputs after the call returns
to data files (it doesn't store them in memory). These data files are read later for call replays and
checks.

**CP100.** A call identifier `<call_id>` is a component path in which each tracked callable element carries its counter value at the time of the call, for example `pipe:1.transformer:3.blocks[0]:1`. The first path element, such as `pipe`, `second_pipe` or `refiner_pipe`, is tracked like every other callable element. This identifier is unique within a run (CP80.5), reads with the CP30 rules, and is the same in A and B when their call order is the same. An element that is callable but not called carries 0. For example, if the run never calls `vae`, the first `decode` call has the identifier `pipe:1.vae:0.decode:1`.

**CP110.** The harness does not care who calls a component. It uses only the inputs and the outputs of each
call. Calls from another pipeline, from the runner, or from any other code are tested like all other calls. CP15 defines what a call is.

**CP120.** Two entries of the same component with different call numbers are separate cases, for example
`pipe.transformer:1` and `pipe.transformer:2`. Overlapping entries are a path error: each of the overlapping cases gets UNRESOLVABLE_PATH (CP140), and the reason names the other entry. Two
entries on the same component are disjoint only if one object has a call number in both entries and the
numbers differ. Then `pipe:1.transformer:1` and `pipe:2.transformer:1` are permitted. The check covers only the entries without a path error of CP80.5. For example, in the LTX-2.3 runner, where `pipe` and `second_pipe` hold the same transformer, `second_pipe.transformer:2` after `pipe.transformer:1` is a path error of CP80.5, and `pipe.transformer:1` stays valid.
*Rationale for the error:* it is better not to support such cases than to make the implementation more
complex.

**CP130.** Method calls such as `pipe.vae.decode` must be testable, where `decode` is a method and `vae` is callable (CP10) but never called, or is not callable. A path through a callable element that the run never calls is valid: the counter of such an element stays 0 (CP80.3), so the call identifiers of the path carry `:0` for it (CP100), and the call number `:0` selects these calls (CP60).

**CP140.** A path must resolve in A and in B. If it doesn't, the rank logs `status=UNRESOLVABLE_PATH case=<case_id> reason=<why>` at the start of phase=run (RL60). Path errors that need a built model show only after the initialization of A; this cost is accepted. Path errors that need no model are errors during collection, as CP60 already says for the call number 0 on the last element. These are a path that breaks the syntax of CP30 or the call number syntax of CP50, and a call number that is not a non-negative integer (CP60). Such a path never reaches a rank.

**CP150.** A component path goes into the test case name in the form that PI50 defines, so every test case can be selected with `-k`.

### Instance A

**IA10.** Instance A runs the component as production does: low-precision math, custom kernels, and the other
settings of the configuration. In version 1 it runs eagerly. 

**IA20.** One instance A do call captures and the replays. There is no separate capture instance. The capture
saves the CPU and CUDA random-number states before each call, and each replay restores them.

**IA30.** A runs the pipeline once, captures the calls of the listed components, and replays them with the captured inputs afterwards (a standalone replay). If a component/case is listed, but never run on a rank, the rank get NOT_REACHED status for the case.

*Rationale for standalone replays:* replaying a component outside of its pipeline ensures that the
component is fully isolated from everything else in the pipeline and always computes a
purely functional `y=f(x)`. This is especially important for component benchmarking implementation later.
Given the huge component coupling observed in xDiT this will likely create an issue someday
that a certain component can't be correctly isolated: in that case, if a proper refactoring isn't
possible, a test case definition could be augmented to supply a code that is going to capture from a
pipeline run an additional information needed to make a correct replay, and then setup/teardown that
for doing the replay.
Potential sources of issues: use of `torch.Generator` by the component, internal caches,
asynchronous work that is still running, hooks by other features running, higher memory use, & etc.

**IA40.** **Fidelity check (A and B).** Each instance replays a captured call once to ensure the component was properly isolated and rerunning it yields binary the same result. B also needs it since it run different dtype specific code. Fidelity check may also fail for another reason: if the component is non-deterministic.

**IA50.** Some components may be validly non-deterministic, hence each case / component path may have an instance-specific fidelity check override flag, set per case in the configuration call (TD10). The flag is `false` by default, so by default each case (all calls of the case/component) must pass the fidelity check in A and in B. If the configuration does not set the flag of B, B uses the flag value of A. The flag does not change what the instances run: A and B always run the fidelity check according to the rules of RL80 and RL100. It changes only the outcome: if the flag of an instance is set, a failed fidelity check on a rank of that instance does not fail the case by itself, and the case fixture issues a warning (PM80). Other reasons, for example a deviation beyond the tolerance, still fail the case. The flag applies only to FIDELITY_FAILED: FIDELITY_READ_FAILED and FIDELITY_EXCEPTION (RL100) are not nondeterminism, so they fail the case also when the flag is set.

**IA60.** If the fidelity check override flag of an instance is not set for the case (IA50) and the fidelity check fails on any rank of that instance, this necessarily fails the pytest test function outcome even if output tolerances are within bounds.

**IA80.** A crash or a hang ends the instance. Version 1 does not recover. An exception that ends the instance counts as a crash. An exception of a component call does not end the instance by itself: the rank records it as CALL_EXCEPTION (RL60), FIDELITY_EXCEPTION or REPLAY_EXCEPTION (RL100) and continues as these requirements say. The rank ends if the device is not usable after the exception (RL65.2).

### Instance B

**IB10.** Instance B is an eager reference. It inherits requirements of A by default (see "Instance A"
section); requirements of this section overrides some of them. B uses the same configuration and
the same world size and parallel layout as A, with these changes:
1. the reference dtype for calculating in extended precision: fp32 by default; a parameter,
   because some models might need a smaller dtype; If it uses
   fp32, B forces full fp32 matrix precision: `torch.backends.cuda.matmul.allow_tf32 = False`,
   `torch.backends.cudnn.allow_tf32 = False` and `torch.set_float32_matmul_precision("highest")`.
2. quantization off, so B loads normal weights;
3. dense attention;
4. vendor packages blocked;
5. no compile, no step cache, no FP8 communication, no hybrid schedules, and no custom attention/Ulysses all-to-all transport or backend-specific attention options.
6. B gets the same list of component paths (cases) to work on as A. B knows where A stores its dump files, and for the case calls for which it can run replays, it can try to read dump files that A produced to replay them with higher precision. Calls that exist in A (have at least status DUMPED) but never replayed in B (this means replay on A's data, since other replay is fidelity check and it's irrelevant in the context, i.e. calls in B with status REPLAYED), or calls that have at least status DUMPED in B, but never had that status in A, necessary fail its pytest test function even if other calls of the case might pass tolerance checks.

**IB15.** Version 1 protects B from known lossy xDiT features only (such as against sparse attention algorithms, or against caching), so it's possible that a new lossy feature might lead to "inexact"/approximate results in B (the user is responsible for checking that). Generalizing the protection is the future work item.

**IB18.** Unless explicitly said otherwise, whenever the document says that B casts data to the reference type, the mantissa rule applies: B casts to the reference dtype if the data dtype offers less precision (less mantissa bits) than the reference dtype. Boolean and integer dtypes aren't converted to the reference dtype regardless.

**IB20.** B loads the model in bf16, but if A uses a more precise data type, B loads in that type, and casts to the reference dtype if the data dtype offers less precision (less mantissa bits) than the reference dtype (so if the reference dtype is bf16 and there's fp32 data, that higher precision data stays unmodified). It does not load a checkpoint in the reference dtype (unless it coincides with what A uses). B converts all components at once.

**IB30.** After B loads a model, a `TorchDispatchMode` audit checks all dtypes used to run the model (including replays). It warns about dtypes with less precision than the reference dtype, and about custom calls. The check does not fail, only prints a warning informing about an imprecise dtype use, or a custom call. (it's a known limitation of version 1 needs to be addressed in future versions that these warnings aren't recorded and are produced only during instance B runs)

**IB40.** B runs the pipeline in the reference dtype with the same run arguments as A (changes of IB10 applied). It captures its own calls and runs its own fidelity check on them.

*Rationale:* if the replay is faithful with B's inputs, it is also faithful with A's inputs. That
holds if faithfulness depends on the context and state of the replay and not on the input values.
A component whose behavior depends on its inputs and on hidden state could break this assumption,
so a fidelity check on own inputs is needed.

**IB50.** After pipeline run and components fidelity check B replays the inputs of A (using A's random-number states, but restoring the original state after a replay).

**IB70.** B has three run-related parameters for the user: the reference dtype, the self-attention backend and the cross-attention backend, and also own per-path fidelity check override flag (IA50), and deadlines.

**IB80.** An attention backend that declares a fallback, or that needs a blocked vendor package, makes instance B UNSUPPORTED (RL40). The default self-attention backend of B is `sdpa_efficient`. If the user sets the cross-attention backend of B (IB70), B passes it to xDiT. Otherwise B removes the cross-attention backend from its xDiT settings (TD40), so xDiT also uses the self-attention backend of B for cross-attention.

### Rank lifecycle

**RL10.** **Logging.** In its lifetime a rank comes through a sequence of phases (in which all ranks must participate), described in the order below. To preserve events happened/observed during rank's lifetime, each rank creates in the configuration's directory (TD75) a structured log file that, during the instance execution, only the rank can write to. On a rank startup, rank gets from the launcher a path to data directory to store the dumps and the log file. The log file name is `<instance_id>_rank_<rank_number>.jsonl`, where `<instance_id>` is `A` for instance A, or `B` otherwise, and `<rank_number>` is just torchrun's LOCAL_RANK value. Before starting torchrun, the launcher checks that no rank log file of the instance (`<instance_id>_rank_*.jsonl`) already exists in the configuration's directory; if any exists, the launcher fails with a nonzero exit code (TD140). It's also an error if the file existed when the rank started. Each rank appends (and flushes immediately) to their own log file progress records (TD110, TD120), status changes and all other information that requirements of this document mandate to save and pass to pytest/user.

Each log record must have at least one common field: a UTC timestamp in ISO 8601 `YYYY-MM-DDThh:mm:ssZ` format. Records related to a case must have another common field `case=<case_id>` - the case identifier, so one can use it to find entries related to the case. A case call related records must also have `call=<call_id>` field set. The file hence serves as a structured timestamped log of all important events the rank observed. Neither rank, nor launcher never deletes anything from the file, only appends to it.

After the instance ends, the ownership of the rank logs passes to the launcher (TD120). The launcher uses the number of ranks N that it gave to torchrun (HL120) and does not infer it from the files that exist. It reads the `world_size` value of each `started=true` record (RL30). All values must be equal to each other and to N. A different value is a harness defect, and the launcher exits with a nonzero code (TD140). If the log of one of the ranks 0 to N-1 does not exist, the launcher creates it. Then, before it applies TD120, the launcher appends a `started=false world_size=<N>` record to each rank log without a `started=true` record, so that each rank log has the value. TD120 applies to a created log as to a log without case records.

**RL20.** Getting to the next phase is recorded in the rank's log with a corresponding field `phase=`. These records are used by the launcher to enforce deadlines (TD110).

**RL30.** When a rank just starts, it writes `started=true world_size=<W>` log record. `<W>` is the value of the `LOCAL_WORLD_SIZE` environment variable that torchrun sets for the rank. The rank takes the value from the environment, because the distributed environment is not initialized at that time.

**RL40.** **phase=initialization** This is where the rank parses the flags that the launcher gives it (TD50) and determines if it can run the configuration. If the rank cannot run the configuration, it writes the instance-level record `status=UNSUPPORTED reason=<what is not supported>` and exits with an error. This automatically forces torchrun to kill all other ranks. By reading the log files the launcher is able to correctly identify the cause and set all cases statuses to UNSUPPORTED too.
*Rationale for not setting case statuses in rank code:* In case of a hang or a crash, the launcher have to identify cases that didn't run to assign them appropriate statuses. We simply reuse this machinery for setting case statuses for unsupported configuration too.

**RL50.** **phase=loading** Doesn't have specific statuses.

**RL60.** **phase=run** During this phase rank runs the model pipeline and captures data. From the beginning, the rank has a set of cases it has to run; it makes a copy of this set into "unseen cases set". Before it installs hooks, the rank resolves the path of each case and tests the rules of its elements that need the model (CP15, CP30-CP50; CP140 lists the path errors that collection finds), checks the parents of the elements (CP80.5), and checks the entries for overlap (CP120). For each case with a path error it logs `status=UNRESOLVABLE_PATH case=<case_id> reason=<why>` and removes the case from the set of cases it has to run and from the "unseen cases set". Such a case gets no hook and no NOT_REACHED. The rank installs hooks to tracked components and when a hook fires, if the case call conditions are met, the rank synchronizes the device (RL65.3) and then:
1. removes the case from "unseen cases set" if it's still there; adds the call identifier with the case identifier to an internal map from call identifiers to case identifiers (called "call-to-case map"); logs `status=ABOUT_TO_START case=<case_id> call=<call_id> files=<files>` (where `<files>` is a 2-element tuple, each element of which is a list of filenames in the same directory that will contain dumped data for the call of the case. The first element is for files having data necessary to start the call, such as inputs, rng states & etc, and the second element is for outputs; Filepaths follow a pattern and can be recovered by the rank later from the generic data path it has and a call identifier),
2. saves component inputs and other applicable runtime data to the case call specific dump file it previously allocated (or files, depending on what is more convenient),
3. runs the call and synchronizes the device directly after it (RL65.1),
4. similarly saves outputs on the call return
5. if dumps were successful: the rank writes a `status=DUMPED case=<case_id> call=<call_id> files=<files>` (`<files>` have the same value as step 1 sets) record to the log and appends the call identifier to an internal ordered list of calls to replay (called "replay list").

If during steps 2 or 4 the rank finds that it can't process the call data correctly (for example, some of the data to dump isn't serializable or FD30 does not permit it, a tensor has quantized dtype, which can't be de-quantized without special knowledge and hence used for B, or a data file basename is longer than 255 bytes (FD40)), instead of step 5 that case call records `status=UNSUPPORTED case=<case_id> call=<call_id> reason=<why>`. The rank writes this record when the call returns, also when it found the problem in step 2. The call thus stays open (HLS16) while it runs. If the rank found the problem in step 2, it still runs the call, but it does not do step 4. Then the pipeline run proceeds.

If the call raises an exception in step 3, the rank logs `status=CALL_EXCEPTION case=<case_id> call=<call_id> reason=<exception_details>` and does not do steps 4 and 5. This record replaces the UNSUPPORTED record of a problem found in step 2, and its reason then also names that problem. Then the rank applies RL65.2 and raises the same exception again, so the pipeline handles it as it does without the harness. If the exception passes through other open calls of listed components on the rank (nested components), each of these calls also gets its own CALL_EXCEPTION record.

**RL65.** **Errors of a call and the device.** This requirement applies to each call that the rank runs, in RL60 and in RL100.
1. The rank synchronizes the device directly after the call. An exception that the call or this synchronization raises is an exception of the call: CALL_EXCEPTION in RL60, FIDELITY_EXCEPTION or REPLAY_EXCEPTION in RL100.
2. After the rank logs CALL_EXCEPTION (RL60) or a failure status of RL100, it synchronizes the device. If this synchronization raises an exception, the device is not usable, and the rank ends at once with a nonzero exit code. This is a crash (IA80): the launcher appends CRASHED to the open calls and FAILED_TO_START to the cases with pending calls (TD120).
3. In RL60, the rank also synchronizes the device before RL60 step 1. If this synchronization raises an exception, the device is not usable, and the rank ends at once with a nonzero exit code, as in item 2. The call has no ABOUT_TO_START record yet, so the crash does not blame it.
4. In RL100, if the synchronization of step 3 or step 5 raises an exception, the device is not usable, and the rank ends at once with a nonzero exit code, as in item 2.

*Rationale:* a kernel can report an error asynchronously, at the next synchronization point. Without item 1, such an error shows in a later step or a later call and gets a wrong status, for example UNSUPPORTED in RL60.4, REPLAY_WRITE_FAILED in RL100 step 4, or an exception status of an unrelated later call. To save the outputs, RL60.4 must wait until the call finishes on the device anyway, so item 1 adds almost no waiting to a call that the rank dumps. Some device errors leave the device unusable. If the rank continued, all its later calls would fail with the same error, and their statuses would blame calls that did nothing wrong. When the rank ends, the later cases get FAILED_TO_START with the instance-level CRASHED as the reason, which is correct. The rank logs the failure status before the synchronization of item 2, because a synchronization on a broken device can also hang, and the record must exist also then.

A component can also depend on the work of other streams. It can wait inside the call for work that another stream started before the call, as the all-to-all attention of xDiT does ([attention_a2a.py:983](../../../xfuser/core/distributed/attention_a2a.py#L983-L983)). It can also return outputs that another stream still writes, so that the caller waits for that stream after the call. A synchronization of one stream does not wait for such work. The saves of RL60 steps 2 and 4 and of RL100 step 4, and the comparison of RL100 step 6, could then read data that is not ready, and an error of that work would show in a later call. A synchronization of the device waits for the work of all streams. With item 3, the inputs are ready before RL60 step 2 saves them, and an error of the earlier work of the pipeline ends the rank before the call has a record, so the crash does not blame the call. With item 4, an asynchronous error of the reads or the cast of RL100 step 2 shows at the synchronization of step 3. The rank has then logged no failure status for the call, so the call is open, and the crash blames it. The device synchronizations take away the overlap of the host and the device at each call that the rank runs, so the run is slower. The harness accepts this, because correct data matters more than the speed of the tests. RL70 does not exclude the time of these synchronizations, because they wait for the device work of the pipeline.

*Limitation of version 1:* the synchronization of the device also waits for the communication kernels of the rank, which end only when the peer ranks start their side. Ranks that start point-to-point communication in different orders around a call can thus wait until a deadline gives HANGED. The synchronization also does not wait for data that peer ranks copy outside the streams of the device, for example with the SDMA transport of xDiT ([transport.py:1-30](../../../xfuser/core/distributed/sdma/transport.py#L1-L30)).

**RL70.** **Duration of phase=run for the timeouts of TD110.** Since this phase execute a potentially lengthy code that isn't meant to be accounted for in the phase's deadline timeout calculation, the rank maintains an internal counter `duration_excluded` that is set to 0 when the phase starts. Execution of the code doesn't belong to the pipeline duration deadline threshold (such as dumping input, output & etc) is timed and added to the `duration_excluded`. During the phase, to each log record the rank produces, it automatically adds a  `duration_excluded=` field with the current value of the counter. Hence the launcher can always calculate a true duration of the phase for TD100-TD110 by subtracting from the `now()` timestamp, the timestamp of the latest `phase=` change, and the latest observed `duration_excluded=`.

Imprecise timing of the dumps in progress and nested calls in progress, which might still get timed out due to lengthy inner dump operation is an accepted limitation of version 1 and is a future work.

**RL80.** **phase=after_run** Once the model finishes running, only these things could have happened to each of the calls of each of the cases that the rank should have run during the model run phase:
1. the call have obtained UNSUPPORTED status. It makes the call excluded from replays.
2. the call have completed successfully and got `status=DUMPED`.
3. the whole case never had a single call; the case is in the "unseen cases set" (RL60)
4. the call raised an exception that the pipeline handled, and got `status=CALL_EXCEPTION` (RL60). It makes the call excluded from replays.

Before it writes `phase=after_run` (RL20), the rank waits in a barrier of all ranks of the instance, so it is still in phase=run while it waits.
*Rationale:* ranks can end the pipeline run at different times, for example when only one rank decodes the output of the pipeline. Without the barrier, a rank that ends early would wait for the other ranks in the `all_gather_object()` call below, under the deadline of phase=after_run (TD100). That deadline is much shorter than the deadline of phase=run that applies to the ranks that still run the pipeline.

For each case in the "unseen cases set" the rank logs `status=NOT_REACHED case=<case_id>`.
The user is responsible for choosing components that run equally successfully (in terms of statuses) on all ranks simultaneously.

To keep the replays of RL100 in a lock step, all ranks compare their "replay lists" with one `all_gather_object()` call. The ranks share their own "replay lists" with others, so each rank ends up with the same lists of all ranks. Each item of a shared list is a call identifier with its case identifier from the "call-to-case map" (RL60.1). Then each rank builds an ordered "final replay list" in steps. In each step, the "current call" of the list of a rank is the first call of that list, in list order, that is not in the "final replay list" yet and that the earlier steps did not mark with CASE_CALLS_MISMATCH; if no such call exists, the list has no current call. The step compares the current calls of the lists of all ranks:
1. if the current calls of all ranks exist and have the same call identifier, this call is added to the "final replay list";
2. otherwise, that is, if the current call of some rank does not exist, or the current calls of the ranks have different call identifiers: The rank marks the current call of its own list, if it has one, with `status=CASE_CALLS_MISMATCH case=<case_id> call=<call_id> reason=<why>`, where `<why>` names the call identifiers of the current calls of all ranks and the ranks without a current call. Then the rank takes the case identifiers of the current calls of all ranks, and marks each call of its own "replay list" that belongs to one of these cases, is not in the "final replay list" yet and doesn't have CASE_CALLS_MISMATCH yet, with `status=CASE_CALLS_MISMATCH case=<case_id> call=<call_id>`.

The steps repeat until no list has a current call. Each rank applies them to the lists of all ranks, because the current calls of the other ranks depend on their marks, but it logs only the marks of its own calls. A call with CASE_CALLS_MISMATCH is never added to the "final replay list". The steps use only the shared lists, so each rank gets the same "final replay list", which guarantees the same call replay sequence across ranks. It's an accepted limitation of version 1 that the same list of calls still doesn't guarantee the same code executing in the calls. It's also an accepted limitation of version 1 (HL50) that a case can get CASE_CALLS_MISMATCH only because, in the same step, another rank has a call of another case as its current call, for example when one rank misses a call. The first CASE_CALLS_MISMATCH record in the log of a rank names the first call of the rank that differed, and its reason names the calls of all ranks in that step.

Instance B runs this procedure on its own "replay lists", and its fidelity checks (RL90) use its "final replay list". In the same `all_gather_object()` call, each rank r of B also shares the call identifiers that have `status=DUMPED` in the log of rank r of A and those that have `status=CASE_CALLS_MISMATCH` in the log of rank r of A. The calls of the "final replay list" of B that have `status=DUMPED` and no `status=CASE_CALLS_MISMATCH` on all ranks of A, in the order of the "final replay list" of B, make the list of A's calls (RL90). This list is the same on all ranks of B. A call of the "final replay list" of B that some rank of A didn't dump or marked with `CASE_CALLS_MISMATCH` is not replayed with A's inputs on any rank of B (IB10.6); it gets CALL_A_NOT_APPROPRIATE when its fidelity check ends (RL100).
*Rationale for the intersection:* all candidates come from the same "final replay list" of B, so the lists of the ranks can differ only in which calls they contain, not in their order. Excluding calls that some rank of A did not dump or marked `CASE_CALLS_MISMATCH` removes exactly the calls that are missing or inconsistent across ranks in A and could hang or crash collectives in B. The procedure above would also mark the case of the call that another rank has in the place of a missing call, although that case has no problem.

After all other records of this phase, each rank r of B logs `status=CALL_A_NOT_FOUND case=<case_id> call=<call_id>` for each call that has `status=DUMPED` in the log of rank r of A (regardless of whether A later marked it `CASE_CALLS_MISMATCH`) and has no record in the log of rank r of B, unless the case has a case-level status (HLS15.2) in the log of the rank. `<case_id>` comes from the DUMPED record of A: the "call-to-case map" of B has entries only for the calls that B made.
*Rationale:* a case-level status already gives the reason why the case cannot pass on the rank; other statuses of the case after it only make the log harder to read.

Before it writes `phase=replay` (RL20, RL90), the rank waits in a barrier of all ranks of the instance, so it is still in phase=after_run while it waits.
*Rationale:* without the barrier, a rank that finishes phase=after_run early enters phase=replay and opens PRE_FIDELITY on the first call while another rank is still running the cleanup deletions or log writes of phase=after_run; a crash or hang on the slower rank would then blame the open call in phase=replay (TD120.2.2), and a short `call` deadline could expire while the slower rank is legitimately within `after_run`.

**RL90.** **phase=replay** Two kind of replays are needed:
- both instance A and B should replay each call for fidelity check IA40-IA60, also when the fidelity check override flag is set (IA50);
- instance B also replays each call of its list of A's calls (RL80), using A's data casted to reference dtype (IB18) to obtain reference outputs of the component. The result of B's fidelity check for the call, also FIDELITY_READ_FAILED or FIDELITY_EXCEPTION, does not matter here: it is local to a rank, so it must not decide which calls a rank replays (RL100). A failed fidelity check still makes the case fail, unless the fidelity check override flag of B is set (IA50, IA60, PM40).

Instance B runs both replays: first it runs fidelity check replays on its own inputs and outputs, then it runs replays on A's inputs. Before writing `phase=replay`, all ranks pass the barrier at the end of phase=after_run (RL80). The rank runs phase=replay, including the reads and the casts of RL100, under `torch.inference_mode()`, as the xDiT runner runs the model ([base_model.py:1434-1435](../../../xfuser/model_executor/models/runner_models/base_model.py#L1434-L1435)).

**RL100.** Call replays run in the order of their list (RL80): the "final replay list" for fidelity checks, and the list of A's calls for B replaying A. They run in a lock step, with a device synchronization and a barrier before and after replay. This helps to time execution properly to ensure correct call timeouts (TD100.3), and help to correctly attribute crashes, should they happen. For each call of the list, in order, the rank does:
1. the rank logs `status=<status> case=<case_id> call=<call_id>` where the `<status>` is `PRE_FIDELITY` if this is fidelity check, or `PRE_REPLAY` if this is B replaying inputs from A. For B replaying A, the log record also gets `file=<file>` entry with `<file>` being a filename in the same directory that will contain outputs of the call.
2. the rank reads inputs, rng states and outputs (only if it's a fidelity check), from the call replay files (the paths are recoverable from data directory path and the call identifier). For B replaying A, the rank then casts the inputs to the reference dtype (IB18 applies). The cast keeps the sizes, the strides, the storage offsets and the storage sharing of the inputs, counted in elements (FD30.1).
3. The rank executes a device synchronization and a barrier.
4. the rank saves current CPU and CUDA rng states into a temporary variable; restores rng states from loaded from the input file values, execute the call with loaded inputs (for B replaying A, the inputs cast in step 2) and synchronizes the device (RL65.1), obtains the replayed call outputs, and, for B replaying A, saves them to the `<file>`. Finally it restores the original CPU and CUDA rng states from the temporary variable, also when a failure occurred in this step.
5. The rank executes a device synchronization and a barrier.
6. if this is a fidelity check, the rank perform bitwise comparison of each of the elements of obtained output with expected (read in step 2). Any mismatch in the outputs structure or content gives `status=FIDELITY_FAILED case=<case_id> call=<call_id>`. If the check passes, the rank logs instead `status=FIDELITY_PASSED case=<case_id> call=<call_id>`.
7. Otherwise if this isn't a fidelity check, the rank logs `status=REPLAYED case=<case_id> call=<call_id> file=<file>` (`<file>` has the same value as item 1 sets for it).

A failure in step 2 or step 4 gives a failure status instead of the status of step 6 or step 7. The rank logs `status=<failure> case=<case_id> call=<call_id> reason=<why>` when the failure occurs, where `<failure>` is:
1. in step 2: FIDELITY_READ_FAILED or REPLAY_READ_FAILED if the rank cannot read the data of the call; REPLAY_CAST_FAILED if the cast of A's inputs raises an exception. The rank does not execute step 4.
2. in step 4: FIDELITY_EXCEPTION or REPLAY_EXCEPTION, with `reason=<exception_details>`, if the call raises an exception (RL65.1). The rank does not save outputs. REPLAY_WRITE_FAILED if the rank cannot save the outputs to the `<file>`.

After a failure status, the rank applies RL65.2. It still executes the device synchronizations and the barriers of steps 3 and 5 for the call, and then continues with the next call of the list, so all ranks keep the lock step. A failure status affects only its call, and its class is as HLS16 says. In B, a failure status of the fidelity check leaves the call pending, as FIDELITY_PASSED and FIDELITY_FAILED do: the call settles when B replays A's inputs for it (RL90) or gives it CALL_A_NOT_APPROPRIATE.

In B, when the fidelity check of a call that is not in the list of A's calls (RL80) ends, that is after step 6, or after the barrier of step 5 when a failure status replaced step 6, and before the next call of the list, the rank logs `status=CALL_A_NOT_APPROPRIATE case=<case_id> call=<call_id> reason=<why>`. `<why>` names the ranks of A that have no `status=DUMPED` for the call and/or the ranks of A that have `status=CASE_CALLS_MISMATCH` for the call. The status settles the call as soon as its fidelity check ends, so a later crash or hang does not leave the call pending (TD120.2.3).

*Limitation of version 1:* if a failure occurs on some ranks only, and the call uses collectives, the other ranks wait in a collective of the call until the call deadline (TD100.3) ends the instance as HANGED. The launcher then gives FAILED_TO_START to the cases with pending calls (TD120). So the replays after a failed call continue only when the failure occurs on all ranks, or when the call uses no collectives. Addressing this is future work.

*Rationale:* strict call execution order and synchronization with barriers are necessary to ensure proper collectives functioning and along with detailed logging help to correctly attribute crashes. A fault that silently damages memory and shows only in a later case is an accepted limit.

**RL120.** If a call on a rank of B reaches status=DUMPED, after it reaches any settled status, the rank automatically deletes data files produced by the DUMPED status.

**RL125.** **phase=cleanup** After phase=replay, the rank calls `cleanup()` of the xDiT runner (`xFuserModelRunner.cleanup()`, [runner.py:154-164](../../../xfuser/runner.py#L154-L164)), as the xDiT runner does at its end. Before it writes `phase=cleanup`, the rank waits in a barrier of all ranks of the instance. This phase doesn't have specific statuses. A crash or a hang in phase=cleanup gives no outcome. PM85 gives a warning.
*Rationale:* a hang in the release then has its own deadline (TD100), and the reason of a HANGED record names this deadline. Without the barrier, a crash or an exit of one rank in the release can stop another rank before that rank logs its last status of phase=replay.

**RL130.** When a rank did all work needed, it writes `finished=true` log record which serves as a marker of a correct ending of the rank. Absence of that marker tells the launcher that the rank ended prematurely (so the rank needs either CRASHED or HANGED, depending on what happened in relations to the timeouts)

### pytest integration

**PI10.** Due to a cost of running instance A and instance B, there are 2 modes of running the test suite:
1. a "fresh run" runs everything in full (i.e. for each configuration in the test suite run instances A and B to perform dumping of inputs/outputs and then run test case functions to obtain results of testing), and
2. a "rerun" whenever possible reuses results of a previous fresh run (i.e. it never runs a single instance A or B for any configuration, instead it only uses previously created files to run test case functions).

**PI20.** The harness defines these custom pytest CLI arguments:
1. flags: `--xdit_no_cache_passed` and `--xdit_allow_rerun`. Both aren't set by default.
2. strings with absolute or relative paths (relative paths are resolved relative to `os.getcwd()`, see FD10):
    1. `--xdit_data_dir` (default: `./_data`) to set the data directory, which contains the configuration subdirectories (FD20) with the data files (TD75) and rank log files (RL10);
    2. `--xdit_metrics_dir` (default: `./_metrics`) to set the metrics directory. The metrics file (TM60) of a case is `<xdit_metrics_dir>/<configuration_name>/<case_part>.jsonl`, where `<configuration_name>` is the configuration name (TD60) and `<case_part>` is the case identifier (CP20) encoded for file names (FD40); see `metrics_file_path()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases).

**PI30.** If `--xdit_no_cache_passed` CLI flag (PI20) is NOT set, for each test passed in a fresh runs or a rerun, the harness appends to each rank log file a record `case=<case_id> pass=true` and deletes their data files. Subsequent reruns detect these records in the log files and "skip" corresponding tests with a message "Passed in previous run" (all ranks of the case must have this `pass=true`; otherwise the case fails with a message "inconsistent pass record for the case: ranks <..> have `pass=true` while ranks <..> doesn't have it").
If `--xdit_no_cache_passed` is set, a passed test doesn't add any record to the rank log files, and does not delete data files, so a subsequent rerun doesn't observe `case=<case_id> pass=true` in rank log files, expects to find data files and executes test case function in full.

**PI40.** If `--xdit_allow_rerun` CLI flag (PI20) is NOT set, which is the default, the harness ALWAYS clean up existing data and rank log files of the configurations that have cases to run (PI60.2.3), and do a fresh run. If the flag is set, the harness does a rerun only when PI60.2.2 chooses it: the flag permits a rerun, but doesn't guarantee it.

**PI50.** Test case names are generated automatically from a configuration call (TD10). The parametrization ID of a test case is `<configuration_name>/<case_part>`, where `<configuration_name>` is the configuration name (TD60-TD80) and `<case_part>` is the component path (CP20) encoded as follows:
1. `[a-zA-Z0-9_.:-]`, `[` and `]` symbols stay unchanged, so a component path that follows CP30 and CP50 and has only ASCII characters does not change;
2. each other symbol becomes `+XX` for each byte of its UTF-8 encoding (`XX` is uppercase hexadecimal).

Neither part contains `/`, so the ID gives back the configuration name and the component path exactly. The test function of a configuration class (TD10) has only this one parametrization, so the parametrization ID of a case is exactly this string. pytest joins the IDs of several parametrizations with `-`, and both the configuration name (TD80) and the case part (item 1) can contain `-`, so `parse_tstcase_id()` could not separate another ID part from them: it would return a wrong configuration name or a wrong case identifier without an error. Another parametrization would also make several tests from one case, but the pass records (PI30), the skips (PM30) and the metrics file (PI20.2.2) are per case, and it can make pytest set up the configuration fixture again (TD85). The node ID of a case is `<module path>::<class name>::<test function name>[<parametrization ID>]`, and the node ID `<module path>::<class name>` selects all cases of one configuration. All symbols of the ID can be part of one `-k` identifier, and pytest does not escape them. The harness needs pytest 7.0 or later, because older versions do not accept `/` in `-k` identifiers. `tstcase_id()` and `parse_tstcase_id()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) implement this scheme.

`-k` matches substrings without regard to letter case. For example, `-k "flux2.default/pipe.transformer"` also selects `flux2.default/pipe.transformer:1`, while `-k "[flux2.default/pipe.transformer]"` (with the brackets of the test name) selects only that case. `-k` cannot tell apart configuration names that differ only in letter case; a node ID can. A component path with other characters is selected by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`: the raw text does not match.

**PI60.** **Pytest life cycle.** Here's how execution steps maps onto pytest:
1. Each pytest module defines configurations (TD10) of a single xDiT model to test, one configuration class for each configuration. The `pytest_generate_tests()` hook of each configuration class parametrizes the test function of the class with an individual test case for each element of configuration's component list (PI50).
2. A global session scoped fixture determines the run mode (PI10) and sets a global `run_mode` flag defining the mode, so other test code could use it:
   1. if `--xdit_allow_rerun` CLI flag (PI20) is NOT set, it's always a fresh run;
   2. otherwise, since the fixture has access to all test case name that are about to execute, and each test case name allow to reconstruct the configuration name exactly, the fixture can determine if a fresh run, or a rerun is needed by inspecting rank log files of the configurations of these cases. If none of these files exists, it's a fresh run. Otherwise a rank log that does not exist is a log without records (HL120), and if and only if for all cases to run all rank log files contain `case=<case_id> pass=true` record for the case, the fixture chooses a fresh run mode for the session; otherwise it choose rerun mode. The user is responsible to not set the flag if any underlying code or configurations changed after the fresh run that created the data.
   3. for a fresh run, after the fixture chooses the mode and before the first configuration fixture runs, it deletes the directories (TD75) in `--xdit_data_dir` of the configurations that have cases to run in the session (the configurations whose rank logs item 2 inspects), with all their content (data files with dumps and rank log files). It deletes no other directory: the directories of the configurations that have no case to run in the session stay. The user is responsible for ensuring that the fresh run doesn't wipe out more data than they wanted: it deletes the data of all cases of these configurations, also of the cases that the pytest selection excludes (TD110).
   *Rationale:* the deletion happens before any instance starts, so if the session ends early (for example, pytest crashes, or `-x`, `--maxfail` or Ctrl+C stops it), no directory of a configuration of the session keeps data of an earlier session. A later rerun then gives errors (PM20) to the cases of the configurations that did not run, instead of results from old data.
3. The configuration fixture (TD40) depending on the value of the global `run_mode` flag either do a fresh run or rerun of the configuration (PI10). For a fresh run, before it launches instance A, the fixture creates the directory of its configuration in `--xdit_data_dir` (TD75), and `--xdit_data_dir` itself if it does not exist. After the configuration fixture, the configuration's individual test case functions run (those that pytest selected, unless a fixture skips them for another valid reason). After that the loop repeats: another configuration fixture runs, then its test cases.

#### Mapping statuses to pytest outcomes

**PM10.** The configuration fixture, the case fixture (TD40) and the test function implement different parts of the mapping from statuses to pytest outcomes. The rules apply in this order, and the first rule that applies gives the outcome of the case: (1) the launcher exited with a nonzero code (TD140): error; (2) PM30: skip; (3) PM20: error; (4) PM40: passed; (5) PM50: failed. IA60 and IB10.6 name conditions under which a case cannot pass. They do not change this order.

**PM20.** **Errors.** In pytest, only setup/teardown or fixture code could emit errors. We generally turn into an error any situation where a test case doesn't have dumped data to work with: the case fixture inspects all rank log files and if it finds that no single corresponding pair of ranks reached DUMPED_A and REPLAYED_B status for the case, it marks the case as "error". If some rank pairs reached DUMPED_A and REPLAYED_B, but others don't, the test function runs on the obtained data, but eventually necessary fails later.
The configuration-(instance-)level errors are reported as case-level error.

**PM30.** **Skips.** Skips in pytest can be generated from both fixtures and test functions.
1. In a fresh run mode, a whole configuration (all cases of the configuration) can be "skipped" only if the configuration is explicitly not supported on the current hardware (not the case for harness version 1).
2. In a rerun mode a test case is "skipped" by the case fixture when all ranks of the case have `case=<case_id> pass=true` record. If only some ranks have the record, but others don't, the test function runs on the available data, but eventually necessary fails later.

**PM40.** **Passed.** Only the test function of a case sets the "passed" outcome. A case that reaches its test function (PM10) is "passed" if and only if all conditions below hold. Otherwise PM50 applies.

   1. **Records.** In each rank log of A and B, the records of the case and of its calls form only sequences that HLS17 permits.
   2. **No case-level status.** No rank log of A or B has a case-level status record of the case (HLS17, rows 18, 19, 21 and 22).
   3. **No partial pass record.** No rank log of A or B has a case=<case_id> pass=true record (PI30). If all rank logs have it, PM30 skips the case, and the test function does not run.
   4. **Calls.** Each call of the case that has a record in at least one rank log of A or B has these statuses on every rank of A and on every rank of B:
      1. in A, the last status of the call is FIDELITY_PASSED, or FIDELITY_FAILED when the fidelity check override flag of A is set (IA50, IA60);
      2. in B, the call has FIDELITY_PASSED, or FIDELITY_FAILED when the fidelity check override flag that applies to B is set (IA50), and the last status of the call is REPLAYED.
   
   A call without records on a rank does not meet this condition. So a call that only A has, that only B has (IB10.6), or that only some ranks have, fails the case.
   5. **Outputs.** For each call and each rank, the outputs that A captured and the outputs of the replay in B have exactly the configured names (TM20) and the same structure, and contain no NaN and no Inf (TM35).
   6. **Values.** For each call, each rank and each output, the output of A is within the tolerances of the output of the corresponding rank of B, and a value that is not a tensor is equal to its counterpart (TM10).

**PM50.** **Failed.** Every other status combination for a test case, whenever possible still runs tolerances checks, but even if the checks passes, necessary leads to a "failed" test outcome. Failure message MUST list all independent reasons that led to the failure.

**PM60.** A test reached test function (i.e. configuration and test fixture didn't generate errors or skips) independently checks captured outputs of each rank of A versus corresponding outputs of a replay with the inputs A that B rank did, against the same tolerance. The test runs as many checks as possible before it fails, like the `EXPECT_` macros of GoogleTest. It uses the installed `pytest-check` package. After/during doing checks, before generating failure, it writes a record to the case metric file with per-output tolerances, per-output per-rank values of tested metrics and the test per-output per-rank test outcome.

**PM70.** The error or failure message lists every rank with its status and, if known, the call identifier, the reason and other applicable information the requirements of this file require to present to a user.

**PM80.** Whatever the pytest outcome is, the case fixture must issue one warning for each call and instance where the call has `status=FIDELITY_FAILED` on at least one rank of the instance and the fidelity check override flag of the instance is set (IA50). Message is "WARNING: the fidelity check of the call <call_id> failed on ranks <ranks> of instance <A or B>. The fidelity check override flag of the instance is set, so this failure does not fail the test. The cause can be valid nondeterminism or an incomplete isolation of the component. You are responsible to know which one it is."

**PM85.** Whatever the pytest outcome is, the case fixture must issue one warning for each instance of the configuration whose rank logs have the instance-level status CRASHED or HANGED (TD120.2). The message names the instance, the status, its reason, and the last `phase=` record of each rank.

**PM90.** Whatever the pytest outcome is, the case fixture must issue one warning for each call, instance and warning text in the `warnings=` fields (FD30.6) of the records of the call. The message names the call identifier, the instance, the ranks whose records have the text, and the text.

#### Files and directories

**FD10.** A session level fixture reads pytest CLI arguments (PI20.2) and resolves `--xdit_data_dir` and `--xdit_metrics_dir` to absolute paths, resolving symlinks. It's an error if the directories resolve to the same path, or if one of them turns out to be a descendant of the other (`check_roots()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases)). Then it stores directories somehow, so other fixtures or test functions work only with absolute paths for these directories. The user is responsible to never run two testing sessions in parallel using the same `--xdit_data_dir` or `--xdit_metrics_dir`. No code checks or prevents that.
*Rationale:* a fresh run deletes configuration directories under `--xdit_data_dir` (PI60.2.3), and the harness never deletes a metrics file (TM60). A data directory inside the metrics directory can be the metrics subdirectory of a configuration (FD20).

**FD20.** `--xdit_data_dir` and `--xdit_metrics_dir` each contain one subdirectory per configuration (TD10), named exactly as the configuration (TD60, TD80). The subdirectory in `--xdit_data_dir` contains the data files (TD75) and the rank log files (RL10) of the configuration. The subdirectory in `--xdit_metrics_dir` contains the metrics files (TM60, PI20.2.2) of the configuration's cases.

**FD30.** **Data files.** The rank writes the data of a call with `torch.save()` and reads it with `torch.load()`. The data files are not a security boundary: the harness reads only the files that it wrote.
1. *Inputs.* A replay (RL100) gets each tensor of the inputs of the call (RL60.2) with the same dtype, device, sizes, strides, storage offset, storage size and storage content as in the run. Tensors of the inputs that share a storage in the run share one storage in the replay; FD30.5 gives the exceptions. An object that the inputs contain several times is one object in the replay.
2. *Outputs.* A restored output has the dtype, the sizes and the values of the output.
3. *Types.* The inputs contain only the types that the specification lists. The cast of IB18 must be able to find each tensor in these types. A tensor is a `torch.Tensor` or a `torch.nn.Parameter` that is not nested and has the strided layout on a `cpu` or `cuda` device. Any other object, for example another tensor subclass, a sparse or nested tensor, or an `nn.Module`, makes the call UNSUPPORTED (RL60). Restoring objects of the model by reference, for example the module that a diffusers attention processor gets as an argument, is future work.
4. *Alignment.* If the data pointer of a restored input tensor has another remainder modulo the alignment that the allocator of the device guarantees than in the run, the rank adds a warning (FD30.6). The specification gives the alignment values. A tensor that the cast of RL100 step 2 makes has no such check, because the cast changes the element size.
5. *Memory sharing that the files cannot keep.* Some tensors of the inputs share memory in the run, but `torch.save()` cannot save them on one storage: views of one storage with different dtypes, and different storages that overlap in memory. In the replay, these tensors keep the layout of FD30.1, but tensors of different dtypes or of different storages do not share memory. The rank adds a warning (FD30.6).
6. *Warnings.* The rank keeps a list of warning texts for each call. It appends each new warning to the list. It writes the list as the `warnings=` field of the next status record of the call, and then empties the list, so a warning is never in two records. PM90 turns the warnings into pytest warnings.
7. *Limitation of version 1.* A replay does not restore storage sharing between the inputs and objects that are not inputs, for example parameters, buffers or caches of the model, or tensors of the caller: the restored storage is a copy. A replay that depends on such sharing can fail the fidelity check (IA40).

*Rationale:* kernels often have bugs that show only for some memory layouts, so a replay must see the layout of the run. A replay with another layout can also fail the fidelity check for a reason that the component does not cause. `torch.save()` keeps the sizes, the strides, the storage offset and the storage of each tensor, and it keeps storage sharing among the objects of one `torch.save()` call. A warning instead of UNSUPPORTED keeps a call testable when it is not known if the difference matters.

**FD40.** **Identifiers in file names.** A case identifier (CP20) or a call identifier (CP100) goes into a basename in encoded form. The encoding uses the identifier string only (it does not parse CP30), so it works for every `[key]` of an `nn.ModuleDict`:
1. `[a-zA-Z0-9_.-]` symbols stay unchanged, except a `.` or `-` at the first position;
2. `:` becomes `@`, `[` becomes `{`, and `]` becomes `}`;
3. each other symbol, and a first `.` or `-`, becomes `%XX` for each byte of its UTF-8 encoding (`XX` is uppercase hexadecimal).

Each identifier has exactly one encoded form, and decoding rejects every other string. The result never contains `/`, whitespace, `:` or a glob symbol (`*?[]`). A metrics file basename longer than 255 bytes is a collection error. A data file basename longer than 255 bytes makes the call UNSUPPORTED (RL60). `path_id_to_file_part()` and `path_id_from_file_part()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) implement this encoding.
