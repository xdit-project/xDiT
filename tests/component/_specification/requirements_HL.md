# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### High-level requirements

**HL10.** The harness tests individual components of xDiT diffusion models, for example a VAE, a transformer, a transformer block, an attention module, a text encoder, or a method such as the VAE decode. It uses exactly the configuration and the weights that the xDiT runner uses for a model configuration.
Version 1 of the harness only supports components that run on all ranks simultaneously. Rank-specific components support is the future work.

**HL15.** Support for pytest `-k` argument is limited. The user is responsible to not request a rerun (`--xdit_allow_rerun`, [requirements_PI.md](requirements_PI.md): PI20) after they change `-k` value (including removing it) or node ID to a selection that wasn't covered by previous fresh run. The harness doesn't track scope of different runs and doesn't warn if certain promised behavior may not work correctly due to an incompatible value of `-k` in a new run/rerun.

**HL20.** The harness takes each component from the model that the xDiT runner builds. It does not extract, hard-code or build a component itself.
Tests for the harness itself are an exception from this requirement.
*Rationale:* the setup of a component depends on the model configuration. For example, the VAE of Wan2.2 can be the VAE of `diffusers`, a DistVAE, or something else. Also, xDiT changes fast ([requirements_UC.md](requirements_UC.md): UC9).

**HL30.** The details of a configuration are private to the configuration: Ulysses, ring, classifier-free guidance, quantized GEMMs and others. The tests do not depend on them. The tests are generic, so that they can run every configuration.

**HL40.** The reference is the same xDiT component, built by the xDiT runner, run potentially
with an extended precision (fp32 by default). It is not a `diffusers` implementation.

**HL50.** One test answers one question: "Does this component, in this regime, with these inputs, work correctly?" A failed check belongs to one test, so only that test fails. A misattribution of failure due to a crash, a hang, or a difference of the "replay lists" between ranks ([requirements_RL.md](requirements_RL.md): RL80) is an accepted limitation of version 1.

**HL60.** A test fails for a deviation beyond its tolerance, a crash, a hang, nondeterminism, or any other detectable issue. Nondeterminism that a fidelity check override flag accepts (UC10, [requirements_IA.md](requirements_IA.md): IA50) gives a warning instead. An audit issue outside of the captured calls ([requirements_IB.md](requirements_IB.md): IB35) also gives a warning instead ([requirements_PM.md](requirements_PM.md): PM95). "Flaky" includes a crash and a hang.

**HL70.** **Working tests first.** Test coverage has priority over correct reports, for example a correct call identifier. A wrong report is acceptable as a documented limitation, possibly with a corresponding future-work item. A deviation from some requirements that a working test needs is permitted with a due documentation.

**HL80.** **Traceability and debuggability.** Each rank executing a model or its components should save a structured log of all events and situations related to execution decisions and defined by these requirements.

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

**HL120.** Multi-node model execution isn't supported, but single node multi-GPU is supported, hence a term "rank" is an alias to "local rank". A term "worker" is an alias to "local rank" too. An instance has N ranks with the numbers 0 to N-1. N is the number of processes that torchrun starts for the instance. The launcher starts torchrun as CI does with the `xdit` runner. The `num_gpus` field of the merged xDiT settings ([requirements_TD.md](requirements_TD.md): TD30) is a positive `int` (not a `bool`) or `None`; `None` means that the field is not set, and every other value is an error. The launcher builds the arguments of `xdit` as CI does: `--nproc_per_node=<num_gpus>` if the field is set, then the flags of TD50. Then it does with them what `xdit` does ([cli.py:181-197](../../../xfuser/cli.py#L181-L197)): it takes the torchrun options `--nproc_per_node`, `--nnodes`, `--node_rank`, `--master_addr` and `--master_port` out of them and gives these options to torchrun. N is the value of `--nproc_per_node`, so an `args` key `nproc_per_node` overrides `num_gpus`, as in CI. If no argument sets `--nproc_per_node`, the launcher computes N with the launch rule of xDiT itself, the `get_nproc_per_node()` function of [cli.py:62-81](../../../xfuser/cli.py#L62-L81), and with no other formula. When an argument sets `--nproc_per_node`, N is `int()` of its last value. N must be at least 1, and a value that `int()` rejects, for example `auto` or `gpu`, is an error. `int()` of the value of `--nnodes` must be 1, and `int()` of the value of `--node_rank` must be 0. An error in the build of the arguments of `xdit`, in the steps of `xdit` or in these checks is an error of the launcher (TD140). An exit of the argument parser is such an error, also the exit with code 0 that `--help` causes. N is the same for A and B (IB10). Each rank reports N in its `started=true` record (RL30), and the launcher checks the reported values (RL10). The pytest part does not compute N: for it, also in rerun mode, N of an instance is the `world_size` value in the log of rank 0 of that instance. If this log does not exist or has no `world_size` value, the instance has no records for the pytest part. Every part of the harness takes the set of ranks from N and never infers it from the files that exist. For the pytest part, a rank log that does not exist is a log without records.
*Rationale for `num_gpus`:* CI gives it to the runner as `--nproc_per_node` ([run.py:544-545](../../../../.ci/run.py#L544-L545)), before the flags of `args`. The ranks do not get the torchrun options, because the parser of the xDiT runner does not know them. xDiT rejects an N that does not match the parallel degrees ([config.py:262-264](../../../xfuser/config/config.py#L262-L264)), so the harness has no check of its own.

**HL130.** The pytest prototype integration in [_prototypes/pytest_integration/](../_prototypes/pytest_integration/) shows how a set of tests can share two expensive processes, select single cases, show live output, and leave no processes behind. The harness takes the parts that fit and changes them as these requirements mandate. The prototype is an implementation hint, not a binding rule, but the final implementation must have no weaker child process handling guarantees and child process console output visibility, than the prototype.

**HL140.** The harness itself must have a test set, ensuring the harness adheres to the requirements. Most important tests are (not exhaustive list):
- random rank fails fidelity check, or crashes, or hangs - the tests must ensure the harness causes correct pytest outcomes in any of these events, for all cases of the configuration.
- whichever permutation of logged statues for cases and calls could appear in rank log files, they are correctly reflected by pytest outcomes

The tests of the harness run on CPU only, unless the tested behavior needs a GPU. On CPU, the steps that use the device (the device synchronizations of RL65 and RL100, and the CUDA random-number states of IA20 and RL100) do nothing.

**HL150.** Comparison of floating-point values should be guarded against `NaN`s that could make them produce wrong results. Separate checks for `NaN`s are needed where it matters; generally, there should be no `NaN`s anywhere.

**HL160.** Whenever the document talks about serializing data into JSON, JSON strict mode (`allow_nan=False`) must be used. Encoding non-finite floating-point values (`NaN`, `Infinity`, `-Infinity`) into predefined strings on write and converting those strings back to floating-point values on read applies only to float-typed fields that can hold non-finite values — specifically metric value fields in the metrics file ([requirements_TM.md](requirements_TM.md): TM70) — never to string fields or to JSON files without non-finite floats (such as rank logs, rank inputs, or xDiT settings JSON). For such float-typed fields:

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
See [requirements_HLS.md](requirements_HLS.md)
