# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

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

**IA50.** Some components may be validly non-deterministic, hence each case / component path may have an instance-specific fidelity check override flag, set per case in the configuration call ([requirements_TD.md](requirements_TD.md): TD10). The flag is `false` by default, so by default each case (all calls of the case/component) must pass the fidelity check in A and in B. If the configuration does not set the flag of B, B uses the flag value of A. The flag does not change what the instances run: A and B always run the fidelity check according to the rules of [requirements_RL.md](requirements_RL.md): RL80 and RL100. It changes only the outcome: if the flag of an instance is set, a failed fidelity check on a rank of that instance does not fail the case by itself, and the case fixture issues a warning ([requirements_PM.md](requirements_PM.md): PM80). Other reasons, for example a deviation beyond the tolerance, still fail the case. The flag applies only to FIDELITY_FAILED: FIDELITY_READ_FAILED and FIDELITY_EXCEPTION (RL100) are not nondeterminism, so they fail the case also when the flag is set.

**IA60.** If the fidelity check override flag of an instance is not set for the case (IA50) and the fidelity check fails on any rank of that instance, this necessarily fails the pytest test function outcome even if output tolerances are within bounds.

**IA80.** A crash or a hang ends the instance. Version 1 does not recover. An exception that ends the instance counts as a crash. An exception of a component call does not end the instance by itself: the rank records it as CALL_EXCEPTION (RL60), FIDELITY_EXCEPTION or REPLAY_EXCEPTION (RL100) and continues as these requirements say. The rank ends if the device is not usable after the exception (RL65.2).

