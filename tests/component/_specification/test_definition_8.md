# Test definition

See [test_definition.md](test_definition.md)

## 8. Fidelity check override flags

1. Each case has one fidelity check override flag for A and one for B ([requirements_IA.md](requirements_IA.md): IA50).
2. The parameter `fidelity_check_override` of the configuration call maps a component path to the flag of A. A path
   that is not a key has the flag `False`.
3. `reference.fidelity_check_override` maps a component path to the flag of B. A path that is not a key has the flag
   of A (IA50). With its own flag, B can require a passed fidelity check where A does not, because B generally uses other kernels with
   other determinism expectations ([requirements_UC.md](requirements_UC.md): UC10).
4. Each key must be a key of `components`, and each value must be a `bool`. Other keys and values are errors during
   collection. Reason: after a typo in a path, the flag would have no effect, and nothing would show it.
5. **Effect.** A and B run the fidelity check of each call of their final replay lists also when the flag is set
   ([requirements_RL.md](requirements_RL.md): RL80, RL90, RL100). The flag changes only the outcome. If the flag of an instance is set, FIDELITY_FAILED on a
   rank of that instance does not fail the case by itself, and
   the case fixture issues a warning ([requirements_PM.md](requirements_PM.md): PM80). FIDELITY_READ_FAILED and FIDELITY_EXCEPTION still fail the case (IA50,
   IA60). [statuses.md](statuses.md) and [checks.md](checks.md) describe the outcomes.
