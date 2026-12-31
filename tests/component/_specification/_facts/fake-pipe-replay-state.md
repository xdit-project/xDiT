# Reconstructing the CPU result of a fake pipeline replay from A's input file

## Facts

1. On two CPU ranks, for both calls of `pipe` per rank, B's saved `float32` replay result exactly matched `2 * x.float() + 1 + noise`. The probe took `x` from A's input file for that rank and call. It restored the CPU state from the same file into a separate `torch.Generator` and drew `noise` with `torch.rand` in `float32` in the shape of `x`.
2. In a separate run with only the state source changed to B's input file for the same rank and call, all four pipeline results differed from that calculation. Each call still reached REPLAYED and passed B's fidelity check. The checks of the first block's values also passed.

Limits include the [fake runner](../../harness/testing/fake_runner.py#L19-L55), its contiguous 2 by 3 CPU inputs, and one run per variant. If A and B save identical states, using the wrong file for the state can give the same result. The probe did not cover a GPU.

## Consequences

1. A test can check which instance supplied the random-number state by using distinct saved states and comparing the pipeline result with a draw in the reference dtype. A's lower-precision output can contain [different noise](noise-depends-on-dtype.md#L5-L13).
2. The first block consumes no randomness. Its later inputs contain the effects of earlier draws already. Replaying that block can verify the input values without testing which state the pipeline replay used.

## How the facts were established

[CPU experiment](fake-pipe-replay-state_code.md) on 2026-12-31 with Python 3.12.3, torch `2.13.0+git3369fa2`, pytest 9.0.3 and xDiT `fb46b22d0c2bcd1d6ad4317318d168196f02f9cb`. The [two-rank fixture](../../harness/harness_tests/cpu/test_rank_a_then_b.py#L48-L74) ran A and B. The probe changed only the state returned by [the replay read](../../harness/replay.py#L174-L201) in a temporary copy. The unmodified [call path](../../harness/replay.py#L208-L237) installed that state for the forward pass. The [pipeline](../../harness/testing/fake_runner.py#L63-L70) runs the linear block and then the noise block.
