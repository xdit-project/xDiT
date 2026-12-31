# Instance A of the harness on Wan2.2 I2V: statuses, replay order, durations and data size

## Facts

The facts hold for one run of the rank program of the harness, without the launcher, for the configuration `wan2_2.default.gfx950` with `num_inference_steps: 5` and the forced settings of TD90, on 8 ranks. The cases are `pipe.transformer`, `pipe.transformer.blocks[0]`, `pipe.transformer_2:5` and `pipe.vae.decode`.

1. **Statuses.** Each rank has 4, 4, 1 and 1 selected calls for these cases. Each of the 80 calls has exactly ABOUT_TO_START, DUMPED, PRE_FIDELITY and FIDELITY_PASSED. Each rank log ends with `finished=true`, has the six phases, and has no other status, no `exception=`, no `audit_issues=` and no `warnings=`. torchrun exits with 0.
2. **Replay order.** The harness replays the calls in the order of their DUMPED records, which is the same on all ranks. Thus each call of `blocks[0]` is replayed directly before the transformer call that contains it. The replays are bitwise equal in this order too. [wan22-spike-a-results.md](wan22-spike-a-results.md): fact 4 has the opposite order.
   1. The forward of the transformer sets `valid_kv_len` for its blocks outside of their arguments ([transformer_wan.py:655](../../../../xfuser/model_executor/models/transformers/transformer_wan.py#L655)). It depends only on the sequence length and the padding, which are equal in all calls of this configuration. The run does not test calls with different shapes.
3. **Outputs.** All saved outputs are finite and not constant. The outputs of the two transformers and of `decode` have the same bytes on all ranks. The outputs of `blocks[0]` differ between the ranks, because each rank has its own chunk of the sequence.
4. **Durations.** The time stamps of the rank log have a resolution of 1 second. The job had shared GPUs, so the values are weak evidence of performance.

   | Interval | Shortest and longest rank | Default deadline of A ([requirements_TD.md](../requirements_TD.md): TD100) |
   |---|---|---|
   | `phase=initialization` | 7 s | 300 s since the last record |
   | `phase=loading` | 83-89 s | 300 s |
   | `phase=run` | 44-50 s; 41.5-47.5 s without the last `duration_excluded` of 2.5-2.6 s | 600 s |
   | `phase=after_run` | below 1 s | 120 s |
   | `phase=replay` | 19 s | no deadline for the phase |
   | `phase=cleanup` | 8 s | 120 s |
   | one call in `phase=run` | at most 6 s (the first transformer call) | 120 s |
   | one fidelity check | at most 1 s, with one exception of 13 s | 120 s |

   1. The exception is the fidelity check of `pipe:1.transformer:3.blocks[0]:1`. It takes 13 s on all ranks at the same time, while the checks of the three other calls of `blocks[0]` take at most 1 s. The probable cause is an eviction of the GPU queues by the driver ([kfd-eviction-slow-calls.md](kfd-eviction-slow-calls.md)), but this run did not record evictions. The interval contains the read of the files, two barriers, the call and the comparison, and the barriers make all ranks wait for the slowest one, so the rank logs do not show which rank or which step was slow.
   2. The complete job took 170 s after the grant of the GPUs.
5. **Data size.** The 160 data files have 35.5 GB, 4.4 GB for each rank. The inputs file of one `blocks[0]` call has 854 MB, and the outputs file of `decode` has 446 MB.

## Consequences

1. The capture, the read of the files and the fidelity checks of the harness work on the real Wan2.2 model without a change of xDiT.
2. A replay of a block before its transformer call is not a source of differences for this configuration. A model whose parent call sets state that changes between the calls can behave differently.
3. The default deadlines of A have a large reserve here: the longest interval uses about 30 % of its deadline.
4. The duration of one fidelity check can be more than ten times that of a similar one. A deadline for a call needs a reserve for that.
5. These four cases at 5 steps need about 36 GB of disk space for A.

## How the facts were established

Run on 2026-12-29, plan Step 31 (milestone M1), with `harness/_temp/milestone_driver.py`.

1. Command, started in `xDiT/tests/component/`:

   ```bash
   /opt/brr/brr run --gpus 8 -- env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
       timeout 13m python harness/_temp/milestone_driver.py A
   ```

2. Versions: xDiT commit `20b56a33595d71fb0c7a8ce97f23dcfc0616f8c1` with clean `xfuser/` and `harness/`, torch `2.13.0+git3369fa2` (HIP 7.17.26374), diffusers `0.41.0.dev0` at commit `9f7aee48215c5d01b1d84b52058669710596c7ee`, Python 3.12.3, 8 AMD GPUs (gfx950). `XDITTEST_RUNNER_FACTORY` was not set.
3. A script decoded the 8 rank logs as JSON lines. It compared the sequence of the statuses of each call, the number of calls of each case and the order of the replays with the expected values, and checked that each file of the DUMPED records exists. A phase lasts from its `phase=` record to the next one, or to `finished=true`.
4. For fact 3, the script read each outputs file with `read_outputs()` on the CPU, tested the values, and compared the sha256 of the bytes between the ranks.
