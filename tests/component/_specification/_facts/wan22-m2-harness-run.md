# Instance B of the harness on Wan2.2 I2V after a run of A: statuses, durations, deleted files and data size

## Facts

The facts hold for one run of the rank program of the harness for B, without the launcher, in the configuration directory of the run of A of [wan22-m1-harness-run.md](wan22-m1-harness-run.md). The configuration is `wan2_2.default.gfx950` with `num_inference_steps: 5`, on 8 ranks. The parameters of B are `float32`, `sdpa_efficient` and no cross-attention backend. The cases are `pipe.transformer`, `pipe.transformer.blocks[0]`, `pipe.transformer_2:5` and `pipe.vae.decode`.

1. **Statuses.** Each rank has the 10 calls of A: 4, 4, 1 and 1 for these cases. Each of the 80 calls has exactly ABOUT_TO_START, DUMPED, PRE_FIDELITY, FIDELITY_PASSED, PRE_REPLAY and REPLAYED, in this order. Each rank log has `started=true world_size=8`, ends with `finished=true`, and has no other status and no `exception=`, `audit_issues=` or `warnings=`. torchrun exits with 0.
2. **Deletion.** None of the 160 files that the DUMPED records of B name exists after the run. All 160 data files of A and all 80 files of the REPLAYED records exist.
3. **Durations.** The time stamps have a resolution of 1 second. The job had shared GPUs, so the values are weak evidence of performance.

   | Interval | Shortest and longest rank | Default deadline of B ([requirements_TD.md](../requirements_TD.md): TD100) |
   |---|---|---|
   | `phase=initialization` | 5 s | 600 s since the last record |
   | `phase=loading`, with the weight cast | 34-36 s | 600 s |
   | `phase=run` | 122-124 s; 117-119 s without the last `duration_excluded` of 5.0-5.1 s | 1200 s |
   | `phase=after_run` | below 1 s | 120 s |
   | `phase=replay` | 130 s | no deadline for the phase |
   | `phase=cleanup` | 8-9 s | 120 s |
   | longest capture of a call: `pipe:1.transformer:1` | 18 s | 240 s |
   | longest fidelity check: `pipe:1.transformer:3` | 20 s | 240 s |
   | longest replay of the inputs of A: `pipe:1.transformer:2` | 19 s | 240 s |
   | longest time between two records | 39 s | 600 s |

   1. Most fidelity checks and replays of a transformer call take 7-8 s. Single ones take 17-20 s, on all ranks at the same time. The probable cause is an eviction of the GPU queues by the driver ([kfd-eviction-slow-calls.md](kfd-eviction-slow-calls.md)), but this run did not record evictions. The barriers make all ranks wait for the slowest one, so the rank logs do not show which rank was slow.
   2. The job took 304 s, with the start of the driver.
4. **Data size.** The 80 replay files have 14.1 GB, 1.8 GB for each rank. The replay file of `decode` has 893 MB. The files of A have 35.5 GB. The size of the deleted files of B was not measured. An estimate from the files of A with twice the bytes for each element is about 8 GB for each rank, thus about 63 GB for 8 ranks at the same time.
5. **Outputs.** All outputs of the replays are `float32`, finite and not constant. The replays of the two transformers and of `decode` have the same bytes on all ranks. Those of `blocks[0]` differ, because each rank has its own chunk of the sequence. Against the `bfloat16` outputs of A, the relative L2 deviation is at most 0.0102 and the cosine similarity at least 0.999948, in the range of [wan22-spike-b-results.md](wan22-spike-b-results.md): fact 4.

## Consequences

1. The rank program of B, with the weight cast, the cast of the inputs of A and the deletion of the files, works on the real Wan2.2 model without a change of xDiT.
2. The default deadlines of B have a large reserve for this configuration: `phase=run` uses about 10 % of its deadline, and the longest call about 8 %.
3. The duration of a call can be more than two times that of a similar call. A deadline for a call needs a reserve for that.
4. The disk must have space for the files of A, the replay files and the dumped files of B at the same time: about 113 GB for these four cases at 5 steps, with the estimate of fact 4.
5. The run does not show the support checks (IB80), the dtype audit (IB30), the handling of FD30.4-FD30.5 and the enforcement of the deadlines, because the harness does not have them at this commit.

## How the facts were established

Run on 2026-12-31, plan Step 41 (milestone M2), with `harness/_temp/milestone_driver.py`.

1. Command, started in `xDiT/tests/component/`:

   ```bash
   /opt/brr/brr run --gpus 8 -- env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
       timeout 13m python harness/_temp/milestone_driver.py B
   ```

2. Versions: xDiT commit `aec97773fe56fe20662671536a4e9bbb900f6f2b` with clean `xfuser/` and `harness/`, torch `2.13.0+git3369fa2`, diffusers `0.41.0.dev0` at commit `9f7aee48215c5d01b1d84b52058669710596c7ee`, Python 3.12, 8 AMD GPUs (gfx950). `XDITTEST_RUNNER_FACTORY` was not set.
3. The script of [wan22-m2-harness-run_code.md](wan22-m2-harness-run_code.md) read the rank logs and checked the calls, the statuses and the files of facts 1-4. It compared the replay files with the outputs files of A in float64 on the CPU.
