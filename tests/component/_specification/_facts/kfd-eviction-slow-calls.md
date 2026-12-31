# Slow component calls: proactive memory compaction makes the GPU driver evict the queues

## Facts

The facts hold for Wan2.2 I2V (`wan2_2.default.gfx950`, `num_inference_steps: 5`, 8 ranks) with the settings of [wan22-m1-harness-run.md](wan22-m1-harness-run.md) for A and of [wan22-m2-harness-run.md](wan22-m2-harness-run.md) for B, on the development machine. The jobs had shared GPUs, but the `brr` log shows no other job during the runs.

1. **Place of the time.** The extra time is inside the `duration=` of a call. It is not in the read or the write of the data files, the barriers or the comparison. A run without probes: `pipe:1.transformer:2` in the fidelity check of A took 16.86 s, and the other transformer calls of the replay phase 0.90-1.38 s. All interval parts outside of the call were at most 0.6 s in A.
2. **The kernels do not run slowly.** In the slow calls of A, the ranks submit all work in 0.05-0.06 s, and then one interval of 14.6-15.2 s between two GPU events contains almost all of the extra time. During it, all 8 GPUs have a utilization of 0-1 % and about 240 W, against about 1150 W in a normal call. No garbage collection of more than 1 ms and no retry of the torch allocator occurs. The stalled GPU can be in a block part without a collective (`ffn` of block 18 on rank 0), while the other ranks wait in the next all-to-all.
3. **Queue evictions.** `/sys/class/kfd/kfd/proc/<host pid>/stats_<gpu>/evicted_ms` is the time in which the driver (KFD) kept the queues of a process off the GPU. It grew by up to 14.6 s in a call of A of 15.8 s, and by up to 9.4 s for one process in calls of B of 18.6 s and 20.3 s. In calls with a normal duration it grew by 0 to about 0.4 s, mostly by 0. The counter grows only when the queues are restored.
4. **Page migration.** `pgmigrate_success` of `/proc/vmstat` grows at the same time. In the 15.8 s call of A, the kernel migrated pages without a pause from 0.5 s to 13.1 s after the start of the call, and the queues were restored from 13.7 s to 15.6 s. In a run of B without the harness work, 757 of 833 samples (0.1 s each) with growing `evicted_ms` also had page migrations, against 192 of 3330 other samples.
5. **Not caused by the harness work.** A process that only built the model and called `runner.run()` repeatedly, without interception, data files or replays, had the same effect. With the settings of B, 10 of 40 transformer calls took 8.4-13.3 s in place of 7.5 s (the first one also contains the warm-up), all with evictions. With the settings of A, 2 of 80 calls took 1.7 s and 2.3 s in place of 0.9 s; this run did not record the evictions.
6. **Cause: proactive compaction.** The runs without the harness work and with the settings of B, with the host setting `vm.compaction_proactiveness` changed between them. The table has the calls 2-40; a normal call takes 7.52 s.

   | `vm.compaction_proactiveness`, in the order of the runs | Calls over 7.6 s | Slowest call | Sum of the extra time | Migrated pages |
   |---|---|---|---|---|
   | 20 (the default) | 16 of 39 | 13.3 s | 27.5 s | 2.9 million |
   | 20 | 12 of 39 | 14.5 s | 19.4 s | 3.5 million |
   | 0 | 0 of 39 | 7.55 s | 0.5 s | 0 |
   | 20 | 12 of 39 | 24.8 s | 47.5 s | 5.3 million |

   1. The number of direct compactions (`compact_stall`) was similar with 0 (4786) and with 20 (3772-4937), so they are not the cause.
   2. A write of a value above 0 starts a compaction at once (upstream kernel source, `compaction_proactiveness_sysctl_handler()`). The last run started 5 minutes after the write, when pages still moved from time to time. This can have made its stalls longer.
7. **Not shown.**
   1. The trigger of the evictions in the driver. In the upstream source (Linux v6.16, not the installed module), `amdgpu_amdkfd_evict_userptr()` stops the queues when the kernel moves a host page that is mapped for the GPU, and `amdgpu_amdkfd_restore_userptr_worker()` tries again as long as other mapped pages move. The path for shared virtual memory in `kfd_svm.c` is similar. The runs did not record which path is used.
   2. If the data files of the harness make the stalls worse. Stalls of 14-25 s also occur without them.
   3. The cause of evictions of about 10 ms without migrations, and of longer ones during the load of the model. The short ones have no visible effect on the calls.

## Consequences

1. A slow call is not evidence of a slow kernel or of a defect of xDiT. Check the growth of `evicted_ms` during the call first.
2. A benchmark or a user run on such a machine has the same stalls. One duration of a call or of a run is weak evidence, also with exclusive GPUs, because the cause is on the host.
3. A deadline for a call needs a reserve of at least 25 s for this effect.
4. `vm.compaction_proactiveness=0` on the host removes the stalls. It needs root on the host and applies to the whole machine. A container cannot set it if its `/proc/sys` is read-only.
5. The replays stay bitwise equal: all 80 fidelity checks of A and all 80 of B passed in each run with stalls.

## How the facts were established

Runs on 2026-12-31: two complete runs of A and of B and one more of A with probes, and runs without the harness work: one with the settings of A (8 pipeline runs) and four with the settings of B (4 pipeline runs each).

1. Harness: a copy of the working tree at commit `0dff27c9a0e427289de4e93f909ff48dfb079af8` with uncommitted changes of `harness/`, which write `duration=` (requirements_RL.md: RL75). `xfuser/` was clean. torch `2.13.0+git3369fa2` (HIP 7.17.26374), kernel `6.8.0-138-generic`, `amdgpu` `6.16.2`, 8 AMD GPUs (gfx950), 16 CPU cores, 3 TB of memory.
2. The first run had no probes. The other runs had GPU events around each block and its `attn1`, `attn2` and `ffn`, `amd-smi monitor` each 0.4 s, and from the second probed run on a sampler of `evicted_ms` and `/proc/vmstat` each 0.1 s. [kfd-eviction-slow-calls_code.md](kfd-eviction-slow-calls_code.md) has the sampler and the probes.
3. In the first probed run of A, a stack dump with `py-spy` slowed the calls 2-4. Their durations are not used here.
