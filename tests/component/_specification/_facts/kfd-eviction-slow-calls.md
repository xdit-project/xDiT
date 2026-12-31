# Slow component calls: the GPU driver evicts the queues while the kernel migrates host pages

## Facts

The facts hold for Wan2.2 I2V (`wan2_2.default.gfx950`, `num_inference_steps: 5`, 8 ranks) with the settings of [wan22-m1-harness-run.md](wan22-m1-harness-run.md) for A and of [wan22-m2-harness-run.md](wan22-m2-harness-run.md) for B, on the development machine. The jobs had shared GPUs, but the `brr` log shows no other job during the runs.

1. **Place of the time.** The extra time is inside the `duration=` of a call. It is not in the read or the write of the data files, the barriers or the comparison. A run without probes: `pipe:1.transformer:2` in the fidelity check of A took 16.86 s, and the other transformer calls of the replay phase 0.90-1.38 s. All interval parts outside of the call were at most 0.6 s in A.
2. **The kernels do not run slowly.** In the slow calls of A, the ranks submit all work in 0.05-0.06 s, and then one interval of 14.6-15.2 s between two GPU events contains almost all of the extra time. During it, all 8 GPUs have a utilization of 0-1 % and about 240 W, against about 1150 W in a normal call. No garbage collection of more than 1 ms and no retry of the torch allocator occurs. The stalled GPU can be in a block part without a collective (`ffn` of block 18 on rank 0), while the other ranks wait in the next all-to-all.
3. **Queue evictions.** `/sys/class/kfd/kfd/proc/<host pid>/stats_<gpu>/evicted_ms` is the time in which the driver (KFD) kept the queues of a process off the GPU. It grew by up to 14.6 s in a call of A of 15.8 s, and by up to 9.4 s for one process in calls of B of 18.6 s and 20.3 s. In calls with a normal duration it grew by 0 to about 0.4 s, mostly by 0. The counter grows only when the queues are restored.
4. **Page migration.** `pgmigrate_success` of `/proc/vmstat` grows at the same time. In the 15.8 s call of A, the kernel migrated pages without a pause from 0.5 s to 13.1 s after the start of the call, and the queues were restored from 13.7 s to 15.6 s. In a run of B without the harness work, 757 of 833 samples (0.1 s each) with growing `evicted_ms` also had page migrations, against 192 of 3330 other samples.
5. **Not caused by the harness work.** A process that only built the model and called `runner.run()` repeatedly, without interception, data files or replays, had the same effect. With the settings of B, 10 of 40 transformer calls took 8.4-13.3 s in place of 7.5 s (the first one also contains the warm-up), all with evictions. With the settings of A, 2 of 80 calls took 1.7 s and 2.3 s in place of 0.9 s; this run did not record the evictions.
6. **Not shown.**
   1. The link from the migration to the eviction is an inference from the times. The known mechanism is that the driver must stop the queues when the kernel moves host pages that are mapped for the GPU.
   2. The source of the migrations is not proven. `vm.compaction_proactiveness` is 20 and direct compaction (`compact_stall`) is rare in the samples with evictions, so the background compaction of the kernel is the most probable source.
   3. No run had the compaction switched off, because this is a setting of the whole machine.
   4. The longest stalls (14-15 s) occurred only in runs with the harness work. The data files fill the page cache, which can cause more compaction. The number of runs is too small to show it.

## Consequences

1. A slow call is not evidence of a slow kernel or of a defect of xDiT. Check the growth of `evicted_ms` during the call first.
2. A benchmark or a user run on such a machine has the same stalls. One duration of a call or of a run is weak evidence, also with exclusive GPUs, because the cause is on the host.
3. A deadline for a call needs a reserve of at least 15 s for this effect.
4. The replays stay bitwise equal: all 80 fidelity checks of A and all 80 of B passed in each run with stalls.

## How the facts were established

Runs on 2026-12-31: two complete runs of A and of B and one more of A with probes, and one run each of A and B settings without the harness work (8 and 4 pipeline runs).

1. Harness: a copy of the working tree at commit `0dff27c9a0e427289de4e93f909ff48dfb079af8` with uncommitted changes of `harness/`, which write `duration=` (requirements_RL.md: RL75). `xfuser/` was clean. torch `2.13.0+git3369fa2` (HIP 7.17.26374), kernel `6.8.0-138-generic`, `amdgpu` `6.16.2`, 8 AMD GPUs (gfx950), 16 CPU cores, 3 TB of memory.
2. The first run had no probes. The other runs had GPU events around each block and its `attn1`, `attn2` and `ffn`, `amd-smi monitor` each 0.4 s, and from the second probed run on a sampler of `evicted_ms` and `/proc/vmstat` each 0.1 s. [kfd-eviction-slow-calls_code.md](kfd-eviction-slow-calls_code.md) has the sampler and the probes.
3. In the first probed run of A, a stack dump with `py-spy` slowed the calls 2-4. Their durations are not used here.
