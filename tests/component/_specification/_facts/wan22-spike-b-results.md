# Instance B of Wan2.2 I2V in fp32 with blocked vendor packages: build, cast, dtype audit and replays of A

## Facts

The facts hold for the configuration `wan2_2.default.gfx950` with `num_inference_steps: 5`, the forced settings of
TD90, and the settings of B: Ulysses degree 8, parallel VAE, `attention_backend: sdpa_efficient`, no
`cross_attention_backend`, the vendor packages blocked, fp32 matrix precision, and the weights cast to fp32 after the
load. 8 ranks, one run.

1. **Build and run.** xDiT builds, initializes, runs the pipeline and cleans up with these settings, without an xDiT
   change, on all 8 ranks.
   1. The blocked packages are `aiter`, `flash_attn`, `flash_attn_interface`, `flex_block_attn`, `sageattention`,
      `sol_attn`, `transformer_engine`, `spas_sage_attn`, `flashinfer` and `flydsl`, each with a `None` entry in
      `sys.modules` before the first `import torch` ([sys-modules-none-block.md](sys-modules-none-block.md)). At the
      end of the run each entry is still `None`.
   2. After `initialize()`, the runtime state of xDiT uses `SDPA_EFFICIENT` as the self-attention and the
      cross-attention backend.
   3. `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False` and
      `torch.set_float32_matmul_precision("highest")`, set before the build, stay set after `initialize()` and after
      the run.
2. **Weights.** The runner loads the weights in bf16, and they are inference tensors, because `initialize()` runs
   under `inference_mode()`.

   | Component of `pipe.components` | Class | Parameters after the load | Buffers |
   |---|---|---|---|
   | `transformer`, `transformer_2` (each) | `xFuserWanTransformer3DWrapper` | 970 bf16, 125 fp32 | 2 fp32, 40 int64 |
   | `text_encoder` | `UMT5EncoderModel` | 242 bf16 | none |
   | `vae` | `AutoencoderKLWan` | 194 bf16 | none |

   1. The other components are not modules: `tokenizer` (`T5Tokenizer`), `scheduler`
      (`UniPCMultistepScheduler`), and `image_encoder` and `image_processor`, which are `None`.
   2. The in-place cast `t.data = t.data.to(torch.float32)` under `torch.inference_mode(t.is_inference())`
      ([inference-param-cast-outside.md](inference-param-cast-outside.md)) converts 970 + 970 + 242 + 194 tensors.
      After it, every floating parameter and buffer is fp32 and still an inference tensor; the int64 buffers stay
      int64. The cast takes 0.1-0.2 s per rank.
   3. A walk of the attributes of the runner model, two levels deep as `_set_eval_mode()` of xDiT does
      ([base_model.py:608-640](../../../../xfuser/model_executor/models/runner_models/base_model.py#L608-L640)),
      finds no module with weights outside `pipe.components`. No module of the components holds a tensor as a plain
      attribute (not a parameter or buffer).
   4. The records are the same on all 8 ranks.
3. **Dtype audit (IB30).** A `TorchDispatchMode` active around `runner.run()` and around each replay call sees
   100404-106542 operations in the run and 85938-88563 operations in the 51 replays of each rank. No operation has a
   floating or complex tensor less precise than fp32 among its inputs or outputs. No bookkeeping error occurs.
   1. The non-`aten` operations are only collectives: `_c10d_functional::all_to_all_single`, `wait_tensor` and
      `_wrap_tensor_autograd` (1600 each in the run; Ulysses), `c10d::send` and `c10d::recv_` (the halo exchange of
      the parallel VAE), `c10d::allgather_`, `c10d::_allgather_base_` and one `c10d::barrier` in the run.
   2. The operation counts differ between ranks because of the halo exchange: ranks 0 and 7 have one neighbor
      (1155 sends and 1218 receives, or the reverse), ranks 1-6 two (2373 of each).
   3. Limits: the audit does not see the operations inside composite operations under `inference_mode()`
      ([dispatch-mode-composite-ops.md](dispatch-mode-composite-ops.md)), kernels that bypass the dispatcher, and
      operations of other threads ([dispatch-mode-thread-local.md](dispatch-mode-thread-local.md)).
4. **Replays of the dumps of A** ([wan22-spike-a-results.md](wan22-spike-a-results.md)). All 51 dumped calls of each
   rank replay in B without an error, in the start order of A, with the RNG states of A, after `torch.load()` of
   A's files and a plain cast of the floating inputs to fp32. Each output of B is fp32; A's outputs are bf16.

   | Element | Max. absolute deviation | Max. relative L2 deviation | Min. cosine similarity |
   |---|---|---|---|
   | `pipe.transformer` | 0.105 | 0.0102 | 0.999948 |
   | `pipe.transformer.blocks[0]` | 0.708 | 0.0040 | 0.999992 |
   | `pipe.transformer.blocks[0].attn1` | 0.279 | 0.0077 | 0.999971 |
   | `pipe.transformer.blocks[0].attn2` | 0.0046 | 0.0022 | 0.999998 |
   | `pipe.transformer.blocks[-1]` | 0.787 | 0.0023 | 0.999997 |
   | `pipe.transformer_2` | 0.232 | 0.0095 | 0.999956 |
   | `pipe.transformer_2.blocks[0]` | 0.514 | 0.0030 | 0.999996 |
   | `pipe.transformer_2.blocks[0].attn1` | 0.156 | 0.0069 | 0.999976 |
   | `pipe.transformer_2.blocks[0].attn2` | 0.0017 | 0.0024 | 0.999997 |
   | `pipe.transformer_2.blocks[-1]` | 0.736 | 0.0024 | 0.999997 |
   | `pipe.vae.decode` | 0.292 | 0.0070 | 0.999976 |

   The values are the extremes over all calls of the element and all 8 ranks; the deviations are computed in
   float64 between the bf16 output of A (`aiter_bf16` attention, bf16 weights) and the fp32 result of B.
   1. The plain cast `.to(torch.float32)` keeps the sizes and strides of each input, but gives each cast tensor a
      storage of its own, of the size of the view, at offset 0. The `blocks[0]` hidden states, a chunk view at
      offset `rank * 48225280` of a 771604480-byte bf16 storage in A, become a 192901120-byte fp32 tensor at offset
      0. `.to()` makes a new tensor for each cast input, so storage sharing between cast inputs cannot be kept.
   2. Inputs that are not less precise than fp32 stay unchanged: the int64 `timestep` (stride `(0,)`) and the fp32
      RoPE tensors keep their storages, offsets and sharing.
5. **Memory and time per rank.** Device peaks (allocated / reserved, GiB) since the previous point: after
   `initialize()` 64.3 / 64.4; after the cast 128.2 / 169.6; during the run 132.4 / 171.3; during the replays
   136.5 / 157.4 (maxima over the ranks). The lowest free device memory at a point is 114.7 GiB of 288.0 GiB. The
   host peak (`ru_maxrss`) is 165.7 GiB per rank process. Times: `initialize()` 83 s, the run 88 s, the 51 replays
   104.5 s, in total 285 s; a replay of a transformer takes up to 7.5 s, of a block 0.19 s, of `decode` 1.6 s.

## Consequences

1. A reference instance B of IB10 can exist for this configuration: xDiT needs no change to build and run with the
   vendor packages blocked, `sdpa_efficient` attention and fp32 weights.
2. The IB20 cast of B can be an in-place `t.data` cast of the parameters and buffers of `pipe.components`, run in the
   inference mode of each tensor; for Wan2.2 no other module of the runner model holds weights.
3. For this configuration, the dtype audit of IB30 sees no operation with a dtype less precise than fp32, so B
   computes in fp32 within the limits of item: fact 3.3.
4. The fp32 weights double the device memory of the weights (about 64 GiB more per rank). With the cached bf16 blocks
   the reserved peak is about 171 GiB (184 GB), which leaves at least 114.7 GiB free on a 288 GB device; whether B
   fits on a 192 GB device is not shown.
5. A plain cast of the inputs of A does not keep storage offsets, storage sizes or storage sharing; a cast that must
   keep the layout of FD30.1 (RL100.2) needs its own implementation.
6. The deviations between A and B for these elements are in the range of a bf16-vs-fp32 difference (relative L2 at
   most about 1 %, cosine at least 0.99994); they are no tolerance proposal.

## How the facts were established

Run on 2026-12-16, plan Step 04 (spike B), with the throwaway script `harness/_temp/spike_wan22.py` in the mode
`--instance b` ([wan22-spike-b-results_code.md](wan22-spike-b-results_code.md) has the script), on the dumps of the
spike A run of [wan22-spike-a-results.md](wan22-spike-a-results.md).

1. Command, started in `xDiT/tests/component/` (a 20-minute limit for this run, by a decision of the user):

   ```bash
   /opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m \
       torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py --instance b
   ```

   Exit code 0; no process left after the run (`pgrep -f spike_wan22.py`).
2. Versions: xDiT commit `35117c0e39cae3b0be1cb8a3143c6a2ee37e32b5` with a clean `xfuser/` (no `xfuser/` change since
   commit `9c2ccd3c54bcb915626c3e376ac0995fa3a104dd` of spike A), torch `2.13.0+git3369fa2` (HIP 7.17.26374),
   diffusers `0.41.0.dev0` at commit `9f7aee48215c5d01b1d84b52058669710596c7ee`, Python 3.12.3,
   `TORCH_FORCE_WEIGHTS_ONLY_LOAD` unset, 8 AMD GPUs (gfx950, 288 GB each).
3. Flags: those of spike A with `--attention_backend sdpa_efficient` in place of `aiter_bf16`.
4. Answers of [plan/step_04.md](../plan/step_04.md): 8 that the run used:
   1. Q04.1: the `sys.modules` block of item: fact 1.1; `triton`, `yunchang` and `torch_npu` not blocked.
   2. Q04.2: the settings of item: fact 1 and their check after the parse.
   3. Q04.3: the cast of item: fact 2.2 for the modules of `pipe.components` and for the modules that the walk of item: fact 2.3
      finds (none); records of the dtype counts, the inference-tensor counts and the plain-attribute tensors.
   4. Q04.4: device peaks (reset after each point) and free memory at 4 points, host `ru_maxrss` at the end.
   5. Q04.5: plain `.to(torch.float32)` of the inputs less precise than fp32, layout records before and after the
      cast, RNG states of A, maximum absolute deviation, relative L2 deviation and cosine similarity in float64.
   6. Q04.6: 20 minutes for this run (the step says 40).
   7. Q04.7: the audit of item: fact 3, active only around `runner.run()` and each replay call; findings recorded, not
      fatal.
5. Each rank wrote `report_b.json` into `harness/_temp/data/spike/rank<r>/`; B wrote no dumps. The reports were
   deleted with the dumps of A after the step ([harness_tests.md](../harness_tests.md): 4.5).
