# Interception, dump, read-back and same-process replay of Wan2.2 I2V component calls

## Facts

The facts hold for the configuration `wan2_2.default.gfx950` with `num_inference_steps: 5` and the forced settings
of TD90 (Ulysses degree 8, parallel VAE, `attention_backend: aiter_bf16`), on 8 ranks, in one run.

1. **Interception.**
   1. Each hooked module element is an `nn.Module`, so the object rule with hooks applies ([component_paths_3.md](../component_paths_3.md): 3.2). The hooks were a forward pre-hook with `prepend=True, with_kwargs=True` and a forward hook with
      `with_kwargs=True, always_call=True` ([component_paths_5.md](../component_paths_5.md): 5.2.1). Classes: `pipe.transformer` and
      `pipe.transformer_2` are `xFuserWanTransformer3DWrapper`, `blocks[0]` and `blocks[-1]` are diffusers
      `WanTransformerBlock`, and `attn1` and `attn2` are diffusers `WanAttention`.
   2. `pipe.vae.decode` is the plain function `decode_guard` of xDiT
      ([vae_manager.py:350-377](../../../../xfuser/model_executor/models/runner_models/vae_manager.py#L350-L377)) in
      the instance dictionary of the `AutoencoderKLWan` object. A class swap of it fails with
      `TypeError: type 'function' is not an acceptable base type`, so the attribute rule applies. A
      `functools.wraps` wrapper set with `setattr(vae, "decode", wrapper)` replaces it and sees the call.
   3. `pipe` is an `xFuserWanImageToVideoPipeline`, not an `nn.Module`. The class swap of component_paths_5.md: 5.3.2 (a subclass with the metaclass, the names and the module of the class, and `__slots__ = ()`),
      works on it and can be undone.
   4. These mechanisms agree with component_paths_5.md: 5.6.3, for every element that the section lists.
   5. The signature of `decode_guard`, and thus of a `functools.wraps` wrapper of it, is `(*args, **kwargs)`.
      `functools.wraps` copies it from the bound method of the diffusers `apply_forward_hook` wrapper, which does not
      use `functools.wraps` itself
      ([accelerate_utils.py:43-48](../../../../../external/diffusers/src/diffusers/utils/accelerate_utils.py#L43-L48)).
   6. The interceptions saw every call on every rank: 4 calls of each `pipe.transformer` element, 6 calls of each
      `pipe.transformer_2` element, and 1 call of `pipe.vae.decode`. This agrees with [test_definition_3_3.md](../test_definition_3_3.md): 3.3.4. The calls start in the same order on all ranks.
2. **Types of the inputs and the outputs.** The same on all 8 ranks; only storage offsets and values differ.

   | Element | Inputs | Output |
   |---|---|---|
   | `pipe.transformer`, `pipe.transformer_2` | `args` an empty `tuple`; `kwargs` a `dict`: `hidden_states` bf16 `[1, 36, 21, 138, 104]`, `timestep` int64 `[1]` with stride `(0,)`, `encoder_hidden_states` bf16 `[1, 512, 4096]`, `encoder_hidden_states_image` `None`, `attention_kwargs` `None`, `return_dict` `False` | `tuple` of one bf16 tensor `[1, 16, 21, 138, 104]` |
   | `blocks[0]`, `blocks[-1]` | `args` a `tuple`: hidden states bf16 `[1, 9419, 5120]`, encoder hidden states bf16 `[1, 512, 5120]`, `temb` bf16 `[1, 6, 5120]`, and a `tuple` of two fp32 RoPE tensors `[1, 9419, 1, 128]`; `kwargs` an empty `dict` | bf16 tensor `[1, 9419, 5120]` |
   | `attn1` | `args` a `tuple`: bf16 `[1, 9419, 5120]`, `None`, `None`, and the `tuple` of two RoPE tensors; `kwargs` empty | bf16 tensor `[1, 9419, 5120]` |
   | `attn2` | `args` a `tuple`: bf16 `[1, 9419, 5120]`, bf16 `[1, 512, 5120]`, `None`, `None`; `kwargs` empty | bf16 tensor `[1, 9419, 5120]` |
   | `pipe.vae.decode` | `args` a `tuple` with bf16 `[1, 16, 21, 138, 104]`; `kwargs` `{"return_dict": False}` | `tuple` of one bf16 tensor `[1, 3, 81, 1104, 832]` |

   1. Each tensor is an exact `torch.Tensor`, strided, on `cuda:<local rank>`, not nested, not quantized, with
      `requires_grad=False`, `is_inference()` true, and no Python attributes. The other leaves are `None` and
      `bool`. No input contains an `nn.Module`.
   2. Views into larger storages:
      1. The hidden states of `blocks[0]` are the chunk of the rank (storage offset `rank * 48225280`) of the padded
         sequence: 75348 tokens plus 4 padding tokens give a 771604480-byte storage, 8 times the 96450560 bytes of
         the view ([transformer_wan.py:561-581](../../../../xfuser/model_executor/models/transformers/transformer_wan.py#L561-L581)).
         The inputs of `blocks[-1]` and of the attention modules are tensors of their own.
      2. The two RoPE tensors are views of two different 38580224-byte storages, at the chunk of the rank.
      3. `timestep` is `t.expand(1)` of the 5-element timestep tensor: a one-element view with stride `(0,)`, whose
         storage offset is the step index.
   3. The input image gives 1104x832 pixels, not the 1280x720 of the entry, because the runner resizes the image
      to the maximum area with its own aspect ratio
      ([wan.py:293-309](../../../../xfuser/model_executor/models/runner_models/wan.py#L293-L309)).
   4. The outputs of `pipe.transformer`, `pipe.transformer_2` and `pipe.vae.decode` are equal on all ranks
      (sha256 of the bytes).
3. **Save and load.** For each of the 408 calls (51 calls on 8 ranks), `torch.save()` of the inputs before the call
   and of the output after it, and `torch.load(weights_only=False)` under `torch.inference_mode()`, restore the
   type of each container and leaf, and for each tensor: the dtype, the device, the sizes, the strides, the storage
   offset, the storage size, the storage sharing among the inputs of the call, `requires_grad`, `is_inference()`,
   the values (sha256 of the byte view), and the content of the whole storage (sha256).
   1. `torch.save()` writes the whole storage of a view. A `.in.pt` file of `blocks[0]` has 854 MB; the views in it
      have 97 MB (hidden states) and 2 x 4.8 MB (RoPE). The dumps of all 408 calls have 142 GB, 17.75 GB per rank.
4. **Replay.** All 408 replays give outputs that are bitwise equal to the dumped outputs (dtype, sizes and bytes).
   1. Procedure: replays in the start order of the calls, the same on all ranks; hooks inactive; inputs read from
      the files under `torch.inference_mode()`; the CPU and CUDA RNG states of the pre-hook set before the call and
      the previous states restored after it; a device synchronization and a barrier before and after each replay;
      the call under `torch.inference_mode()`. Modules are called as `m(*args, **kwargs)`; `pipe.vae.decode` is
      replayed through the original `decode_guard`, not the attribute.
   2. The replay of a block or an attention module runs after the replay of its transformer call, so the state that
      the transformer forward sets (for example `_self_attn_kwargs["valid_kv_len"]`) is that of the same call. Other
      orders were not tested.
   3. Times per rank: `initialize()` 79 s, `run()` with the dumps 55 s, all 51 replays 31 s, total 175 s. One
      replay: a transformer 0.90 s, a block 0.021 s, `attn1` 0.017 s, `attn2` 0.001 s, `decode` 0.66 s.

## Consequences

1. The object rule with hooks, the attribute rule with `setattr`, and the replay targets of component_paths_5.md: 5, work on the real Wan2.2 objects, and the counts match the expected 4, 6 and 1 calls.
2. For this configuration, a fidelity check of these elements in A can pass bitwise; that it passes in every run is
   not shown by one run.
3. The data-file format must keep tuples, dicts, `None`, `bool` and plain strided CUDA tensors, including
   one-element tensors with stride 0 ([byte-view-one-element-stride.md](byte-view-one-element-stride.md)).
4. Saving inputs with their storages (FD30.1) costs disk: the chunk views of `blocks[0]` make its input files 8 times
   larger than the views, and these 11 elements at 5 steps need about 18 GB per rank.
5. A check that a wrapper keeps the signature of the original value is met trivially for `pipe.vae.decode`, whose
   original signature is already `(*args, **kwargs)`.
6. Interception and same-process replay of these elements need no change of xDiT.

## How the facts were established

Run on 2026-12-15, plan Step 03 (spike A), with the throwaway script `harness/_temp/spike_wan22.py`
([wan22-spike-a-results_code.md](wan22-spike-a-results_code.md) has the script).

1. Command, started in `xDiT/tests/component/`:

   ```bash
   /opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m \
       torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py
   ```

   Exit code 0; no process left after the run (`pgrep -f spike_wan22.py`).
2. Versions: xDiT commit `9c2ccd3c54bcb915626c3e376ac0995fa3a104dd` with a clean `xfuser/`, torch
   `2.13.0+git3369fa2` (HIP 7.17.26374), diffusers `0.41.0.dev0` at commit `9f7aee48215c5d01b1d84b52058669710596c7ee`,
   Python 3.12.3, `TORCH_FORCE_WEIGHTS_ONLY_LOAD` unset, 8 AMD GPUs (gfx950).
3. Flags: `--model Wan-AI/Wan2.2-I2V-A14B-Diffusers --prompt <the prompt of the entry> --height 720 --width 1280
   --input_images /app/data/wan_input.jpg --num_frames 81 --ulysses_degree 8 --use_parallel_vae --seed 42
   --num_iterations 1 --num_inference_steps 5 --attention_backend aiter_bf16 --warmup_calls 0`.
4. Answers of [plan/step_03.md](../plan/step_03.md): 8 that the run used:
   1. Q03.1: hooked `pipe.transformer`, `pipe.transformer.blocks[0]`, `.blocks[0].attn1`, `.blocks[0].attn2`,
      `.blocks[-1]`, the same five elements of `pipe.transformer_2`, and `pipe.vae.decode`, on all 8 ranks.
   2. Q03.2: the forced settings of TD90 applied, and a check after the parse confirmed them.
   3. Q03.3: each rank called `setup_logging()`, built the flags inline by the CI rules, parsed them with the xDiT
      runner parser, built `xFuserModelRunner(vars(ns))`, called `print_args()`, `preprocess_args()` and
      `initialize()`, installed the hooks, called `run()` once under `torch.inference_mode()` without `save()`, waited
      at a barrier, replayed, and called `cleanup()`.
   4. Q03.4: a 20-minute `timeout`.
   5. Q03.5: the bitwise comparison of RL100.6 (byte views, [torch-bitwise-equality.md](torch-bitwise-equality.md)),
      with the maximum absolute deviation in float64 for each differing tensor (none differed); RNG states as in
      item: fact 4.1; no other state restored.
   6. Q03.6: the hooks catch each `Exception` of their own work and record it; no hook error, no failed save and no
      failed load occurred.
5. Each rank wrote `report.json` and its dumps into `harness/_temp/data/spike/rank<r>/`. Each call has
   `<seq>_<element>_<n>.in.pt` (`element`, `n`, `args`, `kwargs`, `cpu_rng`, `cuda_rng`) and
   `<seq>_<element>_<n>.out.pt` (`output`). The read-back check compares a description of each input and output at
   dump time with the description after the load; the comparison of the descriptions across ranks gave the rank
   independence of item: fact 2.
