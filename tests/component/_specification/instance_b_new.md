# Instance B

Instance B runs the rank program of A ([instance_a.md](instance_a.md)) with its own xDiT settings and with its own steps at the extension points of [instance_a_2_4.md](instance_a_2_4.md): 2.4. This document defines the xDiT settings that only B gets, the blocked vendor packages, the field `reference` of the rank input, the mantissa rule in the code, the weight cast, how A and B get the same ranks and the same cases, the cast of the inputs of A, and the deletion of the dumped files.

## 1. xDiT settings of B

1. **Place.** These settings are the layer of [test_definition_3_2.md](test_definition_3_2.md): 3.2.3. It applies in B only, on the result of the layer of test_definition_3_2.md: 3.2.2. The introduction of test_definition_3_2.md: 3.2 gives the order of the keys.
2. **Set.** The layer sets these keys of `args`:

   | Key | Value | Requirement |
   |---|---|---|
   | `attention_backend` | The self-attention backend of B ([test_definition_4.md](test_definition_4.md): 4.2) | [requirements_IB.md](requirements_IB.md): IB10.3, IB80 |
   | `cross_attention_backend` | The cross-attention backend of B, if the user gave one (test_definition_4.md: 4.3). Otherwise the layer removes the key. | IB10.3, IB80 |
   | `gemm_quantization` | `none` | IB10.2 |

   Reason to set `gemm_quantization` and not to remove it: with an explicit value, xDiT also ignores `use_fp8_gemms`, `use_fp4_gemms` and `use_int8_gemms` ([args.py:620-626](../../../xfuser/config/args.py#L620-L626)).
3. **Remove.** The layer removes these keys of `args`:

   | Purpose | Keys | Requirement |
   |---|---|---|
   | No quantization | `gemm_config`, `use_fp8_text_encoder`, `fp8_precision_override_prefix_patterns`, `fp8_precision_override_suffix_patterns`, `use_fp8_gemms`, `use_fp4_gemms`, `use_int8_gemms` | IB10.2 |
   | No step cache | `cache_method`, `cache_config`, `use_teacache`, `use_fbcache` | IB10.5 |
   | No FP8 communication | `use_fp8_comms`, `fp8_comms_scale`, `fp8_comms_safety_factor` | IB10.5 |
   | No hybrid schedules | `use_hybrid_attn_schedule`, `hybrid_attn_schedule`, `hybrid_attn_low_precision_backend`, `hybrid_attn_high_precision_backend`, `num_hybrid_attn_high_precision_steps`, `use_hybrid_gemm_schedule`, `num_hybrid_gemm_high_precision_steps` | IB10.5 |
   | No custom all-to-all transport | `attention_a2a`, `attention_a2a_hadamard`, `attention_a2a_output`, `ulysses_a2a`, `ulysses_sdma_head_groups`, `ulysses_sdma_group_streams`, `ulysses_sdma_overlap_qkv` | IB10.5 |
   | No backend-specific attention options | `solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`, `sparseattn_block_size`, `mha_v4_kv_splits`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance` | IB10.5 |
   | No options of the sparse backends | `spargeattn_simthreshold`, `spargeattn_cdfthreshold`, `spargeattn_reorder_sequence`, `use_spargeattn_static_block_mask`, `sol_attn_tau`, `sol_attn_thresh_type`, `sol_attn_kv_splits`, `sol_attn_sink_tokens`, `sol_attn_sink_start`, `vsa_block_size`, `vsa_top_k`, `vsa_top_k_ratio`, `vsa_drop_rates`, `vsa_prob_threshold`, `vsa_reorder_sequence`, `use_vsa_static_block_mask`, `use_vsa_first_frame_mask`, `vsa_collect_density`, `bsa_sparsity`, `bsa_cdf_threshold`, `use_ssta_sparse_text_to_image` | IB10.5 |
   | No separate window backend | `vdn_window_backend` | IB10.3-IB10.5 |

   User's decision for each row.
   1. **Reason to remove a key.** A removed key gives the default of the xDiT parser, so the harness holds no copy of the defaults. A value `None` is not possible, because the flag builder makes the text `None` from it ([test_definition_3_1.md](test_definition_3_1.md): 3.1.6).
   2. **Reason for the options that depend on another one.** xDiT raises `ValueError` for many of these options when the quantization profile or the backend that they need is absent. For example, `use_fp8_text_encoder` needs a profile with FP8, and 35 of the 146 entries of the CI benchmark files set it ([_facts/quant-off-breaks-ci-settings.md](_facts/quant-off-breaks-ci-settings.md)).
   3. **Reason for the options of the sparse backends.** No dense backend reads them, so they change no result of B. IB10.5 excludes them, and without the removal each new xDiT version needs a check that no dense code reads them.
   4. **Reason for `vdn_window_backend`.** Only the model VDN-H3 has this option. There it has priority over `attention_backend` ([minimax_h3.py:1318-1325](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L1318-L1325)), so B would run the backend of A.
4. **Keep.** The layer changes no other key. Thus B keeps, for example, the parallel degrees, `vae_dtype`, `memory_efficient_replicated_load` and `memory_efficient_sharding`. The last two select how the weights get to the ranks, and not a dtype. An option inside the value of a key that the layer sets or removes is an exception: item: 6.1.
5. **Names.** Each key of item: 1.2-1.3 is also the name of the setting in the xDiT parser (the `dest` of the option), which `expected_fields` needs ([instance_a_2_2.md](instance_a_2_2.md): 2.2.3).
6. **Builder.** `instance_settings_b(merged: Mapping[str, Any], *, self_attention_backend: str, cross_attention_backend: str | None) -> InstanceSettings` of `harness/settings.py` applies the layers of B to the merged xDiT settings. It gets the two backends as plain values and not as a `harness.Reference`, so code that has no configuration call can use it. The two parameters are keyword-only, because a call that swaps two `str` values raises no error.
7. **Models that reject the default backend.** Some models accept `sdpa`, but not the default `sdpa_efficient` ([known_limitations.md](known_limitations.md): 69).

## 2. Vendor packages and matrix precision

`process_setup()` of B does these steps in this order. The rank has imported no torch and no xfuser before it ([instance_a_2_3.md](instance_a_2_3.md): 2.3.3).

1. **Block of the vendor packages** (IB10.4). For each package of the list, `process_setup()` sets `sys.modules[<name>] = None`.
   1. **List:** `aiter`, `flash_attn`, `flash_attn_interface`, `flex_block_attn`, `sageattention`, `sol_attn`, `transformer_engine`, `spas_sage_attn`, `flashinfer`, `flydsl` and `mori`. The list is one constant of `harness/instance_b.py`. Wan2.2 builds and runs in B without an xDiT change when all of them except `mori` are blocked ([_facts/wan22-spike-b-results.md](_facts/wan22-spike-b-results.md): fact 1).
   2. **`mori`** is the library of the custom all-to-all transport of the attention. xDiT imports it only inside functions of this transport ([attention_a2a.py:340](../../../xfuser/core/distributed/attention_a2a.py#L340-L340), [attention_a2a.py:483](../../../xfuser/core/distributed/attention_a2a.py#L483-L483), [attention_a2a.py:861](../../../xfuser/core/distributed/attention_a2a.py#L861-L861)). If a setting of this transport reaches B by mistake, the block gives an error and not a result of the custom transport (User's decision).
   3. **Effect.** `import <name>`, `from <name> import <x>` and `import <name>.<submodule>` raise `ModuleNotFoundError`. `importlib.util.find_spec("<name>")` returns `None`. `importlib.util.find_spec("<name>.<submodule>")` raises `ModuleNotFoundError`. `importlib.metadata` still finds the installed distribution ([_facts/sys-modules-none-block.md](_facts/sys-modules-none-block.md)).
   4. **A package of the list that is already in `sys.modules`** with another value than `None` raises `RuntimeError`, whose message names the package. The check comes before the first block. The cause is an import in the rank program before `process_setup()`, or an import that a customization of the interpreter start makes, for example a `.pth` file. A block after such an import does not remove the references that other modules already hold.
   5. **Packages that stay importable:**
      1. `yunchang`: xDiT imports it at module level when a GPU is visible ([usp.py:11-12](../../../xfuser/model_executor/layers/usp.py#L11-L12)), and needs it for sequence parallelism ([config.py:168-173](../../../xfuser/config/config.py#L168-L173));
      2. `distvae`: xDiT imports it at module level for the parallel VAE ([vae_manager.py:7-10](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L7-L10));
      3. `torchao`: xDiT tries to patch it when it imports `runner_utils` ([runner_utils.py:329-333](../../../xfuser/core/utils/runner_utils.py#L329-L333));
      4. `triton`: torch.compile and torchao use it. A block of `triton` is not used for this reason, so the Triton kernels of xDiT itself can run in B ([future_work/index_new.md](future_work/index_new.md): 5).
   6. **Alternatives that are not used:** an import hook in `sys.meta_path` needs more code for the same effect. A change of the installed packages or of `PYTHONPATH` also changes the environment of A.
2. **Import of torch.**
3. **Matrix precision** (IB10.1). If the reference dtype is `"float32"`, `process_setup()` applies the three settings of IB10.1. For another reference dtype, it changes none of them.

xDiT changes `torch.backends.cuda.matmul.allow_tf32` itself during the forward pass of one model (future_work/index_new.md: 4).

## 3. Reference dtype in the rank input

1. **Field.** `RankInput.reference` (instance_a_2_2.md: 2.2.3) has exactly one key, `"dtype"`. Its value is one of the names `"float32"`, `"bfloat16"` and `"float16"` of test_definition_4.md: 4.1. Example: `{"dtype": "float32"}`. Reason for one key: the rank gets the backends of B through the runner flags, and it uses no other parameter of B.
2. **Module.** `harness/reference_dtype.py` holds everything that depends on the permitted names, so the names, the schema of the field and the mantissa rule exist once. It imports no torch and no xfuser at module level, because the configuration decorator uses the names during collection ([test_definition_1.md](test_definition_1.md): 1.8), and the rank imports the module before `process_setup()` (instance_a_2_3.md: 2.3.3).
   1. `REFERENCE_DTYPES: tuple[str, ...]`: the permitted names. The configuration decorator checks `harness.Reference.dtype` with it.
   2. `make_reference(dtype: str) -> dict[str, object]`: makes the field from a name.
   3. `read_reference(reference: dict[str, object]) -> str`: checks the field and returns the name. It raises `ValueError` if the key is missing, if there is another key, or if the value is not a permitted name as an exact `str`. The message names the key and the rule. Reason for `ValueError` also for a value of a wrong type: the field is a part of the rank input, whose checks do the same (instance_a_2_2.md: 2.2.4).
   4. `cast_target()`: item: 4.1.
3. **Check in the rank.** `InstanceB.__init__()` calls `read_reference()`.

## 4. Mantissa rule in the code

1. **Function.** `cast_target(dtype: torch.dtype, reference: torch.dtype) -> torch.dtype | None` of `harness/reference_dtype.py` is the only implementation of the mantissa rule of IB18. It returns `reference` if B casts data of `dtype` to the reference dtype, and `None` if it does not cast them. The result `None` means only that B does not cast the data. It does not mean that `dtype` has enough precision in the sense of IB30: for `complex32`, whose parts have fewer mantissa bits than `float32`, the result is also `None`.
2. **Rule.**
   1. If `dtype.is_floating_point` is false, the result is `None`. This applies to boolean, integer, quantized and complex dtypes.
   2. Otherwise the result is `reference` if `torch.finfo(dtype).eps` is larger than `torch.finfo(reference).eps`, and `None` if not. For each dtype of the table below and each reference dtype, a larger `eps` means fewer mantissa bits ([_facts/finfo-low-precision-dtypes.md](_facts/finfo-low-precision-dtypes.md)).

   | Dtype of the data | Reference `float32` | Reference `bfloat16` | Reference `float16` |
   |---|---|---|---|
   | `float64`, `float32` | `None` | `None` | `None` |
   | `float16` | `float32` | `None` | `None` |
   | `bfloat16` | `float32` | `None` | `float16` |
   | `float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e8m0fnu` | `float32` | `bfloat16` | `float16` |
   | `complex128`, `complex64`, `complex32` | `None` | `None` | `None` |
   | Boolean, integer and quantized dtypes | `None` | `None` | `None` |

3. **Complex dtypes.** The parts of `complex64` have the mantissa bits of `float32`, so no reference dtype has more. IB18 defines no target for `complex32`, and `complex32` is not a permitted input dtype ([instance_a_5_3.md](instance_a_5_3.md): 5.3.3).
4. **`float4_e2m1fn_x2`.** torch gives no `eps` for this dtype, so `torch.finfo(dtype).eps` raises `NotImplementedError`. The exception leaves `cast_target()`. B has no such data: the quantization is off, and the only xDiT code that makes this dtype, the FP4 attention backend, needs the blocked package `flashinfer` ([fp4_quantize.py:21](../../../xfuser/core/distributed/fp4_quantize.py#L21-L21)).
5. **Reference dtype `float16` and `bfloat16` data.** The rule applies as written (User's decision). `float16` has more mantissa bits, but a smaller range: known_limitations.md: 70.
6. **Alternative that is not used:** a table of the dtypes in the code. It needs a change for each new dtype.

## 5. Weight cast

`after_load(runner)` of B casts the model to the reference dtype (IB20). instance_a_2_4.md: 2.4.1 gives its place.

1. **Search.** `after_load()` finds every tensor that it can reach from `runner.model`, at any depth (User's decision):
   1. It follows the attributes of an object, which are the values of its instance `__dict__`, the items of a `list` and of a `tuple`, and the values of a `dict`. Objects of subclasses of these types count too.
   2. It visits each object once, by its identity. Thus reference cycles end, and a tensor or a module that several components share is cast once.
   3. It does not enter classes, functions, methods and Python modules. Reason: they lead to objects that do not belong to the model.
2. **One rule for all tensors.** A `torch.nn.Module` keeps its parameters, its buffers and its submodules in dictionaries of its instance `__dict__`, so the search finds them without a rule for modules. It also finds the tensors that are neither parameters nor buffers, for example a table that a pipeline keeps as a plain attribute. IB20 includes them, because B converts all components.
3. **Cast.** For each tensor `t` for which `cast_target()` returns a dtype, `after_load()` runs `t.data = t.data.to(<that dtype>)` inside `torch.inference_mode(t.is_inference())`. For a tensor that wraps other tensors, it runs the steps of item: 5.3.3 there instead. All other tensors stay unchanged.
   1. The parameters, the buffers, the other tensors and the modules stay the same objects. Thus shared parameters stay shared, and the references that hooks, optimized code and the capture hold stay valid.
   2. Reason for the inference mode of each tensor: a cast of an inference tensor outside inference mode gives no error, but the next forward pass with this tensor fails ([_facts/inference-param-cast-outside.md](_facts/inference-param-cast-outside.md)).
   3. **Tensors that wrap other tensors** (User's decision). This item applies to a tensor `t` for which `torch.utils._python_dispatch.is_traceable_wrapper_subclass(t)` is true. Such a tensor keeps its data in an inner tensor. Example: with `text_encoder_tp_degree` above 1, xDiT splits the text encoder of MiniMax-H3 over the ranks, and the split weights are `DTensor` objects ([minimax_h3.py:616-663](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L616-L663)). For them, the assignment to `t.data` raises no error, but the inner tensor keeps its dtype, and the next forward pass fails ([_facts/dtensor-data-cast.md](_facts/dtensor-data-cast.md)). `after_load()` does these steps, with the method that `torch.nn.Module.to()` uses for such parameters ([_facts/dtensor-swap-cast.md](_facts/dtensor-swap-cast.md)):
      1. It makes a copy with `t.to(<that dtype>)`. If `t` is a `torch.nn.Parameter`, it makes the copy a `torch.nn.Parameter` with the `requires_grad` of `t`.
      2. It sets on the copy each attribute of the instance `__dict__` of `t` that the copy does not have. Reason: the next step also exchanges the `__dict__`, so `t` would lose these attributes.
      3. It calls `torch.utils.swap_tensors(t, <copy>)`, which exchanges the content of the two objects. Thus `t` stays the same object. The function raises `RuntimeError` if a weak reference to `t` exists: item: 5.4 applies.
4. **Error.** If `cast_target()` or the cast raises an exception for a tensor, `after_load()` raises an exception whose message has the path on which the search reached the tensor, and its dtype. B then ends as a crash (instance_a_2_4.md: 2.4.2).
5. **Limits.**
   1. Tensors that no attribute, `list`, `tuple` or `dict` holds are not cast: known_limitations.md: 72.
   2. Weights that share a storage do not share it after the cast: known_limitations.md: 71.
   3. LingBot-Video might fail in B with a dtype error after the cast: future_work/index_new.md: 6.
6. **Alternatives that are not used:**
   1. `module.to(<dtype>)`: it also casts `float64` data to the reference dtype, which IB20 forbids, and it skips the tensors that are neither parameters nor buffers.
   2. A search that stops at a fixed depth or that reads only `pipe.components`: it misses weights without an error. For example, Stable Diffusion 3.5 and Lumina2 keep the diffusers pipeline inside a wrapper, so their weights are one level deeper than those of Wan2.2 ([_facts/legacy-wrapper-hides-modules.md](_facts/legacy-wrapper-hides-modules.md)).
   3. For the tensors of item: 5.3.3, a cast of only the inner tensor: the dtype and the metadata of the outer tensor stay old.
7. **Fake runner.** The search needs nothing from the fake runner except the attribute `model` of the contract of instance_a_2_2.md: 2.2.6.1.
8. **Wan2.2.** For the configuration `wan2_2.default.gfx950`, a search of two attribute levels found all weights in the modules of `pipe.components`: 2376 tensors, whose cast took 0.1-0.2 seconds for each rank (_facts/wan22-spike-b-results.md: fact 2). This time does not include the search of item: 5.1.

## 6. Same ranks and same cases as A

1. **Number of ranks N** (IB10, [requirements_HL.md](requirements_HL.md): HL120). Each instance computes N from its own xDiT settings with the same code. The layer of section: 1 changes no setting that N depends on: `num_gpus`, an `args` key `nproc_per_node` and the parallel degrees stay as in A. Thus N is equal, with one exception: a value of a key that the layer sets or removes can hold another xDiT option, for example `attention_backend: [sdpa, --ulysses_degree, "2"]`. A then gets this option and B does not, so N, the parallel layout or another run argument can differ (future_work/index_new.md: 7). No entry of the CI benchmark files has such a value. Code that starts the ranks without the launcher gives the same N to both instances.
2. **No check of N at run time** (User's decision). Reason: both instances compute N with the same procedure, and no mechanism except that of item: 6.1 is known that makes it different.
3. **Cases** (IB10.6, [requirements_TD.md](requirements_TD.md): TD115). The code that makes the rank inputs selects the cases once, and uses this selection, in the same order, for the rank inputs of A and of B. Each rank input can hold a copy of the list. This applies to the configuration fixture and to code that starts the ranks without it. A program that runs only one instance in each start, for example the milestone driver, takes the cases from one constant. No code compares the lists of A and B, because both come from one selection.

## 7. Cast of the inputs of A

`cast_inputs_of_a(args, kwargs)` of B casts the inputs of A to the reference dtype before their replay (IB18, [requirements_RL.md](requirements_RL.md): RL100.2). instance_a_2_4.md: 2.4.1 gives its place and its contract.

1. **Which tensors.** The method casts a tensor if `cast_target()` (item: 4.1) returns a dtype for it. Each other tensor and each leaf that is not a tensor stays the same object. The rule for the containers is in item: 7.3.
2. **Layout.** The cast keeps the sizes, the strides, the storage offsets and the storage sharing of the inputs, counted in elements ([requirements_FD.md](requirements_FD.md): FD30.1). `Tensor.to()` for each tensor does not do this. For example, for a slice with the strides (8, 1) at the storage offset 10, it gives the strides (4, 1) at the offset 0, and each call makes a storage of its own (probe with torch 2.13 on the CPU).
3. **Algorithm** (User's decision). `rebuild_inputs()` (instance_a_5_3.md: 5.3.5.3) makes the result: it copies the containers and keeps one object for an object that the inputs contain several times. For each tensor of the cast:
   1. The method casts the whole storage of the tensor once: it makes a 1-D tensor of all complete elements of the storage and calls `.to(<reference dtype>)`. It keeps the result for the other tensors of the storage. The key of a storage is `storage._cdata`, as in the save (instance_a_5_3.md: 5.3.5.2). Reason: `data_ptr()` is 0 for each empty storage. The key stays unique during the cast, because `args` and `kwargs` keep all storages alive. It needs no dtype, because after the read each storage that the method casts has only tensors of one dtype (instance_a_5_3.md: 5.3.5).
   2. It makes the new tensor on the result with `Tensor.set_()`, with the storage offset, the sizes and the strides of the old one.
   3. If the type of the old tensor is `torch.nn.Parameter`, the new one is a `torch.nn.Parameter` with the same `requires_grad`. The method ignores `requires_grad` of a plain `torch.Tensor` and the instance `__dict__` of a tensor.
4. **Conj bit and neg bit.** The method has no code for them (User's decision). Only a complex tensor can have the conj bit, and the method casts no complex tensor (item: 4.3), so such a tensor keeps its conj bit: known_limitations.md: 73. An input with the neg bit is UNSUPPORTED (instance_a_5_3.md: 5.3.2.4).
5. **Errors.** The method catches no exception. An `Exception`, also an out-of-memory error, gives REPLAY_CAST_FAILED (RL100.2).
6. **Memory.** A tensor that uses a small part of a large storage causes a cast of the whole storage: known_limitations.md: 74.

## 8. Deletion of the dumped files

`dumped_call_settled(call_id, paths)` of B deletes the files of `paths` (RL120). instance_a_2_4.md: 2.4.1 gives its places.

1. If a file does not exist, B prints a warning with the call identifier and the path to stderr and continues (User's decision). Reason: the purpose of the deletion is met, but only a defect or a program outside the harness can have removed the file.
2. Another `OSError` leaves the method and ends the rank (User's decision; instance_a_2_4.md: 2.4.2). The launcher deletes the files that remain after B ends (TD150).
