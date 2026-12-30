# Test definition

See [test_definition.md](test_definition.md)

## 3. xDiT settings

See [test_definition.md](test_definition.md)

### 3.2 The xDiT settings of an instance

The configuration fixture makes the xDiT settings of each instance from the merged xDiT settings ([requirements_TD.md](requirements_TD.md): TD40). The layers of item: 3.2.2-3.2.3 change `args` with the key order of a `dict` update, as the merge does ([test_definition_3_1.md](test_definition_3_1.md): 3.1.3.4): a key that `args`
already has keeps its position, and a new key goes to the end. The fixture applies these layers in this order:

1. the merged xDiT settings (test_definition_3_1.md: 3.1);
2. the forced settings (TD90), in A and in B: in `args`, `warmup_calls` is `0`, `num_iterations` is `1` and
   `use_torch_compile` is `False`. These values replace the values of the merged xDiT settings. If the settings have no
   `args`, this layer adds it. `False` gives no flag (test_definition_3_1.md: 3.1.6), so the parser keeps its default for `use_torch_compile`, which is off
   ([args.py:1100-1104](../../../xfuser/config/args.py#L1100-L1104));
3. the settings of B, in B only ([requirements_IB.md](requirements_IB.md): IB10, IB70, IB80). [instance_b_new.md](instance_b_new.md): 1 lists them. For the attention
   backends, `attention_backend` is the self-attention backend of B, and `cross_attention_backend` is the
   cross-attention backend of B if the user set it ([test_definition_4.md](test_definition_4.md): 4). If the user did not set it, B removes the key
   `cross_attention_backend` from `args` (IB80).

Then:

4. **Check after the parse.** The xDiT parser also accepts other spellings of a flag: `-` in place of `_`
   ([args.py:40-52](../../../xfuser/config/args.py#L40-L52)), and a unique prefix of a flag (the argparse option
   `allow_abbrev`, which is on by default). Thus an `args` key such as `use-torch-compile: true` can keep a setting of the layer of item: 3.2.2 from taking effect, and a key such as `cross-attention-backend: aiter_bf16` can give B the cross-attention
   backend of A. After the parse, the rank checks each setting that the layers of item: 3.2.2-3.2.3 set or remove:
   1. in A and in B: `warmup_calls` is `0`, `num_iterations` is `1` and `use_torch_compile` is `False`;
   2. in B: `attention_backend` is the self-attention backend of B, and `cross_attention_backend` is the
      cross-attention backend of B, or `None` if the user did not set it. `None` is the default of the parser
      ([args.py:1110-1115](../../../xfuser/config/args.py#L1110-L1115));
   3. in B: the other settings of the layer of item: 3.2.3 that instance_b_new.md: 1.2-1.3 lists.

   If a value differs, the rank writes the instance-level record `status=UNSUPPORTED reason=<the setting>` and exits
   ([requirements_RL.md](requirements_RL.md): RL40). The rank compares the parse of its flags with a parse of the flags of only the settings of the layers of item: 3.2.2-3.2.3,
   which the configuration fixture gives in the rank input. [instance_a_2_2.md](instance_a_2_2.md): 2.2, [instance_a_3_4.md](instance_a_3_4.md): 3.4 describes this check.
5. **Effect of the forced settings.** The run loop of the xDiT runner runs the pipeline code of the runner once for
   each warmup call
   ([base_model.py:1449-1453](../../../xfuser/model_executor/models/runner_models/base_model.py#L1449-L1453)) and once
   for each iteration
   ([base_model.py:1472-1481](../../../xfuser/model_executor/models/runner_models/base_model.py#L1472-L1481)). With
   `use_torch_compile` off, the runner runs neither the compile warmup during the initialization
   ([base_model.py:597-600](../../../xfuser/model_executor/models/runner_models/base_model.py#L597-L600)) nor the
   warmup that captures CUDA graphs
   ([base_model.py:1540-1541](../../../xfuser/model_executor/models/runner_models/base_model.py#L1540-L1541)). Thus the
   run loop runs the pipeline code once. The pipeline code of the runner can still call a pipeline or a component
   several times. The counters count every call ([requirements_CP.md](requirements_CP.md): CP80.4, CP110). Note that in `phase=loading`, enabling
   `--use_fp8_comms` without `--fp8_comms_scale` causes `xFuserModel.initialize()`
   ([base_model.py:554-563](../../../xfuser/model_executor/models/runner_models/base_model.py#L554-L563)) to execute a
   full eager calibration pass before `phase=run`; such configurations may need `--fp8_comms_scale` or an increased
   `Deadlines.loading` override ([instance_a_4.md](instance_a_4.md): 4.2).
