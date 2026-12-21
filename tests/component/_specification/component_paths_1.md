# Component paths

See [component_paths.md](component_paths.md)

## 1. Scope and code

1. **Components** ([requirements_HL.md](requirements_HL.md): HL10, [requirements_UC.md](requirements_UC.md): UC5). A component path leads from the runner model object to one of these:
   1. an `nn.Module`, for example a VAE, a transformer, a transformer block, an attention module or a text encoder;
   2. another callable object, for example a pipeline or an attention processor;
   3. a method or a function, for example `pipe.vae.decode` or `pipe.scheduler.step`.

   [component_paths_3.md](component_paths_3.md): 3 gives the rules. Call numbers select single calls, for example `pipe.transformer:3` ([component_paths_6.md](component_paths_6.md): 6).

   A path can lead to any of these components, but a call whose inputs contain an object that [requirements_FD.md](requirements_FD.md): FD30.3 does not permit
   is UNSUPPORTED ([requirements_RL.md](requirements_RL.md): RL60). For example, each call of a diffusers attention processor is UNSUPPORTED in version 1,
   because the attention module, an `nn.Module`, passes itself to the processor as its argument `attn`
   ([attention_processor.py:607-613](../../../../external/diffusers/src/diffusers/models/attention_processor.py#L607-L613),
   diffusers 0.41.0.dev0).
2. **Components on all ranks** (HL10). Version 1 supports only components that run on all ranks at the same time.
   The user is responsible for this (RL80). The harness does not check this rule directly. The comparison of the
   replay lists after the run finds the violations that change the dumped calls: if the ranks dump different calls,
   or the same calls in different orders, some of these calls get CASE_CALLS_MISMATCH, and their cases cannot pass.
   A rank on which a case has no call gives the case NOT_REACHED (RL80).
3. **The model of the runner** (HL20, UC9). The rank resolves the paths on the model that the xDiT runner builds,
   after the loading. A path is a string, and the harness hard-codes no component. If xDiT changes the structure of a
   model, a path that no longer resolves gets a path error ([component_paths_4.md](component_paths_4.md): 4). The other paths stay valid, except for the
   effect of component_paths_4.md: 4.3.8.
4. **Code.** Two modules of the harness package ([test_definition_1.md](test_definition_1.md): 1.3) hold the
   path code:
   1. `harness/component_paths.py`: the syntax and the checks during collection ([component_paths_2.md](component_paths_2.md): 2). It does not import
      torch, because the decorator uses it during collection (test_definition_1.md: 1.8 and [test_definition_4.md](test_definition_4.md): 4).
   2. `harness/call_tracking.py`: the path checks at the rank (component_paths_4.md: 4), the interception ([component_paths_5.md](component_paths_5.md): 5), the
      counters, the selection and the call identifiers (component_paths_6.md: 6).

   Neither module reads or writes the rank logs or the data files, and neither uses pytest. The rank gives them their
   inputs and writes their results (component_paths_5.md: 5.5 and [instance_a_5_1.md](instance_a_5_1.md): 5.1). Thus benchmark scripts can use them
   later (HL100).
