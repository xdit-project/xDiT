# Test definition

See [test_definition.md](test_definition.md)

## 4. Parameters of B

`harness.Reference` is a frozen dataclass with keyword-only fields. The fields are the parameters of B ([requirements_IB.md](requirements_IB.md): IB70):

1. `dtype`: the reference dtype (IB10.1). One of `"float32"` (the default), `"bfloat16"` and `"float16"`. IB10.1 needs
   the parameter for models that need a smaller dtype than fp32. The values are strings, because the decorator does not import torch ([test_definition_1.md](test_definition_1.md): 1.8). With `"float16"`, large `bfloat16` values become `inf` ([known_limitations.md](known_limitations.md): 70).
2. `self_attention_backend`: the default is `"sdpa_efficient"` (IB80). B gives it to xDiT as `--attention_backend`. Some models reject the default and accept `"sdpa"` (known_limitations.md: 69).
   Without `cross_attention_backend` in the xDiT settings of B, xDiT also uses it for cross-attention
   ([runtime_state.py:246-264](../../../xfuser/core/distributed/runtime_state.py#L246-L264)).
3. `cross_attention_backend`: `None` (the default) or a backend name.
   1. A name: B gives it to xDiT as `--cross_attention_backend` (IB80).
   2. `None`: B removes `cross_attention_backend` from its `args` (IB80, [test_definition_3_2.md](test_definition_3_2.md): 3.2). This also applies when the entry
      sets the field for A, for example `aiter_bf16` in `wan2_2.quantgemm_quantattn.gfx950`
      ([wan2_2.yaml:227](../../../../.ci/benchmark_configs/wan2_2.yaml#L227-L227)).
   3. For a model without a separate cross-attention backend, xDiT rejects a name if no support check stops B before the build: the check of the model capabilities
      raises `ValueError`
      ([base_model.py:884-897](../../../xfuser/model_executor/models/runner_models/base_model.py#L884-L897)). B then
      ends as a crash ([requirements_IA.md](requirements_IA.md): IA80), after A ran.
4. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None` (the default, with the effect of
   an empty mapping). The fidelity check override flags of B ([test_definition_8.md](test_definition_8.md): 8).
5. `deadlines`: a `harness.Deadlines` or `None` (the default, with the effect of `harness.Deadlines()`). The deadlines of B ([test_definition_6.md](test_definition_6.md): 6).

Checks during collection: the types of the fields, the value of `dtype`, and that each backend name is a non-empty
`str` (or `None` for `cross_attention_backend`). The harness does not check the backend names against xDiT. xDiT reads
a name as the member name of `AttentionBackendType`, without regard to case
([base_model.py:118-124](../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)), and
`AttentionBackendType` is in a module that imports torch ([spec.py:14](../../../xfuser/core/attention/spec.py#L14-L14)).
A wrong name thus shows only in B, after A ran. B also checks that a backend declares no fallback and no sparsity, and that xDiT does not report it as unavailable
(IB80). [instance_a_3_4.md](instance_a_3_4.md): 3.4.2.3 describes these checks.
