# Only the Flux3 per-call cache of xDiT depends on `is_inference()` of its inputs

## Facts

1. At xDiT commit `9c2ccd3c`, the only code in `xfuser/`, in diffusers `0.41.0.dev0` (commit `9f7aee48`,
   `/app/external/diffusers/src/diffusers`) and in DistVAE (`/app/external/DistVAE/distvae`) that reads
   `is_inference()` of a tensor is `PerCallCache.__call__`
   ([transformers_utils.py:65](../../../../xfuser/model_executor/models/transformers/transformers_utils.py#L65-L65)).
   None of these trees calls `torch.is_inference_mode_enabled()`.
2. `PerCallCache` returns its cached result when the same tensor object comes again under the same name. For a normal
   tensor, the version counter must also be unchanged. For an inference tensor, which has no version counter, the
   identity alone decides, so an in-place change of the source between two uses is not detected. With gradients
   enabled, it always computes
   ([transformers_utils.py:46-75](../../../../xfuser/model_executor/models/transformers/transformers_utils.py#L46-L75)).
3. Only the Flux3 transformer uses `PerCallCache`
   ([transformer_flux3.py:215](../../../../xfuser/model_executor/models/transformers/transformer_flux3.py#L215-L215)):
   for the context embedding and the RoPE tables of the text, the image and the image condition
   ([transformer_flux3.py:330-343](../../../../xfuser/model_executor/models/transformers/transformer_flux3.py#L330-L343)).

The search finds only these patterns; a missing match does not prove that no other code depends on the inference state
in another way, for example through an exception that only inference tensors raise.

## Consequences

1. Whether the replay inputs are inference tensors or normal tensors changes the behavior of xDiT code only in Flux3
   components, through this cache.
2. Replay inputs that `torch.load()` makes inside `torch.inference_mode()` are inference tensors
   ([save-compare-type-pitfalls.md](save-compare-type-pitfalls.md): fact 2), as the inputs of a run under inference
   mode are. The cache then takes the same branch as in the run.
3. With normal-tensor inputs, a Flux3 call that changes a cached source in place between two uses recomputes in the
   replay, while the run reused the stale result. The outputs can then differ.

## How the facts were established

Code search on 2026-12-15, without a run: `grep -rn 'is_inference\b\|is_inference('`,
`grep -rn 'is_inference_mode_enabled'` and `grep -rn 'PerCallCache'` with `--include=*.py` over `xfuser/`,
`/app/external/diffusers/src/diffusers` and `/app/external/DistVAE/distvae`, then reading the matched code. Found
during the review of the Step 03 spike script `harness/_temp/spike_wan22.py`, whose replay inputs are inference tensors
because its loads run under `torch.inference_mode()`.
