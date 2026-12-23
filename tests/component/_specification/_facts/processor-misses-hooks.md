# An attention processor runs without its registered module hooks

## Facts

1. With a diffusers `Attention` holding `IPAdapterAttnProcessor2_0`, `resolve_paths()` accepted both `attn.processor` and `attn.processor.to_k_ip[0]`. `CallTracker.interception_records()` reported `hooks` for both. The processor had one forward pre-hook and one forward hook after the call.
2. One CPU call of the attention module returned a tensor of shape `(1, 4, 8)`. With counting on, the observer got only the start of `attn.processor.to_k_ip[0]`. That child runs inside the processor. The processor itself had no start.

## Consequences

1. A valid path and hooks still present on the module do not establish that the harness sees the call.
2. If no call of a selected processor reaches the tracker, its case stays unseen and gets NOT_REACHED in normal `after_run` processing ([instance_a_6_1.md](../instance_a_6_1.md): 6.1.1). The input check that would reject the attention module argument never runs for that processor. The probe measured starts, not rank statuses.

## How the facts were established

[CPU probe](processor-misses-hooks_code.md), 2026-12-23, Python 3.12.3, torch `2.13.0+git3369fa2`, diffusers `0.41.0.dev0` at `9f7aee48215c5d01b1d84b52058669710596c7ee`, xDiT `1faf60e4b43ba707148e46821a58c5e67c5b4375`. One attention module, not an xDiT pipeline. No GPU or distributed run.

1. [Attention.forward](/app/external/diffusers/src/diffusers/models/attention_processor.py#L607-L613) calls the processor with the attention module as its first argument. [IPAdapterAttnProcessor2_0](/app/external/diffusers/src/diffusers/models/attention_processor.py#L4408-L4637) is a real `torch.nn.Module` whose `__call__` does the work directly, including the key projection at line 4605. It does not delegate to the [module call path](/venv/lib/python3.12/site-packages/torch/nn/modules/module.py#L1774-L1917) that invokes the hooks.
2. The tracker [selects hooks](../../harness/call_tracking.py#L617-L618) for a module and [installs them](../../harness/call_tracking.py#L949-L957) with [the forward hook API](../../harness/call_tracking.py#L196-L226).
