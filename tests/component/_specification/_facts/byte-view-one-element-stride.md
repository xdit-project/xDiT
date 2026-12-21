# A one-element tensor with a stride other than 1 breaks the byte view

## Facts

1. torch counts a tensor with one element as contiguous whatever its stride, because the stride of a size-1 dimension
   does not matter for the layout. `t.is_contiguous()` is `True`, and `.contiguous()` and `.reshape(-1)` return a
   tensor with the same stride.
2. For such a tensor with a stride other than 1 and an element size above 1 byte,
   `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` raises
   `RuntimeError: self.stride(-1) must be 1 to view Float as Byte (different element sizes), but got 0`.
   Examples: `torch.tensor(999.).expand(1)` (stride `(0,)`, also in bf16) and `torch.randn(1, 5)[:, 2]` (stride `(5,)`).
3. These tensors work with the same byte view: 0-dim tensors, `torch.arange(10.)[3:4]` (stride `(1,)`), empty tensors,
   and tensors with more than one element, also expanded or transposed ones.
4. This byte view works for all cases of item: facts 2-3, also under `torch.inference_mode()`:

   ```python
   x = t.detach().resolve_conj().resolve_neg().reshape(-1)
   if x.stride(0) != 1:
       x = x.clone(memory_format=torch.contiguous_format)
   x.view(torch.uint8)
   ```

## Consequences

1. A bitwise comparison or a hash of tensor bytes uses the byte view of item: fact 4, not `.contiguous()` alone.
2. Real model inputs have such tensors: the Wan2.2 I2V pipeline passes `timestep = t.expand(latents.shape[0])`
   ([pipeline_wan_i2v.py:204](../../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L204-L204)) to each
   transformer call, which has shape `[1]` and stride `(0,)` for batch size 1.
3. [torch-byte-view-edge-cases.md](torch-byte-view-edge-cases.md) probed shape `(1,)` only with stride 1.

## How the facts were established

Probe on 2026-12-15, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), CPU only. First found by the review of the
Step 03 spike script `harness/_temp/spike_wan22.py`, then reproduced. The probe
([byte-view-one-element-stride_code.md](byte-view-one-element-stride_code.md)) applies the byte view of
[torch-bitwise-equality.md](torch-bitwise-equality.md): fact 2 and the byte view of item: fact 4 to each tensor of item: facts 2-3, and checks the bytes of item: fact 4 against `numpy().tobytes()` of a contiguous copy.
