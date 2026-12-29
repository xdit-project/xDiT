# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.8 Limitations

1. If a failure on some ranks only prevents the call or stops it before its end, and the call uses collectives, the other ranks wait in a collective of the
   call until the deadline `call` ends the instance as HANGED ([requirements_RL.md](requirements_RL.md): RL100).
2. A replay does not restore the storage sharing between the inputs and objects that are not inputs, for example the
   parameters, the buffers or the caches of the model. A replay that depends on such sharing can give FIDELITY_FAILED
   ([requirements_FD.md](requirements_FD.md): FD30.7).
3. A fault that silently damages memory and shows only in a later call gives a status to that later call (RL100,
   rationale).
4. Code inside `run()` can change the autograd mode around a call, and the replay does not restore such a change
   ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.4). Moreover, tensors loaded via `torch.load()` inside `torch.inference_mode()` [are inference
   tensors](_facts/save-compare-type-pitfalls.md) (`is_inference() == True`), so even a component that enters
   `torch.inference_mode(False)` internally cannot mutate them in place or enable `requires_grad` on them during replay.
