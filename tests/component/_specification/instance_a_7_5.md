# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.5 Alignment check ([requirements_FD.md](requirements_FD.md): FD30.4)

`alignment_warnings(read, args, kwargs) -> list[str]` of `data_files.py` returns the warnings of FD30.4 for the
arguments of a replay. `read` is the `ReadInputs` of [instance_a_7_2.md](instance_a_7_2.md): 7.2.2. `args` and `kwargs` are the arguments of the replay:
`read.args` and `read.kwargs` in a fidelity check, and the result of `cast_inputs_of_a()` in a replay of the inputs of
A.

1. The function walks `args` and `kwargs` with the walk of [instance_a_5_3.md](instance_a_5_3.md): 5.3.7, so the tensors get the names of the save. It
   checks each tensor object once, with the name of its first place in the walk.
2. It checks only a tensor `t` that has at least one element and that is an object of the read: the walk of
   `read.args` and `read.kwargs` reaches the same object. Thus it skips:
   1. a tensor with 0 elements, because a kernel reads no memory through it;
   2. a tensor that the cast of B made, because the cast changes the element size (FD30.4). The contract of
      `cast_inputs_of_a()` ([instance_a_2_4.md](instance_a_2_4.md): 2.4) keeps each tensor that the method does not cast as the same object, so the
      test of the identity finds exactly the tensors of the cast, without a second copy of the mantissa rule of [requirements_IB.md](requirements_IB.md): IB18.
3. For a checked tensor, `a` is `device.alignment(t.device)` ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.7), `r_run` is `read.data_ptrs[name] % a`,
   and `r_replay` is `t.data_ptr() % a`. If they differ, the function adds a warning that names the input, both
   remainders and `a`, for example
   `FD30.4: the input args[0] has the remainder 0 of its data pointer modulo 512 in the run and 256 in the replay`.
4. If `read.data_ptrs` has no entry for the name of a checked tensor, the function raises, and the exception ends the rank ([instance_a_7_3.md](instance_a_7_3.md): 7.3.5). The save writes an entry for each tensor (instance_a_5_3.md: 5.3.6), so a missing name shows a defect, for example a `cast_inputs_of_a()` that changes the structure of the arguments.
