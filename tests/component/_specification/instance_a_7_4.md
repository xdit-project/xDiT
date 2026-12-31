# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.4 Reads of the data files

`data_files.py` has two reads. Each read makes new tensors and new objects, so a replay never fills the tensors of the
run or of an earlier replay. Reason: `MaskMetaCache` of xDiT matches its entries by the identity of the mask tensor
([attention_mask.py:75](../../../xfuser/model_executor/layers/attention_mask.py#L75-L75)), so a tensor that changes in
place can give stale metadata.

1. **`read_inputs(path) -> ReadInputs`.** `ReadInputs` is a dataclass of
   `data_files.py` with the fields `args: tuple`, `kwargs: dict`, `rng_states: RngStates` ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.1) and
   `data_ptrs: dict[str, int]` (the data pointers of the input tensors in the run, with the names of the inputs,
   [instance_a_5_3.md](instance_a_5_3.md): 5.3.6). The fields are the values of the keys of the inputs file ([files_new_3.md](files_new_3.md): 3.2.1). The read gives no `map_location` to `torch.load()`, so each tensor gets the device that it had in the
   run ([requirements_FD.md](requirements_FD.md): FD30.1, instance_a_2_8.md: 2.8.3).
2. **`read_outputs(path) -> dict[str, object]`.** The result is the root `dict` of the outputs file (files_new_3.md: 3.2.2). It maps the output names of [requirements_TM.md](requirements_TM.md): TM40 ([test_definition_5_2.md](test_definition_5_2.md): 5.2) to the leaves. The read gives `map_location="cpu"` to `torch.load()`. Reasons for `map_location="cpu"`: the comparison of [instance_a_7_7.md](instance_a_7_7.md): 7.7 runs on the CPU, the outputs of the read then use no device memory during the replay, and FD30.2 does not keep the device of an output. The pytest part reads the outputs with the same function ([instance_a_9.md](instance_a_9.md): 9).
3. **`torch.load()`.** Both reads go through one helper of `data_files.py`, which opens `path` with `open(path, "rb")`
   and passes the file object to `torch.load(file, weights_only=False)` (FD30: the data files are not a security
   boundary). A missing file thus raises `FileNotFoundError` directly, before `torch.load()`.
   1. **No checks of the content.** The harness reads only files that it wrote, and it assumes that they did not change. Thus the reads do not check the content, and an exception leaves the read as it is, with the one exception of item: 7.4.4. If a file is damaged, an exception can also occur later, for example when the rank sets the random-number states, or the values can differ without an exception (User's decision). Reason: without a signature, a check finds only some kinds of damage ([load-misses-changed-bytes.md](_facts/load-misses-changed-bytes.md): fact 1), and no use case needs one.
4. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD`.** When this environment variable has a value that torch reads as true,
   `torch.load()` uses `weights_only=True` also for a call with `weights_only=False`
   ([serialization.py:1479-1494](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494),
   torch 2.13). Its unpickler then [rejects the types](_facts/weights-only-env-override.md) of the data files that it
   does not know, for example a `torch.Generator`, and its error does not name the variable. Thus, when `torch.load()`
   raises an `Exception` and `forced_weights_only_value(os.environ)` (item: 7.4.5) returns a value, the helper raises
   `RuntimeError` with a message that names the variable and its value and ends with the type and the message of the
   exception of `torch.load()`, with that exception as its cause (`raise ... from`).
   1. Reason for a new exception and not a note: the field `reason=` has only `<type>: <message>`, which shows no note
      ([instance_a_5_6.md](instance_a_5_6.md): 5.6.2.1). The message keeps the type and the message of the exception of `torch.load()`, because the
      read can also fail for another reason while the variable is set, for example for a file that is not complete.
   2. The launcher fails when the variable has such a value ([processes.md](processes.md)). Thus this message serves
      the reads without the launcher, for example the reads of the pytest part in a rerun, or a rank that a test of the
      harness starts directly.
5. **`harness/weights_only_env.py`.** `forced_weights_only_value(environ: Mapping[str, str]) -> str | None` returns the
   value of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` in `environ` when torch reads it as true, and `None` otherwise. The rule is a
   copy of the rule of torch 2.13: `value.lower()` is one of `"1"`, `"y"`, `"yes"` and `"true"`
   ([serialization.py:1479-1483](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1483)).
   A comment in the code marks the copy with this link. The module imports no torch, so the launcher can use it without
   an import of torch (processes.md).
