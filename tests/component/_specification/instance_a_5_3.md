# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.3 Save of the inputs

`save_inputs(path, args, kwargs, rng_states) -> list[str]` of `data_files.py` saves the inputs of the call ([requirements_RL.md](requirements_RL.md): RL60.2).
It returns the warnings of [requirements_FD.md](requirements_FD.md): FD30.5 and raises `UnsupportedData(reason)` for a problem of the data ([instance_a_5_5.md](instance_a_5_5.md): 5.5.2). A
save that raises returns no warnings, so the warnings that it found are lost. Reason: the call then has no inputs file
to which they apply, and its record gives the problem (instance_a_5_5.md: 5.5).

1. **One file and one `torch.save()` call.** The file holds the arguments `args` and `kwargs`, the random-number
   states, and the data pointers of item: 5.3.6. [files_new_3.md](files_new_3.md): 3.1-3.2 gives the content identifier and the form of the file.
   1. Reason for one `torch.save()` call: `torch.save()` deduplicates the storages with a map that exists only during
      one call (`id_map`,
      [serialization.py:1234](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1234-L1234),
      torch 2.13). Thus the storage sharing among the inputs (FD30.1) survives only inside one call.
   2. Reason for the random-number states in the same file: RL60.1 lists them with the inputs, as the data that starts
      the call, and one file for this data is the simplest form.
   3. `device.py` gives the random-number states ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.5): the CPU state and, outside CPU mode, the CUDA
      state of the device of the rank ([requirements_IA.md](requirements_IA.md): IA20).
2. **Checks before the save.** Each check that fails makes the call UNSUPPORTED (RL60):
   1. The length of the basenames (FD40). `call_started()` calls `check_basename_length()` of
      [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) for both basenames
      of the call before it calls `save_inputs()`. Reason for the check of the outputs file in RL60.2: the two
      basenames differ only in the content identifier, and the check in RL60.2 avoids a save of the inputs that RL60.4
      could not use.
   2. The types of the inputs (FD30.3), cycle absence, and dataclass field readability: the walk of item: 5.3.7 checks each
      value against the closed set of permitted types of files_new_3.md: 3.3-3.4 and rejects cyclic
      container references and uninitialized dataclass fields (`AttributeError`) with `UnsupportedData` (User's
      decision).
   3. The dtype of each input tensor (item: 5.3.3).
   4. **Neg bit**: if `t.is_neg()` is true for any input tensor `t`, `save_inputs()` raises
      `UnsupportedData`. Reason: checking `is_neg()` uniformly on all inputs avoids walk-order-dependent UNSUPPORTED
      outcomes in A and prevents silent sign loss when B's `cast_inputs_of_a()` rebuilds tensors via `Tensor.set_()`.
   5. **Storage divisibility**: if an input tensor `t` has one of the dtypes `torch.float16`, `torch.bfloat16`,
      `torch.float32`, `torch.float64`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.complex64` and
      `torch.complex128`, and `t.untyped_storage().nbytes() % t.element_size() != 0`, `save_inputs()` raises
      `UnsupportedData`. Reason: [the probe](_facts/save-nondivisible-storage.md) showed that `torch.save()` writes
      such a tensor without an error through a `TypedStorage`, and `torch.load()` of the file raises `RuntimeError`.
      Rejecting it here gives UNSUPPORTED in RL60 instead of FIDELITY_READ_FAILED or REPLAY_READ_FAILED in RL100. The
      check skips the other permitted dtypes: `torch.uint16`, `torch.uint32` and `torch.uint64` save through an
      `UntypedStorage` and load correctly, and a dtype with the element size 1 cannot fail the check.
3. **Permitted dtypes** (RL60). An input tensor must have one of these dtypes: `torch.bool`, `torch.uint8`,
   `torch.int8`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.uint16`, `torch.uint32`, `torch.uint64`,
   `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.complex64` and `torch.complex128`
   (User's decision: `torch.complex32` is excluded because [requirements_IB.md](requirements_IB.md): IB18 defines no complex promotion target). Each other dtype
   makes the call UNSUPPORTED, for example the `float8` dtypes, `torch.float8_e8m0fnu`, `torch.float4_e2m1fn_x2`,
   `torch.complex32`, the quantized dtypes (`torch.qint8`, `torch.quint8`, `torch.qint32`, `torch.quint4x2`,
   `torch.quint2x4`), the `bits` dtypes, and `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`.
   1. Reasons for a list of the permitted dtypes, and not of the forbidden ones. RL60 makes a quantized tensor
      UNSUPPORTED, because B cannot de-quantize it without special knowledge, for example the scale of `float8` data.
      The dtypes outside the list are such dtypes, or dtypes for which the harness does not define how B uses the
      data, for example `torch.complex32`, the `bits` dtypes and the integer dtypes of less than 8 bits. With a list of
      the permitted dtypes, a new dtype of torch stays UNSUPPORTED until the harness defines how B treats it. A check
      of the kind of the dtype is not enough: a probe with torch 2.13 showed that `is_floating_point` is true for the
      `float8` dtypes, for `torch.float8_e8m0fnu` and for `torch.float4_e2m1fn_x2`.
   2. The rule applies to the inputs only. Reason: RL60 rejects a quantized dtype because B cannot use the data as
      its input. The outputs go to the comparisons of [requirements_TM.md](requirements_TM.md): TM10 and TM30 ([checks.md](checks.md)). [instance_a_5_4.md](instance_a_5_4.md): 5.4.1 rejects
      the quantized and sub-byte integer dtypes through `is_supported_tensor()`, and `float4_e2m1fn_x2`/`bits*` in
      `save_outputs()`, because the harness cannot save or compare them.
   3. MX data that is packed into `torch.uint8` has a permitted dtype, so the check does not find it
      ([future_work/index.md](future_work/index.md): 2.14).
4. **Storages that overlap** (FD30.5).
   1. The check uses the distinct storages of the input tensors of the run, as `torch.save()` counts them: by the
      storage behind the Python object (`storage._cdata`,
      [serialization.py:1234](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1234-L1234)),
      not by the Python object.
   2. For each device, the check sorts the byte ranges `[data_ptr, data_ptr + nbytes)` of these storages by their
      start addresses, and skips the storages of 0 bytes. It goes through the ranges in this order and keeps the
      largest end so far. A range that starts below that end joins the current group, and another range starts a new
      group. A comparison of neighbors only is not enough: for the ranges [0, 100), [10, 20) and [30, 40), it misses
      the overlap of [0, 100) and [30, 40).
   3. For each group of two or more storages, `save_inputs()` adds one warning that names the inputs on these
      storages. The save keeps these storages as separate storages, so they do not share memory in the replay
      (FD30.5).
   4. The check runs before item: 5.3.5, on the storages of the run, so it also finds the overlap of the storages that
      item: 5.3.5 clones.
5. **Views of one storage with different dtypes** (FD30.5).
   1. `torch.save()` raises `RuntimeError` "Cannot save multiple tensors or storages that view the same data as
      different types" for them
      ([serialization.py:1224-1232](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1224-L1232),
      torch 2.13). Its check keys the storages by the data pointer of the storage and skips the data pointer 0 and the
      device `meta`, so it also raises for different storages that start at the same address. It does not raise when all dtypes are in `torch.uint8`, `torch.uint16`, `torch.uint32` and `torch.uint64`, because each storage of these dtypes counts as `torch.uint8` ([save-payload-boundaries.md](_facts/save-payload-boundaries.md): fact 1). item: 5.3.5.2 clones these views too, so FD30.5 has one rule for all dtypes.
   2. `save_inputs()` groups the input tensors in the same way. In a group with several dtypes, the dtype with the
      largest total distinct-storage `nbytes` (breaking ties by first appearance in walk order) keeps its storages so a
      0-byte slice never forces cloning a large storage. For each other dtype, it clones each distinct storage once,
      keyed by `(dtype, storage._cdata)` (`UntypedStorage.clone()`, which keeps the device,
      [storage.py:253-255](../../../../../venv/lib/python3.12/site-packages/torch/storage.py#L253-L255)), and makes new
      tensors on the clone: `torch.empty(0, dtype=t.dtype, device=t.device).set_(clone, t.storage_offset(), t.size(),
      t.stride())`. Thus the tensors of one dtype keep their storage sharing and storage sizes (FD30.1). The tensor
      that `set_()` makes has no conj bit and has the type `torch.Tensor`, while `torch.save()` keeps these properties
      of a tensor that it saves without a clone. Thus `save_inputs()` handles them for each tensor `t` that gets a
      clone (`requires_grad` on plain `torch.Tensor` and `t.__dict__` are ignored):
      1. If `t.is_conj()`, the new tensor is `.conj()` of the tensor that `set_()` makes. `.conj()` sets the conj bit
         and does not change the data, so the new tensor has the values of `t`.
      2. If `type(t)` is `torch.nn.Parameter`, the new tensor is `torch.nn.Parameter(new, requires_grad=t.requires_grad)`,
         where `new` is the tensor of item: 5.3.5.2.1 or the tensor that `set_()` makes. A probe with torch 2.13 on the
         CPU made such a parameter inside `torch.inference_mode()`.
   3. The new tensors replace these tensors in a copy of the input structure that only the save uses. The inputs of
      the call stay unchanged, because the component runs on them in RL60.3. `rebuild_inputs()` of `data_files.py` makes the copy. The cast of B also uses it ([instance_a_2_4.md](instance_a_2_4.md): 2.4.1, `cast_inputs_of_a()`):

      ```python
      rebuild_inputs(args: tuple, kwargs: dict, replace: Callable[[torch.Tensor], torch.Tensor]) -> tuple[tuple, dict]
      ```

      1. It calls `replace` once for each distinct tensor object and puts the result at each place of this object. `replace` returns its argument for a tensor that stays the same object.
      2. It makes each container new, also a container without a replaced tensor, except for an empty `tuple`, because Python has only one such object. It never changes `args`, `kwargs` or an object in them. The values of files_new_3.md: 3.3 stay the same objects.
      3. It memoizes **both** containers and tensors by `id()`, so an object that the inputs contain several times is one object in the copy (FD30.1).
      4. It makes a `tuple`, a `list`, a `dict` and an `OrderedDict` with their type, a `defaultdict` with the `default_factory` of the original, and a named tuple with `type(obj)(*items)` ([known_limitations.md](known_limitations.md): 60).
      5. It makes a dataclass instance without a call of its class: `new = object.__new__(type(obj))`, and then `object.__setattr__(new, name, value)` for each attribute of item: 5.3.7.2. Reasons: `type(obj)(**field_values)` raises `TypeError` for a class with a field of `field(init=False)`, it loses an attribute that is not a field without an error, and it runs `__post_init__()` again. `copy.copy()` alone keeps the original tensors. With the same loop after it, the copy can keep an uncast tensor in an attribute that only a hand-written `__slots__` of a base class declares, without an error ([dataclass-shallow-copy.md](_facts/dataclass-shallow-copy.md): fact 2); with this copy, a read of the attribute raises. `object.__setattr__()` also works for a frozen dataclass ([dataclass-copy-attributes.md](_facts/dataclass-copy-attributes.md): facts 2-3). known_limitations.md: 56 gives the case that this copy does not cover.
   4. `save_inputs()` adds a warning that names both the inputs of the kept dtype and the inputs of each dtype that got
      a clone, so the user sees which inputs lost memory sharing with one another.
   5. If a clone fails, for example for lack of device memory, the call is UNSUPPORTED (instance_a_5_5.md: 5.5.1).
   6. A probe with torch 2.13 on the CPU, inside `torch.inference_mode()`, with two `torch.bfloat16` views and one
      `torch.int16` view of one storage, showed the save without an error, and after the read the `torch.bfloat16`
      views on one shared storage and the `torch.int16` view on its own storage, with equal values.
6. **Data pointers** (FD30.4). The file holds the data pointer of each input tensor of the run, taken before the
   clones of item: 5.3.5. It has one entry for each distinct tensor object, with the name of the first place of the object in the walk (item: 5.3.7.3). The alignment check ([instance_a_7_5.md](instance_a_7_5.md): 7.5) compares these data pointers with the data pointers after the read. It also checks each tensor object once, with this name (instance_a_7_5.md: 7.5.1).
7. **Walk and names.** One walk over `args` and `kwargs` checks the types of FD30.3 and finds the tensors for item: 5.3.2-5.3.6. `input_tensors()` of `data_files.py` is this walk, and `rebuild_inputs()` (item: 5.3.5.3) uses the same rules:

   ```python
   input_tensors(args: tuple, kwargs: dict) -> dict[str, torch.Tensor]
   ```

   It returns each distinct tensor object once, under the name of its first place, in the order of the walk. It raises `UnsupportedData` for each value that item: 5.3.2.2-5.3.2.3 rejects.
   1. files_new_3.md: 3.3-3.4 lists the permitted types and the order of the checks. The walk tracks the `id()` of each active ancestor container on the current recursion path to reject cyclic containers. It visits the items of a container in their order, first `args` and then `kwargs`. The save and the read keep this order, so the names of a tensor are the same in the run and in the replay ([leaf-types-save-round-trip.md](_facts/leaf-types-save-round-trip.md): fact 3).
   2. In a dataclass instance, the walk visits the attributes `{f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)} | getattr(obj, "__dict__", {})`, in this order. Reason for the attributes that are not fields: `torch.save()` writes them too (dataclass-copy-attributes.md: fact 1; known_limitations.md: 56 gives an exception), so the walk over the fields only would miss their tensors. An example is the value that a `functools.cached_property` stored. An attribute with a value that files_new_3.md: 3.3-3.4 does not permit makes the call UNSUPPORTED.
   3. The walk names each value with the syntax of the output
      names of TM40 ([test_definition_5_2.md](test_definition_5_2.md): 5.2), relative to the arguments: for example
      `args[0]`, `kwargs["hidden_states"]` or `kwargs["x"][1].hidden` (where `.hidden` is an attribute of a
      dataclass instance). A reason or a warning names the inputs with these names. Reason: the warnings reach the user through
      [requirements_PM.md](requirements_PM.md): PM90, and one syntax for the inputs and the outputs is easier to read. known_limitations.md: 57 gives the rare cases in which two tensors get the same name.
8. **Write.** `save_inputs()` opens the file with the mode `"xb"` and gives the file object to `torch.save()`. If the
   write raises after `open(path, "xb")` succeeded (never on `FileExistsError`), `save_inputs()` unlinks `path`
   (ignoring `OSError`) so a failed write leaves no truncated file behind.
   1. Reason for `"xb"`: a call identifier is unique in a run ([requirements_CP.md](requirements_CP.md): CP100), and a fresh run deletes the configuration
      directory before it starts A ([requirements_PI.md](requirements_PI.md): PI60.2.3). Thus an existing file comes from a defect of the harness or from a
      parallel session (FD10), and an overwrite would mix the data of two runs without a sign.
   2. An existing file, a full disk, or another error of the open or of the write makes the call UNSUPPORTED with the
      reason (instance_a_5_5.md: 5.5.2).
