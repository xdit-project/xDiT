# JSON text, rank-log records and data files of the harness

See [files_new.md](files_new.md)

## 3. Data files of a call

1. **Names.** A rank writes the data of a call ([requirements_FD.md](requirements_FD.md): FD30) into the configuration directory `<xdit_data_dir>/<config_name>/` (FD20). The basename of a data file is `<instance>_<rank>_<call_part>_<content_id>` ([requirements_TD.md](requirements_TD.md): TD75), for example `A_3_pipe@1.transformer@2_inputs.pt`. These are all content identifiers. `data_files.py` holds them as constants ([instance_a_2_3.md](instance_a_2_3.md): 2.3):

   | `<content_id>` | Constant | Content of the file | Writer |
   |---|---|---|---|
   | `inputs.pt` | `INPUTS_CONTENT_ID` | The inputs of the call ([requirements_RL.md](requirements_RL.md): RL60.2). | A and B |
   | `outputs.pt` | `OUTPUTS_CONTENT_ID` | The outputs of the call in the capture (RL60.4). | A and B |
   | `replay.pt` | `REPLAY_CONTENT_ID` | The outputs of the replay of the inputs of A (RL100.4). | B only |

   1. Reason for `replay.pt`: a rank of B writes the outputs of the capture and the outputs of the replay for one call identifier. B deletes the files of the DUMPED record when the call settles (RL120), but the test still needs the outputs of the replay ([requirements_TM.md](requirements_TM.md): TM10). Thus the two files need different names.
   2. `replay.pt` is not longer than `outputs.pt`. Thus the length check of the basename with `outputs.pt` (FD40, [instance_a_5_3.md](instance_a_5_3.md): 5.3.2.1) also covers the basename with `replay.pt` ([instance_a_7_2.md](instance_a_7_2.md): 7.2.1).
2. **Payloads.** One `torch.save()` call writes each file. Its root object is a `dict`.
   1. The inputs file has these keys:

      | Key | Type | Content |
      |---|---|---|
      | `args` | `tuple` | The positional arguments of the call, with the containers and the objects of the call (item: 3.3-3.4). |
      | `kwargs` | `dict` | The keyword arguments of the call, in the same way. |
      | `rng_states` | `RngStates` ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.1) | The random-number states before the call. |
      | `data_ptrs` | `dict[str, int]` | The data pointers of the input tensors in the run (FD30.4). It has one entry for each distinct tensor object. The key is the name of the first place of this object in the walk (instance_a_5_3.md: 5.3.7). |

   2. The outputs files (`outputs.pt` and `replay.pt`) have one form: the root `dict` maps each output name of TM40 to its leaf, in the order of the walk ([test_definition_5_2.md](test_definition_5_2.md): 5.2). Each tensor is a plain `torch.Tensor` on the CPU ([instance_a_5_4.md](instance_a_5_4.md): 5.4.2). A NumPy array or a PIL image of the output is in the file as the tensor of its conversion (test_definition_5_2.md: 5.2.2.1). Each other leaf keeps its exact type, for example `numpy.float64`.
      1. Reason for this form: the comparisons use only the names and the leaves (TM10, TM20, FD30.2). With the output object itself in the file, a read would import the class of each dataclass in it, and it would run `__post_init__()` of the diffusers outputs again ([outputs.py:123-128](../../../../external/diffusers/src/diffusers/utils/outputs.py#L123-L128)).
      2. Consequence: the file does not keep the containers. Thus no comparison sees their types ([instance_a_7_7.md](instance_a_7_7.md): 7.7.3).
3. **Leaves of the inputs** (FD30.3). Besides tensors, the inputs can contain only values of these types: `float`, `int`, `bool`, `str`, `None`, `torch.Generator` and `PIL.Image.Image`. The check uses `isinstance()`, so it also accepts subclasses, for example `numpy.float64`, which is a `float`, or `PIL.JpegImagePlugin.JpegImageFile`. instance_a_5_3.md: 5.3.2-5.3.3 and instance_a_5_4.md: 5.4.1 give the rules for the tensors.
   1. The walk does not look inside these values. The cast of [requirements_IB.md](requirements_IB.md): IB18 finds each tensor in the containers of item: 3.4, but not a tensor inside a value of these types, for example in the `info` dictionary of an image ([known_limitations.md](known_limitations.md): 3.6). This is a deviation from FD30.3 that [requirements_HL.md](requirements_HL.md): HL70 permits.
   2. Reasons for the last two types: `scheduler.step()` can get a generator, and helpers such as `preprocess()` of a video processor get an image ([component-argument-types.md](_facts/component-argument-types.md): facts 3-4, 9). `torch.save()` keeps the state of a generator and the content of an image, also for a generator on a CUDA device ([cuda-save-load-cross-process.md](_facts/cuda-save-load-cross-process.md): facts 1-2). The read makes such a generator on the device index of the run. This is the device of the rank that reads, because rank r of A and rank r of B use the same device (instance_a_2_8.md: 2.8.3). known_limitations.md: 58-59 give the cases in which the replay differs from the call.
   3. Each other value makes the call UNSUPPORTED, for example a `torch.dtype`, a `torch.device`, a NumPy array, a `torch.Size`, an enum member that is not also a `str`, an `int` or a `float`, a function, or a configuration object that is not a dataclass instance. Reason: the traced calls of the configuration `wan2_2.default.gfx950` ([index.md](index.md): 2.2.3) do not need such values (component-argument-types.md: consequence 2). Other components can get them, for example a NumPy array and a `torch.device` in `set_timesteps()` of a scheduler. known_limitations.md: 3.5 names the known arguments that this rule excludes. Also, the cast of B converts only tensors, so a `torch.dtype` argument would select the dtype of A in B.
4. **Containers of the inputs** (FD30.3). The inputs can contain these containers:
   1. a value whose exact type is `tuple`, `list`, `dict`, `collections.OrderedDict` or `collections.defaultdict`;
   2. a named tuple: an instance of `tuple` whose type has the attribute `_fields`;
   3. a dataclass instance that is not also an instance of `tuple`, `list`, `set`, `frozenset` or `collections.abc.Mapping`.
   4. Order of the checks. The walk (instance_a_5_3.md: 5.3.7) checks a value in this order: a tensor (`isinstance()` of `torch.Tensor`), a leaf of item: 3.3, a `tuple`, a `list` or a named tuple, a mapping, a dataclass instance. A value that matches none of them makes the call UNSUPPORTED.
   5. These values always make the call UNSUPPORTED, also without a tensor in them: a `set` or a `frozenset`, a `BaseOutput` of diffusers, an instance of a subclass of `tuple`, `list` or `dict` whose exact type is not in item: 3.4.1 and that is not a named tuple, a mapping with a key that is not a `str`, and a container that contains itself.
   6. Reason for the exact types: the harness must make a copy of each container with other tensors (instance_a_5_3.md: 5.3.5.3), and it has a rule for the copy of these types only.
   7. Reason for the rejected values: a `set` has no fixed order, so its items have no stable names, and a key that is not a `str` has no name in the syntax of TM40. Components return a `BaseOutput`, but no known component gets one as an argument (component-argument-types.md: fact 1).
