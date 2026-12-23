# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### pytest integration
See [requirements_PI.md](requirements_PI.md)

#### Files and directories

**FD10.** A session level fixture reads pytest CLI arguments (requirements_PI.md: PI20.2) and resolves `--xdit_data_dir` and `--xdit_metrics_dir` to absolute paths, resolving symlinks. It's an error if the directories resolve to the same path, or if one of them turns out to be a descendant of the other (`check_roots()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases)). Then it stores directories somehow, so other fixtures or test functions work only with absolute paths for these directories. The user is responsible to never run two testing sessions in parallel using the same `--xdit_data_dir` or `--xdit_metrics_dir`. No code checks or prevents that.
*Rationale:* a fresh run deletes configuration directories under `--xdit_data_dir` (PI60.2.3), and the harness never deletes a metrics file ([requirements_TM.md](requirements_TM.md): TM60). A data directory inside the metrics directory can be the metrics subdirectory of a configuration (FD20).

**FD20.** `--xdit_data_dir` and `--xdit_metrics_dir` each contain one subdirectory per configuration ([requirements_TD.md](requirements_TD.md): TD10), named exactly as the configuration (TD60, TD80). The subdirectory in `--xdit_data_dir` contains the data files (TD75) and the rank log files ([requirements_RL.md](requirements_RL.md): RL10) of the configuration. The subdirectory in `--xdit_metrics_dir` contains the metrics files (TM60, PI20.2.2) of the configuration's cases.

**FD30.** **Data files.** The rank writes the data of a call with `torch.save()` and reads it with `torch.load()`. The data files are not a security boundary: the harness reads only the files that it wrote.
1. *Inputs.* A replay (RL100) gets each tensor of the inputs of the call (RL60.2) with the same dtype, device, sizes, strides, storage offset, storage size and storage content as in the run. Tensors of the inputs that share a storage in the run share one storage in the replay; FD30.5 gives the exceptions. A tensor, a container, a generator or a PIL image that the inputs contain several times is one object in the replay.
2. *Outputs.* A restored output has the dtype, the sizes and the values of the output.
3. *Types.* The inputs contain only the types that the specification lists. The cast of [requirements_IB.md](requirements_IB.md): IB18 must be able to find each tensor in these types. A tensor is a `torch.Tensor` or a `torch.nn.Parameter` that is not nested and has the strided layout on a `cpu` or `cuda` device. Any other object, for example another tensor subclass, a sparse or nested tensor, or an `nn.Module`, makes the call UNSUPPORTED (RL60). Restoring objects of the model by reference, for example the module that a diffusers attention processor gets as an argument, is future work.
4. *Alignment.* If the data pointer of a restored input tensor has another remainder modulo the alignment that the allocator of the device guarantees than in the run, the rank adds a warning (FD30.6). The specification gives the alignment values. A tensor that the cast of RL100.2 makes has no such check, because the cast changes the element size.
5. *Memory sharing that the files cannot keep.* Some tensors of the inputs share memory in the run, but `torch.save()` cannot always save them on one storage: views of one storage with different dtypes, and different storages that overlap in memory. In the replay, these tensors keep the layout of FD30.1, but tensors of different dtypes or of different storages do not share memory. The rank adds a warning (FD30.6).
6. *Warnings.* The rank keeps a list of warning texts for each call. It appends each new warning to the list. If the list is not empty, it writes the list as the `warnings=` field of the next status record of the call and then empties the list, so a warning is never in two records. [requirements_PM.md](requirements_PM.md): PM90 turns the warnings into pytest warnings.
7. *Limitation of version 1.* A replay does not restore storage sharing between the inputs and objects that are not inputs, for example parameters, buffers or caches of the model, or tensors of the caller: the restored storage is a copy. A replay that depends on such sharing can fail the fidelity check ([requirements_IA.md](requirements_IA.md): IA40).

*Rationale:* kernels often have bugs that show only for some memory layouts, so a replay must see the layout of the run. A replay with another layout can also fail the fidelity check for a reason that the component does not cause. `torch.save()` keeps the sizes, the strides, the storage offset and the storage of each tensor, and it keeps storage sharing among the objects of one `torch.save()` call. A warning instead of UNSUPPORTED keeps a call testable when it is not known if the difference matters.

**FD40.** **Identifiers in file names.** A case identifier ([requirements_CP.md](requirements_CP.md): CP20) or a call identifier (CP100) goes into a basename in encoded form. The encoding uses the identifier string only (it does not parse CP30), so it works for every `[key]` of an `nn.ModuleDict`:
1. `[a-zA-Z0-9_.-]` symbols stay unchanged, except a `.` or `-` at the first position;
2. `:` becomes `@`, `[` becomes `{`, and `]` becomes `}`;
3. each other symbol, and a first `.` or `-`, becomes `%XX` for each byte of its UTF-8 encoding (`XX` is uppercase hexadecimal).

Each identifier has exactly one encoded form, and decoding rejects every other string. The result never contains `/`, whitespace, `:` or a glob symbol (`*?[]`). A metrics file basename longer than 255 bytes is a collection error. A data file basename longer than 255 bytes makes the call UNSUPPORTED (RL60). `path_id_to_file_part()` and `path_id_from_file_part()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) implement this encoding.
