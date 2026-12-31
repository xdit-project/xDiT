# Known limitations

These limitations have no future work item. Follow a title for the full description and backlinks. For additions, see [plan.md](plan.md): 3.8.

## 1 [Cosine similarity is reported without a tolerance check](known_limitations/1.md)

## 2 [Output comparison ignores layout, device, flags, container types and image metadata. Boolean bytes can differ. Alignment skips empty and cast tensors.](known_limitations/2.md)

## 3 [Unsupported argument or output types prevent comparison (UNSUPPORTED, CALL_EXCEPTION or replay failure)](known_limitations/3.md)

1. Exact strided tensors, `nn.Parameter` objects and scalar types.
2. Input-only generators and restricted input containers.
3. PIL images, output-only NumPy arrays and output containers.
4. Excluded modules, special tensors, non-string keys, cycles and `BaseOutput` inputs.
5. Excluded arguments include dtype, device, Size, scheduler arrays, caches and attention masks.
6. Input checks and casts miss tensors in metadata, object attributes and `default_factory`.
7. Excluded outputs include DiagonalGaussianDistribution and DynamicCache.

## 4 [UNSUPPORTED tensor dtypes, quantization, neg bit and indivisible storage sizes](known_limitations/4.md)

## 5 [Encoded data or metrics file names over 255 bytes fail (NAME_MAX)](known_limitations/5.md)

## 6 [Restricted characters in configuration names and content IDs. Encoded pytest selection depends on version.](known_limitations/6.md)

## 7 [Data and metrics roots cannot coincide or nest](known_limitations/7.md)

## 8 [Diffusers attention processors receive a module argument or bypass hooks in `__call__`](known_limitations/8.md)

## 9 [Components running on only some ranks lack a direct diagnostic (CASE_CALLS_MISMATCH, NOT_REACHED)](known_limitations/9.md)

## 10 [Equal call lists can hide different rank code. Misaligned lists can fail unrelated cases.](known_limitations/10.md)

## 11 [Component paths cannot track container modules, arbitrary mapping keys or indexed functions](known_limitations/11.md)

## 12 [Selected cases and path order can change path validity independently in A and B](known_limitations/12.md)

## 13 [Model-dependent path errors surface after loading A. Collection errors can block other tests.](known_limitations/13.md)

## 14 [Direct forward, class calls and saved references bypass interception and counting](known_limitations/14.md)

## 15 [Monkey patches for non-module objects can change exact class checks in both instances](known_limitations/15.md)

## 16 [Call counters and hook pairing assume nested calls on one thread](known_limitations/16.md)

## 17 [Re-raised exceptions or failing recursive pre-hooks can corrupt output records](known_limitations/17.md)

## 18 [Catching a non-Exception BaseException can leave a call open](known_limitations/18.md)

## 19 [Module hook registration has no preflight check and can crash a rank](known_limitations/19.md)

## 20 [`--xdit_allow_rerun` can reuse stale or incomplete data without running A or B](known_limitations/20.md)

## 21 [A fresh run deletes data for unselected cases in the same configuration](known_limitations/21.md)

## 22 [Parallel sessions can collide or delete each other's files without a configuration lock](known_limitations/22.md)

## 23 [Fidelity override turns FIDELITY_FAILED into a warning. B can inherit A's flag.](known_limitations/23.md)

## 24 [Silent GPU memory corruption can be attributed to a later case](known_limitations/24.md)

## 25 [Deadlines include file operations and pending dumps despite duration_excluded](known_limitations/25.md)

## 26 [Device synchronization misses out-of-stream peer copies (SDMA). Point-to-point ordering can hang ranks.](known_limitations/26.md)

## 27 [Partial rank failure in a collective replay hangs peers until the call deadline](known_limitations/27.md)

## 28 [NCCL's default 10-minute barrier timeout can abort ranks before the run deadline](known_limitations/28.md)

## 29 [Unchecked `since_last_record` shorter than `call` can time out peers](known_limitations/29.md)

## 30 [A cleanup crash or hang gives a warning without a case outcome](known_limitations/30.md)

## 31 [Device synchronization changes asynchronous timing in A and can hide races](known_limitations/31.md)

## 32 [Unsupported profile, sparse head balancing, CPU offload and multi-node settings. Late validation can crash.](known_limitations/32.md)

## 33 [`--use_fp8_comms` calibration without `--fp8_comms_scale` can exceed the loading deadline](known_limitations/33.md)

## 34 [Launcher rejects escaped rank input at 32 pages (128 KiB with 4 KiB pages, MAX_ARG_STRLEN)](known_limitations/34.md)

## 35 [Replay can lose storage sharing with other objects, mixed dtypes or overlapping storages and change alignment](known_limitations/35.md)

## 36 [Replay loses autograd and inference mode changes, restricting in-place mutation](known_limitations/36.md)

## 37 [Failed save_inputs() drops earlier warnings](known_limitations/37.md)

## 38 [Files of calls that never reach DUMPED survive until a fresh run](known_limitations/38.md)

## 39 [Rank logs lack fsync and writer validation. Native output can be lost. Apple MPS is unsupported.](known_limitations/39.md)

## 40 [B's dtype audit only warns and misses kernel internals, composite ops, dispatcher bypass and other threads](known_limitations/40.md)

## 41 [B filters only known lossy features. Quantization, FP8 communication and custom transport lack equivalent reference paths.](known_limitations/41.md)

## 42 [Step, warmup and iteration overrides can hide behavior or cause NOT_REACHED](known_limitations/42.md)

## 43 [Pytest collection and selection can skip tests, collide on imports or split fixtures (xdist, ordering, node IDs, `-k`)](known_limitations/43.md)

## 44 [Harness test gaps in collection, imports, CLI scripts, disk cleanup, GPU coverage, milestones and CI duplication](known_limitations/44.md)

## 45 [Test definition validation gaps in class members, parametrization, duplicate keys, YAML, backends, zero tolerances and output names](known_limitations/45.md)

## 46 [Internal pytest API and shared pseudo-terminal limit portability. Linux SIGKILL can leave descendants.](known_limitations/46.md)

## 47 [Pickling or torch.save can fail for hooked modules, swapped classes and attribute wrapper owners](known_limitations/47.md)

## 48 [Other module hooks can change inputs twice, hide calls, outputs or exceptions and delay device errors](known_limitations/48.md)

## 49 [Class swap can miss call starts on binding errors or change `inspect.signature` for `__call__`](known_limitations/49.md)

## 50 [Instance dictionary checks and attribute wrapper undo can fail](known_limitations/50.md)

1. A custom `__dict__` can cause a path error.
2. A C extension can expose a different dictionary and retain the wrapper.
3. Property or `__getattr__` side effects persist.
4. Class lookup can leave an `__annotations__` key.
5. Restoring inherited `object.__new__` can break construction.
6. A key with a matching hash and custom `__eq__` can prevent restoration.

## 51 [Interception through classes and mutually linked functions](known_limitations/51.md)

1. Instance and subclass calls also count.
2. Subclass calls to class methods can receive the wrong `cls`, even via `super()`.
3. Instance dispatch can change for `singledispatchmethod`.
4. A wrapped class can break `isinstance`, class methods and inherited attributes.
5. Functions that hold each other can miss wrappers in any installation order.

## 52 [Paths sharing an owner and attribute use the first original value even if a property changes](known_limitations/52.md)

## 53 [Attribute wrappers can redirect `__wrapped__` calls, miss interception or lose bound method and partial attributes](known_limitations/53.md)

## 54 [Formatting invalid settings can raise or mutate data via `__repr__`, metaclass access or integer digit limits](known_limitations/54.md)

## 55 [At the recursion limit a failed rank-log write can leave the rank running](known_limitations/55.md)

## 56 [Dataclass replay can lose non-field attributes in inherited `__slots__` or frozen slotted instances](known_limitations/56.md)

## 57 [Tensor names collide on dotted or bracketed dataclass attributes and equivalent JSON surrogate keys](known_limitations/57.md)

## 58 [Saving a PIL input decodes it before the call and can change JPEG draft behavior](known_limitations/58.md)

## 59 [Replay separates explicit and implicit draws from the same default generator](known_limitations/59.md)

## 60 [Copying a named tuple reruns its constructor and drops extra attributes](known_limitations/60.md)

## 61 [Unreadable PIL output can end the rank during fidelity comparison](known_limitations/61.md)

## 62 [Dataclass replay can change class-level defaults or invoke descriptor `__set__` on copy](known_limitations/62.md)

## 63 [Empty tensors lose shared zero-byte storage on read](known_limitations/63.md)

## 64 [Some torchrun shutdown timeouts make the grace period unsuitable](known_limitations/64.md)

## 65 [A pipeline or component that leaves its own `TorchDispatchMode` active keeps the dtype audit of B active after its end](known_limitations/65.md)

## 66 [`run_in_pty()` hangs without a message if its caller ignores SIGCHLD](known_limitations/66.md)

## 67 [A tensor subclass that rejects property reads (`__torch_function__`) can end the rank during fidelity comparison](known_limitations/67.md)

## 68 [A failed `torch.save()` can keep tensor storages in memory until garbage collection (mixed dtypes, unpicklable objects)](known_limitations/68.md)

## 69 [Chroma, Krea2 and MiniMax-H3 models reject the default backend `sdpa_efficient`, so B crashes after A ran](known_limitations/69.md)

## 70 [With the reference dtype `float16`, `bfloat16` values above 65504 become `inf` in B, and NaN can follow](known_limitations/70.md)

## 71 [The weight cast of B separates weights that share a storage, so B needs more memory (fused Q, K and V projections)](known_limitations/71.md)

## 72 [The weight cast of B misses tensors in closures, sets, `__slots__`, module globals and `list` or `tuple` subclasses with their own `__iter__` (B can compute with less precision)](known_limitations/72.md)

## 73 [B does not cast `complex64` and `complex128` inputs and weights, and has no code for the conj bit](known_limitations/73.md)

## 74 [The cast of a small view of an input of A converts its whole storage, so B needs more memory (REPLAY_CAST_FAILED when it runs out)](known_limitations/74.md)

## 75 [`duration=` of a call includes the device synchronizations and records of nested calls, the waits for other ranks, and the dtype audit of B](known_limitations/75.md)

## 76 [A change of the system clock while an instance runs shifts its deadlines (possible false HANGED)](known_limitations/76.md)
