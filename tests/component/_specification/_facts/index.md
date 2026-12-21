# Established facts

Facts that sessions established with experiments or code searches, for reuse by other sessions. Each section has the
name of the fact file as its heading, a one-sentence summary of the facts, and their numbered implications. A fact
file gives the full facts with their limits, the consequences, and how the facts were established; the experiment
code, if long, is in its `_code.md` appendix. Open a fact file only when you need these details.

To add facts, first read and follow `_rules.md`.

## torch-bitwise-equality.md

`torch.equal()` and `==` are not bitwise for NaN and signed zero; comparing the raw bytes of the values is.

1. A bitwise tensor comparison compares dtypes, sizes and byte views, not `torch.equal()` results.
2. Float comparisons where NaN or the zero sign matters avoid `torch.equal()` and `==`.

## non-strided-tensors-compare.md

Sparse, nested and `meta` tensors save and load, but their byte view or `torch.equal()` raises.

1. A save for later bitwise comparison rejects such tensors itself.
2. A layout check alone misses nested tensors; `is_nested` must also be checked.
3. A comparison counts such a tensor as a difference instead of raising.

## dtypes-save-and-byte-view.md

All torch dtypes save and have a byte view, except sub-byte integers, which fail to save, and non-contiguous `quint4x2`/`quint2x4`, which fail comparison.

1. A save of outputs checks the dtype first, so sub-byte integers get a clear reason.
2. `float8`, `float4` and `bits` tensors can be compared bitwise through byte views.

## quantized-byte-view-crash.md

Comparing or cloning the `uint8` view of a quantized tensor kills the process with an uncatchable segmentation fault.

1. A bitwise comparison rejects quantized tensors (`t.is_quantized`) before it saves or compares them.
2. Value comparisons of quantized tensors use `dequantize()`, never `.view()`.

## weights-only-env-override.md

A true `TORCH_FORCE_WEIGHTS_ONLY_LOAD` makes `torch.load(weights_only=False)` fail for files with types unknown to the weights-only unpickler, without naming the variable.

1. Code reading its own pickled files checks the variable early or names it on failure.
2. A test of this behavior needs a file with a rejected type.

## stored-exception-keeps-locals.md

Keeping a caught exception after its `except` clause keeps the locals of the function and its callees alive until cyclic garbage collection.

1. Code that must free device tensors at once keeps exception texts, not exception objects.

## xfuser-no-quantized-dtypes.md

`xfuser/` at commit `cfaab4d` makes no tensors with the quantized dtypes of torch.

1. Rejecting the quantized dtypes of torch costs no coverage of current xDiT components.
2. Quantized data packed into plain dtypes passes dtype checks undetected.

## tensor-subclass-compare.md

`DTensor`, `FakeTensor` and wrapper subclasses pass layout, device and quantization checks, but their byte view or `torch.equal()` raises.

1. A bitwise comparison permits only exact `torch.Tensor`/`torch.nn.Parameter` or handles subclasses explicitly.

## torch-byte-view-edge-cases.md

The byte view works for autograd, view, empty-shape and new-dtype edge cases; different NaN payloads of Python floats all print as `nan`.

1. A byte-view comparison needs no `inference_mode()` or `.detach()` for `requires_grad=True` tensors.
2. Difference messages show that NaN bytes differ, not only `nan`.

## cuda-rng-set-state-host-only.md

Restoring a CUDA RNG state touches only host-side state: it neither runs device work nor synchronizes the device.

1. After a device failure, only an explicit synchronization shows the device health.

## torchrun-macros-substitute.md

`torchrun` silently rewrites `$$` and `$local_rank` in every worker CLI argument.

1. A launcher escapes `$` as `$$` or encodes worker arguments, for example as base64.

## save-nondivisible-storage.md

For legacy-storage dtypes, a tensor whose storage size is not a multiple of its element size saves, but its file fails to load.

1. A save of such tensors needs its own storage-size check, limited to legacy dtypes.
2. Outputs that need only values get a storage of exact size before the save.

## dispatch-mode-harness-ops.md

An active `TorchDispatchMode` also sees the operations of `torch.load()` and of `torch.distributed` collectives, including non-`aten` ones.

1. A dtype audit wraps only the code under test or pauses around harness work.

## torch-nccl-barrier-timeout.md

The NCCL process group of xDiT times out after 10 minutes, and `barrier(timeout=...)` cannot extend that.

1. Waits over 10 minutes need a longer process-group timeout, not `barrier(timeout=...)`.
2. Otherwise the NCCL watchdog crashes the ranks before the deadline of the caller.

## save-compare-type-pitfalls.md

`torch.save()` keeps the Python attributes and `requires_grad` of a tensor, `float4` and `bits*` tensors cannot be cast to `float64`, and `numpy.float64` is a `float`.

1. A type check of saved data misses objects in tensor attributes.
2. `float64` metrics reject or separately handle `float4_e2m1fn_x2` and `bits*` tensors.
3. A bitwise float comparison tests `isinstance(a, float)`, so `numpy.float64` compares bitwise.

## pytest-sibling-package-import.md

pytest in its default import mode cannot import a package from a directory next to the test directory, and collects each `test_*.py` module of that package as tests.

1. Such tests need a `conftest.py` in the common parent directory, a `pythonpath` setting, or an installed package.
2. Modules of a non-test package avoid names that match `python_files`.

## pytest-conftest-scope.md

pytest loads the conftest files of all parent directories up to the ini file directory unless options or a local ini file stop it; `collect_ignore` never hides explicit paths.

1. A test directory whose module a parent conftest's package import would shadow runs with `--confcutdir=.` or a local `pytest.ini`.
2. `collect_ignore` keeps a directory out of directory runs only; explicit paths into it still collect.

## pythonpath-child-processes.md

torchrun workers and pytester subprocess sessions keep the `PYTHONPATH` entries of their parent, and an empty entry adds the child's working directory to `sys.path`.

1. Code that prepends to `PYTHONPATH` never writes an empty entry.
2. A package directory that the pytest or launcher process puts into `PYTHONPATH` reaches ranks and pytester sessions.

## pytest-addopts-ini-overrides.md

pytest 9.0.3 ignores ini overrides such as `--strict-markers`, `--strict` and `-o` in the `addopts` of an ini file; the
ini key `strict_markers = true` or the command line enable them.

1. An ini file enables strict markers with `strict_markers = true`, not with `addopts`.
2. The xDiT `pytest.ini` does not make unregistered markers an error; a marker typo only warns.

## pytest-subsumed-arguments.md

pytest drops a command-line path that lies inside another directory argument of the same command, so an explicit path
into a `collect_ignore` directory is lost silently.

1. Ignored tests run only without a parent directory argument in the same command, or with `--keep-duplicates`.

## pytest-package-local-session.md

A `pytest.ini` and a `conftest.py` in a package directory give each run with paths only in that package a session of
its own, without the conftest files of the parent directories.

1. The conftest of the package imports the package itself. A conftest in a test subdirectory cannot when the ini file
   is in that subdirectory; with the ini file in the package directory, it can (pytest-subdir-conftest-import.md).
2. The session restates the markers, the strictness and the environment variables of the parent files.
3. importlib mode in that ini file lets equal test basenames in sibling directories run together.
4. A `config.inipath` check in `pytest_configure` can reject runs that mix package tests with others.
5. A lazy module `__getattr__` of the package raises `AttributeError` for unknown names, because pytest reads them.

## pythonpath-order-and-isolated.md

A child imports a package from the first `PYTHONPATH` entry that has it, and `python -I` keeps `PYTHONPATH` in its
environment for its children.

1. A `PYTHONPATH` helper puts its directory first, or children can import another copy of the package.
2. A supervisor started with `-I` still passes `PYTHONPATH` to the launcher that it starts.

## pytest-subdir-conftest-import.md

When a package directory holds the ini file and a `conftest.py`, a `conftest.py` in a test subdirectory of that package
can import the package, in importlib and prepend mode.

1. The rationale "a test-subdirectory conftest cannot import the package" holds only with the ini file in that subdirectory.

## yaml-read-unicode-error.md

A YAML read of a text-mode file with undecodable bytes raises `UnicodeDecodeError`, neither `OSError` nor
`yaml.YAMLError`, and that class cannot be rebuilt from one message.

1. Error rules for YAML reads also cover `UnicodeDecodeError`, or read the file in binary mode.
2. Wrapping "in a new exception of the same class" fails for `UnicodeDecodeError`.

## byte-view-one-element-stride.md

A one-element tensor with a stride other than 1 counts as contiguous, and its `.contiguous()` byte view raises.

1. Byte views reshape first and clone when the stride is not 1.
2. Real inputs have such tensors, for example an expanded `timestep` of batch size 1.

## xfuser-is-inference-branch.md

In xDiT and its diffusers and DistVAE trees, only the Flux3 per-call cache acts differently for inference tensors and
normal tensors.

1. Replay inputs loaded under `inference_mode()` keep the Flux3 cache behavior of the run.
2. Normal-tensor replay inputs can change results only in Flux3 components, through stale-cache detection.

## wan22-spike-a-results.md

On Wan2.2 I2V with 8 Ulysses ranks, hooks and a `decode` wrapper see all component calls, `torch.save()`/`torch.load()` restore them, and same-process replays are bitwise equal.

1. The interception mechanisms of [component_paths.md](../component_paths.md): 5 work on the real objects without xDiT changes.
2. Data files must keep tuples, dicts, `None`, `bool` and strided CUDA tensors, including stride-0 one-element views.
3. Chunk views make `blocks[0]` input files 8 times larger than the views; budget about 18 GB per rank.
4. The original signature of `pipe.vae.decode` is already `(*args, **kwargs)`.

## inference-param-cast-outside.md

A dtype cast of weights made under `inference_mode()`, done outside it, succeeds silently, but every later forward with these weights raises.

1. Weight casts after xDiT `initialize()` run inside `inference_mode()` or follow each tensor's `is_inference()`.
2. The error shows at the first forward, not at the cast, which misleads the diagnosis.

## sys-modules-none-block.md

A `None` entry in `sys.modules` makes imports of a package and its submodules fail, but dotted `find_spec()` raises and package metadata still finds it.

1. Vendor-package blocks cover top-level names; diffusers and xDiT detection then see the package as missing.
2. Code that checks package metadata or dotted `find_spec()` names can bypass the block or raise.

## dispatch-mode-composite-ops.md

Inside `inference_mode()`, a `TorchDispatchMode` gets composite operations such as `linear` or SDPA undecomposed, and
the operations inside them stay unseen; outside it, the mode gets the decomposed operations.

1. A dtype audit around xDiT `run()` checks only the inputs and outputs of composite operations.
2. Lower-precision tensors inside composite kernels, and the kernel that composite SDPA selects, stay unseen.
3. Running the C++ composite kernel under the mode exposes inner operations; `decompose()` can replace backend kernels.

## dispatch-mode-thread-local.md

A `TorchDispatchMode` active in one thread does not see the operations that a plain Python thread runs meanwhile.

1. A dispatch-mode dtype audit misses torch work that the code under test runs in its own threads.
2. An audit result is complete only after the code under test is checked for such threads.

## wan22-spike-b-results.md

On Wan2.2 I2V with 8 Ulysses ranks, B builds and runs with blocked vendor packages, `sdpa_efficient` and fp32 weights; the dtype audit finds no sub-fp32 operation, and A's calls replay.

1. A reference instance B needs no xDiT change for this configuration.
2. An in-place `t.data` cast of `pipe.components`, in each tensor's inference mode, reaches all Wan2.2 weights.
3. fp32 weights add about 64 GiB per rank; the reserved peak is about 171 GiB.
4. A plain cast of A's inputs loses storage offsets, sizes and sharing; RL100.2 needs its own cast.
5. A-vs-B deviations reach relative L2 about 1 % and cosine 0.99994 for these elements.

## yaml-tagged-scalar-errors.md

Some malformed explicitly tagged YAML scalar values make `yaml.safe_load()` raise plain Python exceptions without a
file position, not `yaml.YAMLError`.

1. Error rules for YAML reads catch every `Exception`, not only `OSError`, `UnicodeDecodeError` and `yaml.YAMLError`.
2. Messages for conversion errors use a source position when available and independently identify the file otherwise.
3. The exception class alone cannot separate read errors from the caller's own `ValueError` or `KeyError` checks.

## yaml-scalar-error-scope.md

Untagged YAML scalars can raise plain `ValueError`, and malformed explicitly tagged scalars can raise `yaml.YAMLError` with a source position.

1. Handle conversion errors outside `yaml.YAMLError` even for files without explicit tags.
2. Use a source position when available without requiring one.

## symlinked-cwd-import-paths.md

Under a working directory reached through a symbolic link, relative paths resolve the link, while absolute paths and
`PYTHONPATH` entries through the link keep it in module paths.

1. Commands that name paths relative to the working directory see resolved package paths; link resolution changes nothing.
2. Resolving a `PYTHONPATH` root changes only the path strings of children, not the imported files.
3. Cross-process path checks use `os.path.samefile()` to stay independent of link resolution.

## identifier-per-char-check.md

In exhaustive pair and random-string tests, `str.isidentifier()` equals a check of the first character alone and of `("_" + c).isidentifier()` for each other character; no whitespace character passes.

1. A per-character scan can report the first character that breaks `isidentifier()`, without a second rule.
2. Rules allowing only identifier-continue characters, ASCII digits and `.[]:-` reject whitespace; a separate check changes only messages and error order.

## yaml-values-strict-json.md

`yaml.safe_load()` gives dates, timestamps, tagged `bytes`/`set`, tuple pairs and non-`str` keys that strict JSON
rejects or silently changes.

1. Unchecked YAML fields sent as strict JSON can fail at encode time, far from the read.
2. A strict-JSON value check of YAML data also rejects tuples and non-`str` keys, which encode without error.

## yaml-cyclic-alias-values.md

YAML anchors and aliases can give self-containing lists and mappings, which survive `copy.deepcopy()` and fail strict-JSON encoding.

1. Recursive value checks of YAML data detect cycles, or they raise `RecursionError`.
2. A strict-JSON check that mirrors the encoder rejects a cycle with `ValueError`.
3. Cycle checks track only enclosing containers, because aliases also share values without a cycle.

## open-int-path-is-fd.md

`open()` reads a `bool` or `int` path as a file descriptor, and closing the file closes that descriptor.

1. A path parameter needs a type check that rejects `bool` and `int` before `open()`.
2. Otherwise `True` or `1` reads and closes the standard output of the process.

## module-copy-keeps-hooks.md

`copy.copy()` and `copy.deepcopy()` of an `nn.Module` keep its forward hooks, so calls of the copy run the hooks of the original.

1. Hooks that intercept one module also see calls of its copies, unless they check `module is` the original.
2. Such calls would change the counters of the original element and could be captured as its calls.

## class-swap-breaks-pickle.md

An object whose class the class swap replaced fails the default `pickle.dumps()` and `torch.save()` until the swap is undone; its copies keep the subclass.

1. Default pickling of a tracked object of the class swap fails while the interception is installed.
2. The class swap test of the path checks leaves pickling intact, because it undoes the swap.

## attr-wrapper-owner-copies.md

Copies of an owner object keep the attribute wrapper, so their method calls run on the original owner and count as calls of the element.

1. Wrapping `scheduler.step` changes LTX-2 pipeline calls and Cosmos3 omni calls that have sound or action latents.
2. Calls of owner copies are captured as element calls, although CP15 excludes them.
3. A wrapper in `vars(owner)` cannot detect shallow copies; a fix needs another mechanism or a documented limitation.

## wrapper-object-deepcopy.md

An attribute wrapper object whose `__deepcopy__` deep-copies the original value leaves deep copies of the owner unwrapped; shallow copies still share it.

1. Solution 4.1 of attribute_wrapper_copies.md works for deep copies and keeps `inspect.signature()` without a copied `__signature__`.
2. `inspect.isfunction()` of the attribute becomes false, which can change branches.

## ltx2-scheduler-deepcopy.md

The diffusers LTX-2 pipelines of the xDiT LTX-2.x runners deep-copy the scheduler in each call and step the copy.

1. Wrapping `scheduler.step` changes each call of that LTX-2 pipeline and counts its audio steps.
2. Affected-code lists for owner copies include the LTX-2.x runners but not the current Cosmos3 runner.

## type-call-uses-base-metaclass.md

A three-argument `type(name, (cls,), ns)` creates the class with the metaclass of `cls`, as `type(cls)(...)` does, unless a meta-metaclass overrides `__call__`.

1. For `ABCMeta` and similar metaclasses, `type(...)` and `type(cls)(...)` of component_paths.md: 5.3.2.1 agree.
2. Tests cannot tell `type(...)` from `type(cls)(...)` without a meta-metaclass `__call__`; such mutants are equivalent.

## attr-wrapper-breaks-pickle.md

While an attribute wrapper is installed, the default pickling of its owner object fails; a `partial` original gives `AttributeError`.

1. Default pickling of an owner of a tracked attribute element fails while the interception is installed.
2. For `pipe.scheduler.step`, the harness makes a picklable scheduler unpicklable; the xDiT VAE likely is already.

## shallow-copy-shares-hooks.md

A module and its shallow copy made before the installation share the harness hooks; if both are tracked, hooks that look up the element by `element_of` start it twice.

1. Hooks that skip copies only by `handler.element_of(mod)` double-count such a module pair.
2. A hook check `mod is module` of the installed module removes the double start and still skips copies.

## torch-hook-order-capture.md

Hooks that torch runs before the harness pre-hook or after the harness forward hook can change the captured values, hide a later exception, or leave a failed call uncounted.

1. The saved inputs can differ from the arguments that the caller passed.
2. A replay applies a global forward pre-hook again if it is still registered.
3. A later default-order forward hook's result change or exception escapes the capture; a later prepend one does not.
4. A pre-hook failure before the harness pre-hook shifts the later call numbers of the module.

## class-swap-call-descriptors.md

An override that always passes the object breaks a `__call__` that is not a plain function: calls raise or get an extra argument.

1. Such tracked objects fail after the installation, also with counting off, unless the override binds as Python does.
2. The override needs one function per object for the tracking identity, also when the bound target is shared.
3. With the descriptor override, a raising binding is not counted, and a later replaced `__call__` is not seen.

## hooked-module-breaks-pickle.md

While the harness hooks are installed, pickling an `nn.Module` with them fails with `AttributeError` naming the local hook function of the harness.

1. Code that pickles a whole tracked module, for example with `torch.save(module)`, fails until the rank ends.
2. A class-swapped object pickles only if its own reduction names the original class, not `type(self)`.
3. A save fails if it pickles the owner of an attribute wrapper itself, not only its field values.

## wraps-metadata-pitfalls.md

`functools.wraps` raises for a callable whose `__name__` is not a string, and on a bound method it copies a signature that includes the receiver.

1. A class swap override that copies names at each call breaks such callables, also with counting off.
2. Wrappers of bound methods must not keep a copied `__signature__`; `__wrapped__` alone gives the right signature.
3. Such a `__name__` makes the creation of an attribute wrapper raise, also during the path checks.
