# Established facts

To add facts, first read and follow `_rules.md`.

## [tensors](topics/tensors.md) — Check, compare or save tensors

- torch-bitwise-equality.md — NaNs and signed zero defeat torch.equal
- non-strided-tensors-compare.md — sparse, nested and meta save but fail comparison
- dtypes-save-and-byte-view.md — sub-byte save failures, float8 and packed byte views
- quantized-byte-view-crash.md — comparing or cloning quantized byte views can segfault
- xfuser-no-quantized-dtypes.md — dtype checks miss quantization packed into ordinary tensors
- tensor-subclass-compare.md — DTensor and FakeTensor pass ordinary filters
- tensor-rejection.md — tensor subclass property access can break input rejection and crash replay during comparison
- torch-byte-view-edge-cases.md — gradients, empty tensors, NaN payload diagnostics
- byte-view-one-element-stride.md — batch-one timestep can fail byte view after contiguous()
- byte-view-neg-bit-clone.md — test of the neg bit passes without `resolve_neg()`, exception of a uint8 view of a neg tensor

## [storage](topics/storage.md) — Save, load and compute metrics

- weights-only-env-override.md — TORCH_FORCE_WEIGHTS_ONLY_LOAD overrides weights_only=False
- save-nondivisible-storage.md — nondivisible legacy storage saves but fails to load
- save-compare-type-pitfalls.md — hidden tensor attributes, float4/bits metrics, NumPy float64
- leaf-types-save-round-trip.md — PIL images, generators, enums, NumPy, dataclasses in data files, object identity, `__post_init__` skipped, CUDA generator device index, pickling failures
- save-payload-boundaries.md — mixed unsigned views, storage vs tensor pointers, scalar and empty tuple identity, hidden PIL and OrderedDict tensors, lost frozen dataclass state, split default generator, big-endian image conversion
- dataclass-copy-attributes.md — copy or cast a dataclass input, `field(init=False)`, `InitVar`, tensors in attributes that are not fields, lost attributes
- dataclass-shallow-copy.md — `copy.copy()` or `object.__new__()` for a dataclass copy, hand-written `__slots__`, attribute missing on a copy or after a load, `FrozenInstanceError` at the load
- load-misses-changed-bytes.md — corrupt data file loads silently, exception types of cut or empty files
- cuda-save-load-cross-process.md — `torch.Generator` or PIL image in saved inputs, device index, replay in another process, fp32 cast that keeps the layout, wrong size of an RNG state
- save-implicit-state.md — live dataclass defaults, repeated descriptor writes, missing tensor aliases, zero-pointer storage sharing and mixed dtypes, PIL mode 1 boolean bytes
- save-error-hides-oserror.md — full disk or failed write during `torch.save()`, RuntimeError `unexpected pos`, missing OSError or errno, cleanup of a partial file
- input-lifetime.md — recursive nested function or closure retains tensors of its memo, originals and casts of an input copy, failed mixed-dtype torch.save retains storage despite dead tensor weak reference until garbage collection
- failed-save-storage-cycle.md — memory or GPU storage retained after a failed torch.save, unpicklable object vs mixed dtypes vs write error
- numpy-scalar-weights-only.md — TORCH_FORCE_WEIGHTS_ONLY_LOAD rejects a valid outputs file with numpy.float64, round-trip test fails under an inherited variable

## [pytest](topics/pytest.md) — Configure and collect tests

- pytest-sibling-package-import.md — sibling imports and accidental collection
- pytest-conftest-scope.md — parent conftests, shadowing and explicit ignored paths
- pytest-addopts-ini-overrides.md — strict markers and -o ignored in ini addopts
- pytest-subsumed-arguments.md — parent argument can drop explicit ignored tests
- pytest-package-local-session.md — local ini, mixed roots, duplicate names, markers, lazy exports
- pytest-subdir-conftest-import.md — ini location controls package visibility
- pytest-capture-hides-flush.md — `capfd` test passes without a flush, live output or line order on a pipe untested, log lines late or out of order

## [imports](topics/imports.md) — Resolve packages in parents and workers

- pythonpath-child-processes.md — pytester and torchrun inherit PYTHONPATH, empty entries add cwd
- pythonpath-order-and-isolated.md — first package wins, python -I passes PYTHONPATH to children
- sys-modules-none-block.md — vendor blocking vs find_spec and metadata
- symlinked-cwd-import-paths.md — samefile across worker paths

## [config](topics/config.md) — Validate paths, identifiers, YAML and JSON

- yaml-read-unicode-error.md — text decoding escapes YAMLError, UnicodeDecodeError needs more than a message
- yaml-tagged-scalar-errors.md — conversion errors outside YAMLError, missing positions
- yaml-scalar-error-scope.md — untagged ValueError and tagged YAMLError
- identifier-per-char-check.md — first invalid character, whitespace and error order
- yaml-values-strict-json.md — dates, bytes, sets, keys and tuples fail or change
- yaml-cyclic-alias-values.md — deepcopy preserves cycles, distinguish shared aliases
- json-loads-not-strict.md — NaN literals, 1e999 overflow, duplicate keys, errors outside JSONDecodeError
- json-big-int-stays-int.md — integer above the float range passes a strict decoder, math.isfinite() raises OverflowError
- json-depth-limits.md — nested value decodes but a Python check before encoding raises RecursionError, int digit limit in dumps
- json-surrogate-writes.md — ensure_ascii choice, log write fails on undecodable bytes, splitlines, grep
- open-int-path-is-fd.md — bool or int paths can close stdout
- open-errors-not-oserror.md — open() raises ValueError for NUL or surrogate paths that isabs() accepts
- layer-args-alias.md — forced arguments change aliased YAML tags unless an empty args override breaks sharing
- override-copy-errors.md — deepcopy before validating overrides leaks RuntimeError or a generator pickle error without the field
- deepcopy-other-value.md — copy after validation returns invalid settings, stays shared with the caller, or loses a key
- json-key-collision.md — surrogate pair and single character give identical JSON, duplicate keys and colliding input or output names
- quant-off-breaks-ci-settings.md — CI entry invalid without quantization or with another attention backend, `use_fp8_text_encoder`, MiniMax-H3 rejects `sdpa_efficient`, options of an unused sparse backend ignored silently
- list-option-changes-ranks.md — list in args emits extra flags, replacing attention_backend changes effective parallel degree and number of ranks
- strptime-accepts-other-forms.md — timestamp check accepts missing zeros, lower case or digits outside ASCII, `TypeError` for a value that is not a string
- nanosecond-time-values.md — duration or uptime loses nanoseconds as a `float`, resolution test passes by chance, `OverflowError` for a damaged number of seconds, parse a timestamp with 9 fraction digits
- fromtimestamp-oserror.md — damaged or too large timestamp raises `OSError` (Errno 75) and not `ValueError`, parse error looks like an I/O error, test value for a time out of range

## [runtime](topics/runtime.md) — Launch workers, handle failures and free memory

- stored-exception-keeps-locals.md — keeping exceptions retains device tensors
- format-exception-failures.md — broken `__str__`, notes, `__cause__` or `__context__`, `SyntaxError` or `ExceptionGroup` while formatting a traceback, stack lost in the fallback, testing the fallback
- killed-write-page-boundary.md — truncated last log line after SIGKILL, SIGTERM or abort, atomic write of a line, long lines with tracebacks, rule of a log reader
- failed-flush-partial-line.md — full disk leaves a truncated log line, close() after a failed write
- finally-exit-recursion-limit.md — RecursionError near the limit, exit helper in `finally` does not end the process, direct `os._exit()`
- cuda-rng-set-state-host-only.md — RNG restore cannot confirm device health
- torchrun-macros-substitute.md — escape dollar signs in worker arguments
- torch-nccl-barrier-timeout.md — barrier timeout cannot extend group deadline, watchdog crashes ranks
- get-backend-string-forms.md — CPU-only group not detected as `gloo`, `undefined` or `cpu:gloo` backend, fake runner lands in GPU mode
- torchrun-master-port-zero.md — free port or port 0 for tests that start ranks, EADDRINUSE, single rank without torchrun, `MASTER_PORT` left by an import
- cpu-rng-state-size-checks.md — valid size of a saved CPU RNG state, `set_rng_state` errors, damaged content
- cpu-default-seed-random.md — `torch.rand` without a seed differs between ranks and runs, comparison of outputs across ranks, failure that does not occur again
- tcpstore-bind-scope.md — torchrun TCPStore wildcard bind fails with EADDRINUSE despite a free localhost port, existing listener on another address
- tcpstore-ipv6-listener-hang.md — torchrun or TCPStore hangs without EADDRINUSE on a port that an IPv4 probe calls free, IPv6-only listener, time limit
- torchrun-signals-rank-cleanup.md — time limit, shutdown timeout variables, grace period or stop of torchrun, orphan ranks after SIGKILL, `subprocess.run(timeout)` or `timeout`, repeated SIGTERM or Ctrl+C, GPUs still busy, child processes of ranks, subreaper, test of a stop
- torch211-no-shutdown-timeout.md — `PET_SHUTDOWN_TIMEOUT` or `TORCH_ELASTIC_SHUTDOWN_TIMEOUT` has no effect in torch 2.11, too short grace period, orphan ranks, torchrun before 2.13 hangs on a rank that SIGKILL does not end
- pty-timeout-status.md — false timeout from exit 124 or -9, `run_in_pty()` elapsed time includes child cleanup, testing timer expiration
- timeout-kill-after.md — zero grace disables SIGKILL and can hang supervisor, negative delay prevents launch, driver exit status for negative subprocess results
- torchrun-rank-exit-code.md — torchrun exits with 1 for each rank failure, test cannot verify rank exit code or signal
- zombie-leader-live-threads.md — process in state `Z` still runs, `/proc/<pid>/stat` check for dead processes, descendant or GPU memory left after cleanup, `RuntimeError` of `run_in_pty()` that processes hold the terminal open, test of a stop
- popen-interrupt-leaks-child.md — Ctrl+C or a raising signal handler during `subprocess.Popen()`, child left alive despite `try`, testing the interrupt
- ignored-sigchld-hides-status.md — `run_in_pty()` or a wait for children hangs after the program ended, SIGCHLD ignored by the parent of the session
- environ-marker-search.md — find surviving processes of a run by an environment variable, `/proc/<pid>/environ` empty after `Popen()` or `ProcessLookupError` for a live process, seldom failure of a cleanup test with a control process, small container
- expandable-segments-rocm.md — `PYTORCH_ALLOC_CONF`, memory fragmentation or out-of-memory of an instance, silently wrong outputs or NaN after `empty_cache()`, hang at the first copy to the GPU, TD130
- kfd-eviction-slow-calls.md — one call, replay, fidelity check or benchmark run much slower than a similar one, GPU stall with 0 % utilization, `evicted_ms`, `vm.compaction_proactiveness`, call deadlines

## [precision](topics/precision.md) — Cast weights and audit dtypes

- dispatch-mode-harness-ops.md — audits include loads and collectives
- xfuser-is-inference-branch.md — Flux3 replay cache depends on inference mode
- inference-param-cast-outside.md — weight cast succeeds but later forwards fail
- dispatch-mode-composite-ops.md — inference hides inner operations and SDPA kernel selection
- dispatch-mode-thread-local.md — dtype audit misses worker threads
- dispatch-mode-exception-type.md — tell a defect of a dtype audit from a component error, component errors mislabeled by a wrapper, audit error swallowed by a component
- dispatch-mode-exit-pops-top.md — audit stays active or sees operations two times after its `with` block, silent failure to stop, `trying to pop from empty mode stack`
- finfo-low-precision-dtypes.md — mantissa bits of float8, float4 or complex dtypes, `inf` after a bf16 to fp16 cast
- dtensor-data-cast.md — DTensor weight reports float32 after .data cast but local data and metadata stay bfloat16, Linear forward fails
- dtensor-swap-cast.md — convert a DTensor weight in place and keep its identity, `Cannot swap t1 because it has weakref`, lost attributes of a weight
- tf32-defaults-env-override.md — default TF32 and matmul precision settings of torch, test of full fp32 precision passes without the code, inherited `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` lowers precision, `allow_tf32` or `set_float32_matmul_precision` alone, oneDNN precision, `RuntimeError` of `get_float32_matmul_precision()`
- inference-mode-off-grad.md — `inference_mode(False)` enables gradients inside `no_grad()`, autograd graph from a weight cast, normal weight cast in inference mode, test that must check `is_inference()`
- dtensor-param-marker.md — `isinstance(weight, Parameter)` passes for an unwrapped DTensor copy, `_is_param`, test of a split weight cast, wrong `requires_grad`
- noise-depends-on-dtype.md — `rand` or `randn` with one seed differs between bf16 and fp32, unexpected deviation of B from A after the RNG state is restored, noise in a fake component
- linear-replay-dtypes.md — CPU Linear replay, mixed bfloat16 and float32 raise, output dtype detects two missing casts
- fake-pipe-replay-state.md — CPU fake pipeline replay with B's RNG state passes fidelity, REPLAYED and first-block checks, distinguish states with a float32 draw from A's file

## [interception](topics/interception.md) — Capture, count, copy and pickle objects

- module-copy-keeps-hooks.md — copied modules affect capture and counters
- class-swap-breaks-pickle.md — default pickle fails until undo, copies retain subclass
- attr-wrapper-owner-copies.md — copy calls original owner, affects LTX-2 and some Cosmos3 pipelines
- wrapper-object-deepcopy.md — deep vs shallow copies, signature and isfunction
- type-call-uses-base-metaclass.md — metaclass selection and equivalent mutants
- attr-wrapper-breaks-pickle.md — wrapping scheduler.step breaks owner serialization
- shallow-copy-shares-hooks.md — pre-existing copies can double-count
- torch-hook-order-capture.md — replay, changed values, missed exceptions, shifted call numbers
- class-swap-call-descriptors.md — non-function `__call__`, binding failures and tracking identity
- hooked-module-breaks-pickle.md — torch.save(module) fails, owner and class reduction exceptions
- wraps-metadata-pitfalls.md — bad names, bound signatures and path checks
- scheduler-setattr-forwarding.md — setattr on forwarding owners, silent class swap failure, leaked undo, scheduler.step recursion, C types refusing base setter
- own-class-attribute-swap.md — proxies or isinstance tricks defining `__class__` or `__dict__`, silent swap failure, leaked undo, direct class setter
- attr-wrapper-accepted-misses.md — NOT_REACHED or missed calls behind `__getattr__` forwarders, function attributes and install order, static or class methods of a class raising
- module-proxy-misses-hooks.md — isinstance() accepts module proxies, NOT_REACHED or crash at hook registration
- processor-misses-hooks.md — diffusers IPAdapterAttnProcessor2_0 overrides module `__call__`, hooks present but no capture, NOT_REACHED instead of UNSUPPORTED
- hidden-dict-owner-writes.md — `__getattribute__` or own `__dict__` hides writes from vars(), leaked test wrapper replaces another value
- hidden-dict-own-field-lost.md — path check with vars() overwrites a forwarding owner's own field or leaves a new key, exact undo without vars()
- owner-probe-hidden-writes.md — real vars(owner), overridden dict.get or hidden descriptor __set__, leaked wrapper or overwritten field despite base setter
- moduledict-proxy-index.md — isinstance reads __class__ during indexing, wrong ModuleDict key type, invalid string keys accepted or rank crash
- swap-missing-override.md — metaclass reuse or __init_subclass__ removes __call__, successful class swap misses calls despite type check
- instance-dict-without-vars.md — read or undo attribute writes despite overridden `__dict__`, `__getattribute__`, `dict.get` or metaclass, getset vs member descriptors
- class-owner-wrapper-binding.md — wrapper on a class, wrong `cls` for subclasses, extra argument for builtin, partial or nested class, partialmethod, install order
- dict-slot-alias-hides-writes.md — slot descriptor as `__dict__` passes a type check, leaked test wrapper outside C extensions, write that the dictionary does not show
- class-owner-c-classmethod.md — wrapper on a class, `dict.fromkeys` or other C class methods wrong through objects, `super()` or metaclass methods get wrong `cls`, form of the test wrapper decides the path check
- class-new-undo-breaks-init.md — path to `__new__` of a class, constructor raises TypeError after an undo that restored the namespace
- class-owner-dispatch-binding.md — wrapper on a class, `singledispatchmethod` silently wrong, `partialmethod` of a static or class method raises, calls through objects or subclasses counted
- attr-wrapper-own-attributes.md — `__wrapped__` of a tracked function runs another function, raises or shifts arguments, path to `__wrapped__` misses calls in any install order, `functools.partial` loses `args`
- dict-type-equality.md — metaclass equality accepts a fake `__dict__` descriptor, rejected path changes another owner's method despite undo
- swap-call-lookup.md — metaclass redirects `__call__` or proxy reports function type, wrong class swap output with counting off, capture and replay
- dict-key-equality.md — own `__eq__` of a key in the instance dictionary defeats the undo of a path check, `dict.get` runs owner code
- call-signature-lookup.md — metaclass hides `__get__`, `inspect.signature` differs from the call, wrong keyword arguments under a class swap, `__signature__ = None`
- temporary-id-reuse-memo.md — wrong object from a memo or visited set keyed by `id()`, getters with temporary objects, copy of inputs, testing the defect

## [models](topics/models.md) — Capture, budget memory and replay real pipelines

- wan22-spike-a-results.md — Wan2.2 capture, decode signature, replay, types, strides, disk
- wan22-spike-b-results.md — Wan2.2 vendor blocking, fp32 audit, memory, deviations, replay casts lose storage offsets, sizes and sharing
- wan22-m1-harness-run.md — Wan2.2 run of A by the harness, phase and call durations against deadlines, slow fidelity check, replay of a block before its transformer, disk
- wan22-m2-harness-run.md — Wan2.2 run of B by the harness after A, phase and call durations against deadlines, slow replay or fidelity check, deleted dumps, disk
- ltx2-scheduler-deepcopy.md — LTX-2 audio steps use copies, current Cosmos3 runner unaffected
- component-argument-types.md — argument types of pipelines, blocks and schedulers, images, generators, dtype and device leaves, input dataclasses, caches, NumPy pipeline outputs, image helpers with PIL or NumPy results, in-place changes
- set-timesteps-encoder-types.md — `set_timesteps()` with NumPy sigmas or a device, `vae.encode()` distribution objects, text encoders that return or take a `DynamicCache`, rejected component inputs and outputs
- legacy-wrapper-hides-modules.md — find all weights or components of SD3.5 or Lumina2, module search misses a wrapped pipeline, eval mode not set
