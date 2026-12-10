# Phase 04: Strict JSON, rank logs, device helpers, and FD30 data files

Master index: [plan.md](../plan.md). Several steps in this phase interface with schemas owned by the outdated
[files.md](../files.md); resolve the listed open questions with the user before coding those steps.

## Step 11: Strict JSON helper, `weights_only_env`, and `RankInput`

1. **Goal.** Implement the torch-free strict JSON encoder/decoder helper, `harness/weights_only_env.py`, and
   `harness/rank_input.py`.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/json_codec.py` (suggested).
   2. `xDiT/tests/component/harness/weights_only_env.py` (mandated by
      [instance_a.md](../instance_a.md) sections 2.3 and 7.4.5).
   3. `xDiT/tests/component/harness/rank_input.py` (mandated by
      [instance_a.md](../instance_a.md) sections 2.2 and 2.3).
   4. `xDiT/tests/component/harness_tests/test_rank_input.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL160).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2, 2.3, 2.5.6, 7.4.5;
      [weights-only-env-override.md](../_facts/weights-only-env-override.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 10, 11, 14).
5. **Open questions to ask the user before coding.**
   1. `ensure_ascii=True` vs `ensure_ascii=False` for strict JSON writes (rank logs, `RankInput`, metrics files) when
      paths or text fields contain non-ASCII characters ([spec_update.md](../../spec_update.md) `files.md`: 10).
6. **Scope and key invariants.**
   1. Strict JSON helper: validates exact built-in value types (`type(v) in (str, int, float, bool, type(None), list,
      tuple, dict)`), finite floats (`math.isfinite`), exact `str` dict keys (top-level and nested), and serializes
      with `json.dumps(..., allow_nan=False)` (HL160, [instance_a.md](../instance_a.md) section 2.5.6). No float-string
      decoding here. Also expose HL160's `encode_float()` / `decode_float()` exclusively for TM70 float metric fields.
   2. `forced_weights_only_value(environ)`: returns `environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]` when `value.lower() in
      {"1", "y", "yes", "true"}`, else `None`, with a comment referencing torch `serialization.py`
      ([instance_a.md](../instance_a.md) section 7.4.5).
   3. `RankInput`: fields `instance`, `config_dir`, `flags`, `expected_flags`, `expected_fields`, `cases`,
      `reference: dict[str, object] | None = None`. Enforce all checks of [instance_a.md](../instance_a.md) section
      2.2.4 in `__post_init__()`, `to_json()` (omitting `"reference"` key for `"A"`, unescaped `$`), and `from_json()`
      (exact permitted key set, `"reference"` present iff `instance == "B"`, non-empty absolute `config_dir`, `list` of
      `str` fields, non-empty unique non-empty `cases`).
   4. All three modules import no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~130.
8. **Required tests.**
   1. Strict JSON: accepts valid built-ins, rejects `NaN`/`inf`, rejects non-`str` dict keys, rejects custom subclasses
      (for example `IntEnum` or `str` subclass), rejects cycles; HL160 `encode_float()`/`decode_float()` round-trip.
   2. `forced_weights_only_value()`: `"1"`, `"Y"`, `"yes"`, `"TRUE"` return value; unset, `""`, `"0"`, `"false"` return
      `None`.
   3. `RankInput` round-trip for A and B (`"reference"` absent in A JSON, preserved in B JSON), `$` and `$local_rank`
      preserved unescaped, and rejection of every invalid input listed in [instance_a.md](../instance_a.md) section 2.2.4.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_rank_input.py`.
   2. Checklist: `RankInput` checks match [instance_a.md](../instance_a.md) section 2.2.4; zero `torch`/`xfuser`/
      `pytest` imports; `ensure_ascii` choice confirmed with user.

## Step 12: Rank log writer, process exit helpers, and shared rank-log reader

1. **Goal.** Implement `harness/rank_log.py` (`RankLogWriter`, `end_rank()`, `end_with_exception()`) and the shared
   torch-free rank-log reader used by the launcher, `InstanceB`, and pytest.
2. **Prerequisites.** Steps 01, 11.
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/rank_log_reader.py` (suggested; torch-free per
      [spec_update.md](../../spec_update.md) `files.md`: 16).
   3. `xDiT/tests/component/harness_tests/test_rank_log.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL10, RL20, RL70, HLS30, HL80, HL160, FD30.6).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 2.5, 2.6.2, 2.7, 6.4.1.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 10, 14, 16, 17, 19–21; `processes.md`: 15).
5. **Open questions to ask the user before coding.**
   1. Exact JSON key name for the UTC ISO 8601 `YYYY-MM-DDThh:mm:ssZ` timestamp field ([spec_update.md](../../spec_update.md)
      `files.md`: 14).
   2. Form of `warnings=` on call status records without warnings: omit the key (recommended, not confirmed in
      [spec_update.md](../../spec_update.md) `files.md`: 17) or write `"warnings": []`.
   3. Exact rule for the shared rank-log reader to skip a launcher-terminated truncated line (left when a rank is
      killed mid-write and the launcher appends on a new line) while still raising on missing files, I/O errors, or
      unexpected corrupt records ([spec_update.md](../../spec_update.md) `files.md`: 16; `processes.md`: 15).
6. **Scope and key invariants.**
   1. `RankLogWriter`: opens `<config_dir>/<instance>_rank_<rank>.jsonl` with mode `"x"` and `encoding="utf-8"`;
      `start_phase(name)` validates against the six phases (`initialization`, `loading`, `run`, `after_run`, `replay`,
      `cleanup`), updates current phase **before** writing, resets `duration_excluded = 0.0` on `"run"`, and writes
      `phase=<name>`; `write(fields)` copies `fields`, rejects caller-supplied reserved keys (timestamp key,
      `duration_excluded`), injects UTC timestamp and (only in `phase=run`) `duration_excluded`, writes one strict-JSON
      line + `\n`, and flushes immediately (no `os.fsync()`).
   2. `excluded()` context manager: only accumulates `time.monotonic()` elapsed seconds in `phase=run` (outermost block
      only; `finally` clause ensures exceptions still accumulate).
   3. Write/validation/flush failure in `RankLogWriter` prints to stderr (ignoring stderr errors) and calls
      `end_rank(1, self)` in a `finally` clause.
   4. `end_rank(code, writer=None)` closes writer if open, flushes stdout/stderr ignoring errors, calls `os._exit(code)`.
      `end_with_exception(exc, writer=None)` formats `<type>: <message>` and full traceback (preserving Python 3.11+
      `__notes__`), prints traceback to stderr, writes `exception=`/`traceback=` record if writer is open, and calls
      `end_rank(1, writer)` in `finally`.
   5. Shared rank-log reader parses complete `\n`-terminated JSONL lines, applies the user-confirmed truncated-line rule,
      and imports no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. `RankLogWriter`: `"x"` fails on existing file, UTC ISO timestamp format, `start_phase()` valid/invalid phases,
      `duration_excluded` present with `0.0` on `phase=run`, incremented by `excluded()` (including nested and
      exception-raising blocks), absent on all other phases, caller dict not mutated, reserved keys rejected.
   2. `end_rank()` and `end_with_exception()` (monkey-patching `os._exit`): writer closed, `exception=` and
      `traceback=` (including `add_note()`) written, broken writer or broken stderr still reaches `os._exit(1)`.
   3. Shared reader: normal records, trailing partial line without `\n`, launcher-terminated truncated line followed by
      launcher records, missing file / unexpected corrupt record raising.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_rank_log.py`.
   2. Checklist: all three open questions confirmed with user; no HLS30 validation inside writer
      ([instance_a.md](../instance_a.md) section 2.5.5); `os._exit()` reached unconditionally on failure; zero
      `torch`/`xfuser`/`pytest` imports.

## Step 13: Device helpers and CPU/GPU mode

1. **Goal.** Implement `harness/device.py` for CPU-mode detection, explicit CUDA device capture, synchronization, RNG
   state capture/restore, and allocator alignment constants.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/device.py` (mandated by [instance_a.md](../instance_a.md) sections 2.3 and 2.8).
   2. `xDiT/tests/component/harness_tests/test_device.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL100, HL140, IA20, RL65, RL100, FD30.4).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 2.8;
      [cuda-rng-set-state-host-only.md](../_facts/cuda-rng-set-state-host-only.md).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Type alias `RngStates = tuple[torch.Tensor, torch.Tensor | None]`.
   2. Module state starts unconfigured; `is_cpu_mode()`, `synchronize()`, `get_rng_states()`, and `set_rng_states()`
      raise `RuntimeError` before `configure_mode()`.
   3. `configure_mode() -> bool`: reads `torch.distributed.get_backend() == "gloo"`; in GPU mode captures
      `torch.device("cuda", torch.cuda.current_device())` once and passes that explicit device to every
      `torch.cuda.synchronize()`, `get_rng_state()`, and `set_rng_state()` call.
   4. CPU mode makes zero CUDA calls: `synchronize()` is a no-op, `get_rng_states()` returns
      `(torch.get_rng_state(), None)`, and `set_rng_states()` validates `cuda_state is None`.
   5. `alignment(device)`: independent of `_cpu_mode`; returns `64` for `"cpu"`, `512` for `"cuda"`, and raises
      `ValueError` otherwise.
   6. Import `torch` only; no rank log, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~75.
8. **Required tests.**
   1. Unconfigured `RuntimeError` checks; `alignment()` for `cpu`, `cuda`, `meta` (`ValueError`).
   2. CPU mode (mocked `get_backend() == "gloo"`): `synchronize()` no-op, `get_rng_states()`/`set_rng_states()`
      reproduces identical random draws, rejects non-`None` `cuda_state`.
   3. GPU mode (mocked `get_backend() == "nccl"` and mocked `torch.cuda.*` on CPU): verifies explicit captured device
      index is passed to `synchronize`, `get_rng_state`, and `set_rng_state`, and rejects `cuda_state is None`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_device.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) section 2.8.3; zero CUDA calls in CPU mode; no rank-log,
      `xfuser`, or `pytest` imports.

## Step 14: `data_files.py` part 1 — tensor filter and walks

1. **Goal.** Start `harness/data_files.py` with `UnsupportedData`, `is_supported_tensor()`, permitted input/output
   dtype sets, the TM40 output walk, and the FD30.3 input walk and naming.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_data_files_walks.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TM10, TM40, RL60, FD30.3).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 5.2;
      [instance_a.md](../instance_a.md) sections 5.3.2–5.3.3, 5.3.7, 5.4.1;
      [non-strided-tensors-compare.md](../_facts/non-strided-tensors-compare.md);
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md);
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md);
      [tensor-subclass-compare.md](../_facts/tensor-subclass-compare.md);
      [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md);
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 13).
5. **Open questions to ask the user before coding.**
   1. Exact closed set of permitted FD30.3 input leaf types (specifically whether `PIL.Image.Image`, `torch.Generator`,
      `torch.dtype`, `torch.device`, `slice`, `bytes`, `complex`, etc. are included) and permitted deterministic-order
      input container types (confirming `tuple`, `list`, `NamedTuple`, `dict`, `OrderedDict`, `defaultdict`,
      non-mapping dataclasses, and `str`-only mapping keys; [spec_update.md](../../spec_update.md) `files.md`: 13.2–13.4).
6. **Scope and key invariants.**
   1. `is_supported_tensor(t)`: true iff `type(t) in (torch.Tensor, torch.nn.Parameter)`, `t.layout == torch.strided`,
      `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and `t.dtype` not in `int1`–`int7`
      or `uint1`–`uint7`.
   2. TM40 output walk ([test_definition.md](../test_definition.md) section 5.2): check leaf -> `tuple`/`list` ->
      `Mapping` (`str` keys via `json.dumps(key)`) -> non-mapping dataclass instance (`dataclasses.fields()`; catch
      `AttributeError` -> `UnsupportedData`); track active ancestor `id()`s to reject cycles; reject output tensors
      failing `is_supported_tensor()` or having `float4_e2m1fn_x2`/`bits*` dtypes.
   3. FD30.3 input walk ([instance_a.md](../instance_a.md) sections 5.3.2–5.3.3, 5.3.7): enforce exact permitted input
      dtypes (15 dtypes, excluding `complex32`, `float8*`, `float4*`, `bits*`, quantized, sub-byte ints), reject
      `t.is_neg()`, reject non-divisible storage on the 9 legacy-storage dtypes, enforce user-confirmed closed leaf and
      container set with active-ancestor cycle detection, memoize shared objects by `id()`, and format names with TM40
      syntax relative to `args`/`kwargs`.
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. `is_supported_tensor()`: plain tensor, `nn.Parameter`, sparse, nested (including strided nested), `meta`,
      quantized (`qint8`, `quint4x2`), sub-byte int (`int1`), `torch.Tensor` subclass, wrapper subclass.
   2. TM40 output walk: bare leaf `""`, nested tuple/list/mapping/NamedTuple/dataclass, diffusers-style dataclass+mapping
      subclass taking mapping branch, escaped string keys (`"a\"b"`, `"é"`), non-`str` mapping key, cycle, uninitialized
      `field(init=False)`, `float4_e2m1fn_x2`/`bits8` rejection.
   3. FD30.3 input walk: all 15 permitted dtypes, rejected dtypes (`float8_e4m3fn`, `complex32`, `bits8`, `qint8`,
      `int4`), `t.is_neg()`, non-divisible legacy storage vs `uint16` non-divisible storage, cyclic container,
      uninitialized dataclass field, unsupported type (`nn.Module`), shared-object memoization, user-confirmed leaf
      types (such as `PIL.Image.Image` and `torch.Generator`).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_data_files_walks.py`.
   2. Checklist: closed FD30.3 type list confirmed with user; mapping check precedes dataclass check in TM40 walk;
      no rank-log, `xfuser`, or `pytest` imports.

## Step 15: `data_files.py` part 2 — save inputs and outputs

1. **Goal.** Add overlap detection, multi-dtype storage view cloning with memoized container rebuild, `save_inputs()`,
   output compaction, and `save_outputs()` to `harness/data_files.py`.
2. **Prerequisites.** Step 14.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_data_files_save.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD75, RL60.2, RL60.4, FD30.1–FD30.3, FD30.5).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 5.3.1, 5.3.4–5.3.8, 5.4.2;
      [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 9, 12, 18; `harness_tests.md`: 21.1–21.2,
      22.11).
5. **Open questions to ask the user before coding.**
   1. Exact three `<content_id>` constants (inputs, capture outputs, B replay outputs; must match `[A-Za-z0-9.-]+` with
      no `_`, and replay content ID byte length <= capture outputs content ID byte length;
      [spec_update.md](../../spec_update.md) `files.md`: 12).
   2. Exact on-disk payload schema written by `save_inputs()` and `save_outputs()` (confirming flat `{output_name: leaf}`
      mapping for outputs per [spec_update.md](../../spec_update.md) `files.md`: 9.2 and 18).
6. **Scope and key invariants.**
   1. Overlap check ([instance_a.md](../instance_a.md) section 5.3.4): group distinct storages by `storage._cdata` per
      device, skip 0-byte storages, sort byte intervals `[data_ptr, data_ptr + nbytes)` and track running max end so
      non-neighbor overlaps are detected; emit one warning per group of >=2 storages; run before multi-dtype cloning.
   2. Multi-dtype view cloning ([instance_a.md](../instance_a.md) section 5.3.5): group by storage `data_ptr()` (skip
      0); keep dtype with largest total distinct-storage `nbytes` (tie-break by first walk appearance); clone each other
      `(dtype, storage._cdata)` once via `UntypedStorage.clone()`, rebuild views with `set_()`, preserve `is_conj()` and
      `nn.Parameter(new, requires_grad=t.requires_grad)`; rebuild input containers via memoized `id()` map without
      mutating caller inputs; emit warning naming both kept and cloned inputs.
   3. Record original `data_ptr()` per input tensor before cloning ([instance_a.md](../instance_a.md) section 5.3.6).
   4. `save_outputs()` ([instance_a.md](../instance_a.md) section 5.4.2): detach/move each output tensor to plain CPU
      `torch.Tensor`, clone on CPU when oversized (`storage.nbytes() > numel * element_size`), non-divisible, or
      sharing `data_ptr()` with another output tensor of a different dtype.
   5. Both saves open with `"xb"` and unlink `path` (ignoring `OSError`) if write fails after `open()` succeeds (never
      unlink on `FileExistsError`). One `torch.save()` per file.
7. **Estimated production code lines.** ~150.
8. **Required tests.**
   1. Overlapping storages (including `[0, 100)`, `[10, 20)`, `[30, 40)` non-neighbor overlap, and 0-byte storages
      ignored).
   2. Views of one storage with two dtypes (largest total `nbytes` kept, `conj` bit and `nn.Parameter.requires_grad`
      preserved, caller inputs unmutated, memoized container identity preserved across `tuple`/`list`/`NamedTuple`/
      `dict`/`OrderedDict`/`defaultdict`/dataclass).
   3. `save_outputs()` compaction for oversized slice, non-divisible storage, multi-dtype shared output storage, and
      `nn.Parameter` stripped to plain CPU tensor.
   4. `"xb"` failure on pre-existing file (file preserved) vs simulated `torch.save()` failure (partial file unlinked).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_data_files_save.py`.
   2. Checklist: content IDs and payload schemas confirmed with user; original caller inputs untouched; single
      `torch.save()` call preserves storage sharing; partial-file cleanup exact.

## Step 16: `data_files.py` part 3 — reads, alignment, and bitwise comparison

1. **Goal.** Complete `harness/data_files.py` with the `torch.load()` helper, `ReadInputs`, `read_inputs()`,
   `read_outputs()`, `alignment_warnings()`, and `compare_outputs()`.
2. **Prerequisites.** Steps 11, 13, 14, 15.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_data_files_read_compare.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (FD30.1–FD30.4, RL100.6, HL100).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 7.4, 7.5, 7.7;
      [torch-bitwise-equality.md](../_facts/torch-bitwise-equality.md);
      [torch-byte-view-edge-cases.md](../_facts/torch-byte-view-edge-cases.md);
      [weights-only-env-override.md](../_facts/weights-only-env-override.md);
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 18; `harness_tests.md`: 21.1, 21.3, 24.5,
      24.7).
5. **Open questions to ask the user before coding.** None beyond Step 15's confirmed payload schema.
6. **Scope and key invariants.**
   1. Shared `_load_file(path, *, map_location)` opens `"rb"` first (so missing file raises `FileNotFoundError`), calls
      `torch.load(f, weights_only=False, map_location=...)`, and on `Exception` when `forced_weights_only_value(os.environ)`
      is truthy raises `RuntimeError` naming the variable, its value, and the underlying `<type>: <message>` chained
      with `raise ... from`.
   2. `read_inputs(path, *, cpu_mode=None) -> ReadInputs`: no `map_location`; validates every walked input tensor name
      has an `int` in `data_ptrs`, and validates `rng_states` 2-tuple shape/dtype/device (and `cuda_state` presence
      against `cpu_mode` when provided).
   3. `read_outputs(path) -> dict[str, object]`: `map_location="cpu"`; validates every key is `str`, every tensor
      passes `is_supported_tensor()`, and every non-tensor leaf is a TM40 leaf type.
   4. `alignment_warnings(read, args, kwargs)`: walks `args`/`kwargs`, checks each non-empty tensor once only if it is
      an object reached in `read.args`/`read.kwargs` (by identity, skipping cast tensors), and compares
      `read.data_ptrs[name] % a` vs `t.data_ptr() % a` using `device.alignment(t.device)`.
   5. `compare_outputs(expected, result)`: validates `expected` up front (raising `UnsupportedData` if invalid, even
      when keys differ), flattens `result` via TM40 walk (returning one difference if rejected), compares keys in
      deterministic order (`expected` insertion order, then extra keys in `result`), compares tensors by dtype -> size
      -> CPU byte view (`resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` + `torch.equal()`),
      compares `isinstance(a, float)` (including `numpy.float64`) via `struct.pack("<d", ...)` showing hex bytes when
      `repr()` matches (distinct NaN payloads), and formats texts starting with `output <repr(name)>: `.
7. **Estimated production code lines.** ~150.
8. **Required tests.**
   1. Full save->read round-trips: slice at storage offset, transpose, stride-0 expand, shared storage, `conj`,
      `nn.Parameter`, repeated object identity, corrupt `data_ptrs`/`rng_states`/output leaves raising on read.
   2. `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` with a file containing a weights-only-rejected type (for example
      `torch.Generator`) verifying enriched `RuntimeError` with cause.
   3. `alignment_warnings()`: remainder mismatch warning, 0-element tensor skipped, cast-replaced tensor skipped by
      identity, missing `data_ptrs` entry raising.
   4. `compare_outputs()`: all cases in [spec_update.md](../../spec_update.md) (`harness_tests.md`: 24.5) — same NaN
      equal, distinct NaN payloads (tensor and Python/`numpy.float64` with hex bytes) differ, `0.0` vs `-0.0` differ,
      strides/`conj`/`Parameter`/`requires_grad`/container type/empty containers equal, unsupported `result` tensors
      counted as differences without crashing, invalid `expected` raises `UnsupportedData`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_data_files_read_compare.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) sections 7.4, 7.5, and 7.7; zero rank-log, `xfuser`, or
      `pytest` imports; one tensor copied to CPU at a time in `compare_outputs()`.
