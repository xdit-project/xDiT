# Phase 07: Process supervision and launcher

Master index: [plan.md](../plan.md). [processes.md](../processes.md) and [prototype_changes.md](../prototype_changes.md)
are outdated; implement from [requirements.md](../requirements.md) (HL120, HL130, TD50, TD100, TD110, TD120, TD125,
TD130, TD140, TD150, RL10, RL70), [instance_a.md](../instance_a.md) sections 2.2, 3.3.3.1, 7.4.5, and
[spec_update.md](../../spec_update.md) (`processes.md`, `prototype_changes.md`). Resolve all listed open questions
with the user before coding each affected step.

## Step 28: PTY runner and child-subreaper supervisor

1. **Goal.** Adapt [terminal.py](../../_prototypes/pytest_integration/terminal.py) into the harness package to run
   subprocesses under a pseudo-terminal with live output forwarding and child-subreaper descendant cleanup (HL130).
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_terminal.py` (suggested; porting relevant tests from
      `_prototypes/pytest_integration/terminal_tests/`).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL130, TD140).
   2. Prototype reference: [terminal.py](../../_prototypes/pytest_integration/terminal.py) and
      [harness.py](../../_prototypes/pytest_integration/harness.py).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 5; `processes.md`: 22).
5. **Open questions to ask the user before coding.**
   1. Default `grace_period` between `SIGTERM` and `SIGKILL` for GPU processes (`30.0` seconds is marked Not confirmed
      in [processes.md](../processes.md) section 4.6 and [prototype_changes.md](../prototype_changes.md) section 2.9.2).
   2. How the configuration fixture should receive the launcher's `stderr` error reason for TD140 / PM10.1 while
      running the launcher via `run_in_pty()` (which connects both stdout and stderr to one PTY; for example a separate
      error-reason file/fd vs capturing stderr separately).
6. **Scope and key invariants.**
   1. Preserve all guarantees of [terminal.py](../../_prototypes/pytest_integration/terminal.py) (HL130):
      `PR_SET_CHILD_SUBREAPER`, `PR_SET_PDEATHSIG`, `/proc` descendant tree scanning, `SIGTERM` then `SIGKILL` after
      `grace_period`, `OPOST` disabled on PTY, `stdin=DEVNULL`, clean signal state via `os.posix_spawnp`, exception
      cleanup before re-raising.
   2. Apply any user-confirmed adjustment for default `grace_period` and launcher failure-reason capture.
   3. Import standard library only (`ctypes`, `os`, `select`, `signal`, `subprocess`, `termios`, etc.).
7. **Estimated production code lines.** ~180 (adapted as one cohesive module from the prototype per plan sizing rule).
8. **Required tests.**
   1. Live output streaming without `\r\n` mangling, exit codes and negative signal codes, `OSError` on missing binary,
      orphaned double-forked daemon descendants killed on normal exit and on exception, `SIGTERM`-ignoring child killed
      by `SIGKILL` after short `grace_period`, and failure-reason capture if added per open question 5.2.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_terminal.py`.
   2. Checklist: both open questions confirmed with user; no weakening of child-process cleanup or live output
      visibility compared to [terminal.py](../../_prototypes/pytest_integration/terminal.py) (HL130).

## Step 29: Launcher pre-flight checks, environment setup, and `torchrun` arguments

1. **Goal.** Implement launcher pre-flight validation, TD130 environment setup, `xfuser.cli` option extraction and
   HL120 checks, `$`-escaping, and `MAX_ARG_STRLEN` validation.
2. **Prerequisites.** Steps 01, 02, 11, 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher_args.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_launcher_args.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, TD50, TD130, TD140, RL10, IB10).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.1;
      [test_definition.md](../test_definition.md) sections 3.1.5.5, 3.1.6–3.1.7;
      [instance_a.md](../instance_a.md) sections 2.2.2, 3.3.3.1, 7.4.5;
      [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 1, 2, 8, 9, 11, 12, 16–19, 21, 24;
      `xdit_changes.md`: 4, 6; `harness_tests.md`: 12, 13, 18); [ci_refactoring.md](../future_work/ci_refactoring.md)
      section 2.5.2.
5. **Open questions to ask the user before coding.**
   1. Confirm exact input schema and transport from the configuration fixture to the launcher (CLI argument vs JSON
      file; [spec_update.md](../../spec_update.md) `processes.md`: 12).
   2. Confirm whether the launcher of B should verify that its computed `N` equals `world_size` from rank 0's log of A
      and fail with a nonzero exit on mismatch ([spec_update.md](../../spec_update.md) `processes.md`: 19).
6. **Scope and key invariants.**
   1. Environment guards (each failure raises a clear launcher error for TD140):
      1. `PYTHONOPTIMIZE`: unset, `""`, or `int(v) == 0` allowed; any other value rejected.
      2. `PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS`: unset or `int(v) == 0` allowed; `""`, non-integer, or
         non-zero rejected.
      3. `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: rejected when `forced_weights_only_value(env)` is not `None`.
   2. Pre-existing rank-log check (RL10, TD140): scan `config_dir` using `parse_rank_log_name()`; fail if any
      `<instance>_rank_<rank>.jsonl` already exists.
   3. TD130 environment setup: set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` if absent; for instance B, set
      `PYTORCH_ALLOC_CONF=expandable_segments:True` if none of `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`, or
      `PYTORCH_HIP_ALLOC_CONF` is set. Preserve `XDITTEST_RUNNER_FACTORY` unchanged.
   4. HL120 argument building and `xfuser/cli.py` steps (marked as a copy of the step order of `xfuser/cli.py:main()`
      per [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.5.2): call `build_xdit_args()` from
      `harness/ci_shared.py`, run `_launcher_parser().parse_args()`, `extract_torchrun_args()`,
      `_shortened_launcher_flag()`, and `get_nproc_per_node()` when `--nproc_per_node` is absent; catch `SystemExit`
      (including `SystemExit(0)` from `--help`) as launcher error; enforce `N = int(last_nproc_per_node) >= 1`
      (rejecting `auto`/`gpu`/`cpu`/`xpu`), `int(nnodes) == 1`, and `int(node_rank) == 0`.
   5. Build `RankInput.to_json()`, escape every `$` to `$$` only for the `torchrun` argv element, verify
      `len(escaped.encode("utf-8")) < os.sysconf("SC_PAGE_SIZE") * 32` (`MAX_ARG_STRLEN`), and assemble
      `[sys.executable, "-m", "torch.distributed.run", *torchrun_opts, "-m", "harness.instance_rank", escaped]`.
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. All environment checks in [spec_update.md](../../spec_update.md) (`harness_tests.md`: 18): `PYTHONOPTIMIZE`
      (`""`, `"0"`, `"1"`, `"abc"`), `PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS` (`"0"`, `"1"`, `""`, `"abc"`),
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD` (`"1"`, `"Y"`, `"yes"`, `"TRUE"`, `"0"`, `""`).
   2. TD130 env defaults (both set when missing and preserved when already defined, for A and B).
   3. Pre-existing rank log detection (blocks matching instance log, ignores other instance's logs and data files).
   4. HL120 arg extraction ([spec_update.md](../../spec_update.md) `harness_tests.md`: 13): `args.nproc_per_node`
      overriding `num_gpus`, `nproc_per_node: auto`, `nnodes: 2`, `node_rank: 1`, shortened flag `nnode`, invalid flag,
      `help: true`.
   5. `$`-escaping (`$`, `$$`, `$local_rank`, `${local_rank}`) and `MAX_ARG_STRLEN` rejection.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_launcher_args.py`.
   2. Checklist: both open questions confirmed with user; `cli.py` step-order copy clearly marked; `RankInput.to_json()`
      itself stays unescaped; `SystemExit(0)` caught as launcher failure.

## Step 30: Incremental deadline monitor (TD100, TD110, RL70)

1. **Goal.** Implement the incremental rank-log deadline monitor that tracks all N ranks' phase, per-call, and
   since-last-record deadlines while accounting for `duration_excluded`.
2. **Prerequisites.** Steps 01, 05, 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/deadlines.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_deadlines.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD100, TD110, RL20, RL70, RL125, RL130, HLS16, HLS17).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 6;
      [instance_a.md](../instance_a.md) sections 2.1.2, 5.7, 6, 7, 8.1, 8.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 3, 14, 23, 25).
5. **Open questions to ask the user before coding.**
   1. Confirm polling interval for reading rank logs while `torchrun` runs, and confirm timestamp arithmetic for
      `phase=run` (`now - phase_start_ts - latest_duration_excluded`) when record timestamps have 1-second ISO
      resolution ([instance_a.md](../instance_a.md) section 2.5.2.1; [spec_update.md](../../spec_update.md)
      `processes.md`: 23, 25).
6. **Scope and key invariants.**
   1. Incrementally tail `\n`-terminated complete lines from each rank's log (`0..N-1`), ignoring any incomplete
      trailing line not yet ending with `\n`. Before a rank's log exists, treat instance start time as its last-record
      timestamp (TD100.4).
   2. Enforce all four TD100 rules simultaneously per rank:
      1. Phase deadlines (`loading`, `run`, `after_run`, `cleanup`) start at `phase=<name>` and end at the next
         `phase=` record or `finished=true`. In `phase=run`, subtract the latest observed `duration_excluded` (RL70).
      2. Call deadline (`call`, TD100.3): runs independently for each open call (supports nested calls!) from
         `ABOUT_TO_START` / `PRE_FIDELITY` / `PRE_REPLAY` until that call's ending status (`DUMPED`, `UNSUPPORTED`,
         `CALL_EXCEPTION`, `FIDELITY_*`, `REPLAY_*`, `REPLAYED`).
      3. `since_last_record` (TD100.4): applies whenever no deadline of items 1–2 applies on that rank (before first
         `phase=`, in `phase=initialization`, in `phase=replay` outside any open call interval — including barriers
         after failures and the end-of-`phase=replay` barrier — and after `finished=true`).
   3. On the first violated deadline, return a structured violation naming the rank, the violated TD100 deadline,
      elapsed vs limit, and (for a call deadline) `<case_id>` and `<call_id>`.
   4. Pure injectable clock (`now_fn`) so all deadline tests run instantaneously on CPU without sleeping.
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. Phase deadlines for `loading`, `run` (with and without `duration_excluded` offsetting elapsed time), `after_run`,
      and `cleanup`.
   2. Open call deadlines in `phase=run` (including nested open calls where outer or inner call expires) and in
      `phase=replay` (`PRE_FIDELITY`, `PRE_REPLAY`).
   3. `since_last_record`: before log exists, in `phase=initialization`, between calls in `phase=replay`, at
      end-of-`phase=replay` barrier, and after `finished=true` (when a rank fails to exit).
   4. Incomplete line without `\n` ignored until completed; exact deadline-reason text returned.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_deadlines.py`.
   2. Checklist: open question confirmed with user; nested open calls tracked individually; `phase=replay` has no phase
      deadline; phase deadlines stop at `finished=true`; deterministic injectable-clock tests.

## Step 31: Post-instance rank-log processor (RL10, TD120, TD125, TD150)

1. **Goal.** Implement the post-instance rank-log reconciliation that verifies world sizes, creates missing rank logs,
   appends TD120 statuses, enforces TD125, and cleans up B's DUMPED files per TD150.
2. **Prerequisites.** Steps 01, 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/post_run.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_post_run.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, RL10, RL30, TD120, TD125, TD140, TD150, HLS16,
      HLS17 rows 16, 17, 21–25).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.3;
      [instance_a.md](../instance_a.md) sections 3.4.4, 8.4–8.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 6, 10, 13–15; `harness_tests.md`: 14,
      15).
5. **Open questions to ask the user before coding.** None (depends on truncated-line rule confirmed in Step 12).
6. **Scope and key invariants.**
   1. Read all existing logs among ranks `0..N-1` (never inferring `N` from existing files; HL120). Verify every
      `started=true` record has `world_size == N`; any mismatch raises a harness defect so launcher exits nonzero
      (RL10, TD140).
   2. Create any missing rank log `0..N-1`. If an existing log's last byte is not `\n` (killed mid-write), write `\n`
      before appending launcher records ([spec_update.md](../../spec_update.md) `processes.md`: 15). Append
      `started=false world_size=<N>` to every rank log lacking `started=true` (RL10).
   3. Apply TD120 in exact priority order (never appending to a non-open call):
      1. **TD120.1 (Unsupported):** if >=1 rank has instance-level `status=UNSUPPORTED`, take `reason` from the
         lowest-numbered such rank ([instance_a.md](../instance_a.md) section 3.4.4), append
         `status=UNSUPPORTED case=<case_id> reason=<reason>` for every case to every rank log `0..N-1`, and nothing
         else.
      2. **TD120.3 (Normal end):** if all `N` rank logs have `finished=true`, append nothing (regardless of exit code
         or post-`finished=true` kill).
      3. **TD120.2 (Crash or hang):** `X = "HANGED"` if killed for missed deadline, else `"CRASHED"`. On each rank log:
         append instance-level `status=X reason=<why>`, append `status=X case=<case_id> call=<call_id>` for each open
         call (HLS16), and append `status=FAILED_TO_START case=<case_id>` for each case that (a) has no `NOT_REACHED`
         or `UNRESOLVABLE_PATH`, (b) has no `CRASHED`/`HANGED` call, and (c) has no call record or >=1 pending call
         (HLS16, noting `CASE_CALLS_MISMATCH` does not satisfy (a)).
   4. **TD125 sanity check:** validate every case appears at least once in each of the `N` rank logs; raise on defect.
   5. **TD150 (instance B only):** regardless of normal/crash/hang outcome, for every call on every rank `0..N-1` of B
      that reached `status=DUMPED`, delete all files listed in its `files=` field (ignoring files already deleted by
      RL120).
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. World-size mismatch -> error; missing rank logs created with `started=false world_size=<N>`; truncated last line
      without `\n` terminated with `\n` before launcher records.
   2. TD120.1 lowest-rank reason selection across heterogeneous `UNSUPPORTED` ranks; TD120.3 all `finished=true` with
      nonzero exit code or kill appends nothing; TD120.2 open calls (single + nested) get `CRASHED`/`HANGED`; pending
      calls (`DUMPED` in A/B, `FIDELITY_*` in B, `CASE_CALLS_MISMATCH` + pending call) get `FAILED_TO_START`; settled
      calls (`CALL_A_NOT_APPROPRIATE`, `REPLAYED`, `NOT_REACHED`, `UNRESOLVABLE_PATH`) stay untouched; cleanup-phase
      crash appends only instance-level `CRASHED`.
   3. TD125 defect detection; TD150 deletes remaining B `DUMPED` files while leaving A files and B replay output files
      untouched.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_post_run.py`.
   2. Checklist: HLS16 open/pending/settled classification exact for A vs B; TD120.2.3 conditions (a)(b)(c) exact;
      TD150 never deletes B replay output files (`file=` of `REPLAYED`).

## Step 32: Launcher entrypoint (`harness/launcher.py`)

1. **Goal.** Implement `harness/launcher.py` (`python -m harness.launcher`) combining Steps 29–31 to launch
   `torchrun`, monitor deadlines, terminate hung process trees, run post-instance log processing, and report launcher
   errors per TD140.
2. **Prerequisites.** Steps 23, 24–27, 29, 30, 31.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher.py` (mandated by [processes.md](../processes.md) section 1.3 and
      [requirements.md](../requirements.md) TD110/TD140).
   2. `xDiT/tests/component/harness_tests/test_launcher.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD100, TD110, TD120, TD125, TD130, TD140, TD150, RL10,
      HL120).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 11–14, 22).
5. **Open questions to ask the user before coding.** None beyond Steps 28–30 (launcher input format, stderr reason
   channel, grace period, and `N_B == world_size_A` check).
6. **Scope and key invariants.**
   1. Parse launcher input, run Step 29 pre-flight checks, environment setup, and command assembly, print the launched
      command.
   2. Spawn `torchrun` and loop polling both process exit and Step 30 deadline monitor.
   3. On a missed deadline: emit a warning message naming the violated deadline (TD110), stop `torchrun` and its
      descendants (`SIGTERM`, then `SIGKILL` after the confirmed grace period), and record the missed-deadline reason
      for Step 31.
   4. On crash (nonzero exit or signal without missed deadline): format exit code or signal reason for Step 31.
   5. Run Step 31 post-instance reconciliation and TD150 cleanup; exit `0` when all launcher duties succeeded (even if
      the instance crashed, hung, or was unsupported; TD140).
   6. On any launcher pre-flight failure, `torchrun` spawn failure, RL10 world-size defect, or TD125 defect: print the
      clear reason to stderr (and write to the confirmed reason channel if separate) and exit nonzero (TD140).
   7. Import no `torch` or `xfuser` until needed (note `xfuser.cli` is imported for HL120 argument extraction).
7. **Estimated production code lines.** ~110.
8. **Required tests.**
   1. Subprocess tests mocking `torchrun` with a small Python script: normal exit (`finished=true`) -> exit 0;
      simulated worker crash -> exit 0 with `CRASHED` + `FAILED_TO_START` appended; simulated worker hang -> warning,
      process tree killed, exit 0 with `HANGED` appended; pre-flight error / pre-existing rank log / world-size defect
      -> nonzero exit with reason on stderr.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_launcher.py`.
   2. Checklist: launcher exits 0 for clean/unsupported/crashed/hanged instances and nonzero only for TD140 launcher
      failures; prints command; kills entire `torchrun` tree on missed deadline.
