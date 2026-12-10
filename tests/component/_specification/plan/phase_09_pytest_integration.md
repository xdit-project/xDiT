# Phase 09: Pytest integration and wiring

Master index: [plan.md](../plan.md). [pytest_integration.md](../pytest_integration.md) is outdated; implement from
[requirements.md](../requirements.md) (TD10, TD40, TD70, TD85, TD110, TD115, TD140, PI10–PI60, PM10–PM30, PM80–PM90,
FD10, FD20, HL15, HL120, HL130), [test_definition.md](../test_definition.md) sections 1.4–1.5, 7.4, and
[spec_update.md](../../spec_update.md) (`pytest_integration.md`, `files.md`). Resolve all listed open questions with
the user before coding each affected step.

## Step 38: Pytest CLI options, plugin hooks, and `conftest.py`

1. **Goal.** Implement the pytest CLI options (PI20), `pytest_configure` TD70 registry reset, `conftest.py`
   collection exclusion of `_prototypes`, and the session-scoped fixture that resolves directories (FD10), selects
   `run_mode` (PI40, PI60.2), and deletes fresh-run configuration directories (PI60.2.3).
2. **Prerequisites.** Steps 01, 07, 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/plugin.py` (suggested).
   2. `xDiT/tests/component/conftest.py` (mandated by [pytest_integration.md](../pytest_integration.md) section 1.3 and
      1.5).
   3. `xDiT/tests/component/harness_tests/test_session_mode.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD70, PI10, PI20, PI40, PI60.2, FD10, FD20, HL15, HL120).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 7.4.1;
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`check_roots()`, `parse_tstcase_id()`,
      `config_dir()`).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 2, 3, 6; `files.md`: 1, 2, 4).
5. **Open questions to ask the user before coding.**
   1. Confirm whether any marker file stays in configuration directories or whether directories are deleted directly
      without a marker file as PI60.2.3 states ([spec_update.md](../../spec_update.md) `files.md`: 2).
   2. Confirm how `harness` is made importable for both pytest and `torchrun` worker subprocesses (for example setting
      `PYTHONPATH` in launcher/conftest vs `sys.path` in `xDiT/tests/component/conftest.py`;
      [spec_update.md](../../spec_update.md) `processes.md`: 11; [pytest_integration.md](../pytest_integration.md)
      section 1.5).
6. **Scope and key invariants.**
   1. `conftest.py` sets `collect_ignore = ["_prototypes"]` so `_prototypes/pytest_integration/harness.py` never
      shadows `harness/` in the same pytest session.
   2. `pytest_addoption`: registers `--xdit_no_cache_passed` (`action="store_true"`), `--xdit_allow_rerun`
      (`action="store_true"`), `--xdit_data_dir` (default `"./_data"`), and `--xdit_metrics_dir` (default
      `"./_metrics"`).
   3. `pytest_configure`: resets the TD70 session registry (`reset_registry()` from Step 07) so `pytester` runs inside
      one process do not report false duplicate-name errors ([test_definition.md](../test_definition.md) section 7.4.1).
   4. Session-scoped fixture (PI60.2, FD10):
      1. Resolves `--xdit_data_dir` and `--xdit_metrics_dir` against `os.getcwd()` and validates non-overlap via
         `check_roots()` (FD10); exposes only resolved absolute paths.
      2. Extracts `(config_name, case_id)` for every selected harness test item in `request.session.items` via
         `parse_tstcase_id()`.
      3. Chooses `run_mode` (`"fresh"` vs `"rerun"`): if `--xdit_allow_rerun` is False -> `"fresh"`; else inspects
         rank logs of the selected configurations (using `N` from rank 0's `world_size`, treating missing rank logs as
         empty; HL120): if no rank log exists across selected configs -> `"fresh"`; else if every selected case has
         `pass=true` on all ranks of A and B -> `"fresh"`; else -> `"rerun"` (PI60.2.2).
      4. In `"fresh"` mode, deletes `<data_root>/<config_name>` for every configuration that has selected cases
         (leaving unselected configurations' directories untouched; never touching `--xdit_metrics_dir`), **before** any
         configuration fixture runs (PI60.2.3).
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. FD10 overlapping roots (`data == metrics`, `data` inside `metrics`, `metrics` inside `data`, symlink overlap)
      rejected; relative paths resolved from `os.getcwd()`.
   2. PI60.2 `run_mode` matrix: default -> fresh; `--xdit_allow_rerun` with no logs -> fresh; with all selected cases
      having `pass=true` on all ranks -> fresh; with one case missing `pass=true` or one rank missing `pass=true` ->
      rerun; unselected configuration directories preserved during fresh cleanup.
   3. TD70 registry reset across repeated `pytest_configure` calls.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_session_mode.py`.
   2. Checklist: both open questions confirmed with user; fresh-run deletion happens in session fixture before any
      configuration runs; metrics directory never deleted; `collect_ignore = ["_prototypes"]` present.

## Step 39: Configuration fixture (`xdittest_configuration`)

1. **Goal.** Implement the class-scoped configuration fixture runtime handling TD70 second-start detection, selected
   cases extraction, fresh-run directory creation, live PTY execution of launcher A and conditional launcher B (TD115),
   and launcher failure capture (TD140).
2. **Prerequisites.** Steps 06, 07, 12, 24, 28, 32, 38.
3. **Target files.**
   1. `xDiT/tests/component/harness/fixtures.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_config_fixture.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD40, TD70, TD85, TD110, TD115, TD140, PI10, PI60.3,
      PM10, HL130).
   2. Up-to-date specification: [index.md](../index.md) section 4.3;
      [test_definition.md](../test_definition.md) sections 1.5, 3.2, 7.4.5;
      [instance_a.md](../instance_a.md) section 2.2.
   3. Prototype reference: [harness.py](../../_prototypes/pytest_integration/harness.py) (`console_writer`,
      `_console_size`, `_capture_suspended`).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 2, 8, 10).
5. **Open questions to ask the user before coding.** None beyond Steps 28, 29, and 38.
6. **Scope and key invariants.**
   1. Second-start guard (TD70, TD85): track started configuration names on the session state; if `config_name` already
      started in this session, raise an exception naming the configuration and unsupported ordering options (`--ff`,
      `--nf`, random-order plugins).
   2. Selected cases: extract selected case IDs belonging to this configuration class from `request.session.items` in
      `components` order (matching `selected_cases()` semantics from the prototype).
   3. In `"fresh"` mode (PI60.3):
      1. Create `--xdit_data_dir` and `<data_root>/<config_name>`.
      2. Build instance-A settings + `expected_flags` + `expected_fields` (Step 06), print a header line via live
         `console_writer()`, and run `python -m harness.launcher` for A under `run_in_pty()` (Step 28, HL130).
      3. If launcher A exits nonzero: record launcher-error reason (TD140, PM10.1) and do not run B.
      4. Else inspect A's rank logs (using `N` from rank 0's `world_size`): if at least one call on any rank of A has
         `status=DUMPED` (TD115), build instance-B settings + `expected_flags` + `expected_fields` + `reference`
         (Step 24), print header line, and run launcher B under `run_in_pty()`. If launcher B exits nonzero, record
         launcher-error reason (TD140).
   4. In `"rerun"` mode: run no launcher (PI10).
   5. Return an immutable configuration-result object to case fixtures (TD40 — never store on `self` or class
      attributes).
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. Second-start guard raises on second setup of same configuration name in one session.
   2. TD115 gate: B runs when >=1 call on any rank of A reached `DUMPED`; B does NOT run when A has 0 `DUMPED` calls
      (for example `UNSUPPORTED`, `NOT_REACHED`, or early crash) or when launcher A exits nonzero.
   3. Rerun mode runs neither launcher A nor launcher B.
   4. Live `console_writer()` works under default capture, `-s`, `--capture=sys`, and `-p no:capture` (HL130); nonzero
      launcher exit captures stderr reason into configuration result.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_config_fixture.py`.
   2. Checklist: data passed solely via fixture return value (TD40); TD115 checks `DUMPED` across all ranks `0..N-1`;
      live console output matches prototype guarantees (HL130).

## Step 40: Case fixture (`xdittest_case`), `test_c`, and decorator wiring

1. **Goal.** Complete `harness/fixtures.py` with `xdittest_case` and `test_c`, and wire them cleanly to the shims
   attached by `harness.configuration()` (Step 07).
2. **Prerequisites.** Steps 07, 34, 37, 39.
3. **Target files.**
   1. `xDiT/tests/component/harness/fixtures.py` (suggested).
   2. `xDiT/tests/component/harness/test_definition.py` (suggested, wiring shims to `fixtures.py`).
   3. `xDiT/tests/component/harness_tests/test_case_fixture_wiring.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD10, TD40, PM10–PM90, PI30, PI50, PI60.3).
   2. Up-to-date specification: [index.md](../index.md) sections 4.6–4.7;
      [test_definition.md](../test_definition.md) sections 1.5, 1.8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 9, 10, 11, 12).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `xdittest_case` (function-scoped):
      1. Reads aggregated status evaluation for `(config_result, case_id)` via Step 33–34.
      2. Always emits all PM80, PM85, and PM90 warnings via `warnings.warn(...)` regardless of whether the case ends as
         error, skipped, passed, or failed (including in rerun mode).
      3. Applies PM10.1–PM10.3: launcher nonzero exit -> raise error with launcher reason; PM30 skip ->
         `pytest.skip("Passed in previous run")`; PM20 no `DUMPED_A`+`REPLAYED_B` rank pair -> raise error with PM70
         details.
      4. Otherwise returns the prepared case context to `test_c`.
   2. `test_c`: calls the Step 37 check runner with the case context, `pytest-check`, metrics root, run mode, and
      `--xdit_no_cache_passed`.
   3. Keep lazy imports inside the decorator-attached methods in `harness/test_definition.py` so importing a test
      module during collection still imports no `torch` and no `xfuser` ([test_definition.md](../test_definition.md)
      section 1.8; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 11).
7. **Estimated production code lines.** ~110.
8. **Required tests.**
   1. End-to-end mocked-launcher `pytester` test confirming `test_c` executes through `@harness.configuration`, emits
      PM80/PM85/PM90 warnings on error/skip/pass/fail, enforces PM10 ordering, writes metrics, and caches passed cases.
   2. Subprocess collection-only test confirming `pytest --collect-only` on a test module using `@harness.configuration`
      imports neither `torch` nor `xfuser`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_case_fixture_wiring.py`.
   2. Checklist: warnings emitted before `pytest.skip()` and before PM20/TD140 error raises; collection stays
      torch-free and xfuser-free; node IDs follow `<module>::<Class>::test_c[<config_name>/<case_part>]` (PI50).
