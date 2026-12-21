# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### pytest integration

**PI10.** Due to a cost of running instance A and instance B, there are 2 modes of running the test suite:
1. a "fresh run" runs everything in full (i.e. for each configuration in the test suite run instances A and B to perform dumping of inputs/outputs and then run test case functions to obtain results of testing), and
2. a "rerun" whenever possible reuses results of a previous fresh run (i.e. it never runs a single instance A or B for any configuration, instead it only uses previously created files to run test case functions).

**PI20.** The harness defines these custom pytest CLI arguments:
1. flags: `--xdit_no_cache_passed` and `--xdit_allow_rerun`. Both aren't set by default.
2. strings with absolute or relative paths (relative paths are resolved relative to `os.getcwd()`, see [requirements_FD.md](requirements_FD.md): FD10):
    1. `--xdit_data_dir` (default: `./_data`) to set the data directory, which contains the configuration subdirectories (FD20) with the data files ([requirements_TD.md](requirements_TD.md): TD75) and rank log files ([requirements_RL.md](requirements_RL.md): RL10);
    2. `--xdit_metrics_dir` (default: `./_metrics`) to set the metrics directory. The metrics file ([requirements_TM.md](requirements_TM.md): TM60) of a case is `<xdit_metrics_dir>/<configuration_name>/<case_part>.jsonl`, where `<configuration_name>` is the configuration name (TD60) and `<case_part>` is the case identifier ([requirements_CP.md](requirements_CP.md): CP20) encoded for file names (FD40); see `metrics_file_path()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases).

**PI30.** If `--xdit_no_cache_passed` CLI flag (PI20) is NOT set, for each test passed in a fresh runs or a rerun, the harness appends to each rank log file a record `case=<case_id> pass=true` and deletes their data files. Subsequent reruns detect these records in the log files and "skip" corresponding tests with a message "Passed in previous run" (all ranks of the case must have this `pass=true`; otherwise the case fails with a message "inconsistent pass record for the case: ranks <..> have `pass=true` while ranks <..> doesn't have it").
If `--xdit_no_cache_passed` is set, a passed test doesn't add any record to the rank log files, and does not delete data files, so a subsequent rerun doesn't observe `case=<case_id> pass=true` in rank log files, expects to find data files and executes test case function in full.

**PI40.** If `--xdit_allow_rerun` CLI flag (PI20) is NOT set, which is the default, the harness ALWAYS clean up existing data and rank log files of the configurations that have cases to run (PI60.2.3), and do a fresh run. If the flag is set, the harness does a rerun only when PI60.2.2 chooses it: the flag permits a rerun, but doesn't guarantee it.

**PI50.** Test case names are generated automatically from a configuration call (TD10). The parametrization ID of a test case is `<configuration_name>/<case_part>`, where `<configuration_name>` is the configuration name (TD60-TD80) and `<case_part>` is the component path (CP20) encoded as follows:
1. `[a-zA-Z0-9_.:-]`, `[` and `]` symbols stay unchanged, so a component path that follows CP30 and CP50 and has only ASCII characters does not change;
2. each other symbol becomes `+XX` for each byte of its UTF-8 encoding (`XX` is uppercase hexadecimal).

Neither part contains `/`, so the ID gives back the configuration name and the component path exactly. The test function of a configuration class (TD10) has only this one parametrization, so the parametrization ID of a case is exactly this string. pytest joins the IDs of several parametrizations with `-`, and both the configuration name (TD80) and the case part (item 1) can contain `-`, so `parse_tstcase_id()` could not separate another ID part from them: it would return a wrong configuration name or a wrong case identifier without an error. Another parametrization would also make several tests from one case, but the pass records (PI30), the skips ([requirements_PM.md](requirements_PM.md): PM30) and the metrics file (PI20.2.2) are per case, and it can make pytest set up the configuration fixture again (TD85). The node ID of a case is `<module path>::<class name>::<test function name>[<parametrization ID>]`, and the node ID `<module path>::<class name>` selects all cases of one configuration. All symbols of the ID can be part of one `-k` identifier, and pytest does not escape them. The harness needs pytest 7.0 or later, because older versions do not accept `/` in `-k` identifiers. `tstcase_id()` and `parse_tstcase_id()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) implement this scheme.

`-k` matches substrings without regard to letter case. For example, `-k "flux2.default/pipe.transformer"` also selects `flux2.default/pipe.transformer:1`, while `-k "[flux2.default/pipe.transformer]"` (with the brackets of the test name) selects only that case. `-k` cannot tell apart configuration names that differ only in letter case; a node ID can. A component path with other characters is selected by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`: the raw text does not match.

**PI60.** **Pytest life cycle.** Here's how execution steps maps onto pytest:
1. Each pytest module defines configurations (TD10) of a single xDiT model to test, one configuration class for each configuration. The `pytest_generate_tests()` hook of each configuration class parametrizes the test function of the class with an individual test case for each element of configuration's component list (PI50).
2. A global session scoped fixture determines the run mode (PI10) and sets a global `run_mode` flag defining the mode, so other test code could use it:
   1. if `--xdit_allow_rerun` CLI flag (PI20) is NOT set, it's always a fresh run;
   2. otherwise, since the fixture has access to all test case name that are about to execute, and each test case name allow to reconstruct the configuration name exactly, the fixture can determine if a fresh run, or a rerun is needed by inspecting rank log files of the configurations of these cases. If none of these files exists, it's a fresh run. Otherwise a rank log that does not exist is a log without records ([requirements_HL.md](requirements_HL.md): HL120), and if and only if for all cases to run all rank log files contain `case=<case_id> pass=true` record for the case, the fixture chooses a fresh run mode for the session; otherwise it choose rerun mode. The user is responsible to not set the flag if any underlying code or configurations changed after the fresh run that created the data.
   3. for a fresh run, after the fixture chooses the mode and before the first configuration fixture runs, it deletes the directories (TD75) in `--xdit_data_dir` of the configurations that have cases to run in the session (the configurations whose rank logs item 2 inspects), with all their content (data files with dumps and rank log files). It deletes no other directory: the directories of the configurations that have no case to run in the session stay. The user is responsible for ensuring that the fresh run doesn't wipe out more data than they wanted: it deletes the data of all cases of these configurations, also of the cases that the pytest selection excludes (TD110).
   *Rationale:* the deletion happens before any instance starts, so if the session ends early (for example, pytest crashes, or `-x`, `--maxfail` or Ctrl+C stops it), no directory of a configuration of the session keeps data of an earlier session. A later rerun then gives errors (PM20) to the cases of the configurations that did not run, instead of results from old data.
3. The configuration fixture (TD40) depending on the value of the global `run_mode` flag either do a fresh run or rerun of the configuration (PI10). For a fresh run, before it launches instance A, the fixture creates the directory of its configuration in `--xdit_data_dir` (TD75), and `--xdit_data_dir` itself if it does not exist. After the configuration fixture, the configuration's individual test case functions run (those that pytest selected, unless a fixture skips them for another valid reason). After that the loop repeats: another configuration fixture runs, then its test cases.

#### Mapping statuses to pytest outcomes
See [requirements_PM.md](requirements_PM.md)

#### Files and directories
See [requirements_FD.md](requirements_FD.md)
