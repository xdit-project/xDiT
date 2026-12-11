# Stage 4: launcher

Master index: [plan.md](../plan.md). This file holds Steps 52-61. The stage builds the launcher of an instance: the
PTY runner with its supervisor, the checks and the environment before torchrun starts, the enforcement of the
deadlines, and the processing of the rank logs after the instance ends. The stage reaches milestone M3: the launcher
runs instance A and then instance B of `wan2_2.default.gfx950` on the real model. The stage uses the rank program of
Stages 1-3 only in the tests of Steps 59 and 60 and in M3. The pytest code that starts the launcher is in Step 76.

## Step 52: Specification gate: launcher contract

1. **Type and goal.** `gate`. Get a complete definition of the launcher contract into the specification before a
   step codes it, and get the answers to the single-step questions of Steps 53-61.
2. **Prerequisites.** None. The gate can run before the code of Stages 1-3 ([plan.md](../plan.md) section 3.3.6).
   1. Some entities below refer to entities of other gate steps: E01.1, E01.2, E01.4 and E01.5 (Step 01), E13.1-E13.5
      (Step 13), E17.8 (Step 17), E23.6 (Step 23), E32.3 and E32.5 (Step 32), E36.1-E36.5 (Step 36), E46.1, E46.2
      and E46.5 (Step 46). The specification session keeps the definitions consistent with them.
   2. This step does not ask what those entities ask. In particular, the place of the check "N of B is equal to N
      of A" is E32.5.2.2 (Step 32), and the value of `ensure_ascii` and the strictness of the decode of the
      launcher input are E13.3.1.3 and E13.5 (Step 13).
3. **Shared entities.**
   1. **E52.1: the schema and the transport of the launcher input.**
      1. Undefined:
         1. The carrier of the input from the configuration fixture to the launcher: command-line arguments, a file,
            or stdin. Facts for the decision: `run_in_pty()` gives the program `/dev/null` as stdin
            ([terminal.py:66](../../_prototypes/pytest_integration/terminal.py#L66-L66)), and Linux limits one
            command-line argument to `MAX_ARG_STRLEN` ([instance_a.md](../instance_a.md) section 2.2.2).
         2. The schema: the names and the JSON types of the fields, and the form of "the xDiT settings of the
            instance" (one object with the fields of an entry, or separate fields).
         3. The checks that the launcher does on its input, and the result of a failed check.
            [instance_a.md](../instance_a.md) section 2.2.4 gives only the checks of the rank input.
         4. The fields for the grace period and the polling interval, if E52.4.1.3 or E52.6.1.2 puts
            a value into the input.
         5. The command line of the launcher. [processes.md](../processes.md) section 1.3 says
            "`python -m harness.launcher` with the instance name, the configuration and the absolute data directory".
            This list differs from the content list of [spec_update.md](../../spec_update.md) (`processes.md`: 12).
         6. Not asked here: the value of `ensure_ascii` for the text of the input, and if the decode rejects the
            literals `NaN`, `Infinity` and `-Infinity` and an object that has one key two times. E13.3.1.3
            and E13.5 (Step 13) hold these questions, and the launcher input follows their locations.
      2. Fixed by the sources:
         1. The content: the instance, `config_dir`, the xDiT settings of the instance, `expected_flags`,
            `expected_fields`, the selected cases, the deadlines, and in B the field `reference`
            ([spec_update.md](../../spec_update.md) `processes.md`: 12).
         2. The xDiT settings go to the launcher as strict JSON (`allow_nan=False`, HL160, no float-string decoding;
            [spec_update.md](../../spec_update.md) `processes.md`: 9.1). `args` holds only JSON types and finite
            floats ([test_definition.md](../test_definition.md) section 3.1.4.3).
         3. The launcher gets `num_gpus` absent, `None`, or a positive `int`
            ([spec_update.md](../../spec_update.md) `processes.md`: 8; [test_definition.md](../test_definition.md)
            section 3.1.4.5).
         4. The configuration fixture makes `expected_flags`, `expected_fields` and `reference`, and the launcher
            builds the rank input from its own input ([instance_a.md](../instance_a.md) section 2.2.1;
            [spec_update.md](../../spec_update.md) `pytest_integration.md`: 8).
         5. `config_dir` is the absolute path of the configuration directory, and the cases are the selected cases in
            the order of `components` ([instance_a.md](../instance_a.md) section 2.2.3).
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 55, 58, 59, 60, 61, 76.
      5. User decisions: strict JSON for the xDiT settings ([spec_update.md](../../spec_update.md) `processes.md`:
         9.1).
   2. **E52.2: the encoding and the defaults of the deadlines.**
      1. Undefined:
         1. The JSON form of the six deadlines: key names, unit and type. `datetime.timedelta` has no JSON form.
         2. Which side replaces a `None` field with the default of the instance: the pytest side before it builds the
            launcher input, or the launcher. The answer fixes the module that holds the table of the defaults.
            `harness.Deadlines` is code of Step 63, and M3 (Step 61) runs without pytest.
         3. The checks of the launcher on the values that it gets.
         4. The step that implements and tests the table of the twelve defaults of
            [test_definition.md](../test_definition.md) section 6.1 (six deadlines, for A and for B). Candidates:
            Step 63, if the pytest side replaces `None`; Step 58, if the launcher replaces it. With the first
            answer, the code that the answer of Q61.1 names gives all six values to the launcher in M3.
      2. Fixed by the sources: the six fields `loading`, `run`, `after_run`, `cleanup`, `call` and `since_last_record`
         with separate defaults for A and B ([test_definition.md](../test_definition.md) section 6.1; TD100);
         `harness.Deadlines` is a frozen dataclass whose fields are a positive `datetime.timedelta` or `None`
         (section 6.2); `deadlines` gives the deadlines of A and `reference.deadlines` those of B (section 6.3); the
         decorator checks the types and positive values during collection (section 6.4).
      3. Candidate owning file: [processes.md](../processes.md), or [test_definition.md](../test_definition.md)
         section 6 (candidate; the user decides).
      4. Used by: Steps 56, 58, 59, 61, 63, 76.
      5. User decisions: none.
   3. **E52.3: the ownership of the process tree.**
      1. Undefined:
         1. How the launcher stops "the instance and all its descendant processes" (TD110). The supervisor of
            `run_in_pty()` is the child subreaper
            ([terminal.py:8-13](../../_prototypes/pytest_integration/terminal.py#L8-L13),
            [terminal.py:208](../../_prototypes/pytest_integration/terminal.py#L208-L208)). Thus the kernel reparents a
            rank whose torchrun parent ended to the supervisor, not to the launcher, and a scan of the descendants of
            the launcher does not find it.
         2. The owner of this invariant: the processing after the instance (RL10, TD120, TD125, TD150) starts only
            when no process of the instance is alive. RL10 says that only the rank writes to its rank log during the
            instance execution, and that the launcher owns the rank logs after the instance ends. A rank that lives
            on can write a record while the launcher appends statuses. The append helper of Step 37 has the
            precondition that no process of the instance writes the rank log (E36.4.2.6 of Step 36). This
            entity defines the launcher side of that guarantee, and Step 57 depends on it. Steps 36 and 37 do not
            wait for this entity.
         3. The stop interface. The supervisor stops the descendants only when the program ends or when the
            supervisor gets SIGTERM
            ([terminal.py:226-229](../../_prototypes/pytest_integration/terminal.py#L226-L229)), and `run_in_pty()`
            returns only when no process holds the terminal
            ([terminal.py:129-147](../../_prototypes/pytest_integration/terminal.py#L129-L147)). Possible answers:
            the launcher is a child subreaper itself and uses a public function of `terminal.py` that stops all
            descendants; or `terminal.py` gets a stop handle; or the launcher asks the supervisor.
         4. If a launcher that runs without the supervisor is a supported case (Step 61 runs without pytest), and what
            cleans up then.
         5. The process group or session of torchrun, and what the launcher does when it gets SIGINT or SIGTERM
            itself. The prototype runs the program in the process group of the caller
            ([terminal.py:15-17](../../_prototypes/pytest_integration/terminal.py#L15-L17)). `xdit` starts torchrun
            with `start_new_session=True` ([cli.py:216-219](../../../../xfuser/cli.py#L216-L219)).
         6. The relation to the shutdown of torchrun. In the local torch 2.13 source, torchrun sends SIGTERM to its
            workers and SIGKILL after 30 seconds (`_shutdown(death_sig=SIGTERM, timeout=30)` in
            `torch/distributed/elastic/agent/server/local_elastic_agent.py`, lines 517-527; read in the source, not
            verified by a run).
      2. Fixed by the sources:
         1. A missed deadline gives a warning message, and the launcher kills the instance and all its descendant
            processes (TD110).
         2. The harness has no weaker guarantees for the child processes and for the visibility of their console
            output than the prototype (HL130; [spec_update.md](../../spec_update.md) `prototype_changes.md`: 5).
         3. Design basis: the configuration fixture starts each launcher through `run_in_pty()`, and the supervisor
            kills every leftover process at the end ([processes.md](../processes.md) section 1.2). The launcher is
            the parent of torchrun and enforces the deadlines (section 4.1). On a missed deadline, the launcher stops
            the process tree of torchrun with SIGTERM, then SIGKILL after the grace period, and then records the hang
            (section 4.5). `run_in_pty()` needs no stop handle ([prototype_changes.md](../prototype_changes.md)
            section 2.3.2).
         4. A rank that does not exit after `finished=true` is killed after the deadline of TD100.4
            ([spec_update.md](../../spec_update.md) `processes.md`: 14.2).
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 54, 57, 58, 59, 61, 76.
      5. User decisions: none.
   4. **E52.4: the grace period.**
      1. Undefined:
         1. The value. "30 seconds" is "Not confirmed" in [processes.md](../processes.md) section 4.6 and in
            [prototype_changes.md](../prototype_changes.md) section 2.9.2.
         2. If one value serves the stop of the instance by the launcher (E52.3) and the cleanup of the supervisor
            (`grace_period` of `run_in_pty()`).
         3. Where the value lives: the constant `DEFAULT_GRACE_PERIOD` of `terminal.py`, an argument that the
            configuration fixture gives, or a field of the launcher input (E52.1). No field of `harness.Deadlines`
            ([test_definition.md](../test_definition.md) section 6.1) and no option of PI20 holds it.
         4. The relation to the 30-second shutdown of torchrun (E52.3.1.6).
         5. How the tests of the harness get a short value: the hang scenarios of Steps 58 and 59, and those of
            Step 79 through pytest. A test with a process that ignores SIGTERM waits one full grace period.
      2. Fixed by the sources: the order SIGTERM, then SIGKILL after the grace period ([processes.md](../processes.md)
         section 4.5; [terminal.py:252-275](../../_prototypes/pytest_integration/terminal.py#L252-L275)); the default
         of the prototype is 5 seconds
         ([terminal.py:39](../../_prototypes/pytest_integration/terminal.py#L39-L39)).
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 54, 58, 59, 61, 76, 79.
      5. User decisions: none.
   5. **E52.5: the exit codes and the processing after a defect.**
      1. Undefined:
         1. The result of a TD125 defect. TD125 says only "It's a harness bug", and TD140 does not list it. A nonzero
            exit gives the outcome error to every case of the configuration (PM10).
         2. After a world-size defect of RL10: if the launcher still creates the missing rank logs, appends
            `started=false`, applies TD120 and TD125, and after B deletes the files of TD150, before it exits with a
            nonzero code.
         3. After a TD125 defect: if TD150 still runs.
         4. A failure of the launcher after torchrun started, for example an I/O error or a corrupt record that the
            reader of Step 37 reports (E36.2): if the launcher stops the instance first, and if it appends records.
         5. A torchrun that cannot start (`OSError`): the records, if any.
         6. The values of the nonzero exit codes.
         7. The test for "rank logs of the instance" before torchrun starts: a conflict inside the requirements.
            The docstring of `parse_rank_log_name()` in
            [requirements_appendix_a.md:211](../requirements_appendix_a.md#L211-L211) says "Also the launcher's
            filter for rank logs (RL10)". RL10 gives the pattern `<instance_id>_rank_*.jsonl`, and so do
            [instance_a.md](../instance_a.md) section 2.5.1 and [spec_update.md](../../spec_update.md)
            (`processes.md`: 11.3, user decision). The function rejects names that the pattern matches, for example
            `A_rank_01.jsonl` and `A_rank_x.jsonl`. Which text changes? Step 55 uses the pattern.
      2. Fixed by the sources:
         1. The launcher exits with 0 when it worked. A nonzero exit means that the launcher failed, found rank logs
            of the instance before it started torchrun, or rejected the arguments of the instance. The launcher
            prints the reason to stderr (TD140).
         2. A `world_size` value that differs from N is a harness defect, and the launcher exits with a nonzero code
            (RL10).
         3. TD150 applies "no matter if B ended properly, or crashed, or hanged".
         4. The order RL10, TD120, TD125, TD150 ([index.md](../index.md) section 4.4.3).
         5. After a crash, a hang or an UNSUPPORTED instance, the launcher exits with 0 when it wrote its records
            (TD140; [processes.md](../processes.md) section 2.3).
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 55, 57, 58, 59, 60.
      5. User decisions: the failures of the checks before torchrun are launcher failures
         ([spec_update.md](../../spec_update.md) `processes.md`: 11.1, 11.3, 17, 18, 24).
   6. **E52.6: the polling interval.**
      1. Undefined:
         1. The time between two reads of the rank logs. The launcher detects a missed deadline at most one interval
            late.
         2. Where the value lives: a constant of the launcher, or a field of the launcher input (E52.1).
         3. How the tests of the harness get a short value: the hang scenarios of Steps 58 and 59, and those of
            Step 79 through pytest. Each test of a missed deadline waits up to one interval.
      2. Fixed by the sources: the launcher "periodically reads these files" (TD110). The constant `_POLL_INTERVAL`
         of the prototype ([terminal.py:46](../../_prototypes/pytest_integration/terminal.py#L46-L46)) is the
         interval of the terminal loop, not of the rank logs.
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 58, 59, 79.
      5. User decisions: none.
   7. **E52.7: the channel of the failure reason.**
      1. Undefined:
         1. How the configuration fixture gets the reason of a nonzero exit. `run_in_pty()` gives the program one
            pseudo-terminal as stdout and stderr
            ([terminal.py:3-6](../../_prototypes/pytest_integration/terminal.py#L3-L6),
            [terminal.py:88-92](../../_prototypes/pytest_integration/terminal.py#L88-L92)), so the caller gets one
            byte stream that also holds the output of torchrun and of the ranks.
         2. The form of the reason: one line or several lines, its encoding, and if it holds a traceback.
         3. If the channel needs a change of `terminal.py`. `run_in_pty()` gives the supervisor only the status pipe
            (`pass_fds`, [terminal.py:95](../../_prototypes/pytest_integration/terminal.py#L95-L95)), and the
            supervisor starts the program with `os.posix_spawnp()`
            ([terminal.py:215-222](../../_prototypes/pytest_integration/terminal.py#L215-L222)). A separate file
            descriptor thus needs a change in both places. A file in `config_dir` needs none.
      2. Fixed by the sources: the launcher prints the reason of a nonzero exit to stderr, and the message of the pytest
         error includes the reason (TD140; [spec_update.md](../../spec_update.md) `processes.md`: 22;
         `pytest_integration.md`: 10). The message of an error of the HL120 steps must reach the user
         ([spec_update.md](../../spec_update.md) `processes.md`: 9.6).
      3. Candidate owning file: [processes.md](../processes.md), with the reading side in
         [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 54, 55, 58, 60, 76.
      5. User decisions: none.
   8. **E52.8: the 10-minute timeout of the NCCL process group.**
      1. Undefined:
         1. If the launcher does more than nothing, for example a note in the `reason=` of CRASHED, or a warning for
            a configured deadline above 10 minutes.
         2. The document that tells the user about the limitation. [spec_update.md](../../spec_update.md)
            (`processes.md`: 20) says "Document this as a version-1 limitation".
         3. What M3 does when B waits longer than 10 minutes in a barrier and ends as CRASHED.
      2. Fixed by the sources: a rank that waits longer than 10 minutes in a barrier or collective of the default NCCL
         process group ends as a crash before a longer deadline ends, so the instance gets CRASHED and not HANGED
         ([instance_a.md](../instance_a.md) section 6.5.3; [spec_update.md](../../spec_update.md) `processes.md`:
         20; [torch-nccl-barrier-timeout.md](../_facts/torch-nccl-barrier-timeout.md), which says that no run
         showed the timeout). The defaults of B are 20 minutes for `run` and 10 minutes for `since_last_record`
         ([test_definition.md](../test_definition.md) section 6.1). The `gloo` backend of the CPU tests has a
         30-minute default (the same fact file, item 1), so the CPU tests cannot show this behavior.
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 56, 58, 59, 61, 84.
      5. User decisions: the limitation is documented and not removed in version 1
         ([spec_update.md](../../spec_update.md) `processes.md`: 20).
   9. **E52.9: the texts of the launcher.**
      1. Undefined:
         1. The content of the `reason=` of the instance-level HANGED beyond the name of the missed deadline: the
            rank, the elapsed time and the limit, and for the deadline `call` the case identifier and the call
            identifier. Also the rank and the deadline that the reason names when one read finds several missed
            deadlines.
         2. The form of the exit code or the signal in the `reason=` of the instance-level CRASHED.
         3. The text and the stream of the warning message of TD110.
      2. Fixed by the sources: for HANGED the reason names the missed deadline of TD100, and for CRASHED it gives the
         exit code or the signal (TD120.2.1). Each rank log gets the instance-level record (TD120.2). The PM85 warning
         shows the reason. The launcher sees only the exit code of torchrun ([spec_update.md](../../spec_update.md)
         `processes.md`: 13).
      3. Candidate owning file: [processes.md](../processes.md) (candidate; the user decides).
      4. Used by: Steps 56, 57, 58, 59.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 53: none.
   2. Step 54: none. Its content follows from E52.3, E52.4 and E52.7.
   3. Step 55:
      1. **Q55.1.** What is the reason of the launcher failure for an exit of the argument parser? Evidence: HL120
         and [spec_update.md](../../spec_update.md) (`processes.md`: 9.6) say that the exit is a launcher failure
         and that its message must reach the user. The parser ends with `SystemExit(2)` for an argument that it does
         not know and with `SystemExit(0)` for `--help` ([spec_update.md](../../spec_update.md)
         `future_work/index.md`: 12). A probe with Python 3.12.3 and `_launcher_parser()` of `xfuser/cli.py` shows
         that argparse prints its text itself before the exit: the usage of all options and the error to stderr, and
         a help text of about 33 kB to stdout. No source says if the reason on the channel of E52.7 holds the
         argparse text, or what it says for `SystemExit(0)`.
      2. **Q55.2.** Does the `PYTHONOPTIMIZE` check reject a value that `int()` reads as 0 and CPython does not?
         Evidence: [index.md](../index.md) section 4.4.1 and [spec_update.md](../../spec_update.md) (`processes.md`:
         11.1) permit a value that `int()` reads as 0. With `PYTHONOPTIMIZE=0_0`, `int()` gives 0, but a probe with
         Python 3.12.3 gives `__debug__ == False`, so the `assert` checks of
         [instance_a.md](../instance_a.md) section 3.3.3.1 are off.
   4. Step 56:
      1. **Q56.1.** Which moment is "the instance start moment" of TD100.4: the start of the launcher, or the start
         of torchrun? Does it also serve a rank log that exists and has no complete record? Evidence: TD100.4 names
         the moment and does not define it, and it speaks only of a log file that the rank did not create yet.
      2. **Q56.2.** Does TD100.4 apply to a rank that wrote `finished=true` and exited, while another rank is in
         phase=cleanup? Evidence: TD100 says "After `finished=true`, only item 4 applies", and
         [spec_update.md](../../spec_update.md) (`processes.md`: 14.2) speaks only of a rank that does not exit. The
         launcher sees only torchrun, not the rank processes. With the defaults, `cleanup` (2 minutes) is shorter
         than `since_last_record` (5 or 10 minutes), so the case needs a configuration with `cleanup` above
         `since_last_record`. [test_definition.md](../test_definition.md) section 6.4 has a rule of this kind only
         for `call`.
   5. Step 57:
      1. **Q57.1.** What does the launcher do when a deletion of TD150 fails for a reason other than a missing file?
         Evidence: TD150 and RL120 give no rule for a failed deletion. A missing file is the normal case, because the
         rank deletes the same files (RL120).
   6. Step 58: none. Its open points are in E52.1-E52.9.
   7. Step 59: none. Its open points are in E01.2, E17.8, E46.1, E46.2, E46.5, E52.3, E52.4 and E52.6.
   8. Step 60: none. Its open points are in E01.2, E17.8, E46.2, E46.5 and E52.7.
   9. Step 61:
      1. **Q61.1.** Which code builds the launcher inputs of A and B without pytest, and which cases, deadlines and
         data directory does M3 use? Evidence: the configuration fixture (Step 76) makes the xDiT settings of an
         instance, `expected_flags`, `expected_fields` and `reference`
         ([instance_a.md](../instance_a.md) section 2.2.1), and it does not exist at M3. The milestone driver of
         Step 29 starts torchrun directly. If the answer gives M3 a driver file, the place of the file follows the
         location of E01.4 (Step 01).
      2. **Q61.2.** Does M3 start the launcher through `run_in_pty()`, as the configuration fixture does
         ([processes.md](../processes.md) section 1.2), or directly? Evidence: the answer depends on E52.3.1.4, and no
         source describes a run of the launcher without pytest.
      3. **Q61.3.** Which code applies TD115 between A and B in M3? Evidence: TD115 gives this decision to the
         configuration fixture.
      4. **Q61.4.** Does M3 include a run with a forced hang or crash on the real model, to see the stop of GPU
         processes and the grace period (E52.4)? Evidence: [plan.md](../plan.md) section 3.5.5.3 says only "the
         launcher runs A, then B".
      5. **Q61.5.** Which outer time limit does the command of M3 have? Evidence: [plan.md](../plan.md) section
         3.5.2 gives the plain time limit only to the runs before this step, and no source gives a value.
5. **Procedure.**
   1. The agent that runs this step compares each shared entity of item 3 with the documents of
      [plan.md](../plan.md) section 1.
   2. It shows the user the exact list of what is not defined, and the single-step questions of item 4. Then it
      stops.
   3. The user has the specification updated in a specification session and answers the single-step questions.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6, and it writes each answer into the step that uses it: item 5 of Steps 55, 56 and 57, and the milestone
      Step 61.8 ([plan.md](../plan.md) section 3.3.4.4). These edits need the approval of the user
      ([plan.md](../plan.md) section 3.2.8).
   5. A step of Steps 54-61 is blocked only by the entities and the questions of this step that it uses
      ([plan.md](../plan.md) section 3.3.5): it waits until the table of item 6 has the location of each such entity
      and the step has the answer to each such question. Step 53 uses none of them. No step codes a provisional
      answer.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E52.1: the schema and the transport of the launcher input | |
   | E52.2: the encoding and the defaults of the deadlines | |
   | E52.3: the ownership of the process tree | |
   | E52.4: the grace period | |
   | E52.5: the exit codes and the processing after a defect | |
   | E52.6: the polling interval | |
   | E52.7: the channel of the failure reason | |
   | E52.8: the 10-minute timeout of the NCCL process group | |
   | E52.9: the texts of the launcher | |

7. **Pass criteria.**
   1. Each entity of item 3 has a location in the table of item 6, and the definition at that location answers each
      "Undefined" point of the entity.
   2. Each question of item 4 has its answer in its step: item 5 of Steps 55, 56 and 57, and Step 61.8.
   3. The definitions agree with the locations of E13.1-E13.5, E32.3, E32.5 and E36.1-E36.5, where those exist.

## Step 53: `terminal.py`: port of the prototype with its tests

1. **Type and goal.** `code`. Put the prototype module
   [terminal.py](../../_prototypes/pytest_integration/terminal.py) into the harness package without a change, with
   all its tests, so that the harness runs a program under a pseudo-terminal with live output and leaves no process
   of the run behind (HL130).
2. **Prerequisites.** Steps 01 (E01.1, E01.2, E01.5), 02. The step uses no entity and no question of Step 52, so it
   does not wait for Step 52 ([plan.md](../plan.md) section 3.3.5).
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (suggested).
   2. `<harness tests>/test_terminal.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL130, TD110).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 5).
   3. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   4. Design basis: [prototype_changes.md](../prototype_changes.md) sections 1.3, 2.13 and 3;
      [pytest_integration.md](../pytest_integration.md) section 1.5; [processes.md](../processes.md) sections 1.2
      and 3.2; the prototype files [terminal.py](../../_prototypes/pytest_integration/terminal.py) and
      [test_terminal.py](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The module is a copy of the prototype module: `run_in_pty()`, `DEFAULT_GRACE_PERIOD` (5.0), `DEFAULT_SIZE`,
      and the supervisor side. The harness keeps `run_in_pty()` and the subreaper supervisor, and the tests of
      `terminal_tests/` go with it ([prototype_changes.md](../prototype_changes.md) section 1.3).
   2. The copy keeps every guarantee of the prototype (HL130): one pseudo-terminal as stdout and stderr without
      output processing, stdin `/dev/null`, the signal state of a direct run, the exit status in the `subprocess`
      convention, the child subreaper with `PR_SET_PDEATHSIG`, SIGTERM and then SIGKILL after the grace period for
      all descendants, the cleanup before an exception of the caller propagates, and `OSError` for a program that
      cannot start ([terminal.py:63-80](../../_prototypes/pytest_integration/terminal.py#L63-L80)).
   3. The module imports only the standard library, and it has no relative import and no import of `harness`.
      Reason: `run_in_pty()` starts the supervisor as a script with `python -I <path of the module>`
      ([terminal.py:89](../../_prototypes/pytest_integration/terminal.py#L89-L89),
      [terminal.py:330-332](../../_prototypes/pytest_integration/terminal.py#L330-L332)). In that process the file
      is not a module of the package, and `-I` removes the working directory and `PYTHONPATH` from `sys.path`.
   4. The tests are the 19 test functions of the prototype test file. They differ from the prototype only in the
      import of the module: the import at the top
      ([test_terminal.py:13-15](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L13-L15)) and
      the import in the child process of `_start_caller()`
      ([test_terminal.py:104-112](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L104-L112)).
      Both import the module of the harness package with the mechanism of E01.1.
   5. The tests do not put the prototype directory on `sys.path` (E01.5). Reason: the directory holds
      [harness.py](../../_prototypes/pytest_integration/harness.py), which then hides the package `harness`
      ([prototype_changes.md](../prototype_changes.md) section 2.13;
      [pytest_integration.md](../pytest_integration.md) section 1.5).
   6. The limitations of the prototype stay: Linux only, and descendants survive when the supervisor gets SIGKILL
      ([prototype_changes.md](../prototype_changes.md) sections 3.3 and 3.4).
   7. The step does not change the prototype files.
   8. Not in this step: the grace period, a stop interface and the channel of the failure reason (Step 54); the
      console writer of the prototype `harness.py` (Step 75); the call of `run_in_pty()` for a launcher (Step 76).
7. **Estimated production code lines.** About 218 (the prototype module).
8. **Required tests.** The 19 test functions of the prototype test file, with their parameters: the output tests
   (terminal and stdin state, signal state, unchanged bytes, order, live output, large output, last output, output
   of a grandchild, window size, process group, exit status, no descriptor leak, missing program) and the cleanup
   tests (leftover grandchild, daemon after `setsid()` and a double fork, grandchild that ignores SIGTERM, exception
   in the caller, SIGKILL of the caller, SIGKILL of the process group of the caller).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_terminal.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: `harness/terminal.py` has no difference from the prototype module; the test file has all 19 test
      functions with the assertions of the prototype; no test puts the prototype directory on `sys.path`; the tests
      leave no process behind.

## Step 54: `terminal.py`: adaptations

1. **Type and goal.** `code`. Change `harness/terminal.py` only where the definitions of E52.3, E52.4 and E52.7
   need it, and keep every guarantee of the prototype (HL130).
2. **Prerequisites.** Steps 52 (E52.3, E52.4, E52.7), 53.
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (suggested).
   2. `<harness tests>/test_terminal.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL130, TD110, TD140).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 4, 5; `processes.md`: 22).
   3. The locations of E52.3, E52.4 and E52.7 in the table of Step 52.
   4. Design basis: [prototype_changes.md](../prototype_changes.md) sections 2.3 and 2.9;
      [processes.md](../processes.md) sections 4.5 and 4.6.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Grace period.** GPU processes need a longer grace period than the 5-second default of the prototype
      ([prototype_changes.md](../prototype_changes.md) section 2.9; [processes.md](../processes.md) section 4.6).
      The step implements the part of E52.4 that is in `terminal.py`. `run_in_pty()` has the parameter `grace_period`
      ([terminal.py:54-62](../../_prototypes/pytest_integration/terminal.py#L54-L62)), so a caller can give the
      value without a change of the module.
   2. **Stop of the process tree.** The step implements the interface that E52.3 puts into `terminal.py`, if any:
      for example a public function that stops all descendants of the calling process, or a stop handle. The design
      basis says that `run_in_pty()` needs no stop handle ([prototype_changes.md](../prototype_changes.md) section
      2.3.2); the definition of E52.3 decides.
   3. **Failure reason.** The step implements the part of E52.7 that needs a change of `run_in_pty()` or of the
      supervisor, if any.
   4. Each change keeps the guarantees of Step 53.6.2 and the rule of Step 53.6.3 (HL130;
      [spec_update.md](../../spec_update.md) `prototype_changes.md`: 5).
   5. If the definitions of E52.3, E52.4 and E52.7 need no change of `terminal.py`, the step has no code. The
      implementing agent tells the user and proposes to close the step as "not needed".
   6. Not in this step: the use of the interfaces by the launcher (Step 58) and by the configuration fixture
      (Step 76).
7. **Estimated production code lines.** 0 to about 80: about 30 to 50 for a stop interface, about 15 to 30 for a
   reason channel through the supervisor, and a few lines for the grace period.
8. **Required tests.**
   1. All tests of Step 53 pass with their assertions. One exception: if `DEFAULT_GRACE_PERIOD` changes, the test of
      the grandchild that ignores SIGTERM keeps an upper limit that proves that the parameter reached the supervisor.
      The prototype uses `DEFAULT_GRACE_PERIOD` as that limit
      ([test_terminal.py:272](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L272-L272)).
   2. For a stop interface: it stops a program with a grandchild, a daemon after `setsid()` and a double fork, and a
      process that ignores SIGTERM (SIGKILL after the grace period), and it returns only when none is left.
   3. For a reason channel: the caller gets the reason of a program that exits with a nonzero status, separate from
      the output of the program, and the output on the pseudo-terminal stays complete.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_terminal.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: each change maps to a location of E52.3, E52.4 or E52.7; no guarantee of the prototype is weaker;
      the module imports only the standard library.

## Step 55: Launcher pre-flight checks and environment

1. **Type and goal.** `code`. Implement the work of the launcher before torchrun starts: the checks of the
   environment, the check for rank logs that exist, the environment of TD130, the steps of HL120 that give the
   torchrun options, N and the runner flags, and the size check of the rank input.
2. **Prerequisites.** Steps 05 (`ci_shared.py`), 13 (E13.6), 14 (`RankInput`, `weights_only_env.py`), 23 (E23.6),
   29 (command builder), 32 (E32.5), 52 (E52.1, E52.5, E52.7, Q55.1, Q55.2). Step 37 (reader), if the location of
   E32.5 gives the launcher of B the check of N against A.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher_preflight.py` (suggested).
   2. `<harness tests>/test_launcher_preflight.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL160, TD50, TD130, TD140, RL10).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.1;
      [test_definition.md](../test_definition.md) sections 1.9.6, 3.1.4.5, 3.1.5.5, 3.1.6 and 3.1.7;
      [instance_a.md](../instance_a.md) sections 2.2.1-2.2.3, 2.2.6, 2.5.1, 3.3.3.1 and 7.4.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 1, 2, 8, 9, 11, 12, 16-19, 21, 24;
      `xdit_changes.md`: 4, 6; `harness_tests.md (new file)`: 12, 13, 18).
   4. Facts and notes: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md);
      [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.5.
   5. xDiT code: [cli.py:181-197](../../../../xfuser/cli.py#L181-L197).
   6. The locations of E52.1, E52.5 and E52.7 in the table of Step 52, of E13.6 in the table of Step 13, of E23.6
      in the table of Step 23, and of E32.5 in the table of Step 32.
5. **Answers to single-step questions.**
   1. Q55.1: not answered (asked in Step 52).
   2. Q55.2: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **Order.** The checks and steps run in the order of [index.md](../index.md) section 4.4.1. An error ends the
      launcher with a nonzero exit code and a reason (TD140). This step reports each error with its reason to its
      caller; Step 58 maps it to the exit code (E52.5) and the reason channel (E52.7).
   2. **`PYTHONOPTIMIZE`.** The launcher fails when the variable has a non-empty value that `int()` does not read
      as 0. Unset, empty and integer 0 pass ([index.md](../index.md) section 4.4.1;
      [spec_update.md](../../spec_update.md) `processes.md`: 11.1). The message names the variable and the checks
      of N that the variable removes ([instance_a.md](../instance_a.md) section 3.3.3.1). The launcher does not
      remove the variable. A `-O` option of the Python of the launcher needs no check
      ([spec_update.md](../../spec_update.md) `processes.md`: 11.2). Q55.2 can add a rule.
   3. **`PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS`.** The launcher fails when one of them is set and `int()`
      does not read its value as 0. Empty and non-integer values fail. The message names the variable
      ([spec_update.md](../../spec_update.md) `processes.md`: 17).
   4. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD`.** The launcher fails when `forced_weights_only_value(os.environ)` of
      `harness/weights_only_env.py` returns a value. The message names the variable and its value
      ([instance_a.md](../instance_a.md) section 7.4.5; [spec_update.md](../../spec_update.md) `processes.md`:
      24).
   5. **Rank logs that exist.** The launcher fails when a file with a name of the pattern
      `<instance>_rank_*.jsonl` exists in `config_dir` (RL10; [instance_a.md](../instance_a.md) section 2.5.1;
      [spec_update.md](../../spec_update.md) `processes.md`: 11.3). The test is the glob pattern on the basenames.
      `parse_rank_log_name()` of [Appendix A](../requirements_appendix_a.md) is not the test: it rejects names that
      the pattern matches, for example `A_rank_01.jsonl`. Its docstring names it as the filter of the launcher;
      E52.5.1.7 holds this conflict, and this step follows the location of E52.5 if that location changes the
      rule. Glob characters in the path of `config_dir` have no effect on the match. The rank logs of the other
      instance and the data files do not match.
   6. **Environment (TD130).** If `HSA_DISABLE_COREDUMP_ON_EXCEPTION` is not defined, the launcher sets it to `1`
      for itself and its child processes. For B only, if none of `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and
      `PYTORCH_HIP_ALLOC_CONF` is defined, the launcher sets `PYTORCH_ALLOC_CONF=expandable_segments:True`.
      `XDITTEST_RUNNER_FACTORY` passes without a change ([instance_a.md](../instance_a.md) section 2.2.6;
      [spec_update.md](../../spec_update.md) `processes.md`: 16).
   7. **Arguments of `xdit` (HL120, TD50).** The function of `harness/ci_shared.py` (Step 05) gives the arguments:
      `--nproc_per_node=<num_gpus>` if the field is set, then the flags of TD50
      ([test_definition.md](../test_definition.md) sections 3.1.5.5 and 3.1.6).
   8. **Steps of `xdit` (HL120).** The launcher runs the steps of `main()` of `xfuser/cli.py`
      ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197)) in the same order, with the functions of `cli.py`:
      `_launcher_parser().parse_args()`, `extract_torchrun_args()`, `_shortened_launcher_flag()`, and
      `get_nproc_per_node()` if no argument sets `--nproc_per_node`
      ([spec_update.md](../../spec_update.md) `processes.md`: 9.3). A comment marks these lines as a copy of the
      order of the steps of `main()` ([spec_update.md](../../spec_update.md) `processes.md`: 9.4;
      [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.5.2). The launcher does not change `cli.py`
      (HL90; [spec_update.md](../../spec_update.md) `xdit_changes.md`: 6).
   9. **Errors of these steps.** Each one is a launcher failure (HL120; [spec_update.md](../../spec_update.md)
      `processes.md`: 9.6):
      1. a `SystemExit` of the parser, also with code 0 for `help: true` in `args`;
      2. a result of `_shortened_launcher_flag()` that is not `None`. `main()` calls `parser.error()` for it
         ([cli.py:186-189](../../../../xfuser/cli.py#L186-L189)); the function itself only returns the value;
      3. a `ValueError` of `get_nproc_per_node()`. `main()` calls `sys.exit()` for it
         ([cli.py:192-196](../../../../xfuser/cli.py#L192-L196)).
   10. **Checks of the harness (HL120).** N is `int()` of the last value of `--nproc_per_node`, and N is at least 1.
       A value that `int()` rejects, for example `auto`, `gpu`, `cpu` or `xpu`, is an error. `int()` of the value of
       `--nnodes` is 1, and `int()` of the value of `--node_rank` is 0
       ([spec_update.md](../../spec_update.md) `processes.md`: 9.5).
   11. **Results.** The torchrun options as `main()` gives them
       ([cli.py:206-210](../../../../xfuser/cli.py#L206-L210)), N, and the runner flags. When no argument sets
       `--master_port`, torchrun gets the default port 29500 of `xdit`
       ([spec_update.md](../../spec_update.md) `processes.md`: 21).
   12. **Rank input.** The launcher builds the `RankInput` (Step 14) from its input and the runner flags, serializes
       it with `RankInput.to_json()`, and gets the torchrun command from the builder of Step 29
       ([instance_a.md](../instance_a.md) sections 2.2.1-2.2.3; [spec_update.md](../../spec_update.md)
       `processes.md`: 11, 12). An exception of a check of `RankInput` (the location of E13.6 gives the types) is an
       error of this step, with the result that the location of E52.1 gives for a failed check of the launcher
       input.
   13. **Size check.** The launcher fails when the UTF-8 encoding of the `$`-escaped rank input has
       `os.sysconf("SC_PAGE_SIZE") * 32` bytes or more ([instance_a.md](../instance_a.md) section 2.2.2;
       [spec_update.md](../../spec_update.md) `processes.md`: 18).
   14. **N of A and B.** IB10 and HL120 require the same N for A and B. The location of E32.5 says where the check
       is. If it gives the check to the launcher of B, this step compares N with the `world_size` of rank 0 of A,
       read with the reader of Step 37, and a difference is a launcher failure
       ([spec_update.md](../../spec_update.md) `processes.md`: 19).
   15. Implementation need: the functions of this step get the instance, `config_dir`, the xDiT settings and the
       environment mapping as arguments. Rationale: the unit tests then need no launcher process and no transport
       of E52.1.
   16. Not in this step: the decode of the launcher input, the start of torchrun and the import path of the ranks
       (Step 58; E01.1); the torchrun argv, the `$` escape and the printed command (Step 29).
7. **Estimated production code lines.** About 125.
8. **Required tests.**
   1. The environment checks ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 18):
      `PYTHONOPTIMIZE` unset, empty and `0` pass, and `1` and `abc` fail; `PET_VIRTUAL_LOCAL_RANK` and
      `PET_MAX_RESTARTS` with `0` pass, and `1`, an empty value and `abc` fail; `TORCH_FORCE_WEIGHTS_ONLY_LOAD` with
      `1`, `Y`, `yes` and `TRUE` fails, and `0` and an empty value pass. Each message names its variable.
   2. TD130: each variable is set when it is not defined and kept when it is defined, for A and for B; A does not
      set `PYTORCH_ALLOC_CONF`. The test gives its own environment mapping, because
      [conftest.py](../../../conftest.py) sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION` for the pytest process.
   3. Rank logs that exist: `A_rank_0.jsonl`, `A_rank_01.jsonl` and `A_rank_x.jsonl` stop A; the rank logs of B and
      the data files of A do not stop A; a `config_dir` whose path has the characters `[` and `]`.
   4. The steps of HL120 ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 13): `nproc_per_node` in
      `args` together with `num_gpus` (the value in `args` wins); `nproc_per_node: auto`; `nnodes: 2`;
      `node_rank: 1`; a shortened option, for example `nnode`; a flag error; `help: true`; N from
      `get_nproc_per_node()` when no argument sets it; a `ValueError` of `get_nproc_per_node()`.
   5. The torchrun options with their defaults, and `master_port` from `args`.
   6. The size check: a rank input one byte below the limit passes, and one at the limit fails; an input whose `$`
      characters cross the limit only after the escape fails.
   7. If item 6.14 applies: equal N passes, and a different N fails.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_preflight.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: the answers of Q55.1 and Q55.2 are in item 5 and in the code; the check of item 6.5 uses the glob
      pattern, unless the location of E52.5 says otherwise; the copy of the order of `main()` has its mark; the
      three error kinds of item 6.9 are launcher failures; `RankInput.to_json()` stays without the escape; no second
      flag builder exists outside `harness/ci_shared.py`.

## Step 56: Deadline monitor (TD100, RL70)

1. **Type and goal.** `code`. Implement the decision that tells, from the records of the N rank logs and the
   current time, if a rank missed a deadline of TD100, and which one.
2. **Prerequisites.** Steps 02 (`rank_log_name()`), 36 (E36.1, E36.2, E36.3, E36.5), 37 (tail and record model),
   52 (E52.2, E52.8, E52.9, Q56.1, Q56.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/deadline_monitor.py` (suggested).
   2. `<harness tests>/test_deadline_monitor.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD100, TD110, TD120.2.1, RL10, RL20, RL70, RL125, RL130,
      HLS16, HL120).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 6;
      [instance_a.md](../instance_a.md) sections 2.1.2, 2.5.2, 2.5.4, 5.6.5, 5.7, 6, 7 (paragraph "Deadlines"), 8.1
      and 8.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 3, 14, 15, 20, 23, 25).
   4. The locations of E52.2, E52.8 and E52.9 in the table of Step 52, and of E36.1, E36.2, E36.3 and E36.5 in the
      table of Step 36.
   5. Design basis: [processes.md](../processes.md) section 4.1.
5. **Answers to single-step questions.**
   1. Q56.1: not answered (asked in Step 52).
   2. Q56.2: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **One reader.** The monitor gets the records of each rank log from the tail of Step 37 and the state of a rank
      log from the record model of Step 37: the last `phase=` record with its timestamp, the latest
      `duration_excluded`, the open calls (HLS16.1) with the timestamp of the record that opened each, the timestamp
      of the last record, and `finished=true`. The step has no parser, no list of statuses and no list of classes of
      its own ([plan.md](../plan.md) section 2.5; [index.md](../index.md) section 2.1.6). The tail gives only lines
      that end with `\n` ([spec_update.md](../../spec_update.md) `processes.md`: 15).
   2. **Ranks.** The monitor checks the ranks 0 to N-1, with N from the launcher. It does not infer the ranks from
      the files that exist (HL120).
   3. **Deadlines of a rank.** [instance_a.md](../instance_a.md) section 2.1.2 gives the deadline of each phase:
      1. before the first `phase=` record, and in phase=initialization: `since_last_record` (TD100.4);
      2. phase=loading: `loading`; phase=after_run: `after_run`; phase=cleanup: `cleanup` (TD100.1, TD100.2);
      3. phase=run: `run`, and `call` for each open call;
      4. phase=replay: `call` for each open call, and `since_last_record` while the rank has no open call. The
         phase has no phase deadline ([instance_a.md](../instance_a.md) section 7, paragraph "Deadlines");
      5. after `finished=true`: `since_last_record` only (TD100; [spec_update.md](../../spec_update.md)
         `processes.md`: 14.4). Q56.2 can limit this rule.
   4. **Phase deadline.** It runs from the timestamp of the `phase=` record to the next `phase=` record or to
      `finished=true` (TD100). In phase=run, the duration is the current time minus the timestamp of the record
      `phase=run` minus the latest `duration_excluded` (RL70).
   5. **Call deadline.** It runs from the timestamp of ABOUT_TO_START, PRE_FIDELITY or PRE_REPLAY while the call is
      open (TD100.3, HLS16.1). Several calls of a rank can be open, because listed components can be nested
      (TD120.2.2); each has its own deadline. The monitor does not subtract `duration_excluded` from it (TD100.3:
      the deadline includes file operations; [spec_update.md](../../spec_update.md) `processes.md`: 23).
   6. **`since_last_record`.** It runs from the timestamp of the last record of the rank log. Before the rank
      creates its log, the instance start moment is that timestamp (TD100.4; Q56.1). It applies to the barrier at
      the end of phase=replay, because that barrier comes before the record `phase=cleanup`
      ([instance_a.md](../instance_a.md) section 8.1; [spec_update.md](../../spec_update.md) `processes.md`: 14.5),
      and to the steps of phase=replay outside an open call ([spec_update.md](../../spec_update.md) `processes.md`:
      25).
   7. **Barriers under a phase deadline.** A rank that waits in the barrier before `phase=after_run` is in
      phase=run, and a rank that waits in the barrier before `phase=replay` is in phase=after_run (RL80;
      [instance_a.md](../instance_a.md) section 6). The monitor needs no rule for them: the rules of items 6.3 and
      6.4 give this result.
   8. **Result.** The monitor returns no miss, or a miss that names the missed deadline of TD100 (TD120.2.1). The
      location of E52.9 gives the other content of the result and the rule for several misses in one read.
   9. **Time.** Record timestamps have a resolution of 1 second ([instance_a.md](../instance_a.md) section
      2.5.2.1), so a computed duration can be up to 1 second above the real one. The tests use deadlines that this
      does not affect.
   10. **NCCL.** The monitor has no rule for the 10-minute timeout of the NCCL process group, unless the location of
       E52.8 gives one. Such an end is a crash, not a missed deadline ([instance_a.md](../instance_a.md) section
       6.5.3).
   11. Implementation need: the monitor gets the current time as an argument or from a function that the caller
       gives. Rationale: the tests of the deadlines then run without a wait.
   12. The monitor gets the six deadline values of the instance as E52.2 defines them. It does not import
       `harness.Deadlines` (Step 63).
   13. Not in this step: the loop, the polling interval and the stop of the instance (Step 58); the HANGED records
       (Step 57).
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. Each phase deadline: `loading`, `run`, `after_run` and `cleanup`, each with a time just below and just above
      the limit.
   2. `run` with `duration_excluded`: a time above the limit that is below it after the subtraction gives no miss;
      the latest value counts.
   3. `call` in phase=run and in phase=replay (PRE_FIDELITY and PRE_REPLAY); two nested open calls where only the
      outer one or only the inner one is above the limit; a call above the limit of `call` in phase=run while `run`
      is below its limit; `duration_excluded` does not change the call deadline.
   4. `since_last_record`: before the rank log exists, with a rank log without a complete record (answer of Q56.1),
      before the first `phase=` record, in phase=initialization, between two calls of phase=replay, in the barrier
      at the end of phase=replay, and after `finished=true` (answer of Q56.2).
   5. No phase deadline in phase=replay; a phase deadline that ends at `finished=true`.
   6. A last line without `\n` is not a record until the rank completes it.
   7. One rank above a limit while the other ranks are below their limits; the result names the deadline.
   8. The other content of the result, and the result of several missed deadlines in one read, as the location of
      E52.9 defines them.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_deadline_monitor.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: the answers of Q56.1 and Q56.2 are in item 5 and in the code; the module has no JSON parse and no
      status table; each rule of item 6.3 has a test; the tests use no sleep.

## Step 57: Post-instance log processor (RL10, TD120, TD125, TD150)

1. **Type and goal.** `code`. Implement what the launcher does with the rank logs after the instance ends: the
   check of the world sizes, the creation of missing rank logs, the `started=false` records, the records of TD120,
   the check of TD125, and after B the deletion of TD150.
2. **Prerequisites.** Steps 02 (`rank_log_name()`), 13 (E13.1, E13.2, E13.4: the keys, the value types and the
   field `warnings` of the records that this step makes), 15 (the tests make rank logs with the writer), 36
   (E36.1-E36.5), 37 (reader, record model and append helper), 52 (E52.3, E52.5, E52.9, Q57.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/post_run.py` (suggested).
   2. `<harness tests>/test_post_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, RL10, RL30, RL40, RL120, RL125, RL130, TD120,
      TD125, TD140, TD150, HLS15, HLS16, HLS17 rows 16, 17, 21, 22, 24 and 25, HLS30).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.3; [instance_a.md](../instance_a.md) sections
      2.7.4, 3.4.4, 5.8.3, 8.4, 8.5, 9.3 and 10.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 6, 10, 13, 14.1, 15; `statuses.md`: 9,
      12; `files.md`: 16, 17; `harness_tests.md (new file)`: 14, 15).
   4. The locations of E52.3, E52.5 and E52.9 in the table of Step 52, of E36.1-E36.5 in the table of Step 36, and
      of E13.1, E13.2 and E13.4 in the table of Step 13.
5. **Answers to single-step questions.**
   1. Q57.1: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **One model.** The step reads the rank logs with the reader of Step 37, takes the class of each call (open,
      pending, settled; HLS16) and the case-level and instance-level statuses from the record model of Step 37, and
      writes each record with the append helper of Step 37. The step has no parser, no table of statuses and no
      writer of its own ([plan.md](../plan.md) section 2.5). The launcher only appends to a rank log (RL10).
   2. **Start condition.** The caller (Step 58) starts this step only when the instance ended as E52.3 defines.
      The step gets: `config_dir`, the instance, N, the cases, and the way the instance ended (the exit status of
      torchrun, or the missed deadline for which the launcher stopped the instance).
   3. **Ranks.** The step works on the rank logs of the ranks 0 to N-1 and does not infer the ranks from the files
      that exist (HL120, RL10).
   4. **World sizes (RL10).** The `world_size` value of each `started=true` record is equal to N. A different value
      is a harness defect, and the launcher exits with a nonzero code (TD140). The location of E52.5 says which of
      the next items still run after this defect.
   5. **Missing rank logs and `started=false` (RL10).** The step creates the rank log of each rank 0 to N-1 that
      does not exist. Then it appends `started=false world_size=<N>` to each rank log without a `started=true`
      record. If the last line of a rank log has no `\n`, the records of the launcher start on a separate line
      ([spec_update.md](../../spec_update.md) `processes.md`: 15); the append helper of Step 37 does this (E36.4).
      TD120 applies to a created log as to a log without case records.
   6. **TD120.** The step never appends a status to a call that is not open. It applies one of these rules:
      1. **Unsupported instance (TD120.1).** At least one rank log has the instance-level `status=UNSUPPORTED`. The
         step appends `status=UNSUPPORTED case=<case_id> reason=<reason>` for each case to each of the N rank logs,
         and nothing else. If the rank logs have different reasons, the reason of the lowest rank number counts
         ([instance_a.md](../instance_a.md) section 3.4.4; [spec_update.md](../../spec_update.md) `processes.md`:
         13).
      2. **Normal end (TD120.3).** Each of the N rank logs has `finished=true`. The step appends nothing, also when
         torchrun has a nonzero exit status, and also when the launcher killed a rank after `finished=true`
         ([instance_a.md](../instance_a.md) section 8.5; [spec_update.md](../../spec_update.md) `processes.md`:
         14.1).
      3. **Crash or hang (TD120.2).** Every other end. X is HANGED if the launcher stopped the instance for a missed
         deadline, and CRASHED otherwise. To each of the N rank logs the step appends these records. TD120.2 gives
         no order for them; item 6.12 gives the order of this step:
         1. the instance-level record `status=X reason=<why>` (content: E52.9);
         2. `status=X case=<case_id> call=<call_id>` for each open call of that rank log (HLS16.1), also for nested
            open calls;
         3. `status=FAILED_TO_START case=<case_id>` for each case that, in that rank log, (a) has no NOT_REACHED and
            no UNRESOLVABLE_PATH record, (b) has no call with CRASHED or HANGED, with the records of item 2
            included, and (c) has no call record, or has at least one pending call (HLS16.3). CASE_CALLS_MISMATCH is
            a call-level status and does not count for condition (a)
            ([spec_update.md](../../spec_update.md) `processes.md`: 10).
   7. **Classes depend on the instance.** In A, the statuses of the fidelity check settle a call. In B, they leave
      it pending (HLS16.2, HLS16.3). The step gives the instance to the record model.
   8. **TD125.** After item 6, each case has at least one record in each of the N rank logs. A case without a record
      in a rank log is a harness defect. The location of E52.5 gives its result.
   9. **TD150, for B only.** For each call on each rank of B that has a DUMPED record, the step deletes the files of
      the field `files=` of that record, joined with `config_dir`, after every kind of end. A file that does not
      exist is the normal case (RL120). The step does not delete the file of the field `file=` of a REPLAYED record
      and no file of A ([instance_a.md](../instance_a.md) sections 5.8.3 and 9.3). Q57.1 gives the rule for another
      error.
   10. **Order.** RL10, then TD120, then TD125, then TD150 ([index.md](../index.md) section 4.4.3).
   11. **Cleanup phase.** After a crash or a hang in phase=cleanup, the rules of item 6.3 give only the
       instance-level record, and a call-level record only for a call that an exception that is not an `Exception`
       left open ([instance_a.md](../instance_a.md) section 8.4; [spec_update.md](../../spec_update.md)
       `statuses.md`: 9). The step needs no rule for the phase.
   12. Implementation need: the step appends the records of item 6.6.3 in the order 1, 2, 3 of that item, and the
       records of the cases of item 6 in the order of the cases of the launcher input. Rationale: the tests compare
       complete rank logs, and the instance-level record is the reason for the call-level and case-level records
       (HLS17 rows 24 and 25).
   13. Not in this step: the decision that the instance ended, the stop of the processes and the exit code
       (Step 58); the texts of the reasons (Steps 56 and 58 with E52.9).
7. **Estimated production code lines.** About 120.
8. **Required tests.** The tests build rank logs with the writer of Step 15 and the append helper of Step 37.
   1. RL10: a `world_size` that differs from N is a defect; a missing rank log is created with `started=false
      world_size=<N>`; a rank log without `started=true` gets the record; a last line without `\n` stays, and the
      records of the launcher start on a separate line and are readable with the reader of Step 37.
   2. TD120.1: one rank with UNSUPPORTED; two ranks with different reasons (the reason of the lowest rank counts);
      each case in each of the N rank logs, also in a created one; no other record.
   3. TD120.3: all `finished=true` with a nonzero exit status and with a kill after `finished=true`: no record.
   4. TD120.2, for CRASHED and for HANGED: one open call and two nested open calls get X; a case with a DUMPED call
      gets FAILED_TO_START in A and in B; a case with FIDELITY_PASSED gets it in B and not in A; a case with
      CASE_CALLS_MISMATCH and a pending call gets it; a case with NOT_REACHED or UNRESOLVABLE_PATH does not; a case
      with a call that got X does not; a case without a record gets it; settled calls (REPLAYED,
      CALL_A_NOT_APPROPRIATE, CALL_A_NOT_FOUND, CALL_EXCEPTION, the call-level UNSUPPORTED) keep their status.
   5. [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 14): in B, a crash before the fidelity
      check of a call that later gets CALL_A_NOT_APPROPRIATE gives FAILED_TO_START to its case when no call of the case
      has CRASHED or HANGED.
   6. [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 15): a crash and a hang in
      phase=cleanup give only the instance-level record; with an open ABOUT_TO_START call, that call also gets X.
   7. TD125: a case without a record in one rank log is a defect, with the result that the location of E52.5
      defines.
   8. TD150: the files of the DUMPED records of B are deleted after a normal end, a crash and a hang; a file that
      the rank deleted gives no error; the file of `file=` of REPLAYED and the files of A stay; the answer of Q57.1.
   9. The appended records follow the record format of Step 13 and pass the HLS30 rules.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_post_run.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: the answer of Q57.1 is in item 5 and in the code; the module has no parser and no status table; the
      conditions (a), (b) and (c) of TD120.2.3 are exact; no record goes to a call that is not open; TD150 deletes
      only files of DUMPED records of B; the behavior after a defect follows the location of E52.5.

## Step 58: Launcher entrypoint

1. **Type and goal.** `code`. Implement the launcher process of one instance: it uses Steps 54-57 to check the
   input, start torchrun, enforce the deadlines, stop the instance, process the rank logs, and report its own
   failures (TD110, TD140).
2. **Prerequisites.** Steps 01 (E01.1), 13 (E13.3, E13.5), 15 (the mock ranks of the tests write rank logs), 23
   (E23.6), 29, 52 (E52.1-E52.9), 53, 54, 55, 56, 57. The step does not need the rank program (Steps 21-28 and
   33-39): its tests replace torchrun.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher.py` (design basis: [processes.md](../processes.md) section 1.3,
      `python -m harness.launcher`).
   2. `<harness tests>/test_launcher.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL130, TD100, TD110, TD120, TD125, TD130, TD140,
      TD150, RL10, RL130).
   2. Up-to-date specification: [index.md](../index.md) sections 3.2.4 and 4.4;
      [instance_a.md](../instance_a.md) sections 2.1.1, 2.2.1, 2.7.4 and 8.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 11-14, 22; `pytest_integration.md`:
      10; `prototype_changes.md`: 4, 5).
   4. The locations of E52.1-E52.9 in the table of Step 52, of E01.1 in the table of Step 01, of E13.3 and E13.5 in
      the table of Step 13, and of E23.6 in the table of Step 23.
   5. Design basis: [processes.md](../processes.md) sections 1.2-1.4, 2, 3.2 and 4;
      [prototype_changes.md](../prototype_changes.md) sections 2.1 and 2.3.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Sequence** ([index.md](../index.md) section 4.4):
      1. decode the launcher input (E52.1, E52.2; the strictness of the decode follows E13.5, and `ensure_ascii`
         follows E13.3);
      2. run the checks and steps of Step 55;
      3. print the torchrun command ([spec_update.md](../../spec_update.md) `processes.md`: 11; the text comes from
         Step 29, in the form of E23.6);
      4. start torchrun with N ranks as a child process ([processes.md](../processes.md) section 4.1), with
         `/dev/null` as stdin of the ranks (section 3.2) and with the import path that E01.1 defines for the ranks;
      5. until torchrun ends: read the rank logs and ask the monitor of Step 56, with the interval of E52.6
         (TD110);
      6. on a missed deadline: print the warning message (TD110; E52.9) and stop the instance and all its
         descendant processes (E52.3, E52.4);
      7. when the instance ended as E52.3 defines: run Step 57 with N, the cases and the way the instance ended;
      8. exit.
   2. **Way the instance ended.** A missed deadline for which the launcher stopped the instance gives HANGED with a
      reason that names the deadline. Every other end gives the exit code or the signal of torchrun as the reason of
      a possible CRASHED (TD120.2.1; E52.9). Step 57 decides from the rank logs if the end is a normal end
      (TD120.3) or an UNSUPPORTED instance (TD120.1).
   3. **After `finished=true`.** The loop of item 6.1.5 runs until torchrun ends. Thus a rank that does not exit
      after `finished=true` is stopped after the deadline of TD100.4, and the end is still a normal end when all N
      rank logs have `finished=true` ([spec_update.md](../../spec_update.md) `processes.md`: 14.1, 14.2).
   4. **Exit code (TD140).** The launcher exits with 0 when it worked, also after a crash, a hang or an UNSUPPORTED
      instance. It exits with a nonzero code for an error of Step 55 and for a world-size defect of RL10. The
      location of E52.5 gives the other cases.
   5. **Reason.** For a nonzero exit, the launcher prints the reason to stderr (TD140) and gives it to the channel
      of E52.7.
   6. **Environment.** The launcher sets the variables of TD130 for itself, so torchrun and the ranks inherit them.
   7. **Stop of the instance.** The launcher uses the interface that E52.3 defines (code of Step 54, if E52.3 puts
      it into `terminal.py`). The guarantees for the child processes are not weaker than those of the prototype
      (HL130).
   8. Implementation need: the tests replace the start of torchrun with a script that writes rank logs as ranks do.
      The code has a seam for this that the command line of the launcher does not offer. Rationale: the command of
      [spec_update.md](../../spec_update.md) (`processes.md`: 11) stays the only command that the launcher process
      starts for a user.
   9. Not in this step: the rank program; the call of the launcher by the configuration fixture and the header line
      (Step 76); the tests with the real torchrun and the fake runner (Steps 59 and 60).
   10. **Defaults of the deadlines.** If the location of E52.2 gives the launcher the replacement of a `None`
       deadline, this step holds the table of the twelve defaults of [test_definition.md](../test_definition.md)
       section 6.1 and applies it in the decode of item 6.1.1. Otherwise Step 63 holds the table, and this step
       requires six values.
7. **Estimated production code lines.** About 140, and about 15 more if item 6.10 gives this step the table.
8. **Required tests.** Each test runs the launcher with mock ranks in place of torchrun.
   1. Normal end: exit 0, and no record of the launcher.
   2. Crash: a mock that exits with a nonzero status without `finished=true`, and one that a signal kills: exit 0,
      the instance-level CRASHED has the exit code or the signal, and a case without a record gets FAILED_TO_START
      (TD120.2.3).
   3. Hang: the warning message, the stop of the mock with a grandchild and with a process that ignores SIGTERM
      (SIGKILL after the grace period), HANGED with the name of the deadline, exit 0, and no process of the instance
      left.
   4. A mock that writes `finished=true` in all rank logs and does not exit: the launcher stops it after
      `since_last_record`, appends nothing, and exits with 0.
   5. A mock rank that writes the instance-level UNSUPPORTED: the records of TD120.1, and exit 0.
   6. Nonzero exits with the reason on stderr and on the channel of E52.7: an error of Step 55, a rank log that
      exists, and a world-size defect. For a TD125 defect, a torchrun that cannot start and a failure after
      torchrun started: the result that the location of E52.5 defines.
   7. The printed command.
   8. The invariant of E52.3: a mock rank that stays alive after its parent ends does not write after the launcher
      started Step 57.
   9. TD130 through the process: when the environment of the launcher does not define the variables, the mock ranks
      of A get `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` and no `PYTORCH_ALLOC_CONF`, and the mock ranks of B get both
      variables; a value that the environment of the launcher defines reaches the mock ranks without a change. The
      test removes `HSA_DISABLE_COREDUMP_ON_EXCEPTION` from the environment that it gives to the launcher, because
      [conftest.py](../../../conftest.py) sets the variable for the pytest process.
   10. If item 6.10 gives this step the table of the defaults: the twelve values of
       [test_definition.md](../test_definition.md) section 6.1, and a `None` deadline of A and of B gets its default.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: each behavior of E52.1-E52.9 follows its location; exit 0 for normal, crashed, hanged and
      unsupported instances, and a nonzero exit only for the cases of TD140 and E52.5; the module has no parser of
      rank logs and no status table; the tests leave no process behind.

## Step 59: Launcher tests: crash, hang, deadline, barriers

1. **Type and goal.** `test`. Test the launcher with the real torchrun, 2 `gloo` ranks on CPU and the fake runner:
   the rank logs after a crash, a hang and a missed deadline in each phase, and the effect of the barriers on the
   deadlines (HL140).
2. **Prerequisites.** Steps 01 (E01.2), 17 (E17.8), 28, 33, 39, 43, 46 (E46.1, E46.2, E46.4, E46.5), 47, 52
   (E52.1-E52.6, E52.8, E52.9), 58.
3. **Target files.**
   1. `<harness tests>/test_launcher_crash_hang.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL50, HL140, HLS16, HLS17, IA80, RL10, RL65, RL80, RL90,
      RL100, RL120, RL125, RL130, TD100-TD150).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.1.2, 2.7, 2.8, 5.6, 6, 7 (paragraph
      "Deadlines"), 7.3 and 8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 10, 13-15, 20, 23, 25; `statuses.md`:
      9; `harness_tests.md (new file)`: 2, 3, 14, 15, 16, 23, 24.1).
   4. The locations of E46.1, E46.2, E46.4 and E46.5 in the table of Step 46, of E52.1-E52.6, E52.8 and E52.9 in
      the table of Step 52, of E17.8 in the table of Step 17, and of E01.2 in the table of Step 01. E46.4 gives the
      number of the cases and the calls of the test configurations (item 6.2) and the components without a
      collective of `torch.distributed` (item 6.10).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. Each test starts the launcher process (Step 58) as E52.3 defines, with a launcher input of E52.1, short
      deadlines, the short grace period and polling interval that E52.4 and E52.6 give to the tests, and the fake
      runner through `XDITTEST_RUNNER_FACTORY`. The fault injection of Step 47 makes the fault, and the control of
      the fault reaches the ranks through the launcher as the location of E46.1 says (E46.1.1.6). The tests
      run on CPU (HL140; [instance_a.md](../instance_a.md) section 2.8).
   2. Each scenario uses a configuration with more than one case and checks the records of every case in each of the
      N rank logs (HL140: "for all cases of the configuration"). The faulty rank is not only rank 0 (HL140: "random
      rank"); the location of E46.1 says how a test selects the rank and how a failed test runs again with the same
      rank (E46.1.1.5).
   3. Each scenario checks: the exit code 0 of the launcher (TD140); the instance-level record with its reason
      (E52.9); the call-level and case-level records of TD120; that each case has a record in each rank log
      (TD125); that settled calls keep their status; and that no process of the instance is left (TD110, HL130).
   4. **Baseline.** A, then B, without a fault: exit 0, no record of the launcher (TD120.3), no file of a DUMPED
      record of B left after B, and the files of `file=` of the REPLAYED records present (TD150, RL120;
      [instance_a.md](../instance_a.md) sections 5.8.3 and 9.3).
   5. **Crash** (a rank that ends early) and **hang** (a rank that waits), each at least in: phase=initialization,
      phase=loading, phase=run inside a call and inside nested calls, phase=after_run, phase=replay inside a
      fidelity check and in B inside a replay of the inputs of A, and phase=cleanup. A hang gives HANGED, and its
      reason names the deadline of the phase or `call` or `since_last_record` ([instance_a.md](../instance_a.md)
      section 2.1.2). Rationale for the list of the phases: the reason of HANGED names a different deadline in each
      of them (TD120.2.1), and the open calls differ. The location of E46.2 can change the list.
   6. **Barriers** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 23): a rank that ends
      `runner.run()` later than the deadline `after_run` after the other rank does not end the instance as a hang
      (RL80); a rank that ends phase=after_run early waits in the barrier before `phase=replay` and misses no
      deadline (RL80, RL90).
   7. **Cleanup** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 15): a crash and a hang in
      phase=cleanup give only the instance-level record, also when the rank that crashes is the first to pass the
      barrier at the end of phase=replay and another rank is the last to log its last status of phase=replay. With
      the fault of Step 47 that leaves a call open with ABOUT_TO_START as its last status (code of the pipeline
      catches an exception that is not an `Exception`; [instance_a.md](../instance_a.md) section 8.4.2), the
      crash and the hang in phase=cleanup also give the call-level CRASHED or HANGED to that call (TD120.2.2).
   8. **CALL_A_NOT_APPROPRIATE** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 14): with a call
      that a rank of A did not dump, and with a call that has CASE_CALLS_MISMATCH in A, a crash in phase=replay of B
      before the fidelity check of that call gives FAILED_TO_START to its case when no call of the case has CRASHED or
      HANGED; a call that already has CALL_A_NOT_APPROPRIATE stays settled.
   9. **After `finished=true`:** a rank that does not exit is stopped after `since_last_record`, and the instance
      ended normally (TD120.3).
   10. **Lock step.** A hang of one rank in a replay: the other rank waits, the deadline ends the instance as
       HANGED, and the cases with pending calls get FAILED_TO_START (RL100, limitation of version 1).
   11. No test expects HANGED for a wait above 10 minutes in an NCCL collective (E52.8). The tests use `gloo`.
   12. The master address and the master port of each test follow the location of E17.8. Without an `args` key
       `master_port`, torchrun gets the default port 29500 ([spec_update.md](../../spec_update.md) `processes.md`:
       21).
   13. The tests start `gloo` ranks. If they get the marker `gloo` follows the location of E01.2 (E01.2.1.6), and how a
       run of the CPU tests of the harness selects them follows the location of E46.5. The list of
       the tests of this step follows the location of E46.2.
   14. Not in this step: the pytest outcomes of these scenarios (Step 79); the failure paths of the rank program
       without the launcher (Steps 48 and 49); the unit tests of the rules (Steps 56 and 57).
7. **Estimated production code lines.** 0 (test code; about 300 to 400 test lines).
8. **Required tests.** The scenarios of items 6.4-6.10, with the checks of items 6.2 and 6.3.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_crash_hang.py`, from the directory and with the
      import mechanism of E01.1.
   2. Checklist: each scenario checks every case in each rank log; the expected records come from TD120 and HLS17,
      not from a copy of the code of Step 57; the faulty rank varies; the tests run on CPU and leave no process
      behind; the deadlines are short, and the time of the file is reported to the user.

## Step 60: Launcher tests: environment guards, `$` round trip, unsupported

1. **Type and goal.** `test`. Test, through the launcher process and the real torchrun on CPU, the launcher
   failures before torchrun starts, the transport of `$` characters to the ranks, and the UNSUPPORTED instance
   (HL140).
2. **Prerequisites.** Steps 01 (E01.2), 17 (E17.8), 22, 28, 33, 34, 43, 46 (E46.2, E46.5), 52 (E52.1, E52.5,
   E52.7), 55, 58.
   The scenarios of this step need no fault of the fake runner, so the step does not need Step 47 and E46.1. The
   step uses the support checks only through the code of Step 43, and it compares the reason of the launcher
   records with the reason of the rank records, so it names no entity of Step 42.
3. **Target files.**
   1. `<harness tests>/test_launcher_guards.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL140, RL10, RL40, TD90, TD120.1, TD125, TD140,
      TD200, IB80).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.1; [instance_a.md](../instance_a.md) sections
      2.2.2, 2.2.6, 2.5.1, 3.2.1, 3.3.3.1, 3.4 and 7.4.5; [test_definition.md](../test_definition.md) section
      3.2.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 9, 11, 13, 16-18, 22, 24;
      `unsupported.md`: 2, 6, 8; `harness_tests.md (new file)`: 12, 13, 18, 19).
   4. Facts: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md).
   5. The locations of E52.1, E52.5 and E52.7 in the table of Step 52, of E46.2 and E46.5 in the table of Step 46,
      of E17.8 in the table of Step 17, and of E01.2 in the table of Step 01.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Environment guards.** For each of `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS` and
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD`, one value that fails: the launcher exits with a nonzero code, the reason on
      the channel of E52.7 names the variable, and `config_dir` has no rank log, so torchrun did not start
      ([index.md](../index.md) section 4.4.1). The tables of values are in the tests of Step 55.
   2. **Arguments.** `help: true` and one flag error: a nonzero exit with the reason, and no rank log
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 13).
   3. **Rank logs that exist.** A rank log of the instance in `config_dir`: a nonzero exit, the file without a
      change, and no other rank log ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
   4. **`$` round trip.** An `args` value with `$`, `$$`, `$local_rank` and `${local_rank}`: the record `flags=` of
      each rank ([instance_a.md](../instance_a.md) section 3.2.1) has the same text as the runner flags of the
      launcher ([instance_a.md](../instance_a.md) section 2.2.2; [spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 12).
   5. **Size.** A rank input above `MAX_ARG_STRLEN`: a nonzero exit, and no rank log
      ([spec_update.md](../../spec_update.md) `processes.md`: 18).
   6. **UNSUPPORTED instance.** A forced setting spelled with `-` in place of `_`, an abbreviation of the flag of a
      forced setting, `profile: true`, and in B the `args` key `cross-attention-backend`
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12, 19;
      [test_definition.md](../test_definition.md) section 3.2.4). Each gives: the instance-level UNSUPPORTED of the
      ranks, `status=UNSUPPORTED case=<case_id>` with the same reason for each case in each of the N rank logs, no other
      record of the launcher, and exit 0 (TD120.1, TD140).
   7. **Runner factory.** The record `runner_factory=` of each rank has the value of `XDITTEST_RUNNER_FACTORY` of
      the test ([spec_update.md](../../spec_update.md) `processes.md`: 16).
   8. The tests run on CPU (HL140). The master address and the master port of each test follow the location of
      E17.8. If the tests that start `gloo` ranks get the marker `gloo` follows the location of E01.2 (E01.2.1.6), and
      how a run of the CPU tests of the harness selects them follows the location of E46.5. The list of
      the tests of this step follows the location of E46.2.
   9. Not in this step: the value tables of the checks (Step 55); the support checks of a rank without the launcher
      (Steps 43, 48 and 49); the PM10 error of the pytest side (Steps 77-79).
7. **Estimated production code lines.** 0 (test code; about 150 to 250 test lines).
8. **Required tests.** The scenarios of items 6.1-6.7.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_guards.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: each launcher failure has a nonzero exit, its reason, and no rank log from the run; the `$` test
      goes through the real torchrun; the UNSUPPORTED scenarios check each case in each rank log; the tests run on
      CPU and leave no process behind.

## Step 61: Milestone M3: the launcher runs A, then B, on Wan2.2

1. **Type and goal.** `milestone`. Show that the launcher (Step 58) runs instance A and then instance B of the real
   model, without pytest, and leaves the rank logs and data files that the requirements define.
2. **Prerequisites.** Steps 41 (M2), 51, 52 (Q61.1-Q61.5, E52.1-E52.4, E52.8), 54, 58, 59, 60. Step 01 (E01.4), if
   the answer of Q61.1 gives M3 a driver file.
3. **What runs.**
   1. The configuration `wan2_2.default.gfx950` ([index.md](../index.md) section 2.2.3) with the override
      `num_inference_steps: 5`, on 8 GPUs, with the cases of M1 and M2 unless the answer of Q61.1 says otherwise.
   2. The launcher of A, and then the launcher of B for the same cases if at least one call on a rank of A has
      DUMPED (TD115). The answers of Q61.1-Q61.3 say which code builds the launcher inputs, starts the launchers and
      applies TD115.
   3. A data directory without rank logs of the configuration, because the launcher fails when a rank log of its
      instance exists (RL10).
   4. No pytest and no configuration fixture.
4. **Permission and command rules.**
   1. Each run needs the permission of the user and uses `/opt/brr/brr run --gpus 8 -- <command>`
      ([plan.md](../plan.md) section 3.5.1).
   2. The command has a plain outer time limit (answer of Q61.5). Reason: the deadlines of the launcher are under
      test in this step.
   3. If a run shows that xDiT source code must change, the agent stops and asks the user (HL90; Step 51).
5. **Success criteria.**
   1. The launcher of A exits with 0 (TD140). Each of the 8 rank logs of A has `finished=true`, the results of M1
      (Step 31), and no record of the launcher (TD120.3).
   2. The launcher of B starts (TD115) and exits with 0. Each of the 8 rank logs of B has `finished=true`, the
      results of M2 (Step 41), and no record of the launcher.
   3. After B, no file of a DUMPED record of B is left, and the files of `file=` of the REPLAYED records exist
      (RL120, TD150).
   4. The world sizes of A and B are 8 (RL10, HL120).
   5. No process of the instances is left after each launcher (TD110, HL130).
   6. The output of the ranks is visible while they run (HL130), if the answer of Q61.2 starts the launcher through
      `run_in_pty()`.
   7. If the answer of Q61.4 adds a run with a fault: the criteria of that answer.
6. **What to record and where.**
   1. In the facts database ([_facts/](../_facts/), by its `_rules.md`), where other sessions can reuse the result:
      the durations of the phases of A and B against the defaults of TD100; if a rank waited longer than 10 minutes
      in a barrier and how the instance ended (E52.8); the time that the GPU processes need to end after SIGTERM, if
      a run shows it (E52.4); the size of the rank input against `MAX_ARG_STRLEN`.
   2. In the report to the user: the commands, the exit codes, and each difference from item 5.
7. **What to do on failure.**
   1. A failure of the harness code: report the evidence to the user, and correct the code in the step that owns it,
      with its tests. Then repeat the run with a permission for that run.
   2. A result that contradicts a requirement, the specification or a location of Step 52: stop and report the
      problem with a suggestion and all its effects ([plan.md](../plan.md) section 3.4). The user decides.
   3. A need for an xDiT change: stop and ask the user (HL90).
   4. An end as CRASHED after a wait above 10 minutes in a barrier: handle it as the location of E52.8 says, and
      record it as item 6.1 says.
8. **Answers to single-step questions.**
   1. Q61.1: not answered (asked in Step 52).
   2. Q61.2: not answered (asked in Step 52).
   3. Q61.3: not answered (asked in Step 52).
   4. Q61.4: not answered (asked in Step 52).
   5. Q61.5: not answered (asked in Step 52).
