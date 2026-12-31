# Step 52: Specification gate: launcher contract

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `gate`. Get a complete definition of the launcher contract into the specification before a
   step codes it, and get the answers to the single-step questions of Steps 53-61.
2. **Prerequisites.** None. The gate can run before the code of Stages 1-3 ([plan_step_gate.md](../plan_step_gate.md): 3.3.6).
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
            command-line argument to `MAX_ARG_STRLEN` ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.2).
         2. The schema: the names and the JSON types of the fields, and the form of "the xDiT settings of the
            instance" (one object with the fields of an entry, or separate fields).
         3. The checks that the launcher does on its input, and the result of a failed check.
            instance_a_2_2.md: 2.2.4 gives only the checks of the rank input.
         4. The field for the polling interval, if E52.6.1.2 puts
            a value into the input.
         5. The command line of the launcher. [processes.md](../processes.md): 1.3 says
            "`python -m harness.launcher` with the instance name, the configuration and the absolute data directory".
            This list differs from the content list of [su_processes.md](../../su_processes.md): 12.
         6. Not asked here: the value of `ensure_ascii` for the text of the input, and if the decode rejects the
            literals `NaN`, `Infinity` and `-Infinity` and an object that has one key two times. E13.3.1.3
            and E13.5 (Step 13) hold these questions, and the launcher input follows their locations.
         7. Whether the launcher input uses the encoder of [files_new_1.md](../files_new_1.md): 1.4. The merged
            xDiT settings hold only values of the exact built-in types ([test_definition_3_1.md](../test_definition_3_1.md): 3.1.4.7), which this encoder
            accepts.
      2. Fixed by the sources:
         1. The content: the instance, `config_dir`, the xDiT settings of the instance, `expected_flags`,
            `expected_fields`, the selected cases, the deadlines, and in B the field `reference`
            (su_processes.md: 12).
         2. The xDiT settings go to the launcher as strict JSON (`allow_nan=False`, [requirements_HL.md](../requirements_HL.md): HL160, no float-string decoding;
            su_processes.md: 9.1). All fields of the merged xDiT settings hold
            only JSON types and finite floats (test_definition_3_1.md: 3.1.4).
         3. The launcher gets `num_gpus` absent, `None`, or a positive `int`
            (su_processes.md: 8; test_definition_3_1.md: 3.1.4.5).
         4. The configuration fixture makes `expected_flags`, `expected_fields` and `reference`, and the launcher
            builds the rank input from its own input (instance_a_2_2.md: 2.2.1;
            [su_pytest_integration.md](../../su_pytest_integration.md): 8).
         5. `config_dir` is the absolute path of the configuration directory, and the cases are the selected cases in
            the order of `components` (instance_a_2_2.md: 2.2.3).
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 55, 58, 59, 60, 61, 76.
      5. User decisions: strict JSON for the xDiT settings (su_processes.md: 9.1).
   2. **E52.2: the encoding and the defaults of the deadlines.**
      1. Undefined:
         1. The JSON form of the six deadlines: key names, unit and type. `datetime.timedelta` has no JSON form.
         2. Which side replaces a `None` field with the default of the instance: the pytest side before it builds the
            launcher input, or the launcher. The answer fixes the module that holds the table of the defaults.
            `harness.Deadlines` is code of Step 63, and M3 (Step 61) runs without pytest.
         3. The checks of the launcher on the values that it gets.
         4. The step that implements and tests the table of the twelve defaults of
            [test_definition_6.md](../test_definition_6.md): 6.1 (six deadlines, for A and for B). Candidates:
            Step 63, if the pytest side replaces `None`; Step 58, if the launcher replaces it. With the first
            answer, the code that the answer of Q61.1 names gives all six values to the launcher in M3.
      2. Fixed by the sources: the six fields `loading`, `run`, `after_run`, `cleanup`, `call` and `since_last_record`
         with separate defaults for A and B (test_definition_6.md: 6.1; [requirements_TD.md](../requirements_TD.md): TD100);
         `harness.Deadlines` is a frozen dataclass whose fields are a positive `datetime.timedelta` or `None`
         (test_definition_6.md: 6.2); `deadlines` gives the deadlines of A and `reference.deadlines` those of B (test_definition_6.md: 6.3); the
         decorator checks the types and positive values during collection (test_definition_6.md: 6.4).
      3. Candidate owning file: processes.md, or test_definition_6.md: 6 (candidate; the user decides).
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
         2. The owner of this invariant: the processing after the instance ([requirements_RL.md](../requirements_RL.md): RL10, TD120, TD125, TD150) starts only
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
            workers and SIGKILL after 30 seconds by default ([torchrun-signals-rank-cleanup.md](../_facts/torchrun-signals-rank-cleanup.md): facts 2-3, 5, 7-8, 10).
      2. Fixed by the sources:
         1. A missed deadline gives a warning message, and the launcher kills the instance and all its descendant
            processes (TD110).
         2. The harness has no weaker guarantees for the child processes and for the visibility of their console
            output than the prototype (HL130; [su_prototype_changes.md](../../su_prototype_changes.md): 5).
         3. Design basis: the configuration fixture starts each launcher through `run_in_pty()`, and the supervisor
            kills every leftover process at the end (processes.md: 1.2). The launcher is
            the parent of torchrun and enforces the deadlines (processes.md: 4.1). On a missed deadline, the launcher stops
            the process tree of torchrun with SIGTERM, then SIGKILL after the grace period, and then records the hang
            (processes.md: 4.5). `run_in_pty()` needs no stop handle ([prototype_changes.md](../prototype_changes.md):
            2.3.2).
         4. A rank that does not exit after `finished=true` is killed after the deadline of TD100.4
            (su_processes.md: 14.2).
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 54, 57, 58, 59, 61, 76.
      5. User decisions: none.
   4. **E52.4: the grace period.**
      1. Undefined:
         1. Answered by item: 3.4.5: the value. "30 seconds" is "Not confirmed" in processes.md: 4.6 and in
            prototype_changes.md: 2.9.2.
         2. Answered by item: 3.4.5: if one value serves the stop of the instance by the launcher (E52.3) and the cleanup of the supervisor
            (`grace_period` of `run_in_pty()`).
         3. Answered by item: 3.4.5: where the value lives: the constant `DEFAULT_GRACE_PERIOD` of `terminal.py`, an argument that the
            configuration fixture gives, or a field of the launcher input (E52.1). No field of `harness.Deadlines`
            (test_definition_6.md: 6.1) and no option of [requirements_PI.md](../requirements_PI.md): PI20 holds it.
         4. Answered by item: 3.4.5: the relation to the 30-second shutdown of torchrun (E52.3.1.6).
         5. How the tests of the harness in which a mock replaces torchrun get a short value: the hang scenarios of Step 58. A test with a process that ignores SIGTERM waits one full grace period.
            The tests that start torchrun (Step 59, and Step 79 through pytest) use the value of item: 3.4.5.
         6. What the configuration fixture does if `torchrun_grace_period()` raises `ValueError`. The launcher has not started then, so TD140 does not cover this error.
      2. Fixed by the sources: the order SIGTERM, then SIGKILL after the grace period (processes.md:
         4.5; [terminal.py:252-275](../../_prototypes/pytest_integration/terminal.py#L252-L275)); the default
         of the prototype is 5 seconds
         ([terminal.py:39](../../_prototypes/pytest_integration/terminal.py#L39-L39)).
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 54, 58, 59, 61, 76, 79.
      5. User decisions: the period between SIGTERM and SIGKILL is the grace period of [processes_new.md](../processes_new.md): 3 (40 seconds by default), for the stop of the instance by the
         launcher and for the cleanup of the supervisor (`grace_period` of `run_in_pty()`). `torchrun_grace_period()` returns it (processes_new.md: 3.3). The launcher calls it with the environment that it gives to torchrun. The configuration fixture calls it with the environment that it gives to the launcher, and passes the result as `grace_period`. The launcher input has no field for it. Rationale: torchrun waits 30 seconds by default
         after SIGTERM before it sends SIGKILL to its ranks. A shorter or equal period can kill torchrun first. Its ranks
         can then stay alive, and the invariant of item: 3.3.1.2 delays the processing of the rank logs until they end.
   5. **E52.5: the exit codes and the processing after a defect.**
      1. Undefined:
         1. The result of a TD125 defect. TD125 says only "It's a harness bug", and TD140 does not list it. A nonzero
            exit gives the outcome error to every case of the configuration ([requirements_PM.md](../requirements_PM.md): PM10).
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
            [requirements_appendix_a.md](../requirements_appendix_a.md): A says "Also the launcher's
            filter for rank logs (RL10)". RL10 gives the pattern `<instance_id>_rank_*.jsonl`, and so do
            [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1 and su_processes.md: 11.3, user decision. The function rejects names that the pattern matches, for example
            `A_rank_01.jsonl` and `A_rank_x.jsonl`. Which text changes? Step 55 uses the pattern.
      2. Fixed by the sources:
         1. The launcher exits with 0 when it worked. A nonzero exit means that the launcher failed, found rank logs
            of the instance before it started torchrun, or rejected the arguments of the instance. The launcher
            prints the reason to stderr (TD140).
         2. A `world_size` value that differs from N is a harness defect, and the launcher exits with a nonzero code
            (RL10).
         3. TD150 applies "no matter if B ended properly, or crashed, or hanged".
         4. The order RL10, TD120, TD125, TD150 ([index.md](../index.md): 4.4.3).
         5. After a crash, a hang or an UNSUPPORTED instance, the launcher exits with 0 when it wrote its records
            (TD140; processes.md: 2.3).
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 55, 57, 58, 59, 60.
      5. User decisions: the failures of the checks before torchrun are launcher failures
         (su_processes.md: 11.1, 11.3, 17-18, 24).
   6. **E52.6: the polling interval.**
      1. Undefined:
         1. The time between two reads of the rank logs. The launcher detects a missed deadline at most one interval
            late, plus the time that it needs to read and to process all rank logs ([files_new_4.md](../files_new_4.md): 4.1.3).
         2. Where the value lives: a constant of the launcher, or a field of the launcher input (E52.1).
         3. How the tests of the harness get a short value: the hang scenarios of Steps 58 and 59, and those of
            Step 79 through pytest. Each test of a missed deadline waits up to one interval and the time of one read of all rank logs.
      2. Fixed by the sources: the launcher "periodically reads these files" (TD110). The constant `_POLL_INTERVAL`
         of the prototype ([terminal.py:46](../../_prototypes/pytest_integration/terminal.py#L46-L46)) is the
         interval of the terminal loop, not of the rank logs.
      3. Candidate owning file: processes.md (candidate; the user decides).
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
         error includes the reason (TD140; su_processes.md: 22;
         su_pytest_integration.md: 10). The message of an error of the HL120 steps must reach the user
         (su_processes.md: 9.6).
      3. Candidate owning file: processes.md, with the reading side in
         [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 54, 55, 58, 60, 76.
      5. User decisions: none.
   8. **E52.8: the 10-minute timeout of the NCCL process group.**
      1. Undefined:
         1. If the launcher does more than nothing, for example a note in the `reason=` of CRASHED, or a warning for
            a configured deadline above 10 minutes.
         2. If the documentation for the user refers to [known_limitations.md](../known_limitations.md): 28, which describes the limitation, or also explains it elsewhere. su_processes.md: 20 says "Document this as a version-1 limitation".
         3. What M3 does when B waits longer than 10 minutes in a barrier and ends as CRASHED.
      2. Fixed by the sources: a rank that waits longer than 10 minutes in a barrier or collective of the default NCCL
         process group ends as a crash before a longer deadline ends, so the instance gets CRASHED and not HANGED
         ([instance_a_6_5.md](../instance_a_6_5.md): 6.5.3; su_processes.md: 20; [torch-nccl-barrier-timeout.md](../_facts/torch-nccl-barrier-timeout.md), which says that no run
         showed the timeout). The defaults of B are 20 minutes for `run` and 10 minutes for `since_last_record`
         (test_definition_6.md: 6.1). The `gloo` backend of the CPU tests has a
         30-minute default (_facts/torch-nccl-barrier-timeout.md: fact 1), so the CPU tests cannot show this behavior.
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 56, 58, 59, 61, 84.
      5. User decisions: the limitation is documented and not removed in version 1
         (su_processes.md: 20).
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
         shows the reason. The launcher sees only the exit code of torchrun (su_processes.md: 13).
      3. Candidate owning file: processes.md (candidate; the user decides).
      4. Used by: Steps 56, 57, 58, 59.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 53: none.
   2. Step 54: none. Its content follows from E52.3, E52.4 and E52.7, and step_54.md: 6.7.
   3. Step 55:
      1. **Q55.1.** What is the reason of the launcher failure for an exit of the argument parser? Evidence: HL120
         and su_processes.md: 9.6 say that the exit is a launcher failure
         and that its message must reach the user. The parser ends with `SystemExit(2)` for an argument that it does
         not know and with `SystemExit(0)` for `--help` ([su_future_work_index.md](../../su_future_work_index.md): 12). A probe with Python 3.12.3 and `_launcher_parser()` of `xfuser/cli.py` shows
         that argparse prints its text itself before the exit: the usage of all options and the error to stderr, and
         a help text of about 33 kB to stdout. No source says if the reason on the channel of E52.7 holds the
         argparse text, or what it says for `SystemExit(0)`.
      2. **Q55.2.** Does the `PYTHONOPTIMIZE` check reject a value that `int()` reads as 0 and CPython does not?
         Evidence: index.md: 4.4.1 and su_processes.md: 11.1 permit a value that `int()` reads as 0. With `PYTHONOPTIMIZE=0_0`, `int()` gives 0, but a probe with
         Python 3.12.3 gives `__debug__ == False`, so the `assert` checks of
         [instance_a_3_3.md](../instance_a_3_3.md): 3.3.3.1 are off.
   4. Step 56:
      1. **Q56.1.** Which moment is "the instance start moment" of TD100.4: the start of the launcher, or the start
         of torchrun? Does it also serve a rank log that exists and has no complete record? Evidence: TD100.4 names
         the moment and does not define it, and it speaks only of a log file that the rank did not create yet.
      2. **Q56.2.** Does TD100.4 apply to a rank that wrote `finished=true` and exited, while another rank is in
         phase=cleanup? Evidence: TD100 says "After `finished=true`, only item 4 applies", and
         su_processes.md: 14.2 speaks only of a rank that does not exit. The
         launcher sees only torchrun, not the rank processes. With the defaults, `cleanup` (2 minutes) is shorter
         than `since_last_record` (5 or 10 minutes), so the case needs a configuration with `cleanup` above
         `since_last_record`. test_definition_6.md: 6.4 has a rule of this kind only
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
         (instance_a_2_2.md: 2.2.1), and it does not exist at M3. The milestone driver of
         Step 29 starts torchrun directly. If the answer gives M3 a driver file, the place of the file follows the
         location of E01.4 (Step 01).
      2. **Q61.2.** Does M3 start the launcher through `run_in_pty()`, as the configuration fixture does
         (processes.md: 1.2), or directly? Evidence: the answer depends on E52.3.1.4, and no
         source describes a run of the launcher without pytest.
      3. **Q61.3.** Which code applies TD115 between A and B in M3? Evidence: TD115 gives this decision to the
         configuration fixture.
      4. **Q61.4.** Does M3 include a run with a forced hang or crash on the real model, to see the stop of GPU
         processes and the grace period (E52.4)? Evidence: [plan_step_spike_milestone.md](../plan_step_spike_milestone.md): 3.5.5.3 says only "the
         launcher runs A, then B".
      5. **Q61.5.** Which outer time limit does the command of M3 have? Evidence: plan_step_spike_milestone.md: 3.5.2 requires a timeout that bounds the launcher under test, but gives no value.
         When `timeout` stops the command, a Python program without a handler for SIGTERM ends at once, and its ranks can still use the GPUs. The grace period is long enough for the normal stop of torchrun, but it does not limit the time that a rank needs to end after SIGKILL (processes_new.md: 3; torchrun-signals-rank-cleanup.md: facts 2, 10; [harness_tests.md](../harness_tests.md): 7.2.6). How does the command prevent that it ends while ranks still use the GPUs?
5. **Procedure.**
   1. The agent that runs this step compares each shared entity of item: 3 with the documents of
      plan.md: 1.
   2. It shows the user the exact list of what is not defined, and the single-step questions of item: 4. Then it
      stops.
   3. The user has the specification updated in a specification session and answers the single-step questions.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item: 6, and it writes each answer into the step that uses it: [step_55.md](step_55.md): 5, [step_56.md](step_56.md): 5, [step_57.md](step_57.md): 5, and the milestone
      [step_61.md](step_61.md): 8 (plan_step_gate.md: 3.3.4.4.5). These edits need the approval of the user
      (plan.md: 3.2.8).
   5. A step of Steps 54-61 is blocked only by the entities and the questions of this step that it uses
      (plan_step_gate.md: 3.3.5): it waits until the table of item: 6 has the location of each such entity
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
   1. Each entity of item: 3 has a location in the table of item: 6, and the definition at that location answers each
      "Undefined" point of the entity.
   2. Each question of item: 4 has its answer in its step: step_55.md: 5, step_56.md: 5, step_57.md: 5, and step_61.md: 8.
   3. The definitions agree with the locations of E13.1-E13.5, E32.3, E32.5 and E36.1-E36.5, where those exist.
