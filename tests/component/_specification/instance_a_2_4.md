# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See instance_a.md

### 2.4 Extension points

1. [index.md](index.md): 3.2.8, defines the extension points. `instance_rank.py` makes
   one object for the instance of the rank: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B.
   `ExtensionPoints.__init__(self, rank_input: RankInput)` stores `self._rank_input = rank_input`. `instance_rank.py`
   calls the methods of the table below at their places. Each method of `ExtensionPoints` does what A does, and its
   docstring states the contract for B. Reasons: the shared program has no checks of the instance, and the code of B
   is in one module. The work that only B does in the shared procedures of [requirements_RL.md](requirements_RL.md): RL80 and RL100, for example the list of A's
   calls and the replay of the inputs of A, also enters through extension points that do nothing in A ([instance_a_6.md](instance_a_6.md): 6, [instance_a_7.md](instance_a_7.md): 7).

   | Extension point | Place | A | B ([instance_b.md](instance_b.md)) |
   |---|---|---|---|
   | `process_setup()` | The first step of phase=initialization ([instance_a_3_1.md](instance_a_3_1.md): 3.1). The rank program has imported no torch and no xfuser before it ([instance_a_2_3.md](instance_a_2_3.md): 2.3.3). | Nothing. | Blocks the vendor packages ([requirements_IB.md](requirements_IB.md): IB10.4) and sets the matmul precision (IB10.1). |
   | `pre_build_support_reasons(actual, facts) -> list[str]` | Directly after `parse_flags()`, before `build_runner()` ([instance_a_3_4.md](instance_a_3_4.md): 3.4.1). `actual` is `vars()` of the parsed flags, and `facts` is `pre_build_support_facts(actual)`. | Returns `[]`. | Returns the reasons of IB80 from `facts`, for the attention backends that the flags select, before `_validate_config()` runs. |
   | `support_reasons(config, facts) -> list[str]` | After `build_runner()` (instance_a_3_4.md: 3.4.2). `facts` is `support_facts(config)`. | Returns `[]`. | Returns the reasons of IB80 from `facts`, also for the backends that the model selected by default. |
   | `after_load(runner)` | The end of phase=loading, after rank/world-size verification and `device.configure_mode()` ([instance_a_4.md](instance_a_4.md): 4). | Nothing. | Casts the model (IB20). |
   | `model_execution_context()` | Returns a context manager. Entered only around `runner.run(input_args)` ([instance_a_5_1.md](instance_a_5_1.md): 5.1.4) and around `target(*args, **kwargs)` in RL100.4 ([instance_a_7_2.md](instance_a_7_2.md): 7.2.4). | Returns `contextlib.nullcontext()`. | Enables the dtype audit (IB30) for model and component execution only ([reason](_facts/dispatch-mode-harness-ops.md)). |
   | `pause_audit()` | Returns a re-entrant context manager. Entered inside `Capture.call_started()` and `Capture.call_ended()` around harness work (`save_inputs()`, `save_outputs()`, `get_rng_states()`, synchronizations; [instance_a_5_2.md](instance_a_5_2.md): 5.2). | Returns `contextlib.nullcontext()`. | Temporarily suspends IB30 warnings while harness capture code runs inside `runner.run()`. |
   | `after_run_shared(rank) -> tuple[object, object]` | Before the gather of RL80 ([instance_a_6_1.md](instance_a_6_1.md): 6.1.2). `rank` is `int(LOCAL_RANK)`. Returns `(shared_value, local_state)`. `shared_value` goes into the gather, so pickle must be able to save it; `local_state` is passed directly to `lists_of_a()`. | Returns `(None, None)`. | Reads the rank log of rank `rank` of A, returning `(shared_value, local_state)` where `shared_value` holds the DUMPED and CASE_CALLS_MISMATCH call identifiers of rank `rank` of A and `local_state` holds the `(call_id, case_id)` DUMPED items in file order ([instance_a_6_4.md](instance_a_6_4.md): 6.4.1). |
   | `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA` | After the CASE_CALLS_MISMATCH records (instance_a_6_1.md: 6.1.6). `gathered_shared` holds the `shared_value` results of all ranks in rank order; `local_state` is the second element returned by `after_run_shared(rank)`. | Returns `ListsOfA([], {}, [])`. | Returns the list of A's calls, the calls for CALL_A_NOT_APPROPRIATE, and the calls for CALL_A_NOT_FOUND (instance_a_6_4.md: 6.4.2). |
   | `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None` | Directly after CASE_CALLS_MISMATCH ([instance_a_6_3.md](instance_a_6_3.md): 6.3), REPLAYED, CALL_A_NOT_APPROPRIATE ([instance_a_7_1.md](instance_a_7_1.md): 7.1), and after RL65.2 synchronization on replay failures of A's inputs ([instance_a_7_3.md](instance_a_7_3.md): 7.3.3). In B, these are the records that settle a DUMPED call ([requirements_HLS.md](requirements_HLS.md): HLS16). The statuses of the fidelity check, which settle the call in A, are not places of this method. `paths` is a flat tuple of the absolute path strings from the field `files=` of the DUMPED record ([instance_a_5_8.md](instance_a_5_8.md): 5.8). No DUMPED call settles in phase=run (HLS17.5, HLS17.20). | Nothing. | Deletes the files of `paths` (RL120). |
   | `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]` | RL100.2 of the replay of the inputs of A, after the read (instance_a_7_2.md: 7.2.2.2). `args` and `kwargs` are the inputs of A of the read. The replay uses the result. Contract: the method does not mutate `args`, `kwargs` or the objects in them. The result has the structure of `args` and `kwargs`, with one object for each object that they contain several times ([requirements_FD.md](requirements_FD.md): FD30.1), and each tensor that the method does not cast stays the same object. Thus `alignment_warnings()` identifies tensors created by the cast by object identity ([instance_a_7_5.md](instance_a_7_5.md): 7.5): if the method mutated a container of `args` or `kwargs` in place to hold a cast tensor, `alignment_warnings()` would reach that cast tensor while walking `read.args`/`read.kwargs` and mistakenly check its alignment. | Returns `(args, kwargs)`. A never calls it, because its list of A's calls is empty (instance_a_7_1.md: 7.1.4). | Casts the inputs to the reference dtype (IB18) and keeps their layout (FD30.1). |

2. An exception of an extension point ends the rank, as [instance_a_2_7.md](instance_a_2_7.md): 2.7 says. One method differs: an `Exception` of
   `cast_inputs_of_a()` gives REPLAY_CAST_FAILED (RL100.2, instance_a_7_3.md: 7.3).
3. Reason for the parameters of `dumped_call_settled()`: the rank keeps the paths of the files of each DUMPED call
   (instance_a_5_8.md: 5.8), so B needs no second copy of the rules of the file names, and the call identifier lets B name the
   call in a message.
