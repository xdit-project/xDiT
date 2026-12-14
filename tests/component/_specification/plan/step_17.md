# Step 17: Specification gate: data-file format, and rank start in harness tests

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the format
   of the data files (FD30, TD75.4) and the permitted types of the inputs before Steps 18-20 write code for them,
   and the rendezvous of the harness tests that start ranks (E17.8) before Step 22, which is the first such test.
   It also collects the answers to the single-step questions of Steps 18-22.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2; E17.8 builds on the import of the ranks and on the location
   of the harness tests) and Step 03 (spike A): its facts about the types of the input and output leaves and
   containers of the real components feed E17.3 and E17.4. The agent can show the other items to the user before
   Step 03 is done ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E17.1: Content identifiers.**
      1. Undefined:
         1. The values of the three content identifiers, each with its file extension.
         2. The document that holds them. TD75.4 requires that the set of content identifiers is "consistent and
            documented".
      2. Fixed by the sources: a content identifier is unique among the files that a rank writes for one call
         identifier, includes the file extension, and has only the symbols `[a-zA-Z0-9.-]` (TD75.4;
         `data_file_name()` of [requirements_appendix_a.md](../requirements_appendix_a.md) rejects each other
         value). There are three, each for one data file: the inputs file, the outputs file of the capture, and in
         B the outputs file of the replay of the inputs of A. The third differs from the second and is not longer
         than the second, in bytes ([spec_update.md](../../spec_update.md) `files.md`: 12;
         [instance_a.md](../instance_a.md) section 7.2.1). `data_files.py` holds them
         ([instance_a.md](../instance_a.md) section 2.3).
      3. Candidate owning file (candidate; the user decides): [files.md](../files.md) (the serialization of the data
         files, [index.md](../index.md) section 6.10) or [instance_a.md](../instance_a.md) sections 5.3.1 and
         5.4.2.
      4. Used by: Step 19 (the constants), Steps 25 and 27 (the basenames), Step 84 (the user documentation of
         TD75.4).
      5. User decisions: none.
   2. **E17.2: Payload of the data files.**
      1. Undefined:
         1. Inputs file: the type of the root object, and the key or the position of each part (`args`, `kwargs`,
            the random-number states, the data pointers), with the type of each part.
         2. The keys of the data pointers for a tensor object that the inputs contain several times: one entry
            under the name of its first place in the walk, or one entry for each place.
            [instance_a.md](../instance_a.md) section 5.3.6 says "the data pointer of each input tensor of the run
            ... with the name of the input", section 7.4.1.1 requires "an `int` entry for every input tensor name
            produced by walking `args` and `kwargs`", and section 7.5.1 uses "the name of its first place in the
            walk".
         3. Outputs file: the form on disk: the output object itself, or the flat mapping from the output names to
            the leaves ([spec_update.md](../../spec_update.md) `files.md`: 9, "Decide between two forms"; the
            recommendation of its item 9.2 is not a decision for the form on disk).
         4. The checks of the form that each read does. [instance_a.md](../instance_a.md) section 7.4.3 says only
            "A file that does not have the form of files.md makes the read raise".
      2. Fixed by the sources: the inputs file holds `args`, `kwargs`, the random-number states and the data
         pointers with the names of the inputs ([instance_a.md](../instance_a.md) sections 5.3.1 and 5.3.6); one
         `torch.save()` call writes each file (sections 5.3.1.1 and 5.4.2); the fields of `ReadInputs` (section
         7.4.1); the syntax of the input names (section 5.3.7); the output tensors in the file are plain CPU
         tensors (section 5.4.2); `read_outputs()` returns the flat mapping from the output names of TM40 to the
         leaves, whatever the form on disk is (section 7.4.2; [spec_update.md](../../spec_update.md) `files.md`:
         9 and 18).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 19 and 20, Step 44 (the data pointers come before the clones), and Step 50.
      5. User decisions: `read_outputs()` returns the flat mapping, and no check compares the types of the
         containers ([spec_update.md](../../spec_update.md) `files.md`: 9, decision of 2026-12-09).
   3. **E17.3: Permitted leaf types of the inputs (FD30.3).**
      1. Undefined:
         1. The closed list of the leaf types that are not tensors. No up-to-date file has it:
            [instance_a.md](../instance_a.md) section 5.3.2.2 points to `files.md`. The list must decide at
            least: `float`, `int`, `bool`, `str` and `None`; `PIL.Image.Image` and `torch.Generator`
            ([spec_update.md](../../spec_update.md) `files.md`: 13.2, which says that without them each
            call of the Wan pipeline that a case selects is UNSUPPORTED); and each other type that the facts of
            Step 03 show in the inputs of the components of `wan2_2.default.gfx950`.
         2. For each type of the list: a match by the exact type or by `isinstance()` (examples: `bool` and
            `int`; `numpy.float64`, which is a `float`,
            [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md)).
         3. `torch.Generator`: also a generator on a CUDA device? The probe of
            [spec_update.md](../../spec_update.md) (`files.md`: 13.2) used a CPU generator only.
         4. FD30.3 requires that the cast of IB18 can find each tensor in the permitted types. For each leaf type
            of the list, the specification must say that the type holds no tensor, or how the walk reaches its
            tensors.
      2. Fixed by the sources: the definition of a tensor of the inputs (FD30.3; `is_supported_tensor()`,
         [instance_a.md](../instance_a.md) section 5.4.1; [spec_update.md](../../spec_update.md) `files.md`:
         13.1); the permitted dtypes (section 5.3.3); the neg-bit and storage rules (sections 5.3.2.4 and
         5.3.2.5); `requires_grad` of a plain `torch.Tensor` and `t.__dict__` are ignored
         ([spec_update.md](../../spec_update.md) `files.md`: 13.1); an `nn.Module`, another tensor subclass, a
         sparse or a nested tensor make the call UNSUPPORTED (FD30.3).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 18, 39 and 44, and Q48.1 of Step 46 (a type of the inputs file that the weights-only
         unpickler rejects).
      5. User decisions: none for the leaf types.
   4. **E17.4: Matching of the input containers.**
      1. Undefined:
         1. For each permitted container: a match by the exact type or by `isinstance()`.
            [instance_a.md](../instance_a.md) section 5.3.7 excludes "arbitrary unknown container subclasses",
            while the walk of TM40 for the outputs uses `isinstance()`
            ([test_definition.md](../test_definition.md) section 5.2.2).
         2. How the walk recognizes a `NamedTuple`, which section 5.3.5.3 rebuilds with `type(obj)(*items)`.
         3. The meaning of "rejecting `BaseOutput` or non-`str` mapping keys if order or naming is not
            deterministic" (section 5.3.7): is a `BaseOutput` of diffusers (a dataclass and a subclass of
            `OrderedDict`, [test_definition.md](../test_definition.md) section 5.2.2) always rejected as an input,
            and is a key that is not a `str` always rejected ([spec_update.md](../../spec_update.md) `files.md`:
            13.4 requires `str` keys without a condition)?
         4. The order of the checks for a value that matches more than one kind.
         5. Section 5.3.7 excludes "`set`/`frozenset` containing tensors". Is a `set` or a `frozenset` without
            tensors permitted, and as a leaf or as a container?
      2. Fixed by the sources: the closed set of the containers (`tuple`, `list`, `NamedTuple`, `dict`,
         `OrderedDict`, `defaultdict`, non-mapping dataclasses) and the rule of the rebuild of each
         ([instance_a.md](../instance_a.md) section 5.3.5.3; [spec_update.md](../../spec_update.md) `files.md`:
         13.3); the rejection of a cyclic container and of a dataclass field that is not initialized (section
         5.3.2.2); the memo keyed by `id()` and the names in the syntax of TM40 (section 5.3.7).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 18, 39 and 44.
      5. User decisions: the closed set of the containers ([spec_update.md](../../spec_update.md) `files.md`:
         13.3).
   5. **E17.5: Rebuild of a non-mapping dataclass.**
      1. Undefined:
         1. The result for a dataclass with a field of `field(init=False)`. The walk reads each field of
            `dataclasses.fields()`, and `cls(**field_values)` then raises `TypeError`. Is the call UNSUPPORTED (as
            a problem of the data, or through the generic exception path with `traceback=` of
            [instance_a.md](../instance_a.md) section 5.5.2), or does the rebuild have another rule? The rebuild
            runs only for inputs that need a clone (FD30.5) or a cast, so the result of one dataclass type can
            differ between calls.
         2. `cls(**field_values)` runs `__init__()` and `__post_init__()` of the class again. Is this accepted?
         3. The same two points for the rebuild in `cast_inputs_of_a()`. There, an exception of
            `cls(**field_values)` gives REPLAY_CAST_FAILED ([instance_a.md](../instance_a.md) sections 2.4.2 and
            7.3.1). Is this result intended?
      2. Fixed by the sources: the rebuild rule `cls(**field_values)` ([instance_a.md](../instance_a.md) section
         5.3.5.3); a field whose read raises `AttributeError` makes the call UNSUPPORTED (section 5.3.2.2).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 5.3.5.3.
      4. Used by: Step 39 (rebuild for the cast), Step 44 (rebuild for the clones), and the step that E17.6 names for
         the rebuild function (Step 18, if the location of E17.6 gives it the function).
      5. User decisions: none.
   6. **E17.6: Walk and rebuild of the input structure: module, functions and first step.**
      1. Undefined:
         1. The module and the function that hold the rebuild of the input structure with its memo
            ([instance_a.md](../instance_a.md) section 5.3.5.3). Two steps need the same rebuild: Step 39
            (`cast_inputs_of_a()`) and Step 44 (the clones of FD30.5). Step 39 comes first.
         2. Whether `instance_b.py` may import `data_files.py` to use its walk and its rebuild, and whether an
            import inside `cast_inputs_of_a()` (a function-level import, after `process_setup()`) is the permitted
            form. The row of `instance_b.py` in [instance_a.md](../instance_a.md) section 2.3 does not list this
            dependency.
         3. The names and the signatures of the walk over the inputs (Step 18) and of the rebuild, so that Steps
            19, 20, 39 and 44 share one walk and one rebuild.
         4. The step that implements the rebuild first. If the function is in `data_files.py`, a step before Step
            39 implements it (candidate: Step 18), and Steps 39 and 44 only call it. If it is in another module,
            the definition names that module and that step, so that no second copy of the container rules exists
            ([index.md](../index.md) section 2.1.6).
      2. Fixed by the sources: `instance_b.py` imports no torch and no xfuser at module level
         ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.3); the contract of `cast_inputs_of_a()`, whose
         result has one object for each object that the inputs contain several times (section 2.4.1); the rebuild
         memoizes containers and tensors by `id()` and has one rule for each permitted container (section
         5.3.5.3); the cast rebuilds tensors with `Tensor.set_()` (section 5.3.2.4;
         [spec_update.md](../../spec_update.md) `instance_b.md`: 19).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) sections 2.3 and
         5.3.5.3.
      4. Used by: Steps 18, 39 and 44. Steps 39 and 44 refer to this entity and do not decide its points.
      5. User decisions: none.
   7. **E17.7: "Valid size" of the CPU random-number state.**
      1. Undefined: the size that `read_inputs()` accepts for the CPU state.
         [instance_a.md](../instance_a.md) section 7.4.1.2 says "a 1-D CPU `uint8` tensor of valid size" and gives
         no size and no rule to get it.
      2. Fixed by the sources: the other checks of the random-number states (section 7.4.1.2) and the type
         `RngStates` (section 2.8.3.1).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 7.4.1.2.
      4. Used by: Step 20. The callers of `read_inputs()` use the check only through the code of Step 20.
      5. User decisions: none.
   8. **E17.8: Rendezvous of the harness tests that start ranks.**
      1. Undefined:
         1. The master address and the master port of a test that starts torchrun: the default port 29500, or a
            free port that the test selects, so that test runs at the same time do not collide.
         2. The environment that a test gives to a rank that it starts directly, without torchrun (the smoke test
            of Step 22 is the first such test). How this rank imports `harness` and the module of the fake runner
            is E01.1 (Step 01), not a point of this entity.
         3. Whether the harness tests that start process groups can run while another session uses the same node.
         4. Whether the definition covers an instance that an inner pytest session (`pytester`) starts through the
            configuration fixture and the launcher (Steps 76, 78 and 79).
         5. The pytest marker of the tests that start `gloo` ranks is E01.2.1.6 (Step 01), not a point of
            this entity.
      2. Fixed by the sources:
         1. torchrun sets `LOCAL_RANK`, `LOCAL_WORLD_SIZE` and the variables that `torch.distributed` reads, for
            example `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`, for each rank
            ([instance_a.md](../instance_a.md) section 2.2.5).
         2. A runner on CPU initializes the default process group with the backend `gloo` in `initialize()`
            ([instance_a.md](../instance_a.md) section 2.2.6.1.3).
         3. Without an argument for `--master_port`, the port is the default 29500 of `xdit`. Two instances on one
            node at the same time collide; for the sessions of the user this is the responsibility of the user
            ([spec_update.md](../../spec_update.md) `processes.md`: 21; FD10).
         4. Some tests start a rank directly, without the launcher
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12 and 24.7).
      3. Candidate owning file (candidate; the user decides): `harness_tests.md`, which does not exist
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1).
      4. Used by: Step 22 (the first use), and Steps 28, 30, 34, 40, 43, 47, 48, 49, 59, 60, 76, 77, 78 and 79. The
         entity E46.1 (Step 46) refers to this entity and does not ask it again. The entity E62.7 (Step 62) names this
         entity and asks nothing about it.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 18:
      1. **Q18.1.** Are the reason texts of `UnsupportedData` free wording under the content rule of
         [instance_a.md](../instance_a.md) section 5.5.1 ("The reason names the problem, and the input or the
         output if there is one"), or does the user give exact texts? Evidence: no source gives a text. The answer
         applies to all reasons of `data_files.py`; Step 18 records the rule in the docstring of
         `UnsupportedData`.
   2. Step 19:
      1. **Q19.1.** Does the user accept the state of Step 19.6.5 for the milestones M1 (Step 31) and M2 (Step
         41), which run before Step 44? In this state, a call whose inputs have views of one storage with
         different dtypes is UNSUPPORTED, and storages that overlap lose their memory sharing in the replay
         without a warning. Evidence: [instance_a.md](../instance_a.md) sections 5.3.4.3, 5.3.5.1 and 5.5.2 give
         this behavior for a save without the handling of FD30.5. No source says that a milestone can run without
         that handling. The facts of Step 03 show whether the inputs of the cases of M1 have such tensors. If the
         user does not accept the state, the order of Steps 31, 41 and 44 changes, which is a decision of the user
         ([plan.md](../plan.md) section 3.4.2).
   3. Step 20:
      1. **Q20.1.** Which form does `alignment_warnings()` have between this step and Step 44, which implements
         the check of FD30.4? Option 1: a function with the signature
         `alignment_warnings(read, args, kwargs) -> list[str]` of [instance_a.md](../instance_a.md) section 7.5
         that returns an empty list. Consequence: Step 27 holds the call of the function in `replay.py`, the test
         of the warnings in the record that ends the procedure
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.6) with a stand-in for the
         function, and the defect test for an exception of the function. Step 44 changes only the body of the
         function ([plan.md](../plan.md) section 3.4.1). Option 2: no function until Step 44. Consequence: Step 27
         holds no call and none of these two tests. Step 44 adds the function, its call in `replay.py` and both
         tests, and has Step 27 as a prerequisite. With each option, a replay gets no alignment warning before
         Step 44. Evidence: the sources describe only the complete check, and the replay calls it in RL100.2
         (section 7.2.2.3). Steps 20, 27 and 44 follow the answer and do not decide the option.
      2. **Q20.2.** Which check does `read_inputs()` do on `cuda_state` when `cpu_mode` is `None`? Evidence:
         [instance_a.md](../instance_a.md) section 7.4.1.2 gives the rule for `cuda_state` only "when `cpu_mode`
         is provided".
      3. **Q20.3.** Which exception type do `read_inputs()` and `read_outputs()` raise for a failure of their
         validation? Evidence: [instance_a.md](../instance_a.md) sections 7.4.1 and 7.4.2 say "raises", and
         section 7.3.1 turns each `Exception` of the reads into a failure status. No source names a type.
      4. **Q20.4.** Are the texts of the differences of `compare_outputs()` free wording under the rule of
         [instance_a.md](../instance_a.md) section 7.7.5 (the prefix `output <name>: `, the first property that
         differs, its values in the run and in the replay, the bytes in hexadecimal for `float` leaves with the
         same `repr()`), or does the user give exact texts? Evidence: section 7.7.5 gives examples for the dtype,
         the bytes and a missing name only. It gives no text for other sizes, another leaf type, an extra name, a
         tensor of `result` that fails `is_supported_tensor()`, and a value that the walk rejects.
   4. Step 21:
      1. **Q21.1.** How does `instance_rank.py` tell `xdit_runner.py` which logging setup to use: the name and the
         parameter of the function? Evidence: [instance_a.md](../instance_a.md) section 3.1.2 gives the two
         behaviors ("When `XDITTEST_RUNNER_FACTORY` is not set" and "when a custom factory is set"), and section
         2.3 names only "the calls of `setup_logging()`". Section 2.2.6.2 lets only `instance_rank.py` read the
         variable, so the function needs a parameter. No source gives it.
      2. **Q21.2.** Which exception does `load_factory()` raise for a `spec` that does not have exactly one `:`
         (also the empty string `""`), and for a target that is not callable? Evidence:
         [instance_a.md](../instance_a.md) section 2.2.6.2 names `ValueError` only for "an empty or relative
         module name or empty qualified name". For the two other cases it says only "splits `spec` on exactly one
         `:`" and "checks `callable(factory)`". Section 2.2.6 says for `""` only that the rank "fails in
         `load_factory()`".
   5. Step 22:
      1. **Q22.1.** Which components does `model` of the minimal fake runner have? Evidence:
         [instance_a.md](../instance_a.md) section 2.2.6.1 fixes only the contract.
         [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 4) gives the topology of the fake runner
         of the complete test set: two pipelines with a shared module, a pipeline that the runner calls two times,
         and a direct call by the runner. The best case of Steps 25-30 needs at least one component that each
         rank calls in `run()`, with outputs that depend only on the inputs and the random-number states. Option
         1: only this minimum in Step 22, and that topology in Step 47. Option 2: that topology in Step 22. This
         question covers only the content that Steps 21-30 need. Later gates ask what goes beyond it and do not
         ask this question again: E32.7 (Step 32: what a fake runner holds for the weight cast of B), Q40.1 (Step
         36: a floating-point parameter and input for the test of B) and E46.4 (Step 46: the content for the
         complete test set).
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources and with the facts of Step 03.
      It does not ask again what the sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6, and each answer into item 5 of the step that uses it. Each of these edits is a protected document
      modification that the user approves ([plan.md](../plan.md) section 3.2.8).
   5. A step is blocked only by the entities and the questions of this step that it uses
      ([plan.md](../plan.md) section 3.3.5). Its prerequisites name them.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E17.1 Content identifiers | |
   | E17.2 Payload of the data files | |
   | E17.3 Permitted leaf types of the inputs | |
   | E17.4 Matching of the input containers | |
   | E17.5 Rebuild of a non-mapping dataclass | |
   | E17.6 Walk and rebuild of the input structure: module, functions and first step | |
   | E17.7 "Valid size" of the CPU random-number state | |
   | E17.8 Rendezvous of the harness tests that start ranks | |

7. **Pass criteria.**
   1. Each entity of item 3 has a location in the table of item 6, and the text at that location answers each
      "Undefined" sub-item of the entity.
   2. Each question of item 4 has its answer in Step 18.5, 19.5, 20.5, 21.5 or 22.5.
