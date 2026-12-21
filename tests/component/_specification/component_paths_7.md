# Component paths

See [component_paths.md](component_paths.md)

## 7. Calls from any code

1. A path tells only how to reach the component. It does not describe the call stack, and the harness does not use it
   to find the call stack ([requirements_CP.md](requirements_CP.md): CP70). Each path addresses one component: the component that the path reaches without its
   call numbers.
2. The harness does not check which code makes a call (CP110). Calls from another pipeline, from the runner, or from
   any other code count and are tested like all other calls. Examples:
   1. **Several calls of a pipeline.** The distilled LTX-2.5 runner calls `self.pipe(...)` for stage 1
      ([ltx.py:639](../../../xfuser/model_executor/models/runner_models/ltx.py#L639-L639)) and for stage 2
      ([ltx.py:666](../../../xfuser/model_executor/models/runner_models/ltx.py#L666-L666)). The identifiers of the
      calls in stage 2 start with `pipe:2`. In batched mode (`batch_size` is set), the run loop runs the pipeline code
      of the runner once for each batch
      ([base_model.py:1475-1476](../../../xfuser/model_executor/models/runner_models/base_model.py#L1475-L1476),
      [base_model.py:1520](../../../xfuser/model_executor/models/runner_models/base_model.py#L1520-L1520)).
   2. **Direct calls of the runner.** After the pipeline calls, the LTX-2.5 runners call
      `self.pipe.audio_vae.decode(...)`
      ([ltx.py:706](../../../xfuser/model_executor/models/runner_models/ltx.py#L706-L706)). The counter of `pipe` keeps
      the value of the last pipeline call, so in the distilled runner the identifiers of these calls start with
      `pipe:2`, although `pipe` does not make them.
   3. **Shared objects.** The LTX-2.3 runner builds `second_pipe` with the transformer of `pipe`
      ([ltx.py:126-136](../../../xfuser/model_executor/models/runner_models/ltx.py#L126-L136)) and `upsample_pipe`
      with the `vae` of `pipe` ([ltx.py:151](../../../xfuser/model_executor/models/runner_models/ltx.py#L151-L151)).
      With `--task refine`, the LingBot-Video runner gives the `vae` and the `text_encoder` of `pipe` to
      `refiner_pipe`
      ([lingbot_video.py:217-223](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L217-L223)),
      and it calls `vae.encode(...)` on this VAE between the two pipeline calls
      ([lingbot_video.py:410](../../../xfuser/model_executor/models/runner_models/lingbot_video.py#L410-L410)). A
      configuration can list a shared object through one parent only ([component_paths_4.md](component_paths_4.md): 4.3), and its counter counts the calls
      of all pipelines.
3. The results stay valid. Each such call is a real call with its real inputs, and B makes the same calls with the
   same identifiers. Only the identifier can mislead.
4. The user must know which code calls a listed object, and must choose the paths and the call numbers to match.
5. If code calls `m.forward(...)` directly, the case on the module `m` does not see the call ([component_paths_3.md](component_paths_3.md): 3.2). A path
   that ends with `.forward` sees it (CP10).
6. Code can remove or replace an interception during the run, for example with an assignment to the attribute that
   holds a component, or to `__class__`. The later calls of the element are then missing, and no record names the
   cause. The case gets NOT_REACHED or misses some calls. If this happens on some ranks only, the calls that only the
   other ranks dump get CASE_CALLS_MISMATCH ([requirements_RL.md](requirements_RL.md): RL80). If it happens in B only, the missing calls that A dumped get
   CALL_A_NOT_FOUND in B, unless the case has a case-level status (RL80). If it happens in A only, the calls of the final
   replay list of B that some rank of A did not dump get CALL_A_NOT_APPROPRIATE in B when their fidelity check ends (RL100).
7. [future_work/index.md](future_work/index.md): 2.15 describes the limitation of item: 7.2-7.4 and a solution.
   future_work/index.md: 2.23 describes how to detect the lost interceptions of item: 7.6.
