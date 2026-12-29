# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### Instance B

**IB10.** Instance B is an eager reference. It inherits requirements of A by default (see [requirements_IA.md](requirements_IA.md));
requirements of this section overrides some of them. B uses the same configuration and
the same world size and parallel layout as A, with these changes:
1. the reference dtype for calculating in extended precision: fp32 by default; a parameter,
   because some models might need a smaller dtype; If it uses
   fp32, B forces full fp32 matrix precision: `torch.backends.cuda.matmul.allow_tf32 = False`,
   `torch.backends.cudnn.allow_tf32 = False` and `torch.set_float32_matmul_precision("highest")`.
2. quantization off, so B loads normal weights;
3. dense attention;
4. vendor packages blocked;
5. no compile, no step cache, no FP8 communication, no hybrid schedules, and no custom attention/Ulysses all-to-all transport or backend-specific attention options.
6. B gets the same list of component paths (cases) to work on as A. B knows where A stores its dump files, and for the case calls for which it can run replays, it can try to read dump files that A produced to replay them with higher precision. Calls that exist in A (have at least status DUMPED) but never replayed in B (this means replay on A's data, since other replay is fidelity check and it's irrelevant in the context, i.e. calls in B with status REPLAYED), or calls that have at least status DUMPED in B, but never had that status in A, necessary fail its pytest test function even if other calls of the case might pass tolerance checks.

**IB15.** Version 1 protects B from known lossy xDiT features only (such as against sparse attention algorithms, or against caching), so it's possible that a new lossy feature might lead to "inexact"/approximate results in B (the user is responsible for checking that). Generalizing the protection is the future work item.

**IB18.** Unless explicitly said otherwise, whenever the document says that B casts data to the reference type, the mantissa rule applies: B casts to the reference dtype if the data dtype offers less precision (less mantissa bits) than the reference dtype. Boolean and integer dtypes aren't converted to the reference dtype regardless.

**IB20.** B loads the model in exactly the same data types in which A loads it before any quantization, and then casts to the reference dtype if the data dtype offers less precision (less mantissa bits) than the reference dtype (so if the reference dtype is bf16 and there's fp32 data, that higher precision data stays unmodified). It does not load a checkpoint in the reference dtype (unless it coincides with what A uses). B converts all components at once.

**IB30.** After B loads a model, a `TorchDispatchMode` audit checks all dtypes used to run the model (including replays). It warns about dtypes with less precision than the reference dtype, and about custom calls. The check does not fail, only prints a warning informing about an imprecise dtype use, or a custom call. (it's a known limitation of version 1 needs to be addressed in future versions that these warnings aren't recorded and are produced only during instance B runs) IB35 gives the rules for an error in the code of the audit itself.

**IB35.** **Audit issues.** An *audit issue* is an `Exception` that the code of the audit of IB30 itself raises while it checks an operation. An exception of the checked operation is not an audit issue: the caller gets it as without the audit.
1. An audit issue does not reach the pipeline or the component. The operation gives its normal result, the execution continues, and the audit checks the next operations.
2. The rank collects the issues separately for each captured call ([requirements_RL.md](requirements_RL.md): RL60), for each replay (RL100), and for the code of the pipeline run outside of the captured calls. An issue belongs to each captured call that is open when it occurs, or to the code outside if no captured call is open.
3. For each of them, the rank keeps the number of the issues, and the text and the traceback of the first one. It keeps only texts, so that no tensor stays in memory.
4. The rank prints the first three issues of each of them to stderr, with the traceback, the number of the issue, the rank, and the innermost open captured call, the replay, or "outside of the captured calls". It only counts the later issues. At the end of the call, the replay or the pipeline run, it prints the total, also with the rank and the same name of the call, the replay or the code outside.
5. RL60 and RL100 give the status of a call with an issue. CRASHED and HANGED of a call ([requirements_TD.md](requirements_TD.md): TD120) do not name its issues, because the launcher does not know them. For issues outside of the captured calls, the rank writes one record without a `case=` field when the pipeline run ends, also when it ends with an exception. These issues do not end the rank and fail no case. [requirements_PM.md](requirements_PM.md): PM95 gives a warning.
6. If the rank cannot start or stop the audit, the rank ends in the pipeline run (requirements_IA.md: IA80), and a replay gets FIDELITY_EXCEPTION or REPLAY_EXCEPTION.

*Rationale:* an audit issue is a defect of the harness and changes no result. But the precision of the operation is then not checked, so a case that depends on it fails. The code outside of the captured calls gives no value that a test compares.

**IB40.** B runs the pipeline in the reference dtype with the same run arguments as A (changes of IB10 applied). It captures its own calls and runs its own fidelity check on them.

*Rationale:* if the replay is faithful with B's inputs, it is also faithful with A's inputs. That
holds if faithfulness depends on the context and state of the replay and not on the input values.
A component whose behavior depends on its inputs and on hidden state could break this assumption,
so a fidelity check on own inputs is needed.

**IB50.** After pipeline run and components fidelity check B replays the inputs of A (using A's random-number states, but restoring the original state after a replay).

**IB70.** B has three run-related parameters for the user: the reference dtype, the self-attention backend and the cross-attention backend, and also own per-path fidelity check override flag (IA50), and deadlines.

**IB80.** An attention backend that declares a fallback, or that xDiT reports as unavailable in B for any cause, for example because it needs a blocked vendor package, makes instance B UNSUPPORTED (RL40). An attention backend that declares any sparsity also makes B UNSUPPORTED, because B uses dense attention (IB10.3). The default self-attention backend of B is `sdpa_efficient`. If the user sets the cross-attention backend of B (IB70), B passes it to xDiT. Otherwise B removes the cross-attention backend from its xDiT settings (TD40), so xDiT also uses the self-attention backend of B for cross-attention.

