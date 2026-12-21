# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.6 Synchronizations of the device ([requirements_RL.md](requirements_RL.md): RL65)

1. Each synchronization of this section synchronizes the device through `device.py` ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.4),
   not only the current stream. The rationale of RL65 gives the reason: the work of other streams. In CPU mode, the
   synchronizations do nothing (instance_a_2_8.md: 2.8.3). Version-1 limitation (RL65): device synchronization also waits for
   communication kernels (so mismatched point-to-point communication order around a call can hang until a deadline),
   and does not wait for out-of-stream peer copies such as SDMA transport.
2. **Before RL60.1** (RL65.3). `call_started()` synchronizes before it writes ABOUT_TO_START. The synchronization
   waits for the work that the pipeline queued before the call, so the inputs are ready for the save. If it raises,
   the capture adds the note `before the call <call_id> of the case <case_id> (RL65.3)` to the exception with
   `add_note()`, and calls `end_with_exception(exc, writer)` ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2), which ends the rank with exit code 1. The
   call has no record, so the launcher does not give it CRASHED ([requirements_TD.md](requirements_TD.md): TD120.2.2). It gives CRASHED to the open calls, for
   example to the outer call of a nested component, whose work can be the cause.
   1. Reason for the note: the record `exception=` cannot name the call with `case=` and `call=`, because [requirements_HLS.md](requirements_HLS.md): HLS30
      permits `case=` and `call=` together only with `status=`. The formatted traceback in `traceback=` shows the notes of the
      exception; `<message>` does not.
3. **After a return** (RL65.1). `call_ended()` synchronizes before the save of the outputs. An exception of this
   synchronization is the exception of the call: CALL_EXCEPTION, and the interception raises it to the caller
   ([instance_a_5_2.md](instance_a_5_2.md): 5.2.4.2).
4. **After CALL_EXCEPTION** (RL65.2). `call_ended()` synchronizes after the record. If the synchronization raises,
   the rank calls `end_with_exception(exc, writer)`. Reasons for the end at once with `os._exit()` (instance_a_2_7.md: 2.7.1):
   code of the pipeline can catch an exception, so an exception does not surely end the rank, and the normal exit path
   can use the broken device again.
5. The deadline `run` applies to a synchronization that hangs. The synchronization of RL65.1 runs while the call is
   open, so the deadline `call` (TD100.3) also applies to it, and the launcher gives HANGED to the open call
   (TD120.2.2).
