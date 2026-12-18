# The LTX-2 pipelines of xDiT runners deep-copy the scheduler in each call

## Facts

1. In diffusers 0.41.0.dev0, `LTX2Pipeline.__call__` and `LTX2ImageToVideoPipeline.__call__` set
   `audio_scheduler = copy.deepcopy(self.scheduler)` and call `audio_scheduler.step(...)` in the denoising loop next to
   `self.scheduler.step(...)`:
   `/app/external/diffusers/src/diffusers/pipelines/ltx2/pipeline_ltx2.py` lines 1343, 1577 and 1580, and
   `/app/external/diffusers/src/diffusers/pipelines/ltx2/pipeline_ltx2_image2video.py` lines 1422, 1675 and 1684.
2. The xDiT runners `LTX-2.3` ([ltx.py:48-50](../../../../xfuser/model_executor/models/runner_models/ltx.py#L48-L50)),
   `LTX-2` ([ltx.py:265-267](../../../../xfuser/model_executor/models/runner_models/ltx.py#L265-L267)), `LTX-2.5`
   ([ltx.py:768-771](../../../../xfuser/model_executor/models/runner_models/ltx.py#L768-L771)) and `LTX-2.5-full`
   ([ltx.py:815-816](../../../../xfuser/model_executor/models/runner_models/ltx.py#L815-L816)) load these pipelines
   ([ltx.py:126](../../../../xfuser/model_executor/models/runner_models/ltx.py#L126-L126),
   [ltx.py:132](../../../../xfuser/model_executor/models/runner_models/ltx.py#L132-L132),
   [ltx.py:332](../../../../xfuser/model_executor/models/runner_models/ltx.py#L332-L332),
   [ltx.py:337](../../../../xfuser/model_executor/models/runner_models/ltx.py#L337-L337),
   [ltx.py:505-506](../../../../xfuser/model_executor/models/runner_models/ltx.py#L505-L506)).
3. Other diffusers pipelines with `copy.deepcopy(self.scheduler)` in `pipelines/`: `ltx2/pipeline_ltx2_condition.py`,
   `ltx2/pipeline_ltx2_ic_lora.py`, `ltx2/pipeline_ltx2_hdr_lora.py`, `cosmos/pipeline_cosmos3_omni.py` and two
   deprecated text-to-video-zero pipelines. No xDiT runner names their classes; the xDiT Cosmos3 runner uses the xDiT
   pipeline of [attr-wrapper-owner-copies.md](attr-wrapper-owner-copies.md).

## Consequences

1. With an attribute wrapper on `scheduler.step` of a pipeline of an LTX-2 runner, each call of that pipeline runs
   its audio steps on the wrapped scheduler and counts them as calls of the element
   ([attr-wrapper-owner-copies.md](attr-wrapper-owner-copies.md)). In `LTX-2.3` and `LTX-2`, `second_pipe` gets its
   own scheduler ([ltx.py:142-144](../../../../xfuser/model_executor/models/runner_models/ltx.py#L142-L144),
   [ltx.py:354-356](../../../../xfuser/model_executor/models/runner_models/ltx.py#L354-L356)), so a wrapper on
   `pipe.scheduler.step` changes only the calls of `pipe`. The distilled `LTX-2.5` runner calls the same `pipe` twice,
   `LTX-2.5-full` once ([ltx.py:636-693](../../../../xfuser/model_executor/models/runner_models/ltx.py#L636-L693)).
2. The current xDiT runners that the owner copies of the attribute wrapper affect include the LTX-2 runners. The
   current Cosmos3 runner makes no copy ([attr-wrapper-owner-copies.md](attr-wrapper-owner-copies.md), fact 4).

## How the facts were established

Code search on 2026-12-18: `grep -rnE 'deepcopy\(self\.|copy\.copy\(self\.'` in
`/app/external/diffusers/src/diffusers/pipelines/`, `grep -nE 'copy\.deepcopy\(self\.scheduler\)|scheduler\.step\('` in
the two LTX-2 pipeline files, and `grep -rnE 'LTX2\w*Pipeline|TextToVideoZero|Panorama'` and a search for the
condition, IC-LoRA and HDR-LoRA pipeline classes in `xfuser/`. No run was made.
