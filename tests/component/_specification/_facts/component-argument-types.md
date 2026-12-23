# Types in the arguments of calls of pipelines, transformers, VAEs and schedulers

## Facts

xDiT commit `e44bd6b`, diffusers in `/app/external/diffusers`. "Static" means that the source was read, not run.

1. **Containers and leaves in diffusers models** (CPU trace). The hook of each submodule in 35 models of the families Wan,
   WanVACE, Flux, Flux2, QwenImage, LTX, LTX-2, HunyuanVideo, SD3, Chroma, ZImage, Lumina2, Cosmos, Ideogram4, Krea2,
   MiniMax-H3, SkyReelsV2, Sana, CogVideoX, ConsisID, Latte, HunyuanDiT, PixArt and ten autoencoders saw:
   1. only the exact containers `tuple`, `list` and `dict`, and no key other than `str`;
   2. besides tensors, `None`, `bool`, `int`, `float` and `str`, only these leaves: `torch.dtype` (`hidden_dtype=` of
      embedding modules), `torch.device` (rotary embeddings of Cosmos3, LTX-2 and QwenImage), `torch.Generator` (the
      LTX-2 diffusion decoder), and `BlockMask` of flex attention (inside that decoder).
2. **Dataclasses in xDiT wrappers** (static): `AttentionMaskWithMeta`
   ([attention_mask.py:8-23](../../../../xfuser/model_executor/layers/attention_mask.py#L8-L23), Krea2 blocks and attention),
   `_TextKeys` (frozen,
   [transformer_ltx_video.py:69-81](../../../../xfuser/model_executor/models/transformers/transformer_ltx_video.py#L69-L81),
   LTX-Video blocks) and `PrismSeqInfo` with `SeqShard` (frozen, no tensors,
   [sp.py:36-70](../../../../xfuser/model_executor/models/customized/prism/sp.py#L36-L70), Prism blocks). None of them has
   `field(init=False)` or `__post_init__()`.
3. **Generators** (static). Each runner model passes a `torch.Generator` to its pipeline. Most create it on the device of the
   rank, for example
   [base_model.py:1841-1847](../../../../xfuser/model_executor/models/runner_models/base_model.py#L1841-L1847);
   `flux3.py` and `minimax_h3_image.py` create it on the CPU. `scheduler.step()` gets a generator in the pipelines of LingBot,
   CogVideoX, Sana, Sana-Sprint, PixArt, Latte, ConsisID and HunyuanDiT if the scheduler accepts it.
4. **Images** (static). `PIL.Image.Image` objects are arguments of the image-to-video and image-edit pipelines, for example
   Wan I2V, Cosmos3, Flux Kontext, Qwen edit, LTX-2 and MiniMax-H3. The WanVACE runner passes lists that contain one image
   object many times. The MiniMax-H3 Ref2VA runner passes dataclass instances (`MiniMaxH3ImageReference`) that hold
   an image.
5. **Outputs of pipelines** (static). With the arguments that the runners give, the Wan pipeline returns a
   `WanPipelineOutput` with a NumPy array, because its default is `output_type="np"`, and the MiniMax-H3 pipelines return a
   `PipelineState`. Tensors come only from:
   1. the LTX-2 runner, which passes `output_type="latent", return_dict=False` and gets a tuple of tensors
      ([ltx.py](../../../../xfuser/model_executor/models/runner_models/ltx.py), lines 190, 375, 644, 672 and 690), and its
      `upsample_pipe`;
   2. the Krea2 and Ideogram4 runners, if the user gives an `--output_type` other than `pil`: they pass the run argument
      `output_type` to the pipeline (`krea2.py:168`, `ideogram4.py:497`). The other runners do not pass it.
6. **Objects without a general rule** (static): `QwenImage21KVCache` (`kv_cache=` of the Qwen-Image-2.1 transformer),
   `BlockMask` in the named tuple `_PrefixBlockMask` (same file), and `MiniMaxH3VSAMetadata`, which holds a function in a field.
7. The CausalWan pipeline passes caches as lists of `dict` with tensors, and the transformer changes them in place.
8. NumPy arrays and `torch.Size` objects as arguments (static). They are rare, but they occur:
   1. `scheduler.set_timesteps()` gets a NumPy array as `sigmas=` from several pipelines, and a `torch.device`
      ([set-timesteps-encoder-types.md](set-timesteps-encoder-types.md): fact 1);
   2. an upsampling block of the diffusers UNet gets a `torch.Size` as `upsample_size=` if a spatial size of the sample is not a multiple of
      the total upsampling factor
      ([unet_2d_condition.py:1204-1205](/app/external/diffusers/src/diffusers/models/unets/unet_2d_condition.py#L1204-L1205)).

   The survey found no enum and no configuration object as an argument of a transformer, block, VAE or scheduler call.
9. **Image and video helpers of pipelines** (`image_processor`, `video_processor` of diffusers). Inputs (static): the xDiT
   pipelines give PIL images to `preprocess()` and `resize()`, for example
   [pipeline_wan_i2v.py:144](../../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L144) and
   [pipeline_qwen_image_edit.py:269-271](../../../../xfuser/model_executor/pipelines/pipeline_qwen_image_edit.py#L269-L271),
   and a tensor to `postprocess()` and `postprocess_video()`. Outputs (CPU run of `VideoProcessor`):
   1. `preprocess()` returns a tensor, and `resize()` of a PIL image returns a PIL image;
   2. `postprocess_video()` returns a NumPy array for `output_type="np"` (the default), a tensor for `"pt"`, and nested lists of
      PIL images for `"pil"`.
10. `torch.from_numpy(np.array(np.asarray(x), copy=True))` turns such a NumPy array, and a PIL image of the modes RGB, L and 1,
    into a tensor with the same values. `torch.from_numpy(np.array(x))` does the same, also for the modes RGBA, I;16 and F, for
    read-only arrays and for negative strides. Both raise `TypeError` for arrays of objects, strings, dates, records and
    `longdouble`, and `ValueError` for a byte order that is not native. For a palette image (mode P), the tensor has the
    palette indices only, so two images with different palettes can give equal tensors. A masked array loses its mask.

## Consequences

1. The call of a whole pipeline has tensors as outputs only in the cases of item: fact 5. A tool that accepts only tensors as outputs
   cannot test the other pipelines. A tool that also converts NumPy arrays and PIL images can compare the NumPy output of the Wan
   pipeline, but not the `PipelineState` of the MiniMax-H3 pipelines.
2. The traced calls of the entry `wan2_2.default.gfx950` need only tensors, `None`, `bool`, `tuple` and `dict`. No trace of
   `wan2_2.quantgemm_quantattn.gfx950` exists ([wan22-spike-a-results.md](wan22-spike-a-results.md), [wan22-spike-b-results.md](wan22-spike-b-results.md)).
3. A rebuild of input dataclasses with `cls(**fields)` works for each dataclass of item: fact 2.

4. A test of `resize()`, or of a postprocessing helper with NumPy or PIL output, needs these types as outputs, not only as inputs.

## Limits

1. The trace used small random models of diffusers, not the xDiT wrappers, not whole pipelines and not text encoders.
   The test module of `AutoencoderKL` did not run, because the package `parameterized` is missing.
2. The static survey covers the runner models and pipelines at one commit. A search can miss a value that is made
   dynamically.

## How the facts were established

item: fact 1: CPU trace on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2
([component-argument-types_code.md](component-argument-types_code.md)), which builds the models from the test classes of
diffusers. item: facts 2-8: reading and searching the cited sources on 2026-12-23. item: facts 9-10: the same, and a CPU run
of `VideoProcessor(vae_scale_factor=8)` with a random image of 64x48 pixels and a random video tensor (NumPy, Pillow 12.3.0).
