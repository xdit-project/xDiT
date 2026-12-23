# Types in `set_timesteps()` arguments and in the outputs of VAE and text encoders

## Facts

"Static" means that the source was read, not run.

1. **Scheduler method** (CPU run). `retrieve_timesteps()` of the diffusers Flux pipeline, called with a `torch.device` and
   `np.linspace(...)`, passes a `numpy.ndarray` as `sigmas=` and the `torch.device` as `device=` to
   `scheduler.set_timesteps()`.
   1. xDiT pipelines that make such an array for `retrieve_timesteps()` (static): Flux
      ([pipeline_flux.py:275-291](../../../../xfuser/model_executor/pipelines/pipeline_flux.py#L275-L291)), Flux2, Flux Control,
      Lumina2, Qwen-Image and Qwen-Image-Edit.
   2. The Wan I2V pipeline passes no array, but `device=self._execution_device`
      ([pipeline_wan_i2v.py:139](../../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L139), static). It also gives the
      device to `encode_prompt()`, and a dtype and the device to `prepare_latents()`.
2. **VAE encoder output** (CPU run). `AutoencoderKL.encode()` returns a `DiagonalGaussianDistribution`, as `latent_dist` of an
   `AutoencoderKLOutput`, or as the only item of a tuple with `return_dict=False`. The [distribution](/app/external/diffusers/src/diffusers/models/autoencoders/vae.py#L687) is neither a dataclass nor a mapping. [AutoencoderKLWan.encode()](/app/external/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_wan.py#L1176-L1185) builds the same two forms (static). The tested `AutoencoderKL.decode()` output had only a tensor leaf.
3. **Text encoder output** (CPU run). The output of `Qwen3Model` and `MistralModel` with default arguments has a
   `DynamicCache` in `["past_key_values"]`. With `use_cache=False` it has only tensors. The decoder layers get the
   `DynamicCache` as the argument `past_key_values`. `UMT5EncoderModel`, the text encoder class of Wan, returns no such object.
   1. The diffusers pipelines of Qwen-Image, Qwen-Image-Edit, Z-Image and HunyuanVideo do not pass `use_cache` (static).
      The Flux2 Klein pipeline passes `use_cache=False` (static).

## Consequences

1. A tool that permits only tensors, plain values, generators and images as inputs rejects each `set_timesteps()` call that
   gets a `torch.device`, also for Wan.
2. A tool that accepts only tensors, arrays, images and plain values as output leaves rejects `vae.encode()`, and the text
   encoders of item: fact 3 that run with their default cache setting.

## How the facts were established

CPU probe on 2026-12-23 with small random models, Python 3.12.3, torch 2.13.0+git3369fa2, transformers 5.16.1, diffusers in
`/app/external/diffusers` ([set-timesteps-encoder-types_code.md](set-timesteps-encoder-types_code.md)). The static items come
from the cited sources and from the pipeline sources of diffusers. No real checkpoint and no xDiT runner ran.
