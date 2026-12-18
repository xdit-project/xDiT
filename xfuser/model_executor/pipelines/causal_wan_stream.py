"""CausalWan generation as a stream: one block of frames at a time, steerable by prompt.

``CausalWanStream`` runs the same block loop as ``xFuserCausalWanPipeline.__call__``:
denoise a block with the DMD steps, then write it into the key/value caches as clean
context. It returns each block as soon as it is done, decoded with a causal VAE decode
that keeps its cache between blocks, so the joined blocks form one continuous video.

With a fixed length the noise is drawn as in ``__call__`` (one tensor for the whole video),
so the same seed gives the video of ``__call__`` up to small numerical differences.
Without a length the stream draws each block's noise when it starts and evicts the
oldest frames from the key/value caches (keeping the sink frames), so it can continue
until it is closed.
"""

from typing import List, Optional

import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor


class CausalWanStream:
    def __init__(
        self,
        pipe,
        prompt: str,
        image=None,
        height: int = 480,
        width: int = 832,
        num_frames: Optional[int] = 81,
        generator: Optional[torch.Generator] = None,
        num_frames_per_block: int = 3,
        sliding_window_num_frames: int = 21,
        context_noise: int = 0,
        local_attn_size: int = -1,
        sink_size: int = 0,
        max_attention_size: int = 32760,
        dmd_denoising_steps: Optional[List[int]] = None,
        flow_shift: Optional[float] = None,
        max_sequence_length: int = 512,
    ) -> None:
        self.pipe = pipe
        self.generator = generator
        self.height, self.width = height, width
        self.context_noise = context_noise
        self.local_attn_size, self.sink_size, self.max_attention_size = local_attn_size, sink_size, max_attention_size
        self.max_sequence_length = max_sequence_length
        pipe.check_inputs(prompt, None, image, height, width, guidance_scale=0.0)
        pipe._guidance_scale = 0.0
        pipe._guidance_scale_2 = 0.0
        self.device = pipe._execution_device
        transformer = pipe.transformer
        self.dtype = transformer.dtype
        self.prompt_embeds = self._encode(prompt)
        self.image_embeds = None
        if image is not None and transformer.config.image_dim is not None:
            self.image_embeds = pipe.encode_image(image, self.device).to(self.dtype)

        scale_t, scale_s = pipe.vae_scale_factor_temporal, pipe.vae_scale_factor_spatial
        _, p_h, p_w = transformer.config.patch_size
        self.frame_seq_length = (height // (scale_s * p_h)) * (width // (scale_s * p_w))
        self.latent_shape = (1, pipe.vae.config.z_dim, height // scale_s, width // scale_s)
        num_blocks = len(transformer.blocks)
        heads, head_dim = transformer.config.num_attention_heads, transformer.config.attention_head_dim
        kv_size = self.frame_seq_length * sliding_window_num_frames
        self.kv_cache = pipe._initialize_kv_cache(1, num_blocks, heads, head_dim, kv_size, self.dtype, self.device)
        self.kv_cache_2 = pipe._initialize_kv_cache(1, num_blocks, heads, head_dim, kv_size, self.dtype, self.device)
        self.crossattn_cache = pipe._initialize_crossattn_cache(
            1, max_sequence_length, num_blocks, heads, head_dim, self.dtype, self.device
        )
        self.boundary = pipe.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps
        self.timesteps, self.num_high_noise_steps, self.sigma_boundary = pipe._compute_dmd_timesteps(
            dmd_denoising_steps, self.boundary, flow_shift, self.device
        )
        self.block_size = num_frames_per_block

        # Fixed length: the latent noise of the whole video, as __call__ draws it.
        self.latents = None
        self.block_sizes: Optional[List[int]] = None
        if num_frames is not None:
            if num_frames % scale_t != 1:
                num_frames = num_frames // scale_t * scale_t + 1
            num_latent_frames = (num_frames - 1) // scale_t + 1
            self.latents = pipe.prepare_latents(
                1, self.latent_shape[1], height, width, num_frames, torch.float32, self.device, generator
            )
            self.block_sizes = pipe._compute_block_sizes(num_latent_frames, num_frames_per_block, self.boundary)

        self.start = 0
        self.pending: List[torch.Tensor] = []
        if image is not None:
            self._seed_image(image)
        elif self.block_sizes is None:
            self.block_sizes_open_first = 1
        self._decode_cache = [None] * pipe.vae._cached_conv_counts["decoder"]
        self._decoded_frames = 0

    # Text

    def _encode(self, prompt: str) -> torch.Tensor:
        embeds, _ = self.pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=None,
            do_classifier_free_guidance=False,
            num_videos_per_prompt=1,
            max_sequence_length=self.max_sequence_length,
            device=self.device,
        )
        return embeds.to(self.dtype)

    def set_prompt(self, prompt: str) -> None:
        """Condition the blocks that have not started on ``prompt``."""
        self.prompt_embeds = self._encode(prompt)
        # The cross-attention keys and values of the old prompt are cached per layer.
        for layer in self.crossattn_cache:
            layer["is_init"] = False

    # Generation

    def _attention_args(self, kv_cache, start: int) -> dict:
        return self.pipe._build_causal_attn_args(
            kv_cache,
            self.crossattn_cache,
            start,
            self.frame_seq_length,
            self.local_attn_size,
            self.sink_size,
            self.max_attention_size,
            None,
        )

    def _forward(self, model, kv_cache, latents, timestep, start: int):
        with model.cache_context("cond"):
            return model(
                hidden_states=latents.to(self.dtype),
                timestep=timestep,
                encoder_hidden_states=self.prompt_embeds,
                encoder_hidden_states_image=self.image_embeds,
                attention_kwargs=self._attention_args(kv_cache, start),
                return_dict=False,
            )

    def _seed_image(self, image) -> None:
        pipe, vae = self.pipe, self.pipe.vae
        pixels = pipe.video_processor.preprocess(image, height=self.height, width=self.width)
        pixels = pixels.to(self.device, dtype=torch.float32)
        latent = vae.encode(pixels.unsqueeze(2).to(vae.dtype)).latent_dist.mean.float()
        latent = (latent - self._latents_mean(latent)) / self._latents_std(latent)
        zero = torch.zeros([1], device=self.device, dtype=torch.long)
        self._forward(pipe.transformer, self.kv_cache, latent, zero, 0)
        self._forward(pipe.transformer_2, self.kv_cache_2, latent, zero, 0)
        if self.latents is not None:
            self.latents[:, :, :1] = latent
            self.block_sizes.pop(0)
        self.pending.append(latent)
        self.start = 1

    def _latents_mean(self, like: torch.Tensor) -> torch.Tensor:
        config = self.pipe.vae.config
        return torch.tensor(config.latents_mean).view(1, config.z_dim, 1, 1, 1).to(like.device, like.dtype)

    def _latents_std(self, like: torch.Tensor) -> torch.Tensor:
        config = self.pipe.vae.config
        return torch.tensor(config.latents_std).view(1, config.z_dim, 1, 1, 1).to(like.device, like.dtype)

    @property
    def done(self) -> bool:
        return self.block_sizes is not None and not self.block_sizes

    @torch.no_grad()
    def next_block(self) -> np.ndarray:
        """Generate the next block; return its frames as ``uint8 [T, H, W, 3]``."""
        if self.done:
            raise StopIteration
        if self.block_sizes is not None:
            size = self.block_sizes.pop(0)
            noise = self.latents[:, :, self.start : self.start + size].clone()
        else:
            size = getattr(self, "block_sizes_open_first", None) or self.block_size
            self.block_sizes_open_first = None
            noise = randn_tensor(
                (1, self.latent_shape[1], size, *self.latent_shape[2:]),
                generator=self.generator,
                device=self.device,
                dtype=torch.float32,
            )
        block = self._denoise(noise)
        if self.latents is not None:
            self.latents[:, :, self.start : self.start + size] = block
        # Write the finished block into the caches as clean context.
        context = torch.zeros([1], device=self.device, dtype=torch.long) + self.context_noise
        self._forward(self.pipe.transformer, self.kv_cache, block, context, self.start)
        self._forward(self.pipe.transformer_2, self.kv_cache_2, block, context, self.start)
        self.start += size
        self.pending.append(block)
        latents = torch.cat(self.pending, dim=2)
        self.pending = []
        return self._decode(latents)

    def _denoise(self, noise_bcthw: torch.Tensor) -> torch.Tensor:
        pipe = self.pipe
        x = noise_bcthw.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W]
        shape = x.shape
        for index, t in enumerate(self.timesteps):
            high_noise = t >= self.boundary
            model = pipe.transformer if high_noise else pipe.transformer_2
            kv_cache = self.kv_cache if high_noise else self.kv_cache_2
            flat = x.flatten(0, 1).clone()
            timestep = t.expand(1)
            noise_pred = self._forward(model, kv_cache, x.permute(0, 2, 1, 3, 4), timestep, self.start)[0]
            noise_pred = noise_pred.permute(0, 2, 1, 3, 4).flatten(0, 1)
            sigma = pipe._get_sigma_for_timestep(pipe.scheduler, t.unsqueeze(0)).expand(noise_pred.shape[0])
            if high_noise:
                boundary = self.sigma_boundary.expand(noise_pred.shape[0])
                predicted = pipe._pred_noise_to_x_bound(noise_pred, flat, sigma, boundary)
            else:
                predicted = pipe._pred_noise_to_pred_video(noise_pred, flat, sigma)
            predicted = predicted.unflatten(0, shape[:2])
            if index < len(self.timesteps) - 1:
                next_sigma = pipe._get_sigma_for_timestep(pipe.scheduler, self.timesteps[index + 1].unsqueeze(0))
                next_sigma = next_sigma.expand(noise_pred.shape[0])
                fresh = randn_tensor(shape, generator=self.generator, device=self.device, dtype=predicted.dtype)
                fresh = fresh.flatten(0, 1)
                if index < self.num_high_noise_steps - 1:
                    boundary = self.sigma_boundary.expand(noise_pred.shape[0])
                    x = pipe._add_noise_high(predicted.flatten(0, 1), fresh, next_sigma, boundary).unflatten(
                        0, shape[:2]
                    )
                elif index == self.num_high_noise_steps - 1:
                    x = predicted
                else:
                    x = pipe._add_noise(predicted.flatten(0, 1), fresh, next_sigma).unflatten(0, shape[:2])
            else:
                x = predicted
        return x.permute(0, 2, 1, 3, 4)

    # Decoding

    def _decode(self, latents: torch.Tensor) -> np.ndarray:
        """Decode latent frames in order, continuing the causal VAE cache of earlier blocks."""
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        vae = self.pipe.vae
        latents = latents.to(vae.dtype)
        latents = latents * self._latents_std(latents) + self._latents_mean(latents)
        x = vae.post_quant_conv(latents)
        outputs = []
        for index in range(x.shape[2]):
            out = vae.decoder(
                x[:, :, index : index + 1],
                feat_cache=self._decode_cache,
                feat_idx=[0],
                first_chunk=self._decoded_frames == 0,
            )
            self._decoded_frames += 1
            outputs.append(out)
        video = torch.cat(outputs, dim=2)
        if vae.config.patch_size is not None:
            video = unpatchify(video, patch_size=vae.config.patch_size)
        video = torch.clamp(video, min=-1.0, max=1.0)
        frames = self.pipe.video_processor.postprocess_video(video, output_type="np")[0]
        return (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    def close(self) -> None:
        self.kv_cache = self.kv_cache_2 = self.crossattn_cache = None
        self.latents = None
        self._decode_cache = None
