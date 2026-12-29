"""VAE discovery, configuration, and runtime orchestration for runner models."""

import contextlib
import functools
import os
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from distvae.vae import ParallelContext, VAERowSplitError, latent_rows, mark
from distvae.vae import parallel as vae_parallel
from distvae.vae import tile_parallel as vae_tile_parallel
from distvae.vae import tiling as vae_tiling

from xfuser.core.attention.requirements import device_arch
from xfuser.core.distributed.parallel_state import (
    get_vae_parallel_group,
    get_vae_parallel_world_size,
)
from xfuser import envs
from xfuser.envs import _TORCH_GROUPNORM, _is_npu, aiter_group_norm
from xfuser.core.utils.runner_utils import (
    convert_model_convs_to_channels_last,
    log,
)


def _validate_vae_tile_pair(config, capabilities, settings, kind, minimum, constraint) -> None:
    names = tuple(f"vae_tile_{kind}_{axis}" for axis in ("height", "width"))
    flags = tuple(f"--{name}" for name in names)
    values = tuple(getattr(config, name, None) for name in names)
    asked = tuple(value is not None for value in values)
    joined_flags = " and ".join(flags)

    if asked[0] != asked[1]:
        raise ValueError(f"{joined_flags} must be provided together.")
    for value, flag in zip(values, flags):
        if value is not None and value < minimum:
            raise ValueError(f"{flag} must be {constraint}, got {value}.")
    if not asked[0]:
        return
    if not config.enable_tiling:
        raise ValueError(f"{joined_flags} require --enable_tiling.")
    if not capabilities.enable_tiling:
        raise ValueError(
            f"{joined_flags} configure tiled VAE decoding, which model {settings.model_name} does not support."
        )


def validate_vae_config(config, capabilities, settings) -> None:
    """Validate VAE-specific runner configuration without runner state."""
    _validate_vae_tile_pair(config, capabilities, settings, "size", 1, "positive")
    _validate_vae_tile_pair(config, capabilities, settings, "overlap", 0, "non-negative")


def validate_tiny_vae_config(config, settings) -> None:
    if not config.use_tiny_vae:
        if config.tiny_vae_variant is not None:
            raise ValueError("--tiny_vae_variant requires --use_tiny_vae.")
        return

    if settings.tiny_vae is None:
        raise ValueError(f"Model {settings.model_name} does not support --use_tiny_vae.")
    for flag in ("use_parallel_vae", "enable_tiling", "enable_slicing"):
        if getattr(config, flag):
            raise ValueError(f"--use_tiny_vae cannot be combined with --{flag}.")
    for kind in ("size", "overlap"):
        for axis in ("height", "width"):
            name = f"vae_tile_{kind}_{axis}"
            if getattr(config, name) is not None:
                raise ValueError(f"--use_tiny_vae cannot be combined with --{name}.")
    from .loading.tiny_vae import resolve_tiny_vae_variant

    resolve_tiny_vae_variant(settings.tiny_vae, config.tiny_vae_variant)


def _single_frame_forward(conv, forward_3d, x, cache_x=None):
    """A causal convolution's forward: one uncached frame as a 2D convolution, the rest as before."""
    if cache_x is not None or x.shape[2] != 1:
        return forward_3d(x, cache_x)
    pad_w, _, pad_h, _, _, _ = conv._padding
    frame = F.conv2d(
        x[:, :, 0], conv.weight[:, :, -1], conv.bias, conv.stride[1:], (pad_h, pad_w), conv.dilation[1:], conv.groups
    )
    return frame.unsqueeze(2)


def fold_single_frame_causal_convs(model: torch.nn.Module, conv_types: Tuple[type, ...]) -> int:
    """Run `model`'s causal 3D convolutions as 2D convolutions where they see one uncached frame.

    A causal convolution pads time in front only, with zeros when no frame is cached. On one
    frame every temporal slice of its kernel but the last then multiplies zeros, so the 3D
    convolution equals a 2D one with that last slice: a third of the arithmetic for a kernel
    three frames deep, and no padded copy of the input. An image VAE built on a video VAE
    decodes exactly one such frame. Several frames, or a cached one, keep the 3D path.

    `conv_types` are the VAE's causal convolution classes: `nn.Conv3d` subclasses that pad by
    `_padding` (`F.pad` order, all of time's in front) in a `forward(x, cache_x=None)`, as
    diffusers' Qwen-Image VAE does. Returns the number of convolutions changed.
    """
    folded = 0
    for module in model.modules():
        if type(module) not in conv_types or "forward" in vars(module):
            continue
        # One output frame per input frame, from zero padding that precedes it.
        if module.kernel_size[0] != module._padding[4] + 1 or module.stride[0] != 1 or module.dilation[0] != 1:
            continue
        if module.padding != (0, 0, 0) or module.padding_mode != "zeros":
            continue
        module.forward = functools.partial(_single_frame_forward, module, module.forward)
        folded += 1
    return folded


# On these GPUs torch's attention kernel serves one head of 384 dimensions 2.5 to 4 times slower
# than one of 512 (65,536 tokens, the 2048x2048 Qwen-Image decode: MI350X 69 ms against 24 ms,
# MI325X 103 ms against 41 ms).
_ARCHS_PADDING_ATTENTION_HEADS = ("gfx942", "gfx950")
_SLOW_HEAD_DIM = 384
_PADDED_HEAD_DIM = 512


def single_head_attention_blocks() -> Tuple[type, ...]:
    """diffusers' VAE attention blocks with the layout `_padded_head_forward` reproduces."""
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageAttentionBlock
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock

    return (QwenImageAttentionBlock, WanAttentionBlock)


def _padded_head_forward(block, x):
    """A single-head VAE attention block's forward with the head zero-padded to `_PADDED_HEAD_DIM`.

    Zero dimensions add nothing to a dot product and come out as zeros, so the result is the
    same to the bit. The scale stays the unpadded head's.
    """
    identity = x
    batch, channels, frames, height, width = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    qkv = block.to_qkv(block.norm(x)).reshape(batch * frames, 1, channels * 3, -1).permute(0, 1, 3, 2)
    q, k, v = (F.pad(part, (0, _PADDED_HEAD_DIM - channels)) for part in qkv.chunk(3, dim=-1))
    x = F.scaled_dot_product_attention(q, k, v, scale=channels**-0.5)[..., :channels]
    x = x.squeeze(1).permute(0, 2, 1).reshape(batch * frames, channels, height, width)
    x = block.proj(x).view(batch, frames, channels, height, width)
    return x.permute(0, 2, 1, 3, 4) + identity


def pad_attention_heads(model: torch.nn.Module, block_types: Tuple[type, ...]) -> int:
    """Zero-pad the `_SLOW_HEAD_DIM`-wide attention heads of `model` (`_padded_head_forward`).

    `block_types` are the VAE's attention block classes: one head of `dim` channels computed by
    `norm`, `to_qkv` and `proj` over [batch, channels, frames, height, width], as in diffusers'
    Qwen-Image and Wan VAEs. Returns the number of attention blocks changed.
    """
    padded = 0
    for module in model.modules():
        if type(module) not in block_types or "forward" in vars(module):
            continue
        if module.dim != _SLOW_HEAD_DIM:
            continue
        module.forward = functools.partial(_padded_head_forward, module)
        padded += 1
    return padded


_MIOPEN_SUGGEST_NHWC = "PYTORCH_MIOPEN_SUGGEST_NHWC"


def _decoder_uses_nhwc(vae, user_value) -> bool:
    return bool(torch.version.hip) and user_value in (None, "1") and not getattr(vae, "_xfuser_distvae_decoder", False)


def _suggest_nhwc_while_running(module: torch.nn.Module) -> None:
    """Set ``PYTORCH_MIOPEN_SUGGEST_NHWC=1`` for the duration of each call of `module`.

    PyTorch reads the variable at each convolution (`miopen_conv_suggest_memory_format`
    in ATen's ``native/ConvUtils.h``). Set for the whole process, it
    would also move convolutions with a channels-last input to NHWC elsewhere, such
    as a VAE encoder fed by diffusers' image processor.
    """

    def set_variable(_module, _args):
        os.environ[_MIOPEN_SUGGEST_NHWC] = "1"

    def clear_variable(_module, _args, _output):
        os.environ.pop(_MIOPEN_SUGGEST_NHWC, None)

    module.register_forward_pre_hook(set_variable)
    module.register_forward_hook(clear_variable, always_call=True)


# VAEs that decode faster, or in less memory, with the sharded decode's kernels on one rank than with their own
# decoder compiled (one MI355X, bf16): Wan2.1 at 720x1280x81 0.91 s against 1.95 s, Qwen-Image-2.1 at 2048x2048
# 164 ms in both, with 10 GiB against 23 GiB. The GroupNorm image decoders are faster compiled (26 ms against
# 17 ms), and HunyuanVideo-1.5 decodes its whole clip at once, in some 160 GiB.
_SINGLE_RANK_SHARDED = ("AutoencoderKLWan", "AutoencoderKLQwenImage21")
# The architectures where the single-rank decode was measured to win. AITER's FlyDSL conv runs on gfx950 only here, so
# gfx942 takes the Triton conv, with tiles picked on MI355X: on one MI325X the Wan2.1 decode at 720p then takes 2.76 s,
# against 2.26 s compiled with NHWC convolutions (2.00 s with BLOCK_K=32, a gfx942 tile still to measure). Other GPUs,
# RDNA4 included, keep the VAE's own decoder: the Wan decode's peak memory triples at 720p (10 to 29 GiB).
_ARCHS_SINGLE_RANK_SHARDED = ("gfx950",)


# The Wan decoder's causal cache and DistVAE's halo buffers change what its
# frames guard on over the first decodes, past Dynamo's default of 8.
_DISTVAE_RECOMPILE_LIMIT = 64


def _patch_compile_config_while_running(module: torch.nn.Module, dynamo: dict, inductor: dict) -> None:
    """Patch Dynamo's and Inductor's config by `dynamo` and `inductor` for the duration of each call of `module`.

    `module` is a compiled wrapper, whose hooks run outside the graph, so the
    patch covers its traces, compiles and guard checks and nothing else compiled.
    """
    import torch._inductor.config as inductor_config

    patches = []

    def enter(_module, _args):
        stack = contextlib.ExitStack()
        stack.enter_context(torch._dynamo.config.patch(**dynamo))
        stack.enter_context(inductor_config.patch(**inductor))
        patches.append(stack)

    def leave(_module, _args, _output):
        patches.pop().close()

    module.register_forward_pre_hook(enter)
    module.register_forward_hook(leave, always_call=True)


def _swap_group_norms(model: torch.nn.Module, group_norm_cls) -> int:
    """Replace unhooked torch GroupNorms with group_norm_cls and return the number swapped."""
    if group_norm_cls is None:
        return 0
    swapped = 0
    for parent in list(model.modules()):
        for name, child in parent.named_children():
            if type(child) is not _TORCH_GROUPNORM:
                continue
            # Replacing a GroupNorm would discard hooks attached to it.
            if (
                hasattr(child, "_diffusers_hook")
                or hasattr(child, "_hf_hook")
                or child._forward_pre_hooks
                or child._forward_hooks
            ):
                continue
            norm = group_norm_cls(child.num_groups, child.num_channels, child.eps, child.affine)
            norm.weight, norm.bias = child.weight, child.bias
            norm.train(child.training)
            setattr(parent, name, norm)
            swapped += 1
    return swapped


class VAEManager:
    """Owns all VAE-specific policy used by runner-model lifecycles."""

    def __init__(self, config, capabilities, settings) -> None:
        self.config = config
        self.capabilities = capabilities
        self.settings = settings
        self._overlap_sample_shapes = {}

    def decoding_vaes(self, pipes) -> List:
        """Return every unique VAE decoded by the supplied pipeline stages."""
        vaes = []
        for candidate in pipes:
            vae = getattr(candidate, "vae", None)
            if vae is not None and not any(vae is seen for seen in vaes):
                vaes.append(vae)
        return vaes

    def enable_options(self, vaes) -> None:
        """Apply slicing, tiling, exact plans, decode wrappers and padded attention heads."""
        self.pad_attention_heads(vaes)
        tiling_flag = self._tiling_flag()
        for vae in vaes:
            if self.config.enable_slicing:
                vae_tiling.require_vae_support(vae, "slicing", "--enable_slicing")
                log(f"Enabling VAE slicing on {type(vae).__name__}...")
                vae.enable_slicing()

            applied_shape = None
            if self._tiles(vae):
                native_shape = vae_tiling.tile_shape(vae)
                if tiling_flag is not None:
                    vae_tiling.require_vae_support(vae, "tiling", tiling_flag)
                    log(f"Enabling VAE tiling on {type(vae).__name__}...")
                    vae.enable_tiling()
                applied_shape = self._apply_vae_tile_shape(vae)
                self._check_tiles_against_parallel_vae(vae, native_shape)
                self._install_vae_tiled_decode(vae)
            self._install_vae_decode_guard(vae, applied_shape)

    def fold_single_frame_convs(self, vaes, conv_types: Tuple[type, ...]) -> None:
        """Run the decoders' causal 3D convolutions as 2D ones on single frames (`fold_single_frame_causal_convs`).

        For a runner whose VAE only sees single frames. The encoder keeps its 3D convolutions:
        an edited image follows the last bits of its input latents through every step, and
        encoding is a small part of such a call. Not where the parallel VAE owns the decoder
        (`_decodes_with_its_own_layers`).
        """
        for vae in vaes:
            if not self._decodes_with_its_own_layers(vae):
                continue
            folded = fold_single_frame_causal_convs(vae.decoder, conv_types)
            if folded:
                log(f"{type(vae).__name__}: {folded} causal 3D decoder convolutions run as 2D on single frames.")

    def pad_attention_heads(self, vaes) -> None:
        """Zero-pad the VAEs' attention heads where that is the faster kernel (`pad_attention_heads`).

        Also under the parallel VAE: its adapter gathers the whole sequence and calls the block.
        """
        if device_arch().split(":")[0] not in _ARCHS_PADDING_ATTENTION_HEADS:
            return
        block_types = single_head_attention_blocks()
        for vae in vaes:
            padded = pad_attention_heads(vae, block_types)
            if padded:
                log(f"{type(vae).__name__}: {padded} attention heads zero-padded to {_PADDED_HEAD_DIM} dimensions.")

    def _decodes_with_its_own_layers(self, vae) -> bool:
        """Return whether `vae` decodes through its own decoder layers.

        It does on one rank, and under ``--use_parallel_vae`` where each rank decodes whole
        tiles. Where the parallel VAE shards rows instead, it owns the decoder: its adapter
        runs the layers itself, with its own convolutions.
        """
        if not self.config.use_parallel_vae:
            return True
        return self._tiles(vae) and vae_tiling.supports_tile_parallel(vae)

    def prepare_run(self, vaes, input_args) -> None:
        """Apply shape-dependent VAE options for the current invocation."""
        if self._requested_vae_tile_overlap() is None:
            return
        sample_shape = (input_args["height"], input_args["width"])
        for vae in vaes:
            key = id(vae)
            if self._overlap_sample_shapes.get(key) == sample_shape:
                continue
            self._apply_vae_tile_overlap(vae, sample_shape)
            self._overlap_sample_shapes[key] = sample_shape

    def _tiling_flag(self) -> Optional[str]:
        """Return the flag asking this run to tile its VAE decode."""
        return "--enable_tiling" if self.config.enable_tiling else None

    def _tiles(self, vae) -> bool:
        """Return whether this VAE's decode will be cut into tiles."""
        return self._tiling_flag() is not None or getattr(vae, "use_tiling", False)

    def setup_parallel_vae(self, vaes) -> None:
        """Shard VAE decode, and capability-selected encode, across the VAE group."""
        coordinator = get_vae_parallel_group()
        vae_group = coordinator.device_group
        tile_context = ParallelContext(
            group=vae_group,
            rank=coordinator.rank_in_group,
            world_size=coordinator.world_size,
            patch_dim=-2,
            global_ranks=tuple(coordinator.ranks),
        )
        log(
            f"VAE parallel group: world_size={coordinator.world_size}, rank={coordinator.rank_in_group}",
            debug=True,
        )
        try:
            from diffusers.models import AutoencoderKLMiniMaxH3
        except ImportError:
            AutoencoderKLMiniMaxH3 = None
        try:
            from diffusers.models import AutoencoderKLMiniMaxH3Image
        except ImportError:
            AutoencoderKLMiniMaxH3Image = None

        for vae in vaes:
            if getattr(self.config, "parallel_vae_impl", "distvae") == "sharded":
                from xfuser.model_executor.layers.vae_sharded import decode as vae_sharded

                # Group and sequential offload hook the leaf modules, whose weights the sharded decode reads
                # without calling them.
                leaf_offload = self.config.enable_group_cpu_offload or self.config.enable_sequential_cpu_offload
                if vae_sharded.supports(vae) and not self._tiles(vae) and not leaf_offload:
                    encoder = self.capabilities.use_parallel_vae_encoder and vae_sharded.supports_encoder(vae)
                    halo = vae_sharded.install(
                        vae, vae_group, halo=getattr(self.config, "parallel_vae_halo", "auto"), encoder=encoder
                    )
                    log(
                        f"Parallel VAE {'decode and encode' if encoder else 'decode'} on {type(vae).__name__}: "
                        f"row-sharded over {coordinator.world_size} ranks, halo rows over {halo}."
                    )
                    # the decoder only: a GroupNorm encoder runs whole on AITER (faster than DistVAE's split)
                    if self.capabilities.use_parallel_vae_encoder and not encoder:
                        swapped = _swap_group_norms(vae.encoder, aiter_group_norm())
                        if swapped:
                            log(
                                f"{type(vae).__name__} encoder runs whole on every rank, {swapped} GroupNorms on AITER."
                            )
                        else:
                            adapter = vae_parallel.parallelize_encoder(vae, vae_group)
                            log(f"Parallel VAE encoder enabled on {type(vae).__name__} via {adapter}.")
                    continue
                log(
                    f"--parallel_vae_impl sharded does not support {type(vae).__name__} with this "
                    "configuration; using DistVAE."
                )
            if AutoencoderKLMiniMaxH3 is not None and isinstance(vae, AutoencoderKLMiniMaxH3):
                from xfuser.model_executor.models.runner_models.minimax_h3 import (
                    install_minimax_h3_vae_tile_parallel,
                )

                install_minimax_h3_vae_tile_parallel(vae)
                continue
            if AutoencoderKLMiniMaxH3Image is not None and isinstance(vae, AutoencoderKLMiniMaxH3Image):
                from xfuser.model_executor.models.runner_models.minimax_h3_image import (
                    install_minimax_h3_image_tiled_decode,
                )

                install_minimax_h3_image_tiled_decode(vae, coordinator)
                continue
            tile_parallel = vae_tiling.supports_tile_parallel(vae)
            if tile_parallel and self._tiles(vae):
                mark(vae, tile_context)
                log(
                    "Parallel VAE will assign complete tiles of "
                    f"{type(vae).__name__} to ranks instead of sharding rows within each tile."
                )
            elif tile_parallel and vae_parallel.decoder_adapter_name(vae) is None:
                raise ValueError(
                    f"--use_parallel_vae can only distribute {type(vae).__name__} by whole tiles: add --enable_tiling."
                )
            else:
                adapter = vae_parallel.parallelize_decoder(vae, vae_group)
                vae._xfuser_distvae_decoder = True
                log(f"Parallel VAE decoder enabled on {type(vae).__name__} via {adapter}.")
            if self.capabilities.use_parallel_vae_encoder:
                adapter = vae_parallel.parallelize_encoder(vae, vae_group)
                log(f"Parallel VAE encoder enabled on {type(vae).__name__} via {adapter}.")

    def setup_single_rank_decode(self, vaes) -> None:
        """Decode the `_SINGLE_RANK_SHARDED` VAEs with the sharded decode on each rank alone.

        Where the parallel VAE is off, every rank that decodes does so alone. The sharded decode
        over a group of one exchanges no halo rows and gathers nothing: what is left are its
        fused kernels. Its conditions are those of ``--parallel_vae_impl sharded`` (bf16, no
        tiling, no leaf offload), on the ROCm architectures it was measured on
        (`_ARCHS_SINGLE_RANK_SHARDED`). A runner opts in with `_decodes_vae_sharded_on_one_rank`.
        XDIT_VAE_SHARDED_SINGLE_RANK=0 turns this off. Collective: every rank must call it with
        the same VAEs.
        """
        if self.config.use_parallel_vae or envs.XDIT_VAE_SHARDED_SINGLE_RANK == "0":
            return
        if torch.version.hip is None or not dist.is_initialized():
            return
        if device_arch().split(":")[0] not in _ARCHS_SINGLE_RANK_SHARDED:
            return
        if self.config.enable_group_cpu_offload or self.config.enable_sequential_cpu_offload:
            return
        from xfuser.model_executor.layers.vae_sharded import decode as vae_sharded

        eligible = [
            vae
            for vae in vaes
            if type(vae).__name__ in _SINGLE_RANK_SHARDED and vae_sharded.supports(vae) and not self._tiles(vae)
        ]
        if not eligible:
            return
        # new_subgroups is collective over the world; on one process the world is the group of one
        group = dist.group.WORLD if dist.get_world_size() == 1 else dist.new_subgroups(group_size=1)[0]
        for vae in eligible:
            vae_sharded.install(vae, group, halo="nccl")
            log(f"VAE decode on {type(vae).__name__}: the sharded decode's kernels on one rank.")

    def convert_to_channels_last(self, vaes) -> None:
        """Convert every supplied decoding VAE to channels-last exactly once."""
        for vae in vaes:
            self._convert_one_vae_to_channels_last(vae)

    @staticmethod
    def _latent_to_channels_last(z):
        if isinstance(z, torch.Tensor):
            if z.ndim == 4:
                return z.to(memory_format=torch.channels_last)
            if z.ndim == 5:
                return z.to(memory_format=torch.channels_last_3d)
        return z

    def _convert_one_vae_to_channels_last(self, vae) -> None:
        if getattr(vae, "_xfuser_decode_channels_last", False):
            return
        if _is_npu():
            # torch_npu rejects channels_last / channels_last_3d; keep contiguous.
            log("channels_last VAE memory format is not supported on NPU; keeping contiguous", debug=True)
            return
        convert_model_convs_to_channels_last(vae)

        original_decode = vae.decode

        @functools.wraps(original_decode)
        def decode_wrapper(*args, **kwargs):
            if args:
                args = (self._latent_to_channels_last(args[0]), *args[1:])
            elif "z" in kwargs:
                kwargs["z"] = self._latent_to_channels_last(kwargs["z"])
            return original_decode(*args, **kwargs)

        vae.decode = decode_wrapper
        vae._xfuser_decode_channels_last = True

    def _compilable_decoders(self, vaes, distvae: bool = False, tile_parallel: bool = False):
        """Yield ``(vae, decoder)`` for each decoder the compile policy covers.

        ``torch.compile(vae)`` would be a no-op: pipelines call ``vae.decode``,
        not ``vae.forward``, so the compiled wrapper is never entered.  The
        decoder submodule is the thing whose ``forward`` actually runs.

        Under ``--use_parallel_vae`` it yields only a decoder DistVAE sharded,
        with `distvae`, and a decoder whose VAE hands whole tiles to ranks, with
        `tile_parallel`: each rank runs the unchanged decoder on its tiles, and
        the tiles are exchanged outside it. The sharded decode
        (``--parallel_vae_impl sharded``) runs fused kernels and SDMA halos Dynamo
        cannot trace, and model-specific decodes own their execution. It passes
        over a decoder that is compiled already or that the sharded decode runs on
        one rank (`setup_single_rank_decode`).
        """
        if self.config.use_parallel_vae and not (distvae or tile_parallel):
            return
        for vae in vaes:
            decoder = getattr(vae, "decoder", None)
            if decoder is None or isinstance(decoder, torch._dynamo.OptimizedModule):
                continue
            if self.config.use_parallel_vae and not (
                (distvae and getattr(vae, "_xfuser_distvae_decoder", False))
                or (tile_parallel and vae_tile_parallel.context_of(vae) is not None)
            ):
                continue
            if hasattr(vae, "_xfuser_sharded_ctx"):
                continue
            yield vae, decoder

    def prepare_nhwc_decoder_weights(self, vaes, *, distvae: bool = False, tile_parallel: bool = False) -> None:
        """Convert eligible weights before offload hooks capture their CPU copies."""
        user_value = os.environ.get(_MIOPEN_SUGGEST_NHWC)
        for vae, decoder in self._compilable_decoders(vaes, distvae=distvae, tile_parallel=tile_parallel):
            if _decoder_uses_nhwc(vae, user_value):
                convert_model_convs_to_channels_last(decoder)

    def compile_decoders(
        self,
        vaes,
        mode: str = "default",
        nhwc_convs: bool = False,
        static_shapes: bool = False,
        distvae: bool = False,
        tile_parallel: bool = False,
    ) -> None:
        """Compile each VAE's decoder.

        ``mode`` defaults to "default" rather than the caller's compile mode on
        purpose: under CUDA Graphs the decoded image would live in the graph's
        buffer pool and be valid only until the next replay, and the transformer
        replays many times between one decode and the next.

        ``nhwc_convs`` (ROCm): store the decoder's convolution weights
        channels-last, and set ``PYTORCH_MIOPEN_SUGGEST_NHWC=1`` while the decoder
        runs, so MIOpen runs its convolutions in NHWC. Its CK kernels are NHWC, and
        on NCDHW tensors MIOpen transposes every input and output around them. A
        value the user set stands: PyTorch takes only ``1`` as on, and with any
        other value the weights stay contiguous, the layout of the outputs. Not for
        a DistVAE decoder, whose convolutions on row bands run slower in NHWC.

        ``distvae``: also compile a decoder DistVAE sharded under
        ``--use_parallel_vae``. Dynamo traces its halo exchange
        (``batch_isend_irecv``) only with P2P compilation, enabled for the
        decoder's calls alone, and recompiles it past the default limit as the
        causal cache fills.

        On ROCm a decoder compiles with Inductor's ``inplace_buffers`` off, for
        its own calls alone.

        ``static_shapes`` gives each input shape a static graph of its own. A
        tiled decode has smaller tiles at the edges, and from the second shape
        on Dynamo would otherwise trace one dynamic-shape graph for all of them.

        ``tile_parallel``: also compile a decoder whose VAE hands whole tiles to
        ranks under ``--use_parallel_vae``. A runner opts in once it has measured
        it: without ``static_shapes``, the smaller edge tiles go through a
        dynamic-shape graph.

        The encoder stays eager, so its GroupNorms go back to AITER's, the faster
        kernel there (`xFuserModel._uses_aiter_group_norm`): on one MI325X, a
        1024x1024 image through the FLUX.2 encoder takes 23 ms with it, 44 ms with
        torch's.
        """
        kwargs = {"dynamic": False} if static_shapes else {}
        user_value = os.environ.get(_MIOPEN_SUGGEST_NHWC)
        for vae, decoder in self._compilable_decoders(vaes, distvae=distvae, tile_parallel=tile_parallel):
            distvae_decoder = getattr(vae, "_xfuser_distvae_decoder", False)
            nhwc = nhwc_convs and _decoder_uses_nhwc(vae, user_value)
            if nhwc:
                convert_model_convs_to_channels_last(decoder)
            vae.decoder = torch.compile(decoder, mode=mode, **kwargs)
            if nhwc and user_value is None:
                _suggest_nhwc_while_running(vae.decoder)
            dynamo = (
                {"enable_p2p_compilation": True, "recompile_limit": _DISTVAE_RECOMPILE_LIMIT} if distvae_decoder else {}
            )
            # https://github.com/pytorch/pytorch/issues/210212: an in-place buffer
            # that also feeds a reduction can sum a value already overwritten.
            inductor = {"inplace_buffers": False} if torch.version.hip else {}
            if dynamo or inductor:
                _patch_compile_config_while_running(vae.decoder, dynamo, inductor)
            encoder = getattr(vae, "encoder", None)
            swapped = _swap_group_norms(encoder, aiter_group_norm()) if encoder is not None else 0
            if swapped:
                log(f"{type(vae).__name__} encoder stays eager, {swapped} GroupNorms on AITER.")

    def _requested_vae_tile_shape(self) -> Optional[Tuple[int, int]]:
        height = getattr(self.config, "vae_tile_size_height", None)
        width = getattr(self.config, "vae_tile_size_width", None)
        if height is None or width is None:
            return None
        return height, width

    def _requested_vae_tile_overlap(self) -> Optional[Tuple[int, int]]:
        height = getattr(self.config, "vae_tile_overlap_height", None)
        width = getattr(self.config, "vae_tile_overlap_width", None)
        if height is None or width is None:
            return None
        return height, width

    def _apply_vae_tile_shape(self, vae) -> Optional[Tuple[int, int]]:
        """Apply and return the exact requested shape, or retain the default tile shape."""
        shape = self._requested_vae_tile_shape()
        if shape is None:
            return None
        height, width = shape
        plan = vae_tiling.tile_shape_plan(vae, height, width)
        if plan is None:
            native = vae_tiling.tile_shape(vae)
            native_shown = f" The VAE's default tile shape is {native[0]}x{native[1]}." if native is not None else ""
            raise ValueError(
                f"--vae_tile_size_height {height} with --vae_tile_size_width {width} "
                f"is not a shape this VAE ({type(vae).__name__}) can tile exactly."
                f"{native_shown} Choose dimensions compatible with the VAE's latent "
                "scale and tile stride."
            )
        vae_tiling.apply_tile_plan(vae, plan)
        log(f"VAE tile window set to {height}x{width}px ({', '.join(f'{a}={v}' for a, v in sorted(plan.items()))})")
        return shape

    def _apply_vae_tile_overlap(self, vae, sample_shape: Tuple[int, int]) -> None:
        """Apply exact per-axis output-pixel tile overlap when requested."""
        requested = self._requested_vae_tile_overlap()
        if requested is None:
            return
        overlap_height, overlap_width = requested
        plan = vae_tiling.tile_overlap_plan(
            vae,
            overlap_height,
            overlap_width,
            sample_shape=sample_shape,
        )
        if plan is None:
            shape = vae_tiling.tile_shape(vae)
            shape_shown = f"{shape[0]}x{shape[1]} pixels" if shape is not None else "an unknown pixel shape"
            raise ValueError(
                f"The requested VAE tile overlap of {overlap_height}x{overlap_width} pixels "
                f"is not exact for this VAE ({type(vae).__name__}) at its current tile shape "
                f"of {shape_shown}. Height and width are output pixels; use 0 for an inactive "
                "strip axis."
            )
        vae_tiling.apply_tile_plan(vae, plan)
        landed = vae_tiling.tile_overlap(vae)
        shown = f"{landed[0]}x{landed[1]}px" if landed is not None else f"{overlap_height}x{overlap_width}px"
        log(f"VAE tile overlap set to {shown} ({', '.join(f'{a}={v:g}' for a, v in sorted(plan.items()))})")

    def _check_tiles_against_parallel_vae(self, vae, native_shape: Optional[Tuple[int, int]]) -> None:
        """Refuse a tile holding fewer latent rows than row-sharding ranks."""
        if not (self.config.use_parallel_vae and self.capabilities.use_parallel_vae):
            return
        if vae_tile_parallel.context_of(vae) is not None:
            return
        ranks = get_vae_parallel_world_size()
        rows = latent_rows(vae)
        if ranks < 2 or rows is None or rows >= ranks:
            return
        shape = vae_tiling.tile_shape(vae)
        smallest = self._minimum_vae_tile_shape(vae, shape, native_shape, ranks)
        shown = f"{shape[0]}x{shape[1]}px" if shape is not None else "unknown-size"
        native_shown = f"{native_shape[0]}x{native_shape[1]}px" if native_shape is not None else "unknown"
        raise ValueError(
            f"A {shown} VAE tile contains {rows} latent rows, but --use_parallel_vae uses "
            f"{ranks} ranks and requires at least one latent row per rank"
            + (
                f"; the smallest tile shape that satisfies this requirement is "
                f"--vae_tile_size_height {smallest[0]} "
                f"--vae_tile_size_width {smallest[1]}."
                if smallest
                else f". No tile shape up to the VAE's default {native_shown} shape has enough "
                f"latent rows. Decode without tiling, increase --vae_tile_size_height and "
                "--vae_tile_size_width, or use fewer VAE ranks."
            )
        )

    @staticmethod
    def _minimum_vae_tile_shape(
        vae,
        shape: Optional[Tuple[int, int]],
        native_shape: Optional[Tuple[int, int]],
        min_latent_rows: int,
    ) -> Optional[Tuple[int, int]]:
        """Find the first exact plan with enough rows, preserving tile width."""
        if shape is None or native_shape is None:
            return None
        height, width = shape
        native_height = native_shape[0]
        if height > native_height:
            return None
        for candidate in range(height, native_height + 1):
            plan = vae_tiling.tile_shape_plan(vae, candidate, width)
            if plan is None:
                continue
            rows = latent_rows(vae, plan)
            if rows is not None and rows >= min_latent_rows:
                return candidate, width
        return None

    def _install_vae_tiled_decode(self, vae) -> None:
        """Install local or group-dispatched tiled decode when DistVAE provides one."""
        context = vae_tile_parallel.context_of(vae)
        if context is None:
            if self._requested_vae_tile_shape() is None and self._requested_vae_tile_overlap() is None:
                return
            installed = vae_tiling.tiled_decode_for(vae)
        else:
            dispatch, assemble = vae_tile_parallel.sharing(context)
            installed = vae_tiling.tiled_decode_for(vae, dispatch, assemble)
        if installed is None:
            return
        vae.tiled_decode = installed
        if context is None:
            log(f"VAE tiled decode on {type(vae).__name__}: using DistVAE's local overlap loop.")
            return
        log(
            f"VAE tiled decode on {type(vae).__name__}: assigning contiguous groups of "
            f"neighboring tiles across {context.world_size} ranks and blending the decoded "
            "outputs."
        )

    def _install_vae_decode_guard(self, vae, tile_shape: Optional[Tuple[int, int]] = None) -> None:
        """Add actionable OOM and narrow-tile diagnostics to a VAE decode."""
        vae._xfuser_guarded_tile_shape = tile_shape
        if getattr(vae, "_xfuser_decode_guarded", False):
            return
        original_decode = vae.decode

        @functools.wraps(original_decode)
        def decode_guard(*args, **kwargs):
            try:
                return original_decode(*args, **kwargs)
            except VAERowSplitError as e:
                raise ValueError(self._vae_row_split_hint(vae, e)) from e
            except torch.cuda.OutOfMemoryError as e:
                raise torch.cuda.OutOfMemoryError(f"{self._vae_decode_oom_hint(vae)}\n{e}") from e
            except RuntimeError as e:
                shape = getattr(vae, "_xfuser_guarded_tile_shape", None)
                if shape is None or not vae_tiling.is_tile_padding_error(e):
                    raise
                shown = f"{shape[0]}x{shape[1]}"
                raise RuntimeError(
                    f"VAE tiled decode failed with a {shown}px tile shape. At this output size, "
                    "an edge tile is too small for decoder padding. Try another exact height and "
                    "width, or remove --vae_tile_size_height and --vae_tile_size_width to use the "
                    f"VAE's default tile shape.\n{e}"
                ) from e

        vae.decode = decode_guard
        vae._xfuser_decode_guarded = True

    def _vae_row_split_hint(self, vae, error: VAERowSplitError) -> str:
        message = (
            f"Cannot row-shard {error.rows} latent rows in the VAE decoder: this VAE "
            f"processes rows in groups of {error.factor}, but {error.rows} is not divisible "
            f"by {error.factor}."
        )
        scale = getattr(getattr(vae, "config", None), "scale_factor_spatial", None)
        actions = [
            (
                f"Use an output height divisible by {scale * error.factor}"
                if isinstance(scale, int) and scale > 0
                else f"Use a latent height divisible by {error.factor}"
            )
        ]
        if self.capabilities.enable_tiling and vae_tiling.supports_tile_parallel(vae):
            actions.append("enable --enable_tiling to distribute complete tiles instead")
        actions.append("disable --use_parallel_vae")
        return f"{message} {', '.join(actions[:-1])}, or {actions[-1]}."

    def _vae_decode_oom_hint(self, vae) -> str:
        if getattr(self.config, "use_tiny_vae", False):
            return "Tiny VAE decode ran out of memory. Reduce the output resolution, frame count, or batch size."
        if not getattr(vae, "use_tiling", False):
            if self.capabilities.enable_tiling:
                return (
                    "VAE decode ran out of memory with tiling disabled. Re-run with --enable_tiling to decode in tiles."
                )
            return f"VAE decode ran out of memory, and model {self.settings.model_name} does not support VAE tiling."

        shape = vae_tiling.tile_shape(vae)
        if shape is None:
            return (
                f"VAE tiled decode ran out of memory. The {type(vae).__name__} VAE used by "
                f"{self.settings.model_name} does not expose an adjustable pixel-space tile shape."
            )
        height, width = shape
        return (
            f"VAE tiled decode ran out of memory with a {height}x{width}px tile shape. Choose "
            "smaller exact values for --vae_tile_size_height and --vae_tile_size_width, then "
            "rerun and compare peak VRAM."
        )
