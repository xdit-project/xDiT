"""Row-sharded decode for diffusers' Wan-design VAEs: AutoencoderKLWan (Wan2.1 / Wan2.2 A14B) and
AutoencoderKLQwenImage21 (Qwen-Image-2.1, the same design folded to one image: 2D convs, a residual up block).

Every rank of the VAE group decodes a band of latent rows with the decoder's own module structure (diffusers' frame
loop, feature caches and block order are unchanged) but with the hot modules re-bound on this VAE instance:

- residual blocks: RMS norm + SiLU in one pass straight into the next conv's input buffer, convs over
  [T + taps - 1, Hb + 2, W, C] buffers (the history frames of a causal 3D conv, one halo row above and below),
  residual added in place;
- 3x3x3 causal and 3x3 convs (conv_in, conv_out): the same haloed buffers;
- spatial 2x upsample + 3x3 conv: one kernel reading the haloed source rows;
- the residual up block's DupUp shortcut: a channel gather in channels-last order (row-local, no halo);
- mid-block attention: queries are the band's pixels, keys/values are all-gathered (latent resolution);
- RMS norms outside residual blocks: one Triton pass.

Before every 3x3 conv a rank exchanges one row with each neighbour (halo.py: `HaloNccl`, NCCL P2P; `HaloSdma`,
xDiT's SDMA transport over one 2-rank group per neighbouring pair). The producer of a conv buffer writes the two
edge rows first, starts their exchange, writes the interior rows while the rows are in flight, then waits: the
exchange overlaps the interior pass. Activations stay channels-last end to end; the decoded bands are all-gathered
into the full output on every rank, as the stock decode returns it.

Calls the sharded path does not cover (non-bf16 latents, fewer latent rows than ranks) run diffusers' own decode
(every rank decodes the whole output); a batch is decoded one sample at a time.

`install(vae, process_group)` binds all of this to one VAE instance; nothing is patched class-wide. A family is
the class-name prefix of its VAE's modules (`_FAMILIES`): the forwards below serve every family.
"""

import types
from typing import Dict, List, Optional

import torch
import torch.distributed as dist

from xfuser.logger import init_logger
from xfuser.model_executor.layers.vae_sharded import kernels as K
from xfuser.model_executor.layers.vae_sharded.halo import HaloNccl, HaloSdma, auto_halo, exchange
from xfuser.model_executor.layers.vae_sharded.layout import bands

logger = init_logger(__name__)

# VAE class name -> class-name prefix of its decoder's modules
_FAMILIES = {"AutoencoderKLWan": "Wan", "AutoencoderKLQwenImage21": "QwenImage21"}


# ---------------------------------------------------------------------------------------------------------------
# per-decode context and re-bound module forwards
# ---------------------------------------------------------------------------------------------------------------


class _Ctx:
    def __init__(self, group, halo: str):
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        if halo == "auto":
            halo = auto_halo() if self.world == dist.get_world_size() else "nccl"
        self.halo_kind = halo
        if halo.startswith("sdma"):
            self.halo = HaloSdma(group, self.rank, self.world, kernel_issue=halo == "sdma_kernel")
        else:
            self.halo = HaloNccl(group, self.rank, self.world)
        self.band_heights: List[int] = []
        self.bufs: Dict[tuple, list] = {}
        self.active = False  # bound forwards run the sharded path only inside a sharded decode

    def buffer(self, key, T, H2, W, C, device, hist=2):
        """[T + hist, H2, W, C] conv input. With history frames: alternating buffers per (module, slot, shape), as the
        previous one still holds the history; without, a fresh one."""
        if hist == 0:
            return torch.empty(T, H2, W, C, device=device, dtype=torch.bfloat16)
        k = (key, T, H2, W, C)
        st = self.bufs.setdefault(k, [None, None, 0])
        i = st[2]
        if st[i] is None:
            st[i] = torch.empty(T + hist, H2, W, C, device=device, dtype=torch.bfloat16)
        st[2] = 1 - i
        return st[i]


# History frames in front of a conv's haloed input by kernel size: 2 for a causal 3x3x3 conv, 0 for a 3x3 one; the
# other convs (1x1, temporal-only) run unsharded.
_HISTORY = {(3, 3, 3): 2, (3, 3): 0}


def _fill_history(a, prev):
    """a[0:2] = the last two frames of the previous call's buffer (zeros at the start of the video)."""
    if prev is None:
        a[:2].zero_()
    else:
        a[:2].copy_(prev[-2:])


def _norm_exchange(ctx, x5, gamma, scale, a, H, d=1, hist=2):
    """a[hist:, d:d+H] = silu(rmsnorm(x5)) and its `d` halo rows above/below from the neighbours. Over SDMA the edge
    rows are written first and their exchange runs while the interior rows are written (with NCCL P2P that split
    costs more launches than the overlap gains: measured 0.219 -> 0.239 s)."""
    if H <= 2 * d or not ctx.halo_kind.startswith("sdma"):
        K.norm_silu_into(x5, gamma, scale, a[hist:, d : d + H])
        exchange(ctx.halo, a, hist, d)
        return
    if d == 1:
        K.norm_silu_into(x5[:, :, :, :: H - 1], gamma, scale, a[hist:, 1 : H + 1 : H - 1])  # rows 0 and H-1
    else:
        K.norm_silu_into(x5[:, :, :, :d], gamma, scale, a[hist:, d : 2 * d])
        K.norm_silu_into(x5[:, :, :, H - d :], gamma, scale, a[hist:, H : H + d])
    token = ctx.halo.begin(a, hist, d)
    K.norm_silu_into(x5[:, :, :, d : H - d], gamma, scale, a[hist:, 2 * d : H])  # interior
    ctx.halo.finish(token)


def _copy_exchange(ctx, dst, src, f0, H):
    """dst[:, 1:H+1] = src (both [F, H, W, C]-shaped views), edge rows first, overlapping the exchange of frames f0..
    (SDMA halos only, as _norm_exchange)."""
    if H <= 2 or not ctx.halo_kind.startswith("sdma"):
        dst[:, 1 : H + 1].copy_(src)
        exchange(ctx.halo, dst, f0)
        return
    dst[:, 1 : H + 1 : H - 1].copy_(src[:, :: H - 1])
    token = ctx.halo.begin(dst, f0)
    dst[:, 2:H].copy_(src[:, 1 : H - 1])
    ctx.halo.finish(token)


def _depth2(ctx, H):
    """2-row halos need every rank's band at this resolution to be at least 2 rows (all ranks decide alike: the band
    table is shared); one rank needs no exchange at all."""
    if ctx.world == 1 or not ctx.band_heights:
        return False
    scale = H // ctx.band_heights[ctx.rank]
    return min(ctx.band_heights) * scale >= 2


def _resblock_forward(self, x, feat_cache=None, feat_idx=[0]):  # noqa: B006 - diffusers' signature
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x, feat_cache, feat_idx)
    assert feat_cache is not None and x.shape[0] == 1 and x.dtype == torch.bfloat16, "sharded decode: bf16, batch 1"
    _, cin, T, H, W = x.shape
    cout = self.out_dim
    hist = _HISTORY[self.conv1.kernel_size]
    i1, i2 = feat_idx[0], feat_idx[0] + 1
    if _depth2(ctx, H):
        # one exchange per block: conv1's input carries 2 halo rows, so conv1 also yields the row above and below
        # the band, which is conv2's halo; at the image edges that row is zero (conv2's zero padding)
        a1 = ctx.buffer((id(self), 1), T, H + 4, W, cin, x.device, hist)
        if hist:
            _fill_history(a1, feat_cache[i1])
        _norm_exchange(ctx, x, self.norm1.gamma.view(-1), self.norm1.scale, a1, H, 2, hist)
        y1 = K.conv_halo(a1, self.conv1.weight, self.conv1.bias)  # [T, H + 2, W, cout]
        a2 = ctx.buffer((id(self), 2), T, H + 2, W, cout, x.device, hist)
        if hist:
            _fill_history(a2, feat_cache[i2])
        K.norm_silu_into(y1.permute(3, 0, 1, 2).unsqueeze(0), self.norm2.gamma.view(-1), self.norm2.scale, a2[hist:])
        if ctx.rank == 0:
            a2[hist:, 0].zero_()
        if ctx.rank == ctx.world - 1:
            a2[hist:, H + 1].zero_()
    else:
        a1 = ctx.buffer((id(self), 1), T, H + 2, W, cin, x.device, hist)
        if hist:
            _fill_history(a1, feat_cache[i1])
        _norm_exchange(ctx, x, self.norm1.gamma.view(-1), self.norm1.scale, a1, H, 1, hist)
        y1 = K.conv_halo(a1, self.conv1.weight, self.conv1.bias)
        a2 = ctx.buffer((id(self), 2), T, H + 2, W, cout, x.device, hist)
        if hist:
            _fill_history(a2, feat_cache[i2])
        _norm_exchange(
            ctx, y1.permute(3, 0, 1, 2).unsqueeze(0), self.norm2.gamma.view(-1), self.norm2.scale, a2, H, 1, hist
        )
    if hist:
        feat_cache[i1], feat_cache[i2] = a1, a2  # this module's own history format: full haloed buffers
    feat_idx[0] += 2
    out = K.conv_halo(a2, self.conv2.weight, self.conv2.bias)
    xs = x[0].permute(1, 2, 3, 0)
    if isinstance(self.conv_shortcut, torch.nn.Identity):
        out.add_(xs)
    else:
        xc = xs if xs.is_contiguous() else xs.contiguous()
        ws = self.conv_shortcut.weight.view(cout, cin)
        out.view(-1, cout).addmm_(xc.reshape(-1, cin), ws.t()).add_(self.conv_shortcut.bias)
    return out.permute(3, 0, 1, 2).unsqueeze(0)


def _causal_conv_forward(self, x, cache_x=None):
    ctx: _Ctx = self._xfuser_sharded_ctx
    hist = _HISTORY.get(self.kernel_size)
    if ctx.active and all(k == 1 for k in self.kernel_size[-2:]):
        return _pointwise(self, x, cache_x)
    if not ctx.active or hist is None:
        assert not ctx.active or self.kernel_size[-2:] == (1, 1), f"spatial conv {self.kernel_size} without halos"
        return self._xfuser_orig_forward(x, cache_x)
    _, C, T, H, W = x.shape
    a = torch.empty(T + hist, H + 2, W, C, device=x.device, dtype=x.dtype)
    nc = 0 if cache_x is None else min(cache_x.shape[2], hist)
    if nc < hist:
        a[: hist - nc].zero_()
    src = x[0].permute(1, 2, 3, 0)
    if nc:
        src = torch.cat([cache_x[0, :, -nc:].permute(1, 2, 3, 0), src], dim=0)
    _copy_exchange(ctx, a[hist - nc :], src, 0, H)
    return K.conv_halo(a, self.weight, self.bias).permute(3, 0, 1, 2).unsqueeze(0)


def _rms_norm_forward(self, x):
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not (
        ctx.active
        and self.channel_first
        and x.dim() == 5
        and x.shape[0] == 1
        and x.dtype == torch.bfloat16
        and not torch.is_tensor(self.bias)
    ):
        return self._xfuser_orig_forward(x)
    _, C, T, H, W = x.shape
    y = torch.empty(T, H, W, C, device=x.device, dtype=x.dtype)
    K.norm_silu_into(x, self.gamma.view(-1), self.scale, y, silu=False)
    return y.permute(3, 0, 1, 2).unsqueeze(0)


def _attention_forward(self, x):
    """Single-head mid-block attention with the band's pixels as queries and the whole image's keys/values."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    identity = x
    _, C, t, Hb, W = x.shape
    heights = ctx.band_heights
    assert heights[ctx.rank] == Hb, (heights, Hb)
    mh = max(heights)
    xs = torch.empty(t, Hb, W, C, device=x.device, dtype=x.dtype)
    K.norm_silu_into(x, self.norm.gamma.view(-1), self.norm.scale, xs, silu=False)
    qkv = _gemm(xs.view(-1, C), self.to_qkv.weight, self.to_qkv.bias).view(t, 1, Hb * W, 3 * C)
    q, kv = qkv[..., :C], qkv[..., C:]
    padded = torch.zeros(t, 1, mh * W, 2 * C, device=x.device, dtype=x.dtype)
    padded[:, :, : Hb * W] = kv
    if ctx.world == 1:
        KV = kv
    else:
        parts = [torch.empty_like(padded) for _ in range(ctx.world)]
        dist.all_gather(parts, padded, group=ctx.group)
        KV = torch.cat([p[:, :, : h * W] for p, h in zip(parts, heights)], dim=2)
    y = K.attention(q.contiguous(), KV[..., :C].contiguous(), KV[..., C:].contiguous())
    y = _gemm(y.view(-1, C), self.proj.weight, self.proj.bias).view(t, Hb, W, C)
    y += identity[0].permute(1, 2, 3, 0)
    return y.permute(3, 0, 1, 2).unsqueeze(0)


def _gemm(x2, weight, bias):
    """A 1x1 conv on channels-last pixels [P, Cin] -> [P, Cout]. A GEMM, not the conv: MIOpen times its algorithms
    the first time it meets a shape, so with a cold cache the conv's output differed from process to process."""
    w = weight.view(weight.shape[0], -1).t()
    return torch.mm(x2, w) if bias is None else torch.addmm(bias, x2, w)


def _pointwise(conv, x, cache_x=None):
    """A spatially 1x1 causal conv (kt x 1 x 1, kt >= 1) of x [1, C, T, H, W] (any strides), returned channels-last:
    one GEMM over the kt frames each output frame sees (cached ones, else zeros, in front)."""
    _, C, T, H, W = x.shape
    xs = x[0].permute(1, 2, 3, 0)
    kt = conv.kernel_size[0] if len(conv.kernel_size) == 3 else 1
    if kt == 1:
        y = _gemm(xs.reshape(-1, C), conv.weight, conv.bias)
    else:
        pad = conv._padding[4]
        nc = 0 if cache_x is None else min(cache_x.shape[2], pad)
        front = [cache_x[0, :, cache_x.shape[2] - nc :].permute(1, 2, 3, 0)] if nc else []
        if nc < pad:
            front.insert(0, xs.new_zeros(pad - nc, H, W, C))
        a = torch.cat(front + [xs])
        cols = torch.cat([a[k : k + T] for k in range(kt)], dim=-1).view(-1, kt * C)
        y = torch.addmm(conv.bias, cols, K._w2(conv.weight))  # K order (kt, cin)
    return y.view(T, H, W, -1).permute(3, 0, 1, 2).unsqueeze(0)


class _UpConv(torch.nn.Module):
    """Replaces Sequential(Upsample(2x nearest-exact), Conv2d(3x3, pad 1)) inside a Resample."""

    def __init__(self, seq, ctx):
        super().__init__()
        self.seq = seq
        self.ctx = ctx

    def forward(self, x):  # [b * t, c, h, w] band rows
        if not self.ctx.active:
            return self.seq(x)
        N, C, H, W = x.shape
        a = torch.empty(N, H + 2, W, C, device=x.device, dtype=x.dtype)
        _copy_exchange(self.ctx, a, x.permute(0, 2, 3, 1), 0, H)
        conv = self.seq[1]
        return K.up_conv2d_halo(a, conv.weight, conv.bias).permute(0, 3, 1, 2)


def _dup_up_forward(self, x, first_chunk=False):
    """DupUp3D (the residual up block's shortcut) on channels-last activations: output channel c of the factor_t x
    factor_s x factor_s sub-position (a, i, j) is input channel (c * factor + (a * fs + i) * fs + j) // repeats, as
    diffusers' repeat_interleave and view give it; a gather in the band's own rows."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x, first_chunk)
    ft, fs, cout = self.factor_t, self.factor_s, self.out_channels
    src = torch.arange(cout * self.factor, device=x.device).view(cout, ft, fs, fs).permute(1, 2, 3, 0)
    xs = x[0].permute(1, 2, 3, 0)  # [T, H, W, Cin]
    T, H, W, _ = xs.shape
    if first_chunk and T == 1:  # only the last temporal sub-frame is kept: gather just that one
        src, first_chunk = src[ft - 1 :], False
    y = xs[..., src // self.repeats]  # [T, H, W, ft, fs, fs, Cout]
    y = y.permute(0, 3, 1, 4, 2, 5, 6).reshape(T * src.shape[0], H * fs, W * fs, cout)
    if first_chunk:
        y = y[ft - 1 :]
    return y.permute(3, 0, 1, 2).unsqueeze(0)


def _bind(module, fn, ctx):
    if not hasattr(module, "_xfuser_orig_forward"):
        module._xfuser_orig_forward = module.forward
    module._xfuser_sharded_ctx = ctx
    module.forward = types.MethodType(fn, module)


def _decode_band(self, ctx, z):
    """One sample: this rank's band through the re-bound decoder, then the bands all-gathered."""
    n, r = ctx.world, ctx.rank
    bs = bands(z.shape[3], n)
    ctx.band_heights = [h for _, h in bs]
    r0, hb = bs[r]
    ctx.active = True
    try:
        out = self._xfuser_orig_decode(z[:, :, :, r0 : r0 + hb].contiguous(), return_dict=False)[0]
    finally:
        ctx.active = False
        ctx.bufs.clear()
    if n == 1:
        return out
    scale = out.shape[3] // hb
    mh = max(ctx.band_heights) * scale
    padded = torch.zeros(*out.shape[:3], mh, out.shape[4], device=out.device, dtype=out.dtype)
    padded[:, :, :, : out.shape[3]] = out
    parts = [torch.empty_like(padded) for _ in range(n)]
    dist.all_gather(parts, padded, group=ctx.group)
    return torch.cat([p[:, :, :, : h * scale] for p, (_, h) in zip(parts, bs)], dim=3)


def _sharded_decode(self, z: torch.Tensor, return_dict: bool = True):
    """The VAE's own _decode on this rank's band of latent rows; returns the full output on every rank."""
    from diffusers.models.autoencoders.vae import DecoderOutput

    ctx: _Ctx = self._xfuser_sharded_ctx
    if z.dtype != torch.bfloat16 or z.shape[3] < ctx.world:
        return self._xfuser_orig_decode(z, return_dict=return_dict)  # every rank decodes the whole output
    video = torch.cat([_decode_band(self, ctx, z[i : i + 1]) for i in range(z.shape[0])], dim=0)
    return DecoderOutput(sample=video) if return_dict else (video,)


# module class name without the family prefix -> its sharded forward
_FORWARDS = {
    "ResidualBlock": _resblock_forward,
    "CausalConv3d": _causal_conv_forward,
    "RMS_norm": _rms_norm_forward,
    "AttentionBlock": _attention_forward,
    "DupUp3D": _dup_up_forward,
}


def supports(vae) -> bool:
    return (
        type(vae).__name__ in _FAMILIES
        and vae.dtype == torch.bfloat16
        and not getattr(vae.config, "patch_size", None)
        and not getattr(vae, "use_tiling", False)
    )


def installed(vae) -> bool:
    return hasattr(vae, "_xfuser_sharded_ctx")


def install(vae, process_group: Optional[dist.ProcessGroup] = None, halo: str = "auto") -> str:
    """Make `vae.decode` a row-sharded decode over `process_group` (default: the world). Collective. Only the decoder
    is touched (an encoder can be parallelized separately). Returns the halo transport used ("nccl", "sdma" or
    "sdma_kernel")."""
    if not supports(vae):
        raise ValueError(
            f"the sharded VAE decode supports {', '.join(_FAMILIES)} in bf16 without patching or tiling, not "
            f"{type(vae).__name__}"
        )
    prefix = _FAMILIES[type(vae).__name__]
    group = process_group if process_group is not None else dist.group.WORLD
    ctx = _Ctx(group, halo)
    # the post-quant conv runs inside the VAE's _decode on the band, so it is bound too (a GEMM, see _gemm)
    post_quant = [vae.post_quant_conv] if getattr(vae, "post_quant_conv", None) is not None else []
    for m in [*vae.decoder.modules(), *post_quant]:
        name = type(m).__name__
        if not name.startswith(prefix):
            continue
        name = name[len(prefix) :]
        if name in _FORWARDS:
            _bind(m, _FORWARDS[name], ctx)
        elif name == "Resample" and m.mode in ("upsample2d", "upsample3d"):
            up, conv = m.resample[0], m.resample[1]
            assert getattr(up, "mode", None) == "nearest-exact" and conv.kernel_size == (3, 3)
            m.resample = _UpConv(m.resample, ctx)
    vae._xfuser_sharded_ctx = ctx
    vae._xfuser_orig_decode = vae._decode
    vae._decode = types.MethodType(_sharded_decode, vae)
    logger.info(f"sharded {type(vae).__name__} decode on {ctx.world} ranks, halos over {ctx.halo_kind}")
    return ctx.halo_kind
