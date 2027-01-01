"""Row-sharded decode for diffusers' Wan-design VAEs: AutoencoderKLWan (Wan2.1 / Wan2.2 A14B), AutoencoderKLQwenImage
(Qwen-Image and Qwen-Image-Edit: Wan2.1's VAE on one frame), AutoencoderKLQwenImage21 (Qwen-Image-2.1, the same
design folded to one image: 2D convs, a residual up block) and
AutoencoderKLHunyuanVideo15 (HunyuanVideo-1.5: the whole clip at once, replicate padding, pixel-shuffle upsampling,
frame-causal attention); and for the GroupNorm image decoders AutoencoderKL (FLUX.1, Z-Image, ...) and
AutoencoderKLFlux2 (FLUX.2), whose norms take their statistics over the whole image (one small all-gather each).

Every rank of the VAE group decodes a band of latent rows with the decoder's own module structure (diffusers' frame
loop, feature caches and block order are unchanged) but with the hot modules re-bound on this VAE instance:

- residual blocks: RMS norm + SiLU in one pass straight into the next conv's input buffer, convs over
  [T + taps - 1, Hb + 2, W, C] buffers (the history frames of a causal 3D conv, one halo row above and below),
  residual added in place; with replicate padding the buffers also carry the replicated columns ([.., W + 2, C]),
  the image-edge halo rows copy the edge row and the history frames copy the first frame;
- 3x3x3 causal and 3x3 convs (conv_in, conv_out): the same haloed buffers;
- spatial 2x upsample + 3x3 conv: one kernel reading the haloed source rows;
- the residual up block's DupUp shortcut and HunyuanVideo-1.5's pixel-shuffle upsampling: channel gathers in
  channels-last order (row-local, no halo);
- mid-block attention: queries are the band's pixels, keys/values are all-gathered (latent resolution);
- RMS norms outside residual blocks: one Triton pass.

Before every 3x3 conv a rank exchanges one row with each neighbour (halo.py: `HaloNccl`, NCCL P2P; `HaloSdma`,
xDiT's SDMA transport over one 2-rank group per neighbouring pair). The producer of a conv buffer writes the two
edge rows first, starts their exchange, writes the interior rows while the rows are in flight, then waits: the
exchange overlaps the interior pass. Activations stay channels-last end to end; the decoded bands are all-gathered
into the full output on every rank, as the stock decode returns it.

Calls the sharded path does not cover (non-bf16 latents, fewer latent rows than ranks) run diffusers' own decode
(every rank decodes the whole output); a batch is decoded one sample at a time.

Wan's encoder (AutoencoderKLWan, `install(..., encoder=True)`) is sharded the same way, by bands of whole latent rows
(8 image rows each): its residual blocks, causal convs, norms and mid-block attention take the bound forwards above;
its downsamples (a (0, 1, 0, 1) zero pad and a stride-2 3x3 conv) read one halo row from below, and the temporal
stride-2 conv after them is a GEMM. The encoded bands are all-gathered into the full latent on every rank.

`install(vae, process_group)` binds all of this to one VAE instance; nothing is patched class-wide. A family is
the class-name prefix of its VAE's modules and a table of forwards by class-name suffix (`_FAMILIES`).
"""

import inspect
import types
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from xfuser.core.distributed import get_ulysses_parallel_world_size
from xfuser.logger import init_logger
from xfuser.model_executor.layers import usp_sdma
from xfuser.model_executor.layers.vae_sharded import kernels as K
from xfuser.model_executor.layers.vae_sharded.halo import HaloNccl, HaloSdma, auto_halo, exchange
from xfuser.model_executor.layers.vae_sharded.layout import bands

logger = init_logger(__name__)


# ---------------------------------------------------------------------------------------------------------------
# per-decode context and re-bound module forwards
# ---------------------------------------------------------------------------------------------------------------


class _Ctx:
    def __init__(self, group, halo: str, replicate: bool = False):
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        asked = halo
        if halo == "auto":
            halo = auto_halo() if self.world == dist.get_world_size() else "nccl"
        if halo.startswith("sdma"):
            kernel_issue = halo == "sdma_kernel"
            # The transport keeps one peer group per set of ranks, which issues its sends one way
            # (transport.group_for). At Ulysses degree 2 a pair of neighbouring ranks can be a Ulysses group: every
            # pair then issues its sends as Ulysses does.
            if usp_sdma.uses_sdma() and get_ulysses_parallel_world_size() == 2:
                kernel_issue = usp_sdma.kernel_issued()
            halo = "sdma_kernel" if kernel_issue else "sdma"
            if asked != "auto" and halo != asked:
                logger.warning(
                    f"--parallel_vae_halo {asked}: the halo's SDMA sends are issued as the Ulysses ones at "
                    f"--ulysses_degree 2 ({halo})"
                )
            self.halo = HaloSdma(group, self.rank, self.world, kernel_issue=kernel_issue)
        else:
            self.halo = HaloNccl(group, self.rank, self.world)
        self.halo_kind = halo
        # replicate padding (HunyuanVideo-1.5): conv buffers carry their W padding, edges copy the edge pixels
        self.replicate = self.halo.replicate = replicate
        self.cols = slice(1, -1) if replicate else slice(None)  # the image columns of a conv buffer
        self.band_heights: List[int] = []
        self.bufs: Dict[tuple, list] = {}
        self.active = False  # bound forwards run the sharded path only inside a sharded decode

    def buffer(self, key, T, H2, W, C, device, hist=2):
        """[T + hist, H2, W (+ 2 with replicate padding), C] conv input. With history frames from a causal cache:
        alternating buffers per (module, slot, shape), as the previous one still holds the history; else a fresh one."""
        if self.replicate:
            return torch.empty(T + hist, H2, W + 2, C, device=device, dtype=torch.bfloat16)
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


def _finish_edges(ctx, a, hist):
    """Replicate padding, once the rows (halos included) are in: the edge columns copy their neighbours and the
    history frames copy the first frame (diffusers pads all three axes by replication at once)."""
    if not ctx.replicate:
        return
    a[hist:, :, 0].copy_(a[hist:, :, 1])
    a[hist:, :, -1].copy_(a[hist:, :, -2])
    if hist:
        a[:hist].copy_(a[hist : hist + 1].expand(hist, *a.shape[1:]))


def _norm_exchange(ctx, x5, write, a, H, d=1, hist=2):
    """write(x5 rows, a's rows): a[hist:, d:d+H] = the normalized (+ SiLU) x5, and its `d` halo rows above/below from
    the neighbours. Over SDMA the edge rows are written first and their exchange runs while the interior rows are
    written (with NCCL P2P that split costs more launches than the overlap gains: measured 0.219 -> 0.239 s)."""
    c = ctx.cols
    if H <= 2 * d or not ctx.halo_kind.startswith("sdma"):
        write(x5, a[hist:, d : d + H, c])
        exchange(ctx.halo, a, hist, d)
        _finish_edges(ctx, a, hist)
        return
    if d == 1:
        write(x5[:, :, :, :: H - 1], a[hist:, 1 : H + 1 : H - 1, c])  # rows 0 and H-1
    else:
        write(x5[:, :, :, :d], a[hist:, d : 2 * d, c])
        write(x5[:, :, :, H - d :], a[hist:, H : H + d, c])
    token = ctx.halo.begin(a, hist, d)
    write(x5[:, :, :, d : H - d], a[hist:, 2 * d : H, c])  # interior
    ctx.halo.finish(token)
    _finish_edges(ctx, a, hist)


def _rms(norm):
    """Norm factory of an RMS norm (+ SiLU): factory(x5) -> write(rows, out). Per pixel, so x5 is not looked at."""
    gamma, scale = norm.gamma.view(-1), norm.scale
    return lambda x5: lambda rows, out: K.norm_silu_into(rows, gamma, scale, out)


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


def _residual(ctx, key, x, norm1, conv1, norm2, conv2, shortcut, hist, prev=(None, None)):
    """Residual block on the band: norm + SiLU + conv twice, plus the shortcut. norm*: factories (see _rms); conv*:
    (weight, bias); shortcut: (weight [cout, cin], bias), or None for the identity; hist: history frames of the convs;
    prev: the causal cache's buffers from the previous call (zero padding only). Returns the output [T, H, W, cout] and
    the two conv buffers."""
    _, cin, T, H, W = x.shape
    cout = conv1[0].shape[0]
    pad_w = not ctx.replicate
    keep = hist and not ctx.replicate  # the history comes from the causal cache
    if _depth2(ctx, H):
        # one exchange per block: conv1's input carries 2 halo rows, so conv1 also yields the row above and below
        # the band, which is conv2's halo; at the image edges that row is conv2's padding instead
        a1 = ctx.buffer((key, 1), T, H + 4, W, cin, x.device, hist)
        if keep:
            _fill_history(a1, prev[0])
        _norm_exchange(ctx, x, norm1(x), a1, H, 2, hist)
        y1 = K.conv_halo(a1, *conv1, pad_w=pad_w).permute(3, 0, 1, 2).unsqueeze(0)  # rows -1 .. H
        a2 = ctx.buffer((key, 2), T, H + 2, W, cout, x.device, hist)
        if keep:
            _fill_history(a2, prev[1])
        norm2(y1[:, :, :, 1 : H + 1])(y1, a2[hist:, :, ctx.cols])
        for edge, row, src in ((0, 0, 1), (ctx.world - 1, H + 1, H)):
            if ctx.rank == edge:
                if ctx.replicate:
                    a2[hist:, row].copy_(a2[hist:, src])
                else:
                    a2[hist:, row].zero_()
        _finish_edges(ctx, a2, hist)
    else:
        a1 = ctx.buffer((key, 1), T, H + 2, W, cin, x.device, hist)
        if keep:
            _fill_history(a1, prev[0])
        _norm_exchange(ctx, x, norm1(x), a1, H, 1, hist)
        y1 = K.conv_halo(a1, *conv1, pad_w=pad_w).permute(3, 0, 1, 2).unsqueeze(0)
        a2 = ctx.buffer((key, 2), T, H + 2, W, cout, x.device, hist)
        if keep:
            _fill_history(a2, prev[1])
        _norm_exchange(ctx, y1, norm2(y1), a2, H, 1, hist)
    out = K.conv_halo(a2, *conv2, pad_w=pad_w)
    xs = x[0].permute(1, 2, 3, 0)
    if shortcut is None:
        out.add_(xs)
    else:
        xc = xs if xs.is_contiguous() else xs.contiguous()
        out.view(-1, cout).addmm_(xc.reshape(-1, cin), shortcut[0].t()).add_(shortcut[1])
    return out, a1, a2


def _resblock_forward(self, x, feat_cache=None, feat_idx=[0]):  # noqa: B006 - diffusers' signature
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x, feat_cache, feat_idx)
    assert feat_cache is not None and x.shape[0] == 1 and x.dtype == torch.bfloat16, "sharded decode: bf16, batch 1"
    hist = _HISTORY[self.conv1.kernel_size]
    i1, i2 = feat_idx[0], feat_idx[0] + 1
    sc = self.conv_shortcut
    shortcut = None if isinstance(sc, torch.nn.Identity) else (sc.weight.view(self.out_dim, -1), sc.bias)
    prev = (feat_cache[i1], feat_cache[i2]) if hist else (None, None)
    out, a1, a2 = _residual(
        ctx,
        id(self),
        x,
        _rms(self.norm1),
        (self.conv1.weight, self.conv1.bias),
        _rms(self.norm2),
        (self.conv2.weight, self.conv2.bias),
        shortcut,
        hist,
        prev,
    )
    if hist:
        feat_cache[i1], feat_cache[i2] = a1, a2  # this module's own history format: full haloed buffers
    feat_idx[0] += 2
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
    xs = torch.empty(t, Hb, W, C, device=x.device, dtype=x.dtype)
    K.norm_silu_into(x, self.norm.gamma.view(-1), self.norm.scale, xs, silu=False)
    qkv = _gemm(xs.view(-1, C), self.to_qkv.weight, self.to_qkv.bias).view(t, Hb, W, 3 * C)
    kv = _gather_rows(ctx, qkv[..., C:], 1).view(t, 1, -1, 2 * C)
    y = K.attention(qkv[..., :C].reshape(t, 1, Hb * W, C), kv[..., :C].contiguous(), kv[..., C:].contiguous())
    y = _gemm(y.view(-1, C), self.proj.weight, self.proj.bias).view(t, Hb, W, C)
    y += identity[0].permute(1, 2, 3, 0)
    return y.permute(3, 0, 1, 2).unsqueeze(0)


def _gather_rows(ctx, t, dim):
    """The whole image's rows of `t`, which holds this rank's band along `dim` (rows scaled with the resolution); the
    bands are padded to the tallest and all-gathered."""
    if ctx.world == 1:
        return t.contiguous()
    scale = t.shape[dim] // ctx.band_heights[ctx.rank]
    shape = list(t.shape)
    shape[dim] = max(ctx.band_heights) * scale
    padded = t.new_zeros(shape)
    padded.narrow(dim, 0, t.shape[dim]).copy_(t)
    parts = [torch.empty_like(padded) for _ in range(ctx.world)]
    dist.all_gather(parts, padded, group=ctx.group)
    return torch.cat([p.narrow(dim, 0, h * scale) for p, h in zip(parts, ctx.band_heights)], dim=dim)


def _gemm(x2, weight, bias):
    """A 1x1 conv on channels-last pixels [P, Cin] -> [P, Cout]. A GEMM, not the conv: MIOpen times its algorithms
    the first time it meets a shape, so with a cold cache the conv's output differed from process to process."""
    w = weight.view(weight.shape[0], -1).t()
    return torch.mm(x2, w) if bias is None else torch.addmm(bias, x2, w)


def _pointwise(conv, x, cache_x=None):
    """A spatially 1x1 causal conv (kt x 1 x 1, kt >= 1, temporal stride st) of x [1, C, T, H, W] (any strides),
    returned channels-last: one GEMM over the kt frames each output frame sees (cached ones, else zeros, in front)."""
    _, C, T, H, W = x.shape
    xs = x[0].permute(1, 2, 3, 0)
    kt = conv.kernel_size[0] if len(conv.kernel_size) == 3 else 1
    if kt == 1:
        y = _gemm(xs.reshape(-1, C), conv.weight, conv.bias)
    else:
        pad, st = conv._padding[4], conv.stride[0]
        nc = 0 if cache_x is None else min(cache_x.shape[2], pad)
        front = [cache_x[0, :, cache_x.shape[2] - nc :].permute(1, 2, 3, 0)] if nc else []
        if nc < pad:
            front.insert(0, xs.new_zeros(pad - nc, H, W, C))
        a = torch.cat(front + [xs])
        T = (a.shape[0] - kt) // st + 1
        cols = torch.cat([a[k : k + st * (T - 1) + 1 : st] for k in range(kt)], dim=-1).view(-1, kt * C)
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
        return _up_conv(self.ctx, x, self.seq[1])


def _up_conv(ctx, x, conv):
    """2x nearest upsample + 3x3 conv of the band rows x [N, C, H, W] (any strides), returned channels-last."""
    N, C, H, W = x.shape
    a = torch.empty(N, H + 2, W, C, device=x.device, dtype=x.dtype)
    _copy_exchange(ctx, a, x.permute(0, 2, 3, 1), 0, H)
    return K.up_conv2d_halo(a, conv.weight, conv.bias).permute(0, 3, 1, 2)


class _DownConv(torch.nn.Module):
    """Replaces Sequential(ZeroPad2d((0, 1, 0, 1)), Conv2d(3x3, stride 2)) inside an encoder's Resample."""

    def __init__(self, seq, ctx):
        super().__init__()
        self.seq = seq
        self.ctx = ctx

    def forward(self, x):  # [b * t, c, h, w] band rows
        if not self.ctx.active:
            return self.seq(x)
        N, C, H, W = x.shape
        # output row i reads rows 2i .. 2i + 2: a band of even height needs the halo row below, not the one above
        a = torch.empty(N, H + 2, W, C, device=x.device, dtype=x.dtype)
        _copy_exchange(self.ctx, a, x.permute(0, 2, 3, 1), 0, H)
        conv = self.seq[1]
        return K.conv_halo(a, conv.weight, conv.bias, stride=2).permute(0, 3, 1, 2)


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


# ---------------------------------------------------------------------------------------------------------------
# HunyuanVideo-1.5: the whole clip in one call, replicate padding
# ---------------------------------------------------------------------------------------------------------------


def _hv_conv_forward(self, x):
    """HunyuanVideo15CausalConv3d: replicate padding (2 frames in front, 1 pixel around) of a 3x3x3 conv."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    conv = self.conv
    assert conv.kernel_size == (3, 3, 3) and conv.stride == (1, 1, 1) and self.pad_mode == "replicate"
    _, C, T, H, W = x.shape
    a = torch.empty(T + 2, H + 2, W + 2, C, device=x.device, dtype=x.dtype)
    a[2:, 1 : H + 1, 1 : W + 1].copy_(x[0].permute(1, 2, 3, 0))
    exchange(ctx.halo, a, 2)
    _finish_edges(ctx, a, 2)
    return K.conv_halo(a, conv.weight, conv.bias, pad_w=False).permute(3, 0, 1, 2).unsqueeze(0)


def _hv_resblock_forward(self, x):
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    assert x.shape[0] == 1 and x.dtype == torch.bfloat16, "sharded decode: bf16, batch 1"
    sc = self.conv_shortcut
    shortcut = None if sc is None else (sc.weight.view(sc.out_channels, -1), sc.bias)
    c1, c2 = self.conv1.conv, self.conv2.conv
    out, _, _ = _residual(
        ctx, id(self), x, _rms(self.norm1), (c1.weight, c1.bias), _rms(self.norm2), (c2.weight, c2.bias), shortcut, 2
    )
    return out.permute(3, 0, 1, 2).unsqueeze(0)


def _pixel_shuffle(t, r1, r2, r3):
    """Channels-last `_dcae_upsample_rearrange`: [F, H, W, r1 * r2 * r3 * c] -> [F * r1, H * r2, W * r3, c], packed
    channel ((a * r2 + i) * r3 + j) * c + cc going to frame f * r1 + a, row h * r2 + i, column w * r3 + j."""
    F, H, W, cp = t.shape
    c = cp // (r1 * r2 * r3)
    return t.reshape(F, H, W, r1, r2, r3, c).permute(0, 3, 1, 4, 2, 5, 6).reshape(F * r1, H * r2, W * r3, c)


def _hv_upsample_forward(self, x):
    """HunyuanVideo15Upsample: the haloed conv, then the pixel shuffles of its output and of the repeated input (the
    first frame is upsampled in space only), all within the band's rows."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    h = self.conv(x)[0].permute(1, 2, 3, 0)  # [T, H, W, Cf]
    xs = x[0].permute(1, 2, 3, 0)
    if self.add_temporal_upsample:
        hf = _pixel_shuffle(h[:1], 1, 2, 2)
        hh = torch.cat([hf[..., : hf.shape[-1] // 2], _pixel_shuffle(h[1:], 2, 2, 2)])
        sf = _pixel_shuffle(xs[:1], 1, 2, 2).repeat_interleave(self.repeats // 2, dim=-1)
        sn = _pixel_shuffle(xs[1:], 2, 2, 2).repeat_interleave(self.repeats, dim=-1)
        shortcut = torch.cat([sf, sn])
    else:
        hh = _pixel_shuffle(h, 1, 2, 2)
        shortcut = _pixel_shuffle(xs.repeat_interleave(self.repeats, dim=-1), 1, 2, 2)
    return (hh + shortcut).permute(3, 0, 1, 2).unsqueeze(0)


def _hv_attention_forward(self, x):
    """HunyuanVideo15AttnBlock: single-head attention where a pixel sees every pixel of its own and earlier frames;
    queries are the band's pixels, keys/values all-gathered, one frame of queries at a time (two GEMMs and an fp32
    softmax over the keys of frames 0..t)."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    _, C, T, Hb, W = x.shape
    xs = self.norm(x)[0].permute(1, 2, 3, 0).reshape(-1, C)  # [T * Hb * W, C]
    q = _gemm(xs, self.to_q.weight, self.to_q.bias).view(T, Hb * W, C)
    kv = torch.cat([_gemm(xs, self.to_k.weight, self.to_k.bias), _gemm(xs, self.to_v.weight, self.to_v.bias)], -1)
    kv = _gather_rows(ctx, kv.view(T, Hb, W, 2 * C), 1).view(T, -1, 2 * C)  # frame-major keys
    out = torch.empty_like(q)
    for t in range(T):
        keys = kv[: t + 1].reshape(-1, 2 * C)
        s = torch.mm(q[t], keys[:, :C].t(), out_dtype=torch.float32)
        s.mul_(C**-0.5)
        torch.mm(torch.softmax(s, dim=-1).to(q.dtype), keys[:, C:], out=out[t])
    y = _gemm(out.view(-1, C), self.proj_out.weight, self.proj_out.bias).view(T, Hb, W, C)
    y += x[0].permute(1, 2, 3, 0)
    return y.permute(3, 0, 1, 2).unsqueeze(0)


# ---------------------------------------------------------------------------------------------------------------
# GroupNorm decoders (AutoencoderKL, AutoencoderKLFlux2): 2D, statistics over the whole image
# ---------------------------------------------------------------------------------------------------------------


def _gn(ctx, gn, silu=True):
    """Norm factory of a GroupNorm (+ SiLU) over the whole image. factory(x5 band rows) sums this band per group (one
    pass), all-gathers the partial sums (one small exchange) and folds the whole image's statistics into a per-channel
    scale and shift, summed in the same order on every rank; the write applies them. Four launches a norm: the
    sharded decode is launch-bound at 1024^2."""

    def factory(x5):
        _, C, T, H, W = x5.shape
        part = K.gn_stats(x5, gn.num_groups)
        if ctx.world > 1:
            parts = part.new_empty(ctx.world, *part.shape)
            dist.all_gather_into_tensor(parts, part, group=ctx.group)
            part = parts
        scale = H // ctx.band_heights[ctx.rank]
        a, b = K.gn_affine(part, sum(ctx.band_heights) * scale * W * T * (C // gn.num_groups), gn)
        return lambda rows, out: K.affine_silu_into(rows, a, b, out, silu)

    return factory


def _gn_resnet_forward(self, input_tensor, temb=None, *args, **kwargs):
    """ResnetBlock2D without a time embedding or resampling (a VAE decoder's)."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(input_tensor, temb, *args, **kwargs)
    assert temb is None and self.upsample is None and self.downsample is None and input_tensor.shape[0] == 1
    sc = self.conv_shortcut
    assert sc is None or sc.kernel_size == (1, 1)
    shortcut = None if sc is None else (sc.weight.view(sc.out_channels, -1), sc.bias)
    c1, c2 = self.conv1, self.conv2
    n1, n2 = _gn(ctx, self.norm1), _gn(ctx, self.norm2)
    x5 = input_tensor.unsqueeze(2)
    out, _, _ = _residual(ctx, id(self), x5, n1, (c1.weight, c1.bias), n2, (c2.weight, c2.bias), shortcut, 0)
    if self.output_scale_factor != 1:
        out.div_(self.output_scale_factor)
    return out.permute(0, 3, 1, 2)


def _gn_conv_forward(self, x):
    """nn.Conv2d of the decoder: 3x3 (padding 1) over a haloed buffer, 1x1 as a GEMM (see _gemm)."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    N, C, H, W = x.shape
    if self.kernel_size == (1, 1):
        return _gemm(x.permute(0, 2, 3, 1).reshape(-1, C), self.weight, self.bias).view(N, H, W, -1).permute(0, 3, 1, 2)
    assert self.kernel_size == (3, 3) and self.padding == (1, 1) and self.stride == (1, 1) and N == 1
    a = torch.empty(1, H + 2, W, C, device=x.device, dtype=x.dtype)
    _copy_exchange(ctx, a, x.permute(0, 2, 3, 1), 0, H)
    return K.conv_halo(a, self.weight, self.bias).permute(0, 3, 1, 2)


def _gn_norm_forward(self, x):
    """The decoder's nn.GroupNorm (conv_norm_out) over the whole image, channels-last out."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(x)
    x5 = x.unsqueeze(2)
    y = torch.empty(1, x.shape[2], x.shape[3], x.shape[1], device=x.device, dtype=x.dtype)
    _gn(ctx, self, silu=False)(x5)(x5, y)
    return y.permute(0, 3, 1, 2)


def _gn_upsample_forward(self, hidden_states, output_size=None, *args, **kwargs):
    """Upsample2D: 2x nearest + 3x3 conv (one kernel over the haloed source rows)."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(hidden_states, output_size, *args, **kwargs)
    assert self.norm is None and self.interpolate and self.use_conv and not self.use_conv_transpose
    assert output_size is None
    return _up_conv(ctx, hidden_states, self.conv if self.name == "conv" else self.Conv2d_0)


def _gn_attention_forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
    """The mid block's self-attention (diffusers' Attention with a GroupNorm): queries are the band's pixels, keys and
    values all-gathered, through SDPA as the stock processor."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    if not ctx.active:
        return self._xfuser_orig_forward(hidden_states, encoder_hidden_states, attention_mask, **kwargs)
    assert encoder_hidden_states is None and attention_mask is None and self.spatial_norm is None
    assert self.norm_q is None and self.norm_k is None
    x5 = hidden_states.unsqueeze(2)
    _, C, _, Hb, W = x5.shape
    xs = torch.empty(1, Hb, W, C, device=x5.device, dtype=x5.dtype)
    _gn(ctx, self.group_norm, silu=False)(x5)(x5, xs)
    xs = xs.view(-1, C)
    q = _gemm(xs, self.to_q.weight, self.to_q.bias)
    kv = torch.cat([_gemm(xs, self.to_k.weight, self.to_k.bias), _gemm(xs, self.to_v.weight, self.to_v.bias)], -1)
    kv = _gather_rows(ctx, kv.view(Hb, W, -1), 0).view(-1, kv.shape[-1])
    h, d = self.heads, q.shape[-1] // self.heads
    k, v = kv.split(q.shape[-1], dim=-1)
    y = F.scaled_dot_product_attention(*(t.view(1, -1, h, d).transpose(1, 2) for t in (q, k, v)))
    y = _gemm(y.transpose(1, 2).reshape(-1, h * d), self.to_out[0].weight, self.to_out[0].bias).view(1, Hb, W, C)
    if self.residual_connection:
        y += hidden_states.permute(0, 2, 3, 1)
    if self.rescale_output_factor != 1:
        y.div_(self.rescale_output_factor)
    return y.permute(0, 3, 1, 2)


def _bind(module, fn, ctx):
    if not hasattr(module, "_xfuser_orig_forward"):
        module._xfuser_orig_forward = module.forward
    module._xfuser_sharded_ctx = ctx
    module.forward = types.MethodType(fn, module)


def _decode_band(self, ctx, z):
    """One sample: this rank's band of latent rows (dim -2) through the re-bound decoder, then the bands all-gathered."""
    bs = bands(z.shape[-2], ctx.world)
    ctx.band_heights = [h for _, h in bs]
    r0, hb = bs[ctx.rank]
    ctx.active = True
    try:
        out = self._xfuser_orig_decode(z.narrow(-2, r0, hb).contiguous(), **ctx.decode_kwargs)
    finally:
        ctx.active = False
        ctx.bufs.clear()
    return _gather_rows(ctx, out if torch.is_tensor(out) else out[0], -2)


def _sharded_decode(self, z: torch.Tensor, return_dict: Optional[bool] = None):
    """The VAE's own _decode on this rank's band of latent rows; returns the full output on every rank, in the form
    the VAE's _decode returns it (a DecoderOutput or tuple when it takes return_dict, else the tensor)."""
    from diffusers.models.autoencoders.vae import DecoderOutput

    ctx: _Ctx = self._xfuser_sharded_ctx
    kw = {} if not ctx.decode_kwargs else {"return_dict": True if return_dict is None else return_dict}
    if z.dtype != torch.bfloat16 or z.shape[-2] < ctx.world:
        return self._xfuser_orig_decode(z, **kw)  # every rank decodes the whole output
    video = torch.cat([_decode_band(self, ctx, z[i : i + 1]) for i in range(z.shape[0])], dim=0)
    if not kw:
        return video
    return DecoderOutput(sample=video) if kw["return_dict"] else (video,)


def _encode_band(self, ctx, x):
    """One sample: this rank's band of image rows (whole latent rows) through the re-bound encoder, then the latent
    bands all-gathered."""
    f = ctx.encode_factor
    bs = bands(x.shape[-2] // f, ctx.world)
    ctx.band_heights = [h for _, h in bs]
    r0, hb = bs[ctx.rank]
    ctx.active = True
    try:
        out = self._xfuser_orig_encode(x.narrow(-2, r0 * f, hb * f))
    finally:
        ctx.active = False
        ctx.bufs.clear()
    return _gather_rows(ctx, out, -2)


def _sharded_encode(self, x: torch.Tensor):
    """The VAE's own _encode on this rank's band of image rows; returns the whole latent on every rank."""
    ctx: _Ctx = self._xfuser_sharded_ctx
    f = ctx.encode_factor
    if x.dtype != torch.bfloat16 or x.shape[-2] % f or x.shape[-1] % f or x.shape[-2] // f < ctx.world:
        return self._xfuser_orig_encode(x)  # every rank encodes the whole input
    return torch.cat([_encode_band(self, ctx, x[i : i + 1]) for i in range(x.shape[0])], dim=0)


# module class name without the family prefix -> its sharded forward
_WAN_FORWARDS = {
    "ResidualBlock": _resblock_forward,
    "CausalConv3d": _causal_conv_forward,
    "RMS_norm": _rms_norm_forward,
    "AttentionBlock": _attention_forward,
    "DupUp3D": _dup_up_forward,
}
_HV_FORWARDS = {
    "ResnetBlock": _hv_resblock_forward,
    "CausalConv3d": _hv_conv_forward,
    "RMS_norm": _rms_norm_forward,
    "AttnBlock": _hv_attention_forward,
    "Upsample": _hv_upsample_forward,
}
# diffusers' generic modules, under no prefix: only the decoder's (and the post-quant conv) are bound
_GN_FORWARDS = {
    "ResnetBlock2D": _gn_resnet_forward,
    "Conv2d": _gn_conv_forward,
    "GroupNorm": _gn_norm_forward,
    "Upsample2D": _gn_upsample_forward,
    "Attention": _gn_attention_forward,
}


@dataclass(frozen=True)
class _Family:
    prefix: str  # class-name prefix of the decoder's modules
    forwards: Dict[str, Callable]  # class name without the prefix -> its sharded forward
    replicate: bool = False  # replicate padding instead of zeros
    patched: bool = True  # allows a config patch_size (not Wan's: its patched VAE, TI2V-5B, is another decoder)
    encoder: bool = False  # the encoder can be sharded too


_FAMILIES = {
    "AutoencoderKLWan": _Family("Wan", _WAN_FORWARDS, patched=False, encoder=True),
    "AutoencoderKLQwenImage": _Family("QwenImage", _WAN_FORWARDS),
    "AutoencoderKLQwenImage21": _Family("QwenImage21", _WAN_FORWARDS),
    "AutoencoderKLHunyuanVideo15": _Family("HunyuanVideo15", _HV_FORWARDS, replicate=True),
    "AutoencoderKL": _Family("", _GN_FORWARDS),
    "AutoencoderKLFlux2": _Family("", _GN_FORWARDS),
}


def supports(vae) -> bool:
    family = _FAMILIES.get(type(vae).__name__)
    return (
        family is not None
        and vae.dtype == torch.bfloat16
        and (family.patched or not getattr(vae.config, "patch_size", None))
        and not getattr(vae, "use_tiling", False)
    )


def installed(vae) -> bool:
    return hasattr(vae, "_xfuser_sharded_ctx")


def supports_encoder(vae) -> bool:
    return supports(vae) and _FAMILIES[type(vae).__name__].encoder


def _bind_modules(modules, family, ctx):
    for m in modules:
        name = type(m).__name__
        if not name.startswith(family.prefix):
            continue
        name = name[len(family.prefix) :]
        if name in family.forwards:
            _bind(m, family.forwards[name], ctx)
        elif name == "Resample" and m.mode in ("upsample2d", "upsample3d"):
            up, conv = m.resample[0], m.resample[1]
            assert getattr(up, "mode", None) == "nearest-exact" and conv.kernel_size == (3, 3)
            m.resample = _UpConv(m.resample, ctx)
        elif name == "Resample" and m.mode in ("downsample2d", "downsample3d"):
            pad, conv = m.resample[0], m.resample[1]
            assert tuple(pad.padding) == (0, 1, 0, 1) and conv.kernel_size == (3, 3) and conv.stride == (2, 2)
            assert conv.padding == (0, 0)
            m.resample = _DownConv(m.resample, ctx)


def install(vae, process_group: Optional[dist.ProcessGroup] = None, halo: str = "auto", encoder: bool = False) -> str:
    """Make `vae.decode` a row-sharded decode over `process_group` (default: the world), and with `encoder` also
    `vae.encode` a row-sharded encode (see `supports_encoder`). Collective. Returns the halo transport used ("nccl",
    "sdma" or "sdma_kernel")."""
    if not supports(vae):
        raise ValueError(
            f"the sharded VAE decode supports {', '.join(_FAMILIES)} in bf16 without patching or tiling, not "
            f"{type(vae).__name__}"
        )
    if encoder and not supports_encoder(vae):
        raise ValueError(f"the sharded VAE encode does not support {type(vae).__name__}")
    family = _FAMILIES[type(vae).__name__]
    group = process_group if process_group is not None else dist.group.WORLD
    ctx = _Ctx(group, halo, family.replicate)
    ctx.decode_kwargs = {"return_dict": False} if "return_dict" in inspect.signature(vae._decode).parameters else {}
    # the post-quant conv runs inside the VAE's _decode on the band, so it is bound too (a GEMM, see _gemm)
    post_quant = [vae.post_quant_conv] if getattr(vae, "post_quant_conv", None) is not None else []
    _bind_modules([*vae.decoder.modules(), *post_quant], family, ctx)
    vae._xfuser_sharded_ctx = ctx
    vae._xfuser_orig_decode = vae._decode
    vae._decode = types.MethodType(_sharded_decode, vae)
    if encoder:
        resamples = [m for m in vae.encoder.modules() if type(m).__name__ == f"{family.prefix}Resample"]
        ctx.encode_factor = 2 ** sum(m.mode.startswith("downsample") for m in resamples)
        _bind_modules([*vae.encoder.modules(), vae.quant_conv], family, ctx)
        vae._xfuser_orig_encode = vae._encode
        vae._encode = types.MethodType(_sharded_encode, vae)
    what = "decode and encode" if encoder else "decode"
    logger.info(f"sharded {type(vae).__name__} {what} on {ctx.world} ranks, halos over {ctx.halo_kind}")
    return ctx.halo_kind
