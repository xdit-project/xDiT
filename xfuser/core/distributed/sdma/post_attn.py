"""The post-attention monokernel (``--post_attention_monokernel``, after the pre-attention monokernel).

After the pre-attention monokernel and the packed MHA's views, each rank attends its local heads and quantizes the
output to MXFP6 for the output projection right away, as one [W * rows, heads_local * 128] block. Every peer's rows of
it go to that peer on the SDMA engines as one contiguous chunk (one copy of codes, one of scales), landing as K slice
``me`` of the peer's projection input, with a flag behind them that carries the call number. The output projection
then runs as one persistent A6W6 GEMM that consumes its input as it lands (AITER's ``compile_a6w6_host_4w(k_wait=W)``):
before the first K tile of slice c, a workgroup's first block waits for that slice's flag. Its output is the
projection's (bias included), [1, rows, out_features]: the output all-to-all and the separate quantize are gone.

K order: slice src holds source rank src's heads, in the output all-to-all's order (head src * heads_local + h), so
the weight is the projection's own in the host's row order (``xFuserMXFP6Linear.weight_packed_host``). A slice is
``quant_mxfp6_gemm`` of a [rows, heads_local * 128] block: MB = rows / 256 row blocks of heads_local + PADK tiles;
the GEMM reads A with ``a_tile_strides = (heads_local + PADK, MB * (heads_local + PADK))``, ``a_slice_tiles =
heads_local``.

One input buffer per rank, written by the peers in place: a peer sends call n + 1's chunk only after its own attention
for n + 1, which needs this rank's pre-attention monokernel for n + 1, which runs on this rank's stream after its
projection for n. Flags are monotonic (the call number), so nothing resets them. A call's quantized output (the
copies' source, and the GEMM's own slice, read in place) is held for two calls.
"""

import os

import torch
import torch.distributed as dist

from xfuser.core.distributed.sdma import transport

_STATE = {}
# XDIT_POST_ATTN_CHECK=1 (debug): every call also computes the projection through an RCCL all-to-all and the plain
# host GEMM on the same operands, and prints where they differ.
_CHECK = os.environ.get("XDIT_POST_ATTN_CHECK", "0") == "1"
# XDIT_POST_ATTN_WAIT_ALL=1 (default): the GEMM waits once for every slice before its first load, instead of per
# slice in each workgroup's first block. The slowest rank sets the pace and finds every slice in already, so the
# per-slice overlap buys nothing there, while its system-scope acquires cost ~100 us (Wan, MI355X).
_WAIT_ALL = os.environ.get("XDIT_POST_ATTN_WAIT_ALL", "1") == "1"


class _PostAttn:
    def __init__(self, group, rows: int, heads_local: int, out_features: int):
        import aiter
        from aiter.jit.utils.chip_info import get_cu_num
        from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import BLOCK_M, PADK, SCALE_TILE_BYTES, TILE_BYTES
        from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w

        if rows % BLOCK_M:
            raise ValueError(f"the post-attention monokernel needs rows per rank in multiples of {BLOCK_M}, got {rows}")
        self.g = g = transport.group_for(group)
        self.W, self.me = g.world, g.rank
        self.rows, self.hl, self.n = rows, heads_local, out_features
        mb = rows // BLOCK_M
        row_tiles = heads_local + PADK
        self.chunk = mb * row_tiles * TILE_BYTES
        self.chunk_scale = mb * row_tiles * SCALE_TILE_BYTES
        packed, scale = aiter.quant_mxfp6_gemm(
            torch.zeros(rows, heads_local * 128, dtype=torch.bfloat16, device="cuda")
        )
        assert packed.numel() == self.chunk and scale.numel() == self.chunk_scale, "unexpected quant_mxfp6_gemm layout"
        tag = f"{rows}x{heads_local}"
        # One buffer, codes then scales: the local quantize output has the same layout, so the GEMM reads this
        # rank's own slice from it in place (a_self_delta) rather than from a copy here.
        self.codes = self.W * self.chunk
        self.ab = g.buffer(f"post_attn_ab_{tag}", self.codes + self.W * self.chunk_scale)
        self.flags = g._buffer(f"post_attn_flags_{tag}", self.W * 4, uncached=True)
        self.values = torch.arange(1 << 20, dtype=torch.int32, device="cuda")
        self.calls = 0
        self.held = []
        self.kernels = {
            gated: compile_a6w6_host_4w(
                K=self.W * heads_local * 128,
                num_cu=get_cu_num(),
                bias=True,
                a_tile_strides=(row_tiles, mb * row_tiles),
                a_slice_tiles=heads_local,
                k_wait=self.W,
                k_wait_all=_WAIT_ALL,
                residual_gate=gated,
                a_self_delta=True,
            )
            for gated in (False, True)
        }
        me = self.me
        # Per peer p: its rows of this rank's output (codes, then scales, the flag behind them) to slice me.
        self.data = transport.Plan(
            g,
            [[(p * self.chunk, self.ab.peer_bases[i] + me * self.chunk, self.chunk)] for i, p in enumerate(g.peers)],
            None,
        )
        self.scales = transport.Plan(
            g,
            [
                [
                    (
                        p * self.chunk_scale,
                        self.ab.peer_bases[i] + self.codes + me * self.chunk_scale,
                        self.chunk_scale,
                    )
                ]
                for i, p in enumerate(g.peers)
            ],
            [self.flags.peer_bases[i] + me * 4 for i in range(len(g.peers))],
        )
        self._columns = {}

    def __call__(self, attend, weight, weight_scale, bias, residual=None, gate=None):
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from aiter.ops.gemm_op_a6w6 import quant_mxfp6_gemm_hip_out

        self.calls += 1
        n = self.calls
        me, rows, W = self.me, self.rows, self.W
        stream = torch.cuda.current_stream()
        o = attend(0, self.hl)  # [1, W * rows, hl, 128]
        local = torch.empty(self.ab.local.numel(), dtype=torch.uint8, device=o.device)
        packed, scale = local[: self.codes], local[self.codes :]
        quant_mxfp6_gemm_hip_out(o.view(W * rows, self.hl * 128), packed, scale)
        call = self.g.begin()
        call.send(self.data, packed, stream)
        call.send(self.scales, scale, stream, flag_src=self.values[n : n + 1].data_ptr())
        call.end(stream)
        self.held = (self.held + [local])[-2:]
        self_delta = local.data_ptr() - self.ab.local.data_ptr()
        key = bias.data_ptr()
        columns = self._columns.get(key)
        if columns is None:  # the parameters live as long as the model
            columns = self._columns[key] = bias.float().contiguous()
        out = torch.empty((rows, self.n), dtype=torch.bfloat16, device="cuda")
        dummy = columns[:1]
        gated = residual is not None
        extra = ()
        if gated:
            # out = bf16(residual + gate * bf16(projection)): the block's gated residual.
            residual = residual.reshape(rows, self.n).contiguous()
            gate = gate.float().reshape(-1).contiguous()
            extra = (residual.data_ptr(), gate.data_ptr())
        _run_compiled(
            self.kernels[gated],
            self.ab.local[: self.codes],
            weight.view(-1),
            out.view(-1),
            self.ab.local[self.codes :],
            weight_scale.view(-1),
            columns,
            dummy,
            dummy,
            self.flags.ptr,
            n,
            me,
            *extra,
            self_delta,
            rows,
            self.n,
            fx.Stream(stream),
        )
        if _CHECK and not gated:
            self._check(out, o, weight, weight_scale, columns)
        return out.view(1, rows, self.n)

    def _check(self, got, o, weight, weight_scale, columns):
        import aiter
        import flydsl.expr as fx
        from aiter.jit.utils.chip_info import get_cu_num
        from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        W, rows, hl, n = self.W, self.rows, self.hl, self.n
        x = o.reshape(W, rows, hl * 128).contiguous()
        y = torch.empty_like(x)
        dist.all_to_all_single(y, x, group=self.g.process_group)
        x = y.permute(1, 0, 2).reshape(rows, W * hl * 128)  # the output all-to-all's head order
        if not hasattr(self, "_plain"):
            self._plain = compile_a6w6_host_4w(K=W * hl * 128, num_cu=get_cu_num(), bias=True)
        a, a_scale = aiter.quant_mxfp6_gemm(x)
        ref = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
        dummy = columns[:1]
        _run_compiled(
            self._plain,
            a.view(-1),
            weight.view(-1),
            ref.view(-1),
            a_scale.view(-1),
            weight_scale.view(-1),
            columns,
            dummy,
            dummy,
            rows,
            n,
            fx.Stream(torch.cuda.current_stream()),
        )
        torch.cuda.synchronize()
        wrong = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
        if wrong or self.me == 0:
            print(f"post_attn check rank {self.me} call {self.calls}: {wrong} differ from plain GEMM", flush=True)


def post_attention(attend, rows, heads_local, weight, weight_scale, bias, group, residual=None, gate=None):
    """The local heads' attention, exchanged and projected as it lands: [1, rows, out_features] BF16 (bias
    included). ``attend(h0, h1)`` returns the output of local heads [h0, h1) as [1, W * rows, h1 - h0, 128] BF16;
    ``weight``/``weight_scale`` are the projection's in the A6W6 host's row order. With
    ``residual`` ([rows, out] BF16) and ``gate`` ([out] FP32): ``bf16(residual + gate * out)``."""
    key = (tuple(dist.get_process_group_ranks(group)), rows, heads_local, bias.numel())
    state = _STATE.get(key)
    if state is None:
        state = _STATE[key] = _PostAttn(group, rows, heads_local, bias.numel())
    return state(attend, weight, weight_scale, bias, residual, gate)
