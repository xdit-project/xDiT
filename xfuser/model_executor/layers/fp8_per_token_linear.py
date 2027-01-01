"""FP8 linear with one scale per activation row and weight output channel, on hipBLASLt (AITER hipb_mm).

The weight is quantized once at load, one scale per output channel. Each call quantizes its input with
one scale per row (token) and runs hipBLASLt's row-scaled FP8 GEMM through AITER's hipb_mm. The
quantization and the GEMM are one custom op, so torch.compile keeps both in the compiled region.
"""

import functools
from typing import Optional

import torch
import torch.nn as nn

from xfuser.core.utils.aiter_imports import require_aiter
from xfuser.model_executor.layers.fp8_linear import _rehome_sentinel

# hipb_mm's row-scaled FP8 GEMM refuses other shapes (AITER gradlib/csrc/hipbsolgemm.cu: N >= 16,
# N % 16 == 0 and K % 16 == 0). TorchAO's FP8 config leaves the same linears unquantized.
_SHAPE_MULTIPLE = 16


def supports_shape(in_features: int, out_features: int) -> bool:
    """Whether hipb_mm's row-scaled FP8 GEMM takes a [*, in_features] x [in_features, out_features] product."""
    return (
        out_features >= _SHAPE_MULTIPLE and out_features % _SHAPE_MULTIPLE == 0 and in_features % _SHAPE_MULTIPLE == 0
    )


@functools.lru_cache(maxsize=1)
def _quantize_rows():
    # aiter.get_hip_quant builds its dispatch table on every call.
    aiter = require_aiter()
    return aiter.get_hip_quant(aiter.QuantType.per_Token)


@functools.lru_cache(maxsize=1)
def _hipblaslt():
    """AITER, after hipb_mm's hipBLASLt handle and workspace exist for this process's device.

    The extension holds one device's resources per process (aiter.ops.gradlib.hipb_create_extension),
    with a workspace allocated outside torch's caching allocator.
    """
    aiter = require_aiter()
    aiter.hipb_create_extension()
    return aiter


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 [N, K] weight and its float32 [1, N] scales, one per output channel."""
    aiter = require_aiter()
    weight_fp8, scale = aiter.pertoken_quant(weight, quant_dtype=aiter.dtypes.fp8)
    return weight_fp8.contiguous(), scale.reshape(1, -1).to(torch.float32).contiguous()


@torch.library.custom_op("xfuser::fp8_per_token_quantize", mutates_args=())
def _fp8_per_token_quantize(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, K] bf16 -> its FP8 codes [M, K] and float32 row scales [M, 1], as fp8_per_token_gemm computes them."""
    if x.shape[0] == 0:
        return x.new_empty(x.shape, dtype=dtype), x.new_empty((0, 1), dtype=torch.float32)
    # Inductor is free to lay out the input of a call that a graph pass inserted.
    codes, scale = _quantize_rows()(x.contiguous(), quant_dtype=dtype)
    return codes, scale


@_fp8_per_token_quantize.register_fake
def _(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape, dtype=dtype), x.new_empty((x.shape[0], 1), dtype=torch.float32)


@torch.library.custom_op("xfuser::fp8_per_token_gemm", mutates_args=())
def _fp8_per_token_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, x_scale: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """x [M, K] bf16, or with x_scale [M, 1] float32 its FP8 codes and row scales; weight [N, K] FP8,
    weight_scale [1, N] float32 -> [M, N] bf16."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]), dtype=torch.bfloat16)
    aiter = _hipblaslt()
    if x_scale is None:
        x, x_scale = _quantize_rows()(x, quant_dtype=weight.dtype)
    return aiter.hipb_mm(
        x,
        weight.t(),
        solution_index=-1,
        out_dtype=torch.bfloat16,
        scaleA=x_scale,
        scaleB=weight_scale,
    )


@_fp8_per_token_gemm.register_fake
def _(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, x_scale: Optional[torch.Tensor] = None
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


def fp8_per_token_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    input_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """F.linear of ``input`` with an FP8 [N, K] weight and its [1, N] scales; the result in ``input``'s dtype.
    With ``input_scale``, ``input`` is the FP8 codes [..., K] of a bf16 tensor, its rows already quantized as this
    function quantizes them, and ``input_scale`` their float32 scales [M, 1]; the result is bf16."""
    x = input.reshape(-1, input.shape[-1])
    if input_scale is None and x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    output = torch.ops.xfuser.fp8_per_token_gemm(x.contiguous(), weight, weight_scale, input_scale)
    if bias is not None:
        output = output + bias
    dtype = input.dtype if input_scale is None else torch.bfloat16
    return output.to(dtype).view(*input.shape[:-1], weight.shape[0])


def gather_rows(linears, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 weight and scales holding output rows ``rows`` of each of ``linears`` in turn: the FP8 bytes
    and their scales as they are, not quantized again."""
    weight = torch.cat([m.weight_fp8.view(torch.uint8).index_select(0, rows) for m in linears])
    scale = torch.cat([m.weight_scale.index_select(1, rows) for m in linears], dim=1)
    return weight.view(linears[0].weight_fp8.dtype), scale.contiguous()


class xFuserFP8PerTokenLinear(nn.Module):
    """Drop-in BF16 nn.Linear: FP8 weight with a scale per output channel, FP8 input with a scale per
    row, hipBLASLt GEMM.

    ``weight`` is a 0-element sentinel of the original dtype outside the parameters and buffers, as in
    xFuserFP8BlockScaleLinear: code that reads ``linear.weight.dtype`` sees bf16.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None:
        super().__init__()
        if not supports_shape(in_features, out_features):
            raise ValueError(f"hipb_mm's row-scaled FP8 GEMM does not support N={out_features}, K={in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self._compute_dtype = dtype or torch.bfloat16
        self.register_parameter("weight", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load_and_quantize_weights(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        target = torch.device(device) if device is not None else weight.device
        if target.type == "meta":
            raise RuntimeError("FP8 per-token weights cannot be quantized on meta")
        _hipblaslt()
        weight_fp8, weight_scale = quantize_weight(weight.detach().to(target))
        self.weight_fp8 = nn.Parameter(weight_fp8, requires_grad=False)
        self.register_buffer("weight_scale", weight_scale, persistent=True)
        if bias is not None and self.bias is not None:
            self.bias = nn.Parameter(bias.detach().to(target), requires_grad=False)
        self._parameters.pop("weight", None)
        self.__dict__["weight"] = torch.empty(0, dtype=self._compute_dtype, device=target)

    def forward(self, input: torch.Tensor, input_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        return fp8_per_token_linear(input, self.weight_fp8, self.weight_scale, self.bias, input_scale)

    def _apply(self, fn, *args, **kwargs):
        """Carry the ``weight`` sentinel along with module moves (see xFuserFP8BlockScaleLinear._apply)."""
        module = super()._apply(fn, *args, **kwargs)
        sentinel = module.__dict__.get("weight")
        if sentinel is not None:
            module.__dict__["weight"] = _rehome_sentinel(sentinel, fn)
        return module

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
