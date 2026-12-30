"""FP8 linear with one scale per activation row and weight output channel, on hipBLASLt (AITER hipb_mm)
or AITER's 4-wave FlyDSL kernel.

The weight is quantized once at load, one scale per output channel. Each call quantizes its input with
one scale per row (token) and runs a row-scaled FP8 GEMM: AITER's 4-wave kernel where the product fills
the GPU with that kernel's blocks, else hipBLASLt through AITER's hipb_mm. Both read the same weight.
The quantization and the GEMM are one custom op, so torch.compile keeps both in the compiled region.
"""

import functools
from typing import Callable, Optional

import torch
import torch.nn as nn

from xfuser.core.utils.aiter_imports import load_aiter, require_aiter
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


# The 4-wave kernel computes 256 x 256 blocks of the output, one to a compute unit (CU), and a CU that has
# finished one takes the next. It is the faster GEMM where the last round of blocks leaves few CUs idle:
# measured on MI355X over the shapes of Wan, FLUX and Z-Image, from 0.7 of the CUs' time on.
_BLOCK, _LEAST_FILL = 256, 0.7
# It addresses the operands and the bf16 output with signed 32-bit byte offsets, and raises for larger ones.
_BYTE_LIMIT = 2**31


@functools.lru_cache(maxsize=1)
def _four_wave_gemm() -> Optional[Callable]:
    """AITER's 4-wave GEMM of FP8 rows and a row-major weight, or None where this AITER has none."""
    module = load_aiter("aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave")
    return getattr(module, "gemm_a8w8_4wave", None)


@torch.compiler.assume_constant_result
def _has_four_wave_gemm() -> bool:
    """A constant for Dynamo, which would trace into `_four_wave_gemm`'s import and warn about its cache."""
    return _four_wave_gemm() is not None


def fills_the_gpu(rows: int, out_features: int, cus: int) -> bool:
    """Whether [rows, out_features] is at least `_LEAST_FILL` of the blocks that `cus` CUs compute in the
    rounds it takes."""
    blocks = -(-rows // _BLOCK) * -(-out_features // _BLOCK)
    return rows * out_features >= _LEAST_FILL * _BLOCK**2 * cus * -(-blocks // cus)


def takes_four_waves(rows: int, weight: torch.Tensor) -> bool:
    """Whether the GEMM of `rows` rows and an FP8 [N, K] weight runs on AITER's 4-wave kernel."""
    out_features, in_features = weight.shape
    if in_features % 128 or in_features < 256 or not weight.is_cuda or not _has_four_wave_gemm():
        return False
    if rows == 0 or max(2 * rows * out_features, rows * in_features, out_features * in_features) >= _BYTE_LIMIT:
        return False
    return fills_the_gpu(rows, out_features, torch.cuda.get_device_properties(weight.device).multi_processor_count)


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 [N, K] weight and its float32 [1, N] scales, one per output channel."""
    aiter = require_aiter()
    weight_fp8, scale = aiter.pertoken_quant(weight, quant_dtype=aiter.dtypes.fp8)
    return weight_fp8.contiguous(), scale.reshape(1, -1).to(torch.float32).contiguous()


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
    if takes_four_waves(x.shape[0], weight):
        return _four_wave_gemm()(x, weight, x_scale, weight_scale)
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


@torch.library.custom_op("xfuser::fp8_per_token_gemm_swiglu", mutates_args=())
def _fp8_per_token_gemm_swiglu(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, x_scale: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """silu(gate) * up, [M, N / 2] bf16, of what fp8_per_token_gemm gives, gate and up being its halves."""
    if x_scale is None:
        x, x_scale = _quantize_rows()(x, quant_dtype=weight.dtype)
    return _four_wave_gemm()(x, weight, x_scale, weight_scale, swiglu=True)


@_fp8_per_token_gemm_swiglu.register_fake
def _(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, x_scale: Optional[torch.Tensor] = None
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2), dtype=torch.bfloat16)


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
    row, on hipBLASLt or AITER's 4-wave kernel.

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


class FP8PerTokenSwiGLU(nn.Module):
    """A gate-up FP8 linear and the SwiGLU module after it, `silu(gate) * up`, in one launch of AITER's 4-wave
    GEMM, on the linear's own weight. For the calls that `takes` accepts."""

    def __init__(self, linear: xFuserFP8PerTokenLinear, activation: nn.Module) -> None:
        super().__init__()
        self.linear, self.activation, self.out_features = linear, activation, linear.out_features // 2

    def takes(
        self,
        input: torch.Tensor,
        linear: nn.Module,
        activation: nn.Module,
        input_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        """Whether this launch computes `activation(linear(input, input_scale))`. It would run no hook, no wrapped
        forward and no module put in the place of the two it was made for."""
        if linear is not self.linear or activation is not self.activation:
            return False
        for module in (linear, *activation.modules()):
            if module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module):
                return False
        if input_scale is None and input.dtype != torch.bfloat16:
            return False
        return takes_four_waves(input.shape[:-1].numel(), self.linear.weight_fp8)

    def forward(self, input: torch.Tensor, input_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = input.reshape(-1, input.shape[-1]).contiguous()
        output = torch.ops.xfuser.fp8_per_token_gemm_swiglu(
            x, self.linear.weight_fp8, self.linear.weight_scale, input_scale
        )
        return output.view(*input.shape[:-1], self.out_features)
