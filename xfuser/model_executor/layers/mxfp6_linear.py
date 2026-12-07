import math
from typing import Optional

import torch
import torch.nn as nn

from xfuser.config.attention_a2a_codecs import MXFP6
from xfuser.core.utils.aiter_imports import load_aiter, require_aiter

# The model preflight reports a detailed error if AITER does not have this API.
_A6W6 = "aiter.ops.gemm_op_a6w6"


@torch.library.custom_op("xfuser::mxfp6_gemm", mutates_args=())
def _mxfp6_gemm(
    input_2d: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    if input_2d.device.type == "npu":
        # AITER MXFP6 (a6w6) is ROCm/CUDA-only; there is no validated NPU hookup for
        # the MXFP6 packed layout. Conservative NPU default: refuse explicitly (the
        # loader falls back to unquantized when its backend probe reports MXFP6 off).
        # GPU/ROCm path below is untouched.
        raise NotImplementedError(
            "MXFP6 GEMM is not enabled on NPU: AITER MXFP6 is ROCm-only and there is "
            "no validated NPU hookup for the packed layout. "
            "Use --gemm_quantization none (unquantized loader) on NPU."
        )
    a6w6 = require_aiter(_A6W6)
    activation_packed, activation_scale = a6w6.quant_mxfp6_gemm(input_2d)
    return a6w6.gemm_a6w6(
        activation_packed,
        weight_packed,
        activation_scale,
        weight_scale,
        input_2d.shape[0],
        out_features,
        in_features,
        dtype=torch.bfloat16,
    )


@_mxfp6_gemm.register_fake
def _(
    input_2d: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    return torch.empty(
        (input_2d.shape[0], out_features),
        dtype=torch.bfloat16,
        device=input_2d.device,
    )


@torch.library.custom_op("xfuser::mxfp6_gemm_prequantized", mutates_args=())
def _mxfp6_gemm_prequantized(
    activation_packed: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    rows: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    if activation_packed.device.type == "npu":
        # Same conservative NPU refusal as the non-prequantized MXFP6 GEMM (the
        # loader probe reports MXFP6 off on NPU, so this is defensive only).
        raise NotImplementedError(
            "MXFP6 GEMM is not enabled on NPU: AITER MXFP6 is ROCm-only and there is "
            "no validated NPU hookup for the packed layout."
        )
    return require_aiter(_A6W6).gemm_a6w6(
        activation_packed,
        weight_packed,
        activation_scale,
        weight_scale,
        rows,
        out_features,
        in_features,
        dtype=torch.bfloat16,
    )


@_mxfp6_gemm_prequantized.register_fake
def _(
    activation_packed: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    rows: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    return torch.empty(
        (rows, out_features),
        dtype=torch.bfloat16,
        device=activation_packed.device,
    )


class xFuserMXFP6Linear(nn.Module):
    """Drop-in BF16 linear using AITER's MXFP6 A6W6 GEMM."""

    prequantized_input_codec = MXFP6

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        dtype = torch.bfloat16 if dtype is None else dtype
        if dtype != torch.bfloat16:
            raise TypeError("AITER MXFP6 linear supports only torch.bfloat16")
        # forward_prequantized gets the pack sizes in code that Dynamo traces,
        # where the AITER loader must not run. Thus get the function here.
        self._pack_size_fn = getattr(load_aiter(_A6W6), "mxfp6_gemm_pack_size", None)

        self.in_features = in_features
        self.out_features = out_features
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    @staticmethod
    def _is_fsdp_managed_parameter(parameter) -> bool:
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            return False
        return isinstance(parameter, DTensor)

    @staticmethod
    def _destination_device(current, incoming) -> torch.device:
        return incoming.device if current.device.type == "meta" else current.device

    def _remove_packed_state(self) -> None:
        if hasattr(self, "weight_packed"):
            delattr(self, "weight_packed")
        if hasattr(self, "weight_scale"):
            delattr(self, "weight_scale")

    def _install_packed_state(
        self,
        weight_packed: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        current_packed = getattr(self, "weight_packed", None)
        if current_packed is not None and self._is_fsdp_managed_parameter(current_packed):
            raise RuntimeError("Replace MXFP6 packed state before fully_shard")
        self._remove_packed_state()
        if self.weight is not None:
            delattr(self, "weight")
            self.register_parameter("weight", None)
        self.register_parameter(
            "weight_packed",
            nn.Parameter(weight_packed.detach(), requires_grad=False),
        )
        self.register_buffer("weight_scale", weight_scale.detach(), persistent=True)

    def load_and_quantize_weights(
        self,
        weights: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        device: torch.device | None = None,
    ) -> None:
        if weights.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"MXFP6 weight shape must be ({self.out_features}, {self.in_features}), got {tuple(weights.shape)}"
            )
        if weights.dtype != torch.bfloat16:
            raise TypeError("AITER MXFP6 weights must use torch.bfloat16")

        target = torch.device(device) if device is not None else weights.device
        if target.type == "meta":
            raise RuntimeError("MXFP6 weights cannot be quantized on the meta device")
        full_weight = weights.detach().to(target)
        packed = getattr(self, "weight_packed", None)
        if packed is not None and self._is_fsdp_managed_parameter(packed):
            raise RuntimeError("Quantize MXFP6 weights before fully_shard")
        if self.weight is not None and self._is_fsdp_managed_parameter(self.weight):
            raise RuntimeError("Quantize MXFP6 weights before fully_shard")
        self._remove_packed_state()
        if self.weight is not None:
            delattr(self, "weight")
        self.register_parameter("weight", nn.Parameter(full_weight))
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().to(target))
        self._quantize_weights()

    def _quantize_weights(self) -> None:
        if self.weight is None:
            raise RuntimeError("MXFP6 full-precision weight is unavailable")
        if self._is_fsdp_managed_parameter(self.weight):
            raise RuntimeError("Quantize MXFP6 weights before fully_shard")
        weight_packed, weight_scale = require_aiter(_A6W6).quant_mxfp6_gemm(self.weight)
        self._install_packed_state(weight_packed, weight_scale)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        weight_key = prefix + "weight"
        packed_key = prefix + "weight_packed"
        scale_key = prefix + "weight_scale"
        has_packed = packed_key in state_dict or scale_key in state_dict

        if (packed_key in state_dict) != (scale_key in state_dict):
            raise RuntimeError("MXFP6 packed state requires both weight_packed and weight_scale")
        if has_packed and weight_key in state_dict:
            raise RuntimeError("MXFP6 state cannot contain both full and packed weights")

        destination = None
        if has_packed:
            incoming_packed = state_dict[packed_key]
            incoming_scale = state_dict[scale_key]
            expected_packed, expected_scale = require_aiter(_A6W6).mxfp6_gemm_pack_size(
                self.out_features, self.in_features
            )
            if (
                incoming_packed.dtype != torch.uint8
                or incoming_scale.dtype != torch.uint8
                or incoming_packed.numel() != expected_packed
                or incoming_scale.numel() != expected_scale
            ):
                raise ValueError("MXFP6 packed state has an invalid dtype or size")
            current = self.weight_packed if hasattr(self, "weight_packed") else self.weight
            if self._is_fsdp_managed_parameter(current):
                raise RuntimeError("Load MXFP6 packed state before fully_shard")
            destination = self._destination_device(current, incoming_packed)
            self._remove_packed_state()
            if self.weight is not None:
                delattr(self, "weight")
                self.register_parameter("weight", None)
            self.register_parameter(
                "weight_packed",
                nn.Parameter(
                    torch.empty_like(incoming_packed, device=destination),
                    requires_grad=False,
                ),
            )
            self.register_buffer(
                "weight_scale",
                torch.empty_like(incoming_scale, device=destination),
                persistent=True,
            )
        elif weight_key in state_dict:
            packed = getattr(self, "weight_packed", None)
            if packed is not None and self._is_fsdp_managed_parameter(packed):
                raise RuntimeError("Load MXFP6 full-precision state before fully_shard")
            incoming = state_dict[weight_key]
            current = packed if self.weight is None else self.weight
            destination = self._destination_device(current, incoming)
            if self.weight is None or self.weight.device.type == "meta":
                self._remove_packed_state()
                if self.weight is not None:
                    delattr(self, "weight")
                self.register_parameter(
                    "weight",
                    nn.Parameter(torch.empty_like(incoming, device=destination)),
                )

        bias_key = prefix + "bias"
        if bias_key in state_dict and self.bias is not None and self.bias.device.type == "meta":
            incoming_bias = state_dict[bias_key]
            self.bias = nn.Parameter(
                torch.empty_like(
                    incoming_bias,
                    device=destination or incoming_bias.device,
                )
            )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] != self.in_features:
            raise ValueError(f"MXFP6 input has {input.shape[-1]} features, expected {self.in_features}")
        if input.dtype != torch.bfloat16:
            raise TypeError("AITER MXFP6 activations must use torch.bfloat16")
        if not hasattr(self, "weight_packed"):
            self._quantize_weights()

        original_shape = input.shape
        output = torch.ops.xfuser.mxfp6_gemm(
            input.reshape(-1, self.in_features),
            self.weight_packed,
            self.weight_scale,
            self.out_features,
            self.in_features,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*original_shape[:-1], self.out_features)

    def forward_prequantized(
        self,
        payload: torch.Tensor,
        scale: torch.Tensor,
        logical_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Run the GEMM on an activation already packed in the A6W6 layout."""
        rows = math.prod(logical_shape[:-1])
        if logical_shape[-1] != self.in_features or (payload.numel(), scale.numel()) != tuple(
            self._pack_size_fn(rows, self.in_features)
        ):
            raise ValueError(
                f"MXFP6 packed sizes {(payload.numel(), scale.numel())} do not match "
                f"logical input shape {tuple(logical_shape)}"
            )
        if not hasattr(self, "weight_packed"):
            self._quantize_weights()

        output = torch.ops.xfuser.mxfp6_gemm_prequantized(
            payload,
            scale,
            self.weight_packed,
            self.weight_scale,
            rows,
            self.out_features,
            self.in_features,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*logical_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
