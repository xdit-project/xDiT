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


@torch.library.custom_op("xfuser::mxfp6_quantize", mutates_args=())
def mxfp6_quantize(input_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``input_2d`` packed as the A6W6 GEMMs take their A: codes and E8M0 scales."""
    return require_aiter(_A6W6).quant_mxfp6_gemm(input_2d)


@mxfp6_quantize.register_fake
def _(input_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    packed, scale = require_aiter(_A6W6).mxfp6_gemm_pack_size(*input_2d.shape)
    return (
        input_2d.new_empty(packed, dtype=torch.uint8),
        input_2d.new_empty(scale, dtype=torch.uint8),
    )


# AITER's A6W6 operand layout (gemm_op_a6w6.pack_big_torch and pack_scale_torch): tiles of 256
# rows by 128 columns, each holding its 32-column blocks' 24 bytes split 16 + 8 into two
# regions, then the tile's 1024 E8M0 scales in a layout of their own.
_ROW_TILE = 256
_TILE_BYTES = 24576
_TILE_HEAD_BYTES = 16384
_TILE_SCALES = 1024


def _rows_view(packed: torch.Tensor, scale: torch.Tensor, rows: int):
    """The packed operand as two [rows, bytes] parts and its scales as [rows, scales]."""
    tiles = -(-rows // _ROW_TILE)
    steps = packed.numel() // (tiles * _TILE_BYTES)
    if packed.numel() != tiles * steps * _TILE_BYTES or scale.numel() != tiles * steps * _TILE_SCALES:
        raise ValueError(f"MXFP6 packed sizes {(packed.numel(), scale.numel())} do not fit {rows} rows")
    tile = packed.view(tiles, steps, _TILE_BYTES)
    # Within a tile a block's place is (row // 16) * 64 + (block of the 128 columns) * 16 + row % 16.
    head, tail = (
        part.reshape(tiles, steps, 16, 4, 16, -1).permute(0, 2, 4, 1, 3, 5).reshape(tiles * _ROW_TILE, -1)
        for part in (tile[..., :_TILE_HEAD_BYTES], tile[..., _TILE_HEAD_BYTES:])
    )
    # A scale's place is (row // 128) * 512 + block * 128 + (row % 16) * 8 + (row % 128) // 16.
    scales = scale.view(tiles, steps, 2, 4, 16, 8).permute(0, 2, 5, 4, 1, 3).reshape(tiles * _ROW_TILE, -1)
    return head, tail, scales


def _pack_rows(head: torch.Tensor, tail: torch.Tensor, scales: torch.Tensor):
    """Inverse of `_rows_view` for a multiple of 256 rows."""
    tiles = head.shape[0] // _ROW_TILE
    steps = scales.shape[1] // 4
    head, tail = (
        part.reshape(tiles, 16, 16, steps, 4, -1).permute(0, 3, 1, 4, 2, 5).reshape(tiles, steps, -1)
        for part in (head, tail)
    )
    packed = torch.cat([head, tail], dim=-1).reshape(-1)
    scale = scales.reshape(tiles, 2, 8, 16, steps, 4).permute(0, 4, 1, 5, 3, 2).reshape(-1)
    return packed, scale


def gather_packed_rows(sources) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 weight state holding the selected rows of packed weights, in order, as
    `quant_mxfp6_gemm` packs those rows. `sources`: (weight_packed, weight_scale, out_features,
    row indices) of weights with the same in_features; the rows must total a multiple of 256."""
    parts = []
    for packed, scale, rows, index in sources:
        parts.append([x.index_select(0, index) for x in _rows_view(packed, scale, rows)])
    head, tail, scales = (torch.cat(column) for column in zip(*parts))
    if head.shape[0] % _ROW_TILE:
        raise ValueError(f"{head.shape[0]} MXFP6 rows are not a multiple of {_ROW_TILE}")
    return _pack_rows(head, tail, scales)


_GATHER_CHECKED = {}


def packed_row_gather_matches(device: torch.device, in_features: int) -> bool:
    """Whether `gather_packed_rows` agrees with the installed AITER's packing: a gather of
    packed rows against packing the same rows, once per device and width."""
    key = (str(device), in_features)
    if key not in _GATHER_CHECKED:
        quant = require_aiter(_A6W6).quant_mxfp6_gemm
        generator = torch.Generator(device=device).manual_seed(0)
        weight = torch.randn(2 * _ROW_TILE, in_features, generator=generator, device=device).to(torch.bfloat16)
        index = torch.randperm(2 * _ROW_TILE, generator=generator, device=device)[:_ROW_TILE]
        gathered = gather_packed_rows([(*quant(weight), weight.shape[0], index)])
        direct = quant(weight.index_select(0, index).contiguous())
        # Only the logical 128-column steps: AITER leaves its trailing guard steps unspecified.
        steps = -(-in_features // 128)
        _GATHER_CHECKED[key] = all(
            torch.equal(a.view(1, -1, size)[:, :steps], b.view(1, -1, size)[:, :steps])
            for a, b, size in zip(gathered, direct, (_TILE_BYTES, _TILE_SCALES))
        )
    return _GATHER_CHECKED[key]


class xFuserMXFP6Linear(nn.Module):
    """Drop-in BF16 linear using AITER's MXFP6 A6W6 GEMM.

    ``host_layout`` also packs the weight's rows in the order AITER's A6W6 monokernel host
    takes them (``weight_packed_host``, ``weight_scale_host``), for a fused Q/K/V
    projection the pre-attention monokernel runs, and keeps the bias in FP32 as the host's
    epilogue takes it (``bias_host``). It needs the full-precision weight, so it is packed
    when the weight is quantized.
    """

    prequantized_input_codec = MXFP6

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        host_layout: bool = False,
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
        self.host_layout = host_layout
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
        for name in ("weight_packed", "weight_scale", "weight_packed_host", "weight_scale_host", "bias_host"):
            if hasattr(self, name):
                delattr(self, name)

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
        quant_mxfp6_gemm = require_aiter(_A6W6).quant_mxfp6_gemm
        host = None
        if self.host_layout:
            from aiter.ops.flydsl.pre_attention_monokernel import host_weight_order

            order = host_weight_order(self.out_features).to(self.weight.device)
            host = quant_mxfp6_gemm(self.weight.detach()[order].contiguous())
        weight_packed, weight_scale = quant_mxfp6_gemm(self.weight)
        self._install_packed_state(weight_packed, weight_scale)
        if host is not None:
            self.register_buffer("weight_packed_host", host[0], persistent=False)
            self.register_buffer("weight_scale_host", host[1], persistent=False)
            if self.bias is not None:
                self.register_buffer("bias_host", self.bias.detach().float().contiguous(), persistent=False)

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
