"""A linear that switches per diffusion step between two precisions."""

import torch
from torch import nn

from xfuser.core.distributed.runtime_state import get_runtime_state
from xfuser.model_executor.layers.quantized_attention_output import prequantized_consumer


class xFuserHybridLinear(nn.Module):
    """Holds a high-precision and a low-precision linear, and runs one of them per step.

    The GEMM schedule in the runtime state selects the linear. The two linears can use any
    quantization format.
    """

    def __init__(
        self,
        high_precision_linear: nn.Module,
        low_precision_linear: nn.Module,
    ) -> None:
        super().__init__()
        self.high_precision_linear = high_precision_linear
        self.low_precision_linear = low_precision_linear

    def active_linear(self) -> nn.Module:
        """The linear the current diffusion step runs."""
        runtime_state = get_runtime_state()
        use_high_precision = getattr(runtime_state, "use_high_precision_gemm", True)
        if use_high_precision:
            return self.high_precision_linear
        return self.low_precision_linear

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.active_linear()(input)

    @property
    def prequantized_input_codec(self) -> str | None:
        """Codec of the linear the current step runs, or None if it consumes BF16."""
        consumer = prequantized_consumer(self.active_linear())
        return None if consumer is None else consumer.prequantized_input_codec

    def forward_prequantized(
        self,
        payload: torch.Tensor,
        scale: torch.Tensor,
        logical_shape: tuple[int, ...],
    ) -> torch.Tensor:
        return prequantized_consumer(self.active_linear()).forward_prequantized(payload, scale, logical_shape)

    def extra_repr(self):
        return "hybrid_gemm_schedule=True"
