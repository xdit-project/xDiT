"""Replace the linear layers of a module, one layer at a time."""

from typing import Callable, Optional

import torch

from xfuser.core.utils.runner_utils import _weight_is_torchao_quantized


def replace_linears(
    module: torch.nn.Module,
    convert: Callable[[torch.nn.Linear, str], Optional[torch.nn.Module]],
    prefix: str = "",
) -> int:
    """Call ``convert`` for each unquantized ``nn.Linear`` below ``module``, and install its result.

    ``convert`` gets the layer and its name relative to ``module``. It returns the replacement,
    or None to keep the layer. It can return the same layer after an in-place conversion.
    Returns the number of converted layers.
    """
    replaced = 0
    for name, child in list(module.named_children()):
        fqn = f"{prefix}.{name}" if prefix else name
        if isinstance(child, torch.nn.Linear):
            # A layer that an earlier conversion quantized in place stays a Linear.
            if _weight_is_torchao_quantized(child):
                continue
            layer = convert(child, fqn)
            if layer is None:
                continue
            if layer is not child:
                setattr(module, name, layer)
            replaced += 1
        elif next(child.children(), None) is not None:
            replaced += replace_linears(child, convert, fqn)
    return replaced


def shared_linear(linear: torch.nn.Linear) -> torch.nn.Linear:
    """A second ``nn.Linear`` that uses the parameters of ``linear``, without a copy.

    The conversion of one of the two layers does not change the other. Thus two quantized
    layers can be made from one source layer.
    """
    twin = torch.nn.Linear(linear.in_features, linear.out_features, bias=False, device="meta")
    twin.weight = linear.weight
    twin.bias = linear.bias
    return twin.train(linear.training)
