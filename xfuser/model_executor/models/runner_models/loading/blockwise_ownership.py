"""Record what a blockwise load quantizes, so that nothing quantizes it a second time.

A component that the load fills block by block is converted during the fill, before FSDP wraps the
block. The conversion after the load cannot see this, so each blockwise load records the module
paths that it owns, and the later conversion leaves them.

The record uses the wrapped paths, because the fill converts those. A target that names a whole
component becomes the wrapped blocks, and a target below a block stays as it is.
"""

from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.quant.targets import is_under
from .quant_adapter import describe_blockwise_load


def blockwise_owned_targets(targets, wrap_attrs):
    """The shortest paths that contain what the block fill quantizes.

    A target can contain a wrap attribute, and a wrap attribute can contain a target. The fill
    owns the deeper path of each such pair.
    """
    owned = []
    for target in targets:
        for wrap_attr in wrap_attrs:
            if is_under(target, wrap_attr):
                owned.append(target)
            elif is_under(wrap_attr, target):
                owned.append(wrap_attr)
    minimal = []
    for target in sorted(set(owned), key=lambda path: (path.count("."), path)):
        if not any(is_under(target, owner) for owner in minimal):
            minimal.append(target)
    return tuple(minimal)


def record_blockwise_ownership(ledger, adapter, component_name, targets, wrap_attrs, *, formats=()):
    """Log the plan of a blockwise load, and record the paths that the fill quantizes.

    ``formats`` are the formats that the modules of the component take. The fill converts each
    block one time for all of them.
    """
    descriptor = describe_blockwise_load(
        adapter,
        component_name=component_name,
        targets=targets,
        wrap_attrs=wrap_attrs,
    )
    log(descriptor.log_message())
    ledger.describe(component_name, format_name=adapter.format_name)
    if descriptor.materialization_mode != "blockwise":
        return descriptor
    for format_name in formats:
        ledger.describe(component_name, format_name=format_name)
    ledger.record_streamed(
        component_name,
        blockwise_owned_targets(targets, wrap_attrs),
        format_name=adapter.format_name,
    )
    return descriptor
