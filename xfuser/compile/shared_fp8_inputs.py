"""One FP8 conversion for an input that several per-token FP8 GEMMs read.

``xfuser::fp8_per_token_gemm`` converts its bf16 input to FP8 codes and row scales itself, so a
compiled attention converts the same rows once each for Q, K and V. Inductor runs no common
subexpression elimination on inference graphs, and could not look into the op if it did. This
post-grad pass gives such GEMMs one ``xfuser::fp8_per_token_quantize`` of their input. The codes and
scales are the ones each GEMM computes, so every output stays bit for bit the same.
"""

from operator import getitem

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

from xfuser.logger import init_logger
from xfuser.model_executor.layers import fp8_per_token_linear  # registers the two ops

logger = init_logger(__name__)

# These keep a tensor's elements in order, so inputs of one width that differ only by them have equal rows.
_VIEWS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default)


def _rows_of(x: torch.fx.Node) -> tuple:
    """Equal for two inputs that hold the same rows."""
    width = x.meta["val"].shape[-1]
    while x.op == "call_function" and x.target in _VIEWS:
        x = x.args[0]
    return x, width


def _take_codes(graph: torch.fx.Graph, gemm: torch.fx.Node, codes: torch.fx.Node, scale: torch.fx.Node) -> None:
    """Replace ``gemm`` by the call that takes its input converted. A new node: the old one's metadata records the
    inputs it was traced with, and Inductor refuses a call whose inputs have another number."""
    with graph.inserting_before(gemm):
        call = graph.call_function(gemm.target, (codes, *gemm.args[1:3], scale))
    call.meta["val"] = gemm.meta["val"]
    gemm.replace_all_uses_with(call)
    graph.erase_node(gemm)


class SharedFP8Inputs(CustomGraphPass):
    def __call__(self, graph: torch.fx.Graph) -> None:
        gemm = torch.ops.xfuser.fp8_per_token_gemm.default
        quantize = torch.ops.xfuser.fp8_per_token_quantize.default
        readers = {}
        for node in graph.find_nodes(op="call_function", target=gemm):
            if len(node.args) > 3 and node.args[3] is not None or node.kwargs:
                continue  # its input is converted already
            dtype = node.args[1].meta["val"].dtype
            readers.setdefault((*_rows_of(node.args[0]), dtype), []).append(node)
        for (_, _, dtype), gemms in readers.items():
            if len(gemms) < 2:
                continue
            x = gemms[0].args[0]
            with graph.inserting_before(gemms[0]):
                converted = graph.call_function(quantize, (x, dtype))
                parts = [graph.call_function(getitem, (converted, i)) for i in range(2)]
            fake = x.meta["val"]
            with fake.fake_mode:
                converted.meta["val"] = quantize(fake, dtype)
            for part, value in zip(parts, converted.meta["val"]):
                part.meta["val"] = value
            for node in gemms:
                _take_codes(graph, node, *parts)

    def uuid(self) -> bytes:
        # Inductor's cache of compiled graphs stays usable under the pass, and drops them when it changes.
        return get_hash_for_files((__file__, fp8_per_token_linear.__file__))


def install() -> None:
    """Register the pass with Inductor, before the first compiled call. A pass someone else registered stays, alone."""
    config = torch._inductor.config
    if config.post_grad_custom_pre_pass is None:
        config.post_grad_custom_pre_pass = SharedFP8Inputs()
    elif not isinstance(config.post_grad_custom_pre_pass, SharedFP8Inputs):
        logger.warning(
            "Inductor has another post_grad_custom_pre_pass: each per-token FP8 GEMM converts its input itself."
        )
