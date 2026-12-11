# SPDX-License-Identifier: Apache-2.0
"""CPU tests of adapter binding, head layout, and tensor lifetime. The external CUDA kernel is a test double here."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from xfuser.model_executor.layers.magi2_moe import PackedBank, _install_core
from torch import nn


@dataclass(frozen=True)
class Layout:
    backend: str
    router3: torch.Tensor
    experts: tuple
    inter: int


def _core(heads, total=None):
    total = total or heads
    core = nn.Module()
    core.config = SimpleNamespace(
        params_dtype=torch.bfloat16,
        score_func="sigmoid",
        route_norm=True,
        route_scale=4.9,
    )
    core.topk, core.d_head, core.num_experts = 2, 4, 3
    core.num_heads, core.local_num_heads = total, heads
    core.has_real_moe_heads = True
    core.ep_pad_heads = 0
    core.router = nn.Module()
    core.router.register_buffer("expert_bias", torch.arange(heads * 3).float())
    core.gate = nn.Parameter(torch.randn(heads * 3, 4).float())
    for name in ("W_gate", "W_up", "W_down"):
        core.register_parameter(name, nn.Parameter(torch.randn(heads * 3, 4, 4).bfloat16()))
    return core


def prepare(w_gate, w_up, w_down, gate, backend):
    assert backend == "auto"
    return Layout("test", gate.clone(), tuple(w.clone() for w in (w_gate, w_up, w_down)), 4)


def test_instance_local_replacement_releases_raw_and_preserves_ep_order():
    core = _core(2, 3)
    untouched = _core(2, 3)
    core.ep_pad_heads = 1
    core.register_buffer("_ep_pad_zeros", torch.zeros(1, 1, 4, dtype=torch.bfloat16))
    x = torch.arange(60, dtype=torch.bfloat16).reshape(5, 12)
    group = object()
    calls = []

    def dispatch(h, ep_group):
        assert ep_group is group
        assert h.shape == (5, 4, 4) and h[:, -1].count_nonzero() == 0
        calls.append("dispatch")
        return h.reshape(10, 2, 4)

    def kernel(h, layout, bias, **kwargs):
        assert kwargs == {
            "top_k": 2,
            "route_scale": 4.9,
            "norm_eps": 1e-12,
            "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0,
        }
        assert bias.untyped_storage().data_ptr() == core.router.expert_bias.untyped_storage().data_ptr()
        assert layout is core.flashinfer_bank.view()
        calls.append("local")
        return h * 2

    def undispatch(h, ep_group):
        assert ep_group is group
        calls.append("return")
        return h.reshape(5, 4, 4)

    _install_core(core, prepare, kernel, dispatch, undispatch, group)
    torch.testing.assert_close(core._forward_impl(x), 2 * x)
    assert calls == ["dispatch", "local", "return"]
    assert core.gate is core.W_gate is core.W_up is core.W_down is None
    assert untouched.W_gate is not None and not hasattr(untouched, "flashinfer_bank")
    assert isinstance(core.flashinfer_bank, PackedBank)
    prior = core.flashinfer_bank.view()
    core.flashinfer_bank.to(torch.float32)
    refreshed = core.flashinfer_bank.view()
    assert refreshed is not prior and all(w.dtype == torch.float32 for w in refreshed.experts)


def test_dummy_rank_still_participates_in_both_exchanges():
    core = _core(1, 1)
    core.has_real_moe_heads = False
    x = torch.ones(3, 4)
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("Dummy heads must not prepare or run an expert")

    def exchange(h, ep_group):
        calls.append(ep_group)
        return h

    group = object()
    _install_core(core, forbidden, forbidden, exchange, exchange, group)
    assert core._forward_impl(x).count_nonzero() == 0
    assert calls == [group, group]
