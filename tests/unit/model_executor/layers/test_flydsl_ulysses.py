"""Which USP calls the FlyDSL Ulysses all-to-all takes, and how --ulysses_a2a flydsl is validated."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.distributed import flydsl_ulysses
from xfuser.model_executor.layers import usp_sdma


def _qkv(heads=8, seq=4, head_dim=128, dtype=torch.bfloat16):
    return [torch.zeros(1, heads, seq, head_dim, dtype=dtype) for _ in range(3)]


def _reason(*tensors, **overrides):
    q, k, v = tensors or _qkv()
    settings = dict(
        world_size=2,
        ring_world_size=1,
        joint_strategy=None,
        extra_inputs=[],
        head_balanced=False,
        kv_head_repeat=1,
    )
    settings.update(overrides)
    return flydsl_ulysses.unsupported_reason(q, k, v, **settings)


def test_a_plain_bf16_call_takes_the_flydsl_path():
    assert _reason() is None
    assert _reason(world_size=4) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"world_size": 8},
        {"ring_world_size": 2},
        {"joint_strategy": "front"},
        {"extra_inputs": [("gate", torch.zeros(1, 8, 4, 128))]},
        {"head_balanced": True},
        {"kv_head_repeat": 2},
    ],
)
def test_calls_with_unsupported_settings_stay_on_rccl(overrides):
    assert _reason(**overrides) is not None


@pytest.mark.parametrize(
    "tensors",
    [
        [torch.zeros(1, 8, 4, 128, dtype=torch.bfloat16)] + [torch.zeros(1, 4, 4, 128, dtype=torch.bfloat16)] * 2,
        _qkv(head_dim=64),
        [torch.zeros(2, 8, 4, 128, dtype=torch.bfloat16)] * 3,
        _qkv(heads=7),
        _qkv(dtype=torch.float16),
    ],
    ids=["gqa", "head-dim", "batch", "heads", "dtype"],
)
def test_calls_with_unsupported_tensors_stay_on_rccl(tensors):
    assert _reason(*tensors) is not None


@pytest.mark.parametrize(
    ("out", "supported"),
    [
        (torch.zeros(1, 4, 8, 128, dtype=torch.bfloat16), True),
        (torch.zeros(1, 4, 7, 128, dtype=torch.bfloat16), False),
        (torch.zeros(1, 4, 8, 128, dtype=torch.float32), False),
        (torch.zeros(1, 4, 8, 64, dtype=torch.bfloat16), False),
    ],
)
def test_output_exchange_eligibility(out, supported):
    assert (flydsl_ulysses.output_unsupported_reason(out, 2) is None) == supported


@pytest.mark.parametrize(
    ("mode", "flydsl", "sdma"), [("default", False, False), ("flydsl", True, False), ("sdma", False, True)]
)
def test_the_runtime_config_selects_one_transport(monkeypatch, mode, flydsl, sdma):
    from xfuser.config.ulysses_a2a import UlyssesA2AConfig
    from xfuser.core.distributed import runtime_state

    config = UlyssesA2AConfig(mode)
    monkeypatch.setattr(runtime_state, "_RUNTIME", SimpleNamespace(runtime_config=SimpleNamespace(ulysses_a2a=config)))
    assert (flydsl_ulysses.selected(), usp_sdma.selected()) == (flydsl, sdma)


def test_nothing_is_selected_without_a_runtime_state(monkeypatch):
    from xfuser.core.distributed import runtime_state

    monkeypatch.setattr(runtime_state, "_RUNTIME", None)
    assert not flydsl_ulysses.selected()


def test_runner_option_selects_flydsl():
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    assert parser.parse_args(["--model", "MiniMax-H3", "--ulysses_a2a", "flydsl"]).ulysses_a2a == "flydsl"


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"ulysses_degree": 8}, "requires --ulysses_degree 2 or 4"),
        ({"ulysses_degree": 2, "use_fp8_comms": True}, "mutually exclusive"),
        (
            {"ulysses_degree": 4, "attention_backend": "aiter_mxfp8", "attention_a2a": "mxfp8-e4m3"},
            "mutually exclusive",
        ),
    ],
)
def test_flydsl_option_validation(options, match):
    from xfuser.config.args import xFuserArgs

    with pytest.raises(ValueError, match=match):
        xFuserArgs(model="test", ulysses_a2a="flydsl", **options)


def test_flydsl_option_accepts_degrees_two_and_four():
    from xfuser.config.args import xFuserArgs

    for degree in (2, 4):
        assert xFuserArgs(model="test", ulysses_degree=degree, ulysses_a2a="flydsl").ulysses_a2a == "flydsl"


def test_each_fallback_reason_is_warned_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(flydsl_ulysses, "_warned", set())
    monkeypatch.setattr(flydsl_ulysses.logger, "warning", warnings.append)
    for reason in ("ring attention", "ring attention", "joint tensors"):
        flydsl_ulysses.warn_fallback(reason)
    assert len(warnings) == 2 and "(ring attention)" in warnings[0]
