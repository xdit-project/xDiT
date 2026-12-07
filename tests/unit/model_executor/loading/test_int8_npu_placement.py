"""NPU INT8 host-quantization order relative to the device move.

On NPU the INT8 weight is quantized on the host and streamed to the device BEFORE
the unquantized bf16 transformer is moved, so the full-precision module never has
to be device-resident (it does not fit on one 910B3 card). CUDA/ROCm keep the
after-move walk because the AITER 4-wave shuffle needs the weights on the device.
"""

from types import SimpleNamespace

from xfuser.model_executor.models.runner_models.loading import placement


def _loader(local_rank, events):
    class Pipe:
        def to(self, device):
            events.append(("move", device))
            return self

    model = SimpleNamespace(
        config=SimpleNamespace(
            enable_model_cpu_offload=False,
            enable_sequential_cpu_offload=False,
            enable_group_cpu_offload=False,
            use_fp4_gemms=False,
            use_int8_gemms=True,
        ),
        pipe=Pipe(),
    )
    return SimpleNamespace(
        model=model,
        fill_eager_transformers=lambda: None,
        replicated_broadcast_load=lambda: False,
        backends=SimpleNamespace(fp8=None),
    )


def _record_quant(events):
    def fake(loader, local_rank):
        events.append(("quantize", local_rank))

    return fake


def test_npu_int8_quantizes_before_the_device_move(monkeypatch):
    events = []
    loader = _loader(3, events)
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=3))
    monkeypatch.setattr(placement, "_is_npu", lambda: True)
    monkeypatch.setattr(placement, "_convert_int8_on_device", _record_quant(events))

    placement.place_pipeline_components(loader)

    assert [e[0] for e in events] == ["quantize", "move"], events


def test_non_npu_int8_quantizes_after_the_device_move(monkeypatch):
    events = []
    loader = _loader(3, events)
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=3))
    monkeypatch.setattr(placement, "_is_npu", lambda: False)
    monkeypatch.setattr(placement, "_convert_int8_on_device", _record_quant(events))

    placement.place_pipeline_components(loader)

    assert [e[0] for e in events] == ["move", "quantize"], events
