"""torchao ``Float8Tensor`` under inference mode: ``chunk`` and ``narrow`` keep the scale.

Under ``torch.inference_mode`` neither op decomposes, so without a handler they run on the raw
``qdata`` and return plain tensors, and FSDP2 then shards the weight without its scale.
"""

import pytest
import torch

pytest.importorskip("torchao", reason="torchao provides Float8Tensor")
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerTensor, quantize_
from torchao.quantization.quantize_.workflows.float8.float8_tensor import Float8Tensor

from xfuser.core.utils import runner_utils

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 quantization needs a device"),
]

# torchao only quantizes Linear layers whose dimensions are multiples of 16.
_ROWS, _COLS = 32, 64


@pytest.fixture
def float8_weight():
    ok, reason = runner_utils.torchao_float8_fsdp2_patches_available()
    if not ok:
        pytest.skip(reason)
    # The runner quantizes while loading under inference_mode, so the weight is an inference tensor.
    with torch.inference_mode():
        torch.manual_seed(0)
        linear = torch.nn.Linear(_COLS, _ROWS, bias=False, dtype=torch.bfloat16)
        # Preserve Inductor settings for the tests that follow.
        quantize_(
            linear,
            Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor(), set_inductor_config=False),
        )
        weight = linear.weight.data
        assert isinstance(weight, Float8Tensor)
        yield weight


@pytest.mark.parametrize("chunks", [2, 4, 7, _ROWS + 5])
def test_chunk_returns_float8_shards_that_keep_the_scale(float8_weight, chunks):
    full = float8_weight.dequantize()

    shards = torch.chunk(float8_weight, chunks, 0)

    assert all(isinstance(shard, Float8Tensor) for shard in shards)
    assert all(torch.equal(shard.scale, float8_weight.scale) for shard in shards)
    assert torch.equal(torch.cat([shard.dequantize() for shard in shards]), full)
    expected = torch.chunk(full, chunks, 0)
    assert [tuple(shard.shape) for shard in shards] == [tuple(piece.shape) for piece in expected]


def test_chunk_takes_dim_as_a_keyword(float8_weight):
    shards = torch.chunk(float8_weight, 2, dim=1)

    assert [tuple(shard.shape) for shard in shards] == [(_ROWS, _COLS // 2)] * 2
    assert all(isinstance(shard, Float8Tensor) for shard in shards)
    assert all(torch.equal(shard.scale, float8_weight.scale) for shard in shards)


def test_narrow_keeps_the_scale_and_the_selected_rows(float8_weight):
    narrowed = float8_weight.narrow(0, 8, 10)

    assert isinstance(narrowed, Float8Tensor)
    assert tuple(narrowed.shape) == (10, _COLS)
    assert torch.equal(narrowed.scale, float8_weight.scale)
    assert torch.equal(narrowed.dequantize(), float8_weight.dequantize()[8:18])


def test_narrow_is_a_view_of_the_source_qdata(float8_weight):
    """FSDP2 narrows the padded shard buffer and copies into the result, so it must alias the buffer."""
    narrowed = float8_weight.narrow(0, 8, 10)

    assert narrowed.qdata.untyped_storage().data_ptr() == float8_weight.qdata.untyped_storage().data_ptr()
    narrowed.qdata.zero_()
    assert not float8_weight.qdata[8:18].to(torch.float32).any()
    assert float8_weight.qdata[:8].to(torch.float32).any()
