"""Sana linear attention needs yunchang for sequence parallelism."""

import pytest

from xfuser.model_executor.layers import attention_processor


def test_sana_linear_sequence_parallelism_without_yunchang_fails_at_construction(monkeypatch):
    # Without yunchang, each rank would attend only to its own sequence shard
    # and give wrong output.
    monkeypatch.setattr(attention_processor, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(attention_processor, "env_info", {"has_long_ctx_attn": False})

    with pytest.raises(ImportError, match="Sana linear attention needs yunchang"):
        attention_processor.xFuserSanaLinearAttnProcessor2_0()
