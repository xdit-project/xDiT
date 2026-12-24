"""StepVideo attention needs yunchang."""

import sys

import pytest

from xfuser.model_executor.models.customized.step_video_t2v.attentions import Attention


def test_parallel_attention_without_yunchang_fails_when_the_block_is_built(monkeypatch):
    # The long-context package imports yunchang, so make its import fail.
    monkeypatch.setitem(sys.modules, "xfuser.core.long_ctx_attention", None)

    with pytest.raises(ImportError, match=r"StepVideo attention needs yunchang.*xfuser\[yunchang\]"):
        Attention().attn_processor("parallel")
