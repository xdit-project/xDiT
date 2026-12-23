from unittest import mock

import pytest

from xfuser.model_executor.layers import attention_processor


@pytest.mark.parametrize("on_v100", [False, True])
def test_the_v100_decorator_queries_the_device_when_the_function_runs(monkeypatch, on_v100):
    # The device query initializes the GPU runtime, so decorating a function
    # at module load must not do it (#1043).
    is_v100 = mock.Mock(return_value=on_v100)
    compile_disable = mock.Mock(side_effect=lambda func: lambda *args: ("compile disabled", func(*args)))
    monkeypatch.setattr(attention_processor, "is_v100", is_v100)
    monkeypatch.setattr(attention_processor.torch.compiler, "disable", compile_disable)

    decorated = attention_processor.torch_compile_disable_if_v100(lambda value: value + 1)

    is_v100.assert_not_called()
    expected = ("compile disabled", 2) if on_v100 else 2
    assert decorated(1) == expected
    is_v100.assert_called_once_with()
