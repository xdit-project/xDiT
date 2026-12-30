"""Compiled block by block, every layer of a transformers text encoder must run compiled."""

from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3-VL", allow_module_level=True)

from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer  # noqa: E402

from xfuser.model_executor.models.runner_models.base_model import xFuserModel  # noqa: E402

LAYERS = 12  # more than torch._dynamo.config.recompile_limit, 8 by default


class _Runner(xFuserModel):
    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


def _tiny_qwen3_vl():
    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32},
    )
    torch.manual_seed(0)
    return transformers.Qwen3VLForConditionalGeneration(config).eval()


@torch.no_grad()
def _hidden_states(model, tokens):
    input_ids = torch.randint(0, 64, (1, tokens), generator=torch.Generator().manual_seed(1))
    return model(input_ids=input_ids, output_hidden_states=True, use_cache=False).hidden_states


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("wrapped_call", [True, False], ids=["layer-wraps-call", "stock-layer"])
def test_every_layer_runs_compiled_while_hidden_states_are_collected(monkeypatch, fresh_dynamo, wrapped_call):
    """transformers' layers wrapped ``__call__`` before 5.23.0, which put the hook that collects hidden states
    into the graph of each layer; the first case does so with any version."""
    if wrapped_call:
        call = torch.nn.Module.__call__
        monkeypatch.setattr(
            Qwen3VLTextDecoderLayer, "__call__", lambda self, *a, **k: call(self, *a, **k), raising=False
        )
    encoder = _tiny_qwen3_vl()
    expected = {tokens: _hidden_states(encoder, tokens) for tokens in (9, 16)}
    graphs, runs = [], []

    def backend(graph, inputs):
        graphs.append(graph)
        return lambda *args: runs.append(graph) or graph(*args)

    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: compile(module, backend=backend))
    runner = object.__new__(_Runner)
    runner.config = SimpleNamespace(fully_shard_degree=1, profile_capture_phase=False, cache_method=None)
    runner.pipe = SimpleNamespace(text_encoder=encoder)
    runner.settings = SimpleNamespace(
        transformer_attr_names=[], fsdp_strategy={"text_encoder": {"wrap_attrs": ["model.language_model.layers"]}}
    )
    runner._enable_compute_comm_overlap = lambda: None
    runner._disable_reduction_autotuning = lambda: None  # it sets options of Inductor for the process
    runner._prefer_blockwise_compile = lambda: True
    runner._get_compiled_pipe_components = lambda: ["text_encoder"]
    runner._get_compile_warmup_steps = lambda input_args: None
    runner._run_timed_pipe = lambda input_args: None

    runner._compile_model({"num_inference_steps": 4})

    for tokens, states in expected.items():
        runs.clear()
        got = _hidden_states(encoder, tokens)
        assert len(runs) == LAYERS
        assert len(got) == len(states) and all(torch.equal(a, b) for a, b in zip(got, states))
    assert len(graphs) == len(expected)
