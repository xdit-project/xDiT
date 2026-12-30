"""InferenceEngine.destroy releases open sessions and compiled graphs before the process groups they may use."""

import weakref

import torch

from xfuser.config.v2.schema import load_config
from xfuser.core import distributed
from xfuser.engine import engine as engine_module
from xfuser.engine.engine import InferenceEngine, Session
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY, ModelSettings
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

MODEL_NAME = "test/compiled"


class CompiledModel(xFuserInterfaceModel):
    interface = None
    settings = ModelSettings(model_name=MODEL_NAME, output_name="compiled")

    def __init__(self, config, options=None):
        super().__init__(config, options)
        self.closed = []
        self.fail_on = set()

    def _load_model(self):
        return None

    def infer(self, request):
        raise NotImplementedError

    def close_session(self, state):
        self.closed.append(state.name)
        if state.name in self.fail_on:
            raise RuntimeError(f"close failed for {state.name}")
        state.graph = None

    @classmethod
    def example_request(cls, directory):
        return {}


class _SessionState:
    def __init__(self, name, graph, model_ref):
        self.name = name
        self.graph = graph
        self.model_ref = model_ref


class Graph:
    """Stands in for a compiled graph with recorded collectives."""

    def __init__(self, module):
        self.module = module

    def __call__(self, *args):
        return self.module(*args)


def _double(x):
    return x * 2


def test_destroy_releases_compiled_graphs_before_the_process_groups(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, MODEL_NAME, CompiledModel)
    graphs = []

    def backend(module, example_inputs):
        graph = Graph(module)
        graphs.append(weakref.ref(graph))
        return graph

    engine = InferenceEngine(load_config({"model": MODEL_NAME}))
    engine.model = CompiledModel(engine.args)
    engine.model.pipe = torch.compile(_double, backend=backend)
    assert engine.model.pipe(torch.ones(2)).tolist() == [2.0, 2.0]
    assert graphs and graphs[0]() is not None

    alive_at_destroy = []
    monkeypatch.setattr(distributed, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(engine_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        engine_module.dist,
        "destroy_process_group",
        lambda group=None: alive_at_destroy.append([ref() is not None for ref in graphs]),
    )
    engine.destroy()

    assert alive_at_destroy == [[False] * len(graphs)]


def test_destroy_closes_and_releases_open_sessions_before_the_process_groups(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, MODEL_NAME, CompiledModel)
    engine = InferenceEngine(load_config({"model": MODEL_NAME}))
    model = CompiledModel(engine.args)
    engine.model = model

    graph_a, graph_b = Graph(_double), Graph(_double)
    refs = [weakref.ref(graph_a), weakref.ref(graph_b)]
    state_a = _SessionState("a", graph_a, model)
    state_b = _SessionState("b", graph_b, model)
    state_refs = [weakref.ref(state_a), weakref.ref(state_b)]
    engine.sessions["s1"] = Session(state=state_a, opened=0.0, last_used=0.0)
    engine.sessions["s2"] = Session(state=state_b, opened=0.0, last_used=0.0)
    del graph_a, graph_b, state_a, state_b

    observed = []
    monkeypatch.setattr(distributed, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(engine_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        engine_module.dist,
        "destroy_process_group",
        lambda group=None: observed.append(
            (
                list(model.closed),
                list(engine.sessions),
                [ref() is not None for ref in refs],
                [ref() is not None for ref in state_refs],
            )
        ),
    )
    engine.destroy()

    assert observed == [(["a", "b"], [], [False, False], [False, False])]


def test_destroy_closes_remaining_sessions_when_one_close_raises(monkeypatch):
    monkeypatch.setitem(MODEL_REGISTRY, MODEL_NAME, CompiledModel)
    engine = InferenceEngine(load_config({"model": MODEL_NAME}))
    model = CompiledModel(engine.args)
    model.fail_on.add("a")
    engine.model = model

    graph_a, graph_b = Graph(_double), Graph(_double)
    refs = [weakref.ref(graph_a), weakref.ref(graph_b)]
    engine.sessions["s1"] = Session(state=_SessionState("a", graph_a, model), opened=0.0, last_used=0.0)
    engine.sessions["s2"] = Session(state=_SessionState("b", graph_b, model), opened=0.0, last_used=0.0)
    del graph_a, graph_b

    destroyed = []
    monkeypatch.setattr(distributed, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(engine_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(engine_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        engine_module.dist,
        "destroy_process_group",
        lambda group=None: destroyed.append(
            (list(model.closed), list(engine.sessions), [r() is not None for r in refs])
        ),
    )
    engine.destroy()

    assert destroyed == [(["a", "b"], [], [False, False])]
