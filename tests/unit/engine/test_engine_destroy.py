"""InferenceEngine.destroy releases compiled graphs before the process groups they may use."""

import weakref

import torch

from xfuser.config.v2.schema import load_config
from xfuser.core import distributed
from xfuser.engine import engine as engine_module
from xfuser.engine.engine import InferenceEngine
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY, ModelSettings
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

MODEL_NAME = "test/compiled"


class CompiledModel(xFuserInterfaceModel):
    interface = None
    settings = ModelSettings(model_name=MODEL_NAME, output_name="compiled")

    def _load_model(self):
        return None

    def infer(self, request):
        raise NotImplementedError

    @classmethod
    def example_request(cls, directory):
        return {}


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
