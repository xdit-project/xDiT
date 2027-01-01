"""Per-token FP8 GEMMs that read one input take one conversion of it in the graph Inductor compiles.

On the CPU, AITER's quantization and GEMM are replaced by torch ops, and the pass runs on a traced graph, which is
then called.
"""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor.pattern_matcher import fwd_only
from torch._subclasses import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

from xfuser.compile import shared_fp8_inputs
from xfuser.model_executor.layers import fp8_per_token_linear
from xfuser.model_executor.models.runner_models.base_model import xFuserModel

FP8 = torch.float8_e4m3fn
K, N = 32, 16


@pytest.fixture
def converted(monkeypatch):
    """The inputs AITER's quantization was called on."""
    inputs = []

    def quantize(x, quant_dtype):
        inputs.append(x)
        scale = x.float().abs().amax(dim=-1, keepdim=True) / 448.0
        return (x.float() / scale).to(quant_dtype), scale

    def hipb_mm(x_fp8, weight_t, *, solution_index, out_dtype, scaleA, scaleB):
        return ((x_fp8.float() * scaleA) @ (weight_t.float() * scaleB)).to(out_dtype)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_hipblaslt", lambda: SimpleNamespace(hipb_mm=hipb_mm))
    return inputs


def _linear(x, weight, scale):
    return fp8_per_token_linear.fp8_per_token_linear(x, weight, scale)


def _one_input(x, *w):
    return _linear(x, *w), _linear(x, *w), _linear(x, *w)


def _one_input_in_two_shapes(x, *w):
    return _linear(x, *w), _linear(x.view(2, 3, K), *w)


def _two_inputs(x, *w):
    return _linear(x, *w), _linear(x * 2, *w)


def _two_widths(x, *w):
    # The same elements in other rows.
    weight, scale = w
    return _linear(x, *w), _linear(x.view(1, 12, K // 2), weight[:, : K // 2], scale)


def _one_input_twice_and_another(x, *w):
    y = x + 1
    return _linear(x, *w), _linear(y, *w), _linear(x, *w)


def _converted_already(x, *w):
    codes, scale = torch.ops.xfuser.fp8_per_token_quantize(x.view(-1, K), FP8)
    return tuple(torch.ops.xfuser.fp8_per_token_gemm(codes, *w, scale) for _ in range(2))


@pytest.mark.parametrize(
    "call, before, after",
    [
        (_one_input, 3, 1),
        (_one_input_in_two_shapes, 2, 1),
        (_two_inputs, 2, 2),
        (_two_widths, 2, 2),
        (_one_input_twice_and_another, 3, 2),
        (_converted_already, 1, 1),
    ],
)
def test_gemms_of_one_input_share_its_conversion(converted, call, before, after):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 6, K, generator=generator, dtype=torch.bfloat16)
    args = (x, torch.randn(N, K, generator=generator).to(FP8), torch.rand(1, N, generator=generator))
    traced = make_fx(call, tracing_mode="fake")(*args)
    converted.clear()
    expected = traced(*args)
    assert len(converted) == before

    shared_fp8_inputs.SharedFP8Inputs()(traced.graph)
    traced.graph.lint()
    traced.recompile()
    converted.clear()
    actual = traced(*args)

    assert len(converted) == after
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
    for node in traced.graph.nodes:
        if node.op == "call_function":
            assert "val" in node.meta, node
            # Inductor compares a custom op's inputs with those it recorded when it traced the call.
            traced_args, _ = node.meta.get("eager_input_vals", (node.args, None))
            assert len(traced_args) == len(node.args), node


def test_the_pass_keeps_a_dynamic_row_count():
    """A second row count compiles a graph for any. Fixed to one by a pass, it is another graph, in which Inductor
    picks other kernels for the whole block: other low bits in the reductions, and a compilation per row count."""
    rows, env = torch.empty(6, K, dtype=torch.bfloat16), ShapeEnv()
    context = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC])
    with FakeTensorMode(shape_env=env) as mode, torch.no_grad():
        x = mode.from_tensor(rows, symbolic_context=context)
        args = (x, torch.empty(N, K, dtype=FP8), torch.empty(1, N))
        graph = fwd_only(lambda x, *w: (_linear(x, *w), _linear(x.view(1, -1, K), *w)), args).graph
        guards = len(env.guards)

        shared_fp8_inputs.SharedFP8Inputs()(graph)

    (node,) = graph.find_nodes(op="call_function", target=torch.ops.xfuser.fp8_per_token_quantize.default)
    assert all(isinstance(t.shape[0], torch.SymInt) for t in node.meta["val"])
    assert len(env.guards) == guards


class _Runner(xFuserModel):
    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


def _compile(linear):
    model = object.__new__(_Runner)
    model.config = SimpleNamespace(fully_shard_degree=1, profile_capture_phase=False, cache_method=None)
    model.pipe = SimpleNamespace(transformer=torch.nn.Sequential(linear))
    model.settings = SimpleNamespace(fsdp_strategy={}, transformer_attr_names=())
    model._enable_compute_comm_overlap = lambda: None
    model._get_compile_mode = lambda: "default"
    model._get_compile_dynamic = lambda: False
    model._get_compiled_pipe_components = lambda: ["transformer"]
    model._get_compile_warmup_steps = lambda input_args: None
    model._run_timed_pipe = lambda input_args: None
    model._compile_model({"num_inference_steps": 4})


def test_the_runner_installs_the_pass_for_per_token_fp8_linears_only(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    config = torch._inductor.config
    fp8 = fp8_per_token_linear.xFuserFP8PerTokenLinear(K, N, device="meta", dtype=torch.bfloat16)

    def other(graph):
        pass

    with config.patch(post_grad_custom_pre_pass=None):
        _compile(torch.nn.Linear(K, N))
        assert config.post_grad_custom_pre_pass is None
        _compile(fp8)
        installed = config.post_grad_custom_pre_pass
        assert isinstance(installed, shared_fp8_inputs.SharedFP8Inputs)
        # Inductor caches compiled graphs only under passes that name their version.
        assert installed.uuid()
        _compile(fp8)
        assert config.post_grad_custom_pre_pass is installed
        config.post_grad_custom_pre_pass = other
        _compile(fp8)
        assert config.post_grad_custom_pre_pass is other
