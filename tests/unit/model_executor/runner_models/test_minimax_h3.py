from types import SimpleNamespace

import inspect
import sys
import types

import pytest
import torch
from PIL import Image

pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3",
    reason="installed diffusers does not include MiniMax-H3",
)


@pytest.fixture(autouse=True)
def _cuda_device(monkeypatch):
    """Pin the effective device to CUDA for tests that assert literal device
    strings: on a CPU-only CI host get_device() would otherwise resolve every
    rank to "cpu", and the rank-local placement assertion would reduce to
    "cpu" == "cpu" (R2: the regression the test exists for would go silent)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: True)


def _tiny_config():
    return {
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "hidden_size": 24,
        "num_layers": 2,
        "num_refiner_layers": 2,
        "ffn_dim": 32,
        "in_channels": 4,
        "audio_in_channels": 6,
        "patch_size": (1, 2, 2),
        "text_dim": 8,
        "freq_dim": 8,
        "time_embed_hidden_dim": 24,
        "time_embed_dim": 16,
        "rope_freq_dim": 2,
    }


def _tiny_inputs(device, text_tokens=4, audio_tokens=12, video_tokens=48):
    sequence_length = text_tokens + audio_tokens + video_tokens
    text_indices = torch.arange(text_tokens, device=device)
    audio_indices = torch.arange(
        text_tokens,
        text_tokens + audio_tokens,
        device=device,
    )
    video_indices = torch.arange(
        text_tokens + audio_tokens,
        sequence_length,
        device=device,
    )

    token_tags = torch.empty(sequence_length, dtype=torch.long, device=device)
    token_tags[text_indices] = 1
    token_tags[audio_indices] = 2
    token_tags[video_indices] = 0

    timestep_indices = torch.zeros(
        sequence_length,
        dtype=torch.long,
        device=device,
    )
    timestep_indices[audio_indices] = 1

    position_ids = torch.zeros(
        sequence_length,
        3,
        dtype=torch.float32,
        device=device,
    )
    position_ids[:, 0] = torch.arange(
        sequence_length,
        dtype=torch.float32,
        device=device,
    )

    generator = torch.Generator(device="cpu").manual_seed(0)
    return {
        "hidden_states": torch.randn(
            1,
            video_tokens,
            16,
            generator=generator,
            device=device,
        ),
        "audio_hidden_states": torch.randn(
            1,
            audio_tokens,
            6,
            generator=generator,
            device=device,
        ),
        "encoder_hidden_states": torch.randn(
            1,
            text_tokens,
            8,
            generator=generator,
            device=device,
        ),
        "timestep": torch.tensor([0.7, 0.3], device=device),
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }


def _patch_minimax_runtime_state(monkeypatch, *, track_steps=False, attention_backend=None):
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.runner_models import minimax_h3 as minimax_h3_runner
    from xfuser.model_executor.models.transformers import transformer_minimax_h3

    calls = []
    selected_backend = AttentionBackendType.SDPA if attention_backend is None else attention_backend

    class _RuntimeState:
        attention_backend = selected_backend

        def has_attention_schedule(self):
            return False

        def increment_step_counter(self):
            if track_steps:
                calls.append(True)

        def current_step(self):
            return None

    runtime_state = _RuntimeState()

    def getter():
        return runtime_state

    monkeypatch.setattr(transformer_minimax_h3, "get_runtime_state", getter)
    monkeypatch.setattr(minimax_h3_runner, "get_runtime_state", getter)
    monkeypatch.setattr("xfuser.core.distributed.get_runtime_state", getter)
    monkeypatch.setattr("xfuser.model_executor.layers.usp.get_runtime_state", getter)
    return calls


def test_minimax_h3_wrapper_matches_diffusers_u1(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    MiniMaxH3Transformer3DModel = getattr(diffusers, "MiniMaxH3Transformer3DModel", None)
    if MiniMaxH3Transformer3DModel is None:
        pytest.skip("installed diffusers does not include MiniMax-H3")

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_rank",
        lambda: 0,
    )
    _patch_minimax_runtime_state(monkeypatch)

    config = _tiny_config()
    base = MiniMaxH3Transformer3DModel(**config).eval()
    wrapped = xFuserMiniMaxH3Transformer3DWrapper(
        **config,
        attention_backend=AttentionBackendType.SDPA,
    ).eval()
    wrapped.load_state_dict(base.state_dict())
    inputs = _tiny_inputs(torch.device("cpu"))

    with torch.no_grad():
        expected = base(**inputs)
        actual = wrapped(**inputs)
        wrapped.fuse_qkv_projections()
        fused_actual = wrapped(**inputs)

    torch.testing.assert_close(actual.sample, expected.sample)
    torch.testing.assert_close(actual.audio_sample, expected.audio_sample)
    torch.testing.assert_close(fused_actual.sample, expected.sample)
    torch.testing.assert_close(fused_actual.audio_sample, expected.audio_sample)


def test_minimax_h3_padding_alignment():
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    hidden_states = torch.randn(1, 65, 8)
    timestep_indices = torch.zeros(65, dtype=torch.long)
    token_tags = torch.zeros(65, dtype=torch.long)
    position_ids = torch.zeros(65, 3)

    padded = xFuserMiniMaxH3Transformer3DWrapper._pad_rows(
        hidden_states,
        timestep_indices,
        token_tags,
        position_ids,
    )

    assert padded[-1] == 63
    assert padded[0].shape[1] == 128
    assert padded[1].shape == (128,)
    assert padded[2].shape == (128,)
    assert padded[3].shape == (128, 3)
    assert torch.all(padded[2][65:] == -1)


def test_minimax_h3_publishes_the_trailing_pad_length(monkeypatch):
    """Backends without a key-padding mask slice K/V by valid_kv_len instead.

    The key is published on every forward, carrying None when the sequence
    already aligns, because torch.compile guards on this dict's key set.
    """
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)

    wrapper = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.SDPA,
    ).eval()

    with torch.no_grad():
        wrapper(**_tiny_inputs(torch.device("cpu")))
    aligned_keys = set(wrapper._usp_attention_kwargs)
    assert wrapper._usp_attention_kwargs["valid_kv_len"] is None

    with torch.no_grad():
        wrapper(**_tiny_inputs(torch.device("cpu"), text_tokens=5))
    assert wrapper._usp_attention_kwargs["valid_kv_len"] == 65
    assert wrapper._usp_attention_kwargs["max_seqlen_k"] == 65
    assert set(wrapper._usp_attention_kwargs) == aligned_keys


def test_minimax_h3_declares_the_query_pad_and_its_exact_rows_for_sol(monkeypatch):
    """Sol-Attn drops the query pad by valid_q_len and computes the blocks holding text and audio
    keys exactly. Both keys are present on every forward, like valid_kv_len."""
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)
    wrapper = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.SDPA,
    ).eval()
    inputs = _tiny_inputs(torch.device("cpu"), text_tokens=5)

    with torch.no_grad():
        wrapper(**inputs)

    kwargs = wrapper._usp_attention_kwargs
    assert kwargs["valid_q_len"] == kwargs["valid_kv_len"] == 65
    exact = kwargs[EXACT_KV_TOKENS_KEY]
    assert exact.shape == (128,)
    expected = torch.zeros(128, dtype=torch.bool)
    expected[inputs["text_indices"]] = True
    expected[inputs["audio_indices"]] = True
    assert torch.equal(exact, expected)


def test_the_token_refiner_stays_dense_under_sol(monkeypatch):
    """The refiner attends the text alone, too few KV blocks to route; the packed blocks keep Sol."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch, attention_backend=AttentionBackendType.AITER_FP8_SOL)
    backends = []

    def attention(query, key, value, *, backend, **kwargs):
        backends.append(backend)
        return query

    monkeypatch.setattr(transformer_minimax_h3, "attention", attention)
    config = _tiny_config()
    wrapper = xFuserMiniMaxH3Transformer3DWrapper(**config).eval()

    with torch.no_grad():
        wrapper(**_tiny_inputs(torch.device("cpu")))

    refiner = [AttentionBackendType.AITER] * config["num_refiner_layers"]
    blocks = [AttentionBackendType.AITER_FP8_SOL] * config["num_layers"]
    assert backends == refiner + blocks


def _with_video_grid(inputs, grid):
    """Give the video rows raster (t, h, w) coordinates on `grid`, as the pipeline packs them."""
    axes = torch.meshgrid(*(torch.arange(size) for size in grid), indexing="ij")
    coordinates = torch.stack(axes, dim=-1).reshape(-1, 3).float()
    inputs["position_ids"][inputs["video_indices"]] = coordinates
    return inputs


def test_video_rows_follow_the_curve_and_nothing_else_moves():
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import curve_ordered_video_rows

    inputs = _with_video_grid(_tiny_inputs(torch.device("cpu")), (2, 4, 6))
    position_ids, video_indices = inputs["position_ids"], inputs["video_indices"]

    row_order, curve_video_indices = curve_ordered_video_rows(position_ids, video_indices)

    rows = torch.arange(row_order.numel())
    others = ~torch.isin(rows, video_indices)
    assert torch.equal(row_order[others], rows[others]), "text and audio rows keep their places"
    assert torch.equal(curve_video_indices.sort().values, video_indices), "the video takes the same rows"
    reordered = position_ids.index_select(0, row_order)
    assert torch.equal(reordered[curve_video_indices], position_ids[video_indices]), (
        "each video token sits on a row carrying its own coordinates"
    )
    steps = reordered[video_indices].diff(dim=0).abs().sum(dim=-1)
    assert torch.all(steps == 1), "consecutive video rows are neighbouring cells"


def test_video_rows_that_do_not_fill_a_grid_keep_their_order():
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import curve_ordered_video_rows

    inputs = _with_video_grid(_tiny_inputs(torch.device("cpu")), (2, 4, 6))
    inputs["position_ids"][inputs["video_indices"][-1]] = inputs["position_ids"][inputs["video_indices"][0]]

    assert curve_ordered_video_rows(inputs["position_ids"], inputs["video_indices"]) is None


def test_curve_ordered_video_changes_only_what_attention_sees(monkeypatch):
    """Every op but attention is per token, so the outputs match the packed order's; the blocks see
    neighbouring video tokens next to each other."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)
    wrapper = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.SDPA,
    ).eval()
    seen = []
    wrapper.rope.register_forward_hook(lambda module, args, output: seen.append(args[0]))
    inputs = _with_video_grid(_tiny_inputs(torch.device("cpu")), (2, 4, 6))

    with torch.no_grad():
        packed = wrapper(**inputs)
        wrapper.curve_order_video = True
        curve = wrapper(**inputs)

    torch.testing.assert_close(curve.sample, packed.sample)
    torch.testing.assert_close(curve.audio_sample, packed.audio_sample)
    video_rows = inputs["video_indices"]
    assert not torch.all(seen[0][video_rows].diff(dim=0).abs().sum(dim=-1) == 1), "raster order jumps rows"
    assert torch.all(seen[1][video_rows].diff(dim=0).abs().sum(dim=-1) == 1), "the curve does not"


def test_the_curve_order_is_built_once_per_layout(monkeypatch):
    """The pipeline passes the same layout tensors at every step; the order is read from their
    values, a device sync, only when a new layout arrives."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)
    built = []
    build = transformer_minimax_h3.curve_ordered_video_rows
    monkeypatch.setattr(
        transformer_minimax_h3, "curve_ordered_video_rows", lambda *args: built.append(True) or build(*args)
    )
    wrapper = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.SDPA,
    ).eval()
    wrapper.curve_order_video = True
    inputs = _with_video_grid(_tiny_inputs(torch.device("cpu")), (2, 4, 6))

    with torch.no_grad():
        wrapper(**inputs)
        wrapper(**inputs)
        assert len(built) == 1, "a repeated layout reuses its order"
        wrapper(**{**inputs, "position_ids": inputs["position_ids"].clone()})
    assert len(built) == 2, "a new layout gets its own"


@pytest.mark.parametrize(
    "backend,schedule,prepared",
    [
        ("AITER_FP8_SOL", None, True),
        ("AITER_BF16", ["AITER_BF16", "AITER_BF16_SOL"], True),
        ("AITER_BF16", None, False),
    ],
)
def test_sol_prepares_the_refiner_and_the_video_order_before_compile(monkeypatch, backend, schedule, prepared):
    """The refiner's AITER is reached only inside the compiled forward, which cannot import it, and
    the video rows go in curve order for Sol's KV blocks."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.runner_models import minimax_h3 as minimax_h3_runner
    from xfuser.model_executor.models.runner_models.base_model import xFuserModel

    checked = []
    selected = [AttentionBackendType[backend], *(AttentionBackendType[b] for b in schedule or ())]
    runtime = SimpleNamespace(
        selected_attention_backends=lambda: selected,
        _check_if_backend_compatible_with_current_configuration=checked.append,
    )
    monkeypatch.setattr(minimax_h3_runner, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(xFuserModel, "_post_load_and_state_initialization", lambda self, input_args: None)
    model = object.__new__(minimax_h3_runner.xFuserMiniMaxH3Model)
    model.pipe = SimpleNamespace(transformer=SimpleNamespace(curve_order_video=False))
    model.loader = SimpleNamespace(replicated_broadcast_load=lambda: False)

    model._post_load_and_state_initialization({})

    assert checked == ([AttentionBackendType.AITER] if prepared else [])
    assert model.pipe.transformer.curve_order_video is prepared


@pytest.mark.parametrize("cudagraphs", [False, True])
def test_compiled_transformer_marks_a_graph_step_per_call_under_cuda_graphs(monkeypatch, cudagraphs):
    """Under CUDA graphs every denoising step replays one recording, so its output must leave the
    graph pool before the next replay reuses it."""
    from xfuser.model_executor.models.runner_models import minimax_h3 as minimax_h3_runner

    marks = []
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: marks.append(1))
    pool = torch.zeros(3)

    def original_forward(hidden_states, timestep=None):
        raise AssertionError("the compiled forward runs instead")

    forward = minimax_h3_runner._wrap_compiled_forward(
        SimpleNamespace(), original_forward, lambda hidden_states, timestep=None: (pool,), cudagraphs=cudagraphs
    )
    (first,) = forward(torch.ones(3))
    (second,) = forward(torch.ones(3))

    assert len(marks) == (2 if cudagraphs else 0)
    assert (first.data_ptr() == pool.data_ptr()) is not cudagraphs
    assert torch.equal(first, second)


@pytest.mark.parametrize("fully_shard_degree, schedule, steps", [(1, False, 3), (1, True, None), (2, False, None)])
def test_graph_recording_call_runs_the_warmup_steps_where_steps_are_marked(
    monkeypatch, fully_shard_degree, schedule, steps
):
    from xfuser.model_executor.models.runner_models import base_model
    from xfuser.model_executor.models.runner_models import minimax_h3 as minimax_h3_runner

    runtime = SimpleNamespace(has_attention_schedule=lambda: schedule)
    monkeypatch.setattr(minimax_h3_runner, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(base_model, "log", lambda *args, **kwargs: None)
    model = object.__new__(minimax_h3_runner.xFuserMiniMaxH3Model)
    model.config = SimpleNamespace(
        use_torch_compile=True, warmup_calls=0, batch_size=None, fully_shard_degree=fully_shard_degree
    )
    model._records_cudagraphs = lambda: True
    calls = []
    model._run_timed_pipe = lambda args: (calls.append(args["num_inference_steps"]), 0.0)

    assert model._warmup_cudagraph_capture({"num_inference_steps": 50})
    assert calls == [50 if steps is None else steps]


def test_minimax_h3_accepts_sol_backends_where_h3_image_does_not(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.core.attention import registry as attention_registry
    from xfuser.core.attention.spec import Sparsity
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3Model
    from xfuser.model_executor.models.runner_models.minimax_h3_image import xFuserMiniMaxH3ImageModel

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    sol = attention_registry.types_where(sparsity=Sparsity.SOL)

    for backend in sol:
        xFuserMiniMaxH3Model(xFuserArgs(model="MiniMax-H3", task="t2va", attention_backend=backend.name))
    # H3 attends text, video and audio in one sequence: no separate cross-attention backend.
    xFuserMiniMaxH3Model(
        xFuserArgs(
            model="MiniMax-H3",
            task="t2va",
            use_hybrid_attn_schedule=True,
            hybrid_attn_high_precision_backend="AITER_BF16",
            hybrid_attn_low_precision_backend="AITER_FP8_SOL",
            solattn_beta_schedule="0.5:0.0",
        )
    )
    # H3-Image has not been checked with Sol-Attn.
    assert not (xFuserMiniMaxH3ImageModel.supported_attn_backends & sol)


def test_minimax_h3_wrapper_exposes_diffusers_config_signature():
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    init_keys = xFuserMiniMaxH3Transformer3DWrapper._get_init_keys(xFuserMiniMaxH3Transformer3DWrapper)

    assert "hidden_size" in init_keys
    assert "num_layers" in init_keys
    assert "enable_fasth3_vsa" in init_keys


def test_minimax_h3_runner_registration():
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    assert "MiniMaxAI/MiniMax-H3" in MODEL_REGISTRY
    assert "MiniMax-H3" in MODEL_REGISTRY
    assert "MiniMax-H3-Ref2VA" in MODEL_REGISTRY
    assert "FastH3" in MODEL_REGISTRY
    assert "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree" in MODEL_REGISTRY
    assert "FastH3-Dense" in MODEL_REGISTRY
    assert "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree" in MODEL_REGISTRY
    assert "MiniMax-H3-Turbo" in MODEL_REGISTRY


def test_fasth3_defaults_match_inference_contract():
    from xfuser.core.attention import registry as attention_registry
    from xfuser.core.attention.spec import AttentionBackendType, Sparsity

    VSA_H3_BACKENDS = attention_registry.types_where(sparsity=Sparsity.H3)
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        FASTH3_V1_DATAFREE_MODEL_ID,
        xFuserFastH3Model,
        xFuserMiniMaxH3Model,
    )

    assert xFuserFastH3Model.settings.model_name == FASTH3_V1_DATAFREE_MODEL_ID
    assert xFuserFastH3Model.settings.valid_tasks == ["t2va"]
    assert xFuserFastH3Model.settings.default_attention_backend == AttentionBackendType.TRITON_VSA_H3.name
    assert xFuserFastH3Model.default_input_values.num_inference_steps == 4
    assert xFuserFastH3Model._warmup_num_inference_steps == 4
    assert xFuserFastH3Model._enable_fasth3_vsa
    assert xFuserFastH3Model.supported_attn_backends == (xFuserMiniMaxH3Model.supported_attn_backends | VSA_H3_BACKENDS)


def test_fasth3_wrapper_defines_checkpoint_compression_gates(monkeypatch):
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    _patch_minimax_runtime_state(monkeypatch)
    model = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        enable_fasth3_vsa=True,
    )

    for block in model.transformer_blocks:
        gate = block.attn.to_gate_compress
        assert gate.in_features == block.attn.to_q.in_features
        assert gate.out_features == block.attn.to_q.out_features
        assert gate.bias is None


def test_fasth3_dense_defaults_match_inference_contract():
    from xfuser.core.attention import registry as attention_registry
    from xfuser.core.attention.spec import Sparsity

    VSA_H3_BACKENDS = attention_registry.types_where(sparsity=Sparsity.H3)
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        FASTH3_V1_DENSE_DATAFREE_MODEL_ID,
        xFuserFastH3DenseModel,
        xFuserMiniMaxH3Model,
    )

    assert xFuserFastH3DenseModel.settings.model_name == FASTH3_V1_DENSE_DATAFREE_MODEL_ID
    assert xFuserFastH3DenseModel.settings.output_name == "fasth3_dense"
    assert xFuserFastH3DenseModel.settings.valid_tasks == ["t2va"]
    # The dense ablation has no preferred backend, so --attention_backend decides.
    assert xFuserFastH3DenseModel.settings.default_attention_backend is None
    assert xFuserFastH3DenseModel.default_input_values.num_inference_steps == 4
    assert xFuserFastH3DenseModel._warmup_num_inference_steps == 4
    assert not xFuserFastH3DenseModel._enable_fasth3_vsa
    assert xFuserFastH3DenseModel.supported_attn_backends == xFuserMiniMaxH3Model.supported_attn_backends
    assert not (xFuserFastH3DenseModel.supported_attn_backends & VSA_H3_BACKENDS)


def test_fasth3_dense_accepts_dense_backends_and_rejects_vsa(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3DenseModel,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    for backend in ("AITER", "CUDNN"):
        config = xFuserArgs(
            model="FastH3-Dense",
            task="t2va",
            attention_backend=backend,
        )
        xFuserFastH3DenseModel(config)
        assert config.attention_backend == backend

    defaulted = xFuserArgs(model="FastH3-Dense", task="t2va")
    xFuserFastH3DenseModel(defaulted)
    assert defaulted.attention_backend is None

    with pytest.raises(ValueError, match="does not support attention backend"):
        xFuserFastH3DenseModel(
            xFuserArgs(
                model="FastH3-Dense",
                task="t2va",
                attention_backend="TRITON_VSA_H3",
            )
        )


def test_fasth3_dense_allows_the_hybrid_attention_schedule(monkeypatch):
    """Dense attention has no VSA step-coverage constraint, unlike VSA FastH3."""
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3DenseModel,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    aiter = types.ModuleType("aiter")
    aiter.flash_attn_varlen_fp8_pertensor_func = object()
    monkeypatch.setitem(sys.modules, "aiter", aiter)

    config = xFuserArgs(
        model="FastH3-Dense",
        task="t2va",
        use_hybrid_attn_schedule=True,
        hybrid_attn_high_precision_backend="AITER",
        hybrid_attn_low_precision_backend="AITER_FP8",
    )
    xFuserFastH3DenseModel(config)


def test_fp8_attention_reports_why_aiter_does_not_load(monkeypatch):
    """Without a visible GPU, the AITER import raises RuntimeError, not ImportError."""
    from xfuser import xFuserArgs
    from xfuser.core.utils import aiter_imports
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3DenseModel,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delitem(sys.modules, "aiter", raising=False)
    monkeypatch.setattr(aiter_imports, "_import_errors", {"aiter": RuntimeError("No gfx arch found")})

    config = xFuserArgs(
        model="FastH3-Dense",
        task="t2va",
        use_hybrid_attn_schedule=True,
        hybrid_attn_high_precision_backend="AITER",
        hybrid_attn_low_precision_backend="AITER_FP8",
    )
    with pytest.raises(RuntimeError, match="requires AITER varlen FP8 .*RuntimeError: No gfx arch found"):
        xFuserFastH3DenseModel(config)


def test_fasth3_dense_wrapper_omits_compression_gates(monkeypatch):
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    _patch_minimax_runtime_state(monkeypatch)
    model = xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        enable_fasth3_vsa=False,
    )

    # The dense checkpoint ships no to_gate_compress keys, so defining the
    # modules would leave them uninitialized after load.
    for block in model.transformer_blocks:
        assert not hasattr(block.attn, "to_gate_compress")
    assert not model.use_vsa_h3


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="VSA-H3 needs a GPU; not available on NPU")
def test_fasth3_wrapper_runs_vsa_attention(monkeypatch):
    from xfuser.model_executor.layers import usp
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(usp, "get_ulysses_parallel_world_size", lambda: 1)
    from xfuser.core.attention.spec import AttentionBackendType

    _patch_minimax_runtime_state(
        monkeypatch,
        attention_backend=AttentionBackendType.FLEX_VSA_H3,
    )
    model = (
        xFuserMiniMaxH3Transformer3DWrapper(
            **_tiny_config(),
            enable_fasth3_vsa=True,
        )
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )

    inputs = {
        name: value.to("cuda") if isinstance(value, torch.Tensor) else value
        for name, value in _tiny_inputs("cpu").items()
    }
    with torch.no_grad():
        output = model(**inputs)

    assert output.sample.shape == (1, 48, 16)
    assert output.audio_sample.shape == (1, 12, 6)
    assert torch.isfinite(output.sample).all()
    assert torch.isfinite(output.audio_sample).all()


def test_fasth3_accepts_vsa_and_dense_attention_backends(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
    )

    # Announcing the default backend goes through runner_utils.log, which reads
    # RANK/WORLD_SIZE straight from the env.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    for backend in ("AITER", "FLEX_VSA_H3", "TRITON_VSA_H3"):
        config = xFuserArgs(
            model="FastH3",
            task="t2va",
            attention_backend=backend,
        )
        xFuserFastH3Model(config)
        assert config.attention_backend == backend

    defaulted = xFuserArgs(model="FastH3", task="t2va")
    xFuserFastH3Model(defaulted)
    assert defaulted.attention_backend == "TRITON_VSA_H3"


def test_default_attention_backend_is_reusable_by_any_model(monkeypatch):
    """The default backend lives in ModelSettings, so it is not a FastH3-only feature."""
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    model = xFuserMiniMaxH3Model(xFuserArgs(model="MiniMax-H3", task="t2va", attention_backend="AITER"))
    model.settings.default_attention_backend = "AITER_FP8"

    explicit = xFuserArgs(model="MiniMax-H3", task="t2va", attention_backend="AITER")
    model._apply_default_attention_backend(explicit)
    assert explicit.attention_backend == "AITER"

    defaulted = xFuserArgs(model="MiniMax-H3", task="t2va")
    model._apply_default_attention_backend(defaulted)
    assert defaulted.attention_backend == "AITER_FP8"

    model.settings.default_attention_backend = "NOT_A_BACKEND"
    with pytest.raises(ValueError, match="default attention backend"):
        model._apply_default_attention_backend(xFuserArgs(model="MiniMax-H3", task="t2va"))


def test_fasth3_rejects_unsupported_attention_backend():
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
    )

    config = xFuserArgs(
        model="FastH3",
        task="t2va",
        attention_backend="FLASH_3",
    )

    with pytest.raises(ValueError, match="does not support attention backend"):
        xFuserFastH3Model(config)


def test_minimax_h3_accepts_dense_mha_v4_backends(monkeypatch):
    """Dense MHA v4 serves the 64-row pad by slicing K/V, so those rows are in.

    Their Sparge counterparts are not: the sorted-sparse launch requires the key
    length to stay padded to its KV tile.
    """
    from xfuser import xFuserArgs
    from xfuser.core.attention import registry as attention_registry
    from xfuser.core.attention.backends.aiter_mha_v4.spec import (
        DENSE_BACKENDS as AITER_MHA_V4_ONLY_BACKENDS,
    )
    from xfuser.core.attention.spec import Sparsity

    AITER_MHA_V4_SPARGE_BACKEND_SET = attention_registry.types_where(sparsity=Sparsity.SPARGE, head_balanced=True)
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3DenseModel,
        xFuserMiniMaxH3Model,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        _UNSERVED_MHA_V4_BACKENDS,
    )

    for backend in AITER_MHA_V4_ONLY_BACKENDS:
        if backend in _UNSERVED_MHA_V4_BACKENDS:
            # f4f4 has no manifest row of its own; mxfp4 covers it, so this is
            # about availability rather than the alignment bug it used to be.
            assert backend not in xFuserMiniMaxH3Model.supported_attn_backends
            continue
        assert backend in xFuserMiniMaxH3Model.supported_attn_backends
        config = xFuserArgs(model="MiniMax-H3", task="t2va", attention_backend=backend.name)
        xFuserMiniMaxH3Model(config)
        assert config.attention_backend == backend.name

    assert not (xFuserFastH3DenseModel.supported_attn_backends & AITER_MHA_V4_SPARGE_BACKEND_SET)
    # The model's own supported list refuses it before the generic Sparge gate
    # is reached, so the message names what the model does support.
    with pytest.raises(ValueError, match="does not support attention backend"):
        xFuserFastH3DenseModel(
            xFuserArgs(
                model="FastH3-Dense",
                task="t2va",
                attention_backend="AITER_I8FP8_SPARGE",
            )
        )


@pytest.mark.parametrize(
    "unsupported",
    [
        {
            "use_hybrid_attn_schedule": True,
            "hybrid_attn_high_precision_backend": "AITER",
            "hybrid_attn_low_precision_backend": "AITER_FP8",
        },
    ],
)
@pytest.mark.parametrize("backend", ["FLEX_VSA_H3", "TRITON_VSA_H3"])
def test_fasth3_rejects_unsupported_compile_modes(unsupported, backend):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
    )

    config = xFuserArgs(
        model="FastH3",
        task="t2va",
        attention_backend=backend,
        **unsupported,
    )

    with pytest.raises(ValueError, match="VSA-H3"):
        xFuserFastH3Model(config)


@pytest.mark.parametrize(
    "runner, root",
    [
        ("xFuserMiniMaxH3Model", "transformer.transformer_blocks"),
        ("xFuserMiniMaxH3Ref2VAModel", "transformer_ref.transformer_blocks"),
    ],
)
def test_minimax_h3_quantization_policy(runner, root):
    """One format quantizes two projections of each block. A tiered run quantizes each layer and holds three kinds high."""
    from xfuser.config.gemm import GemmQuantizationSpec
    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.quant.targets import resolve

    targets = getattr(minimax_h3, runner).settings.gemm_targets
    tiered = resolve(targets, GemmQuantizationSpec("fp4", "fp8"))

    # Each single format quantizes the same two projections.
    for single in ("fp8", "fp4"):
        pure = resolve(targets, GemmQuantizationSpec(single))
        assert pure.format_for(f"{root}.10.attn.to_qkv") == single
        assert pure.format_for(f"{root}.10.ff.net.0.proj") == single
        assert pure.format_for(f"{root}.10.attn.to_out.0") is None
        assert pure.format_for(f"{root}.0.attn.to_out.0") is None
        assert pure.format_for(f"{root}.10.ff.net.2") is None
        assert pure.format_for(f"{root}.10.adaln_proj.linear") is None
        assert pure.format_for(f"{root}.10.attn.to_gate_compress") is None

    assert tiered.format_for(f"{root}.10.attn.to_qkv") == "fp4"
    # A layer that the model does not name takes the low format, such as the FastH3 gate.
    assert tiered.format_for(f"{root}.10.attn.to_gate_compress") == "fp4"
    assert tiered.format_for(f"{root}.10.attn.to_out.0") == "fp8"
    assert tiered.format_for(f"{root}.10.ff.net.2") == "fp8"
    assert tiered.format_for(f"{root}.10.adaln_proj.linear") == "fp8"
    # The first two blocks and the back half of the stack stay whole at the high format.
    assert tiered.format_for(f"{root}.1.attn.to_qkv") == "fp8"
    assert tiered.format_for(f"{root}.30.ff.net.0.proj") == "fp8"


def _tiny_lora_target():
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.to_q = torch.nn.Linear(4, 6, bias=False)
    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList([block])
    return transformer


def _save_lora(tmp_path, tensors, metadata=None, name="turbo.safetensors"):
    from safetensors.torch import save_file

    path = tmp_path / name
    save_file(tensors, str(path), metadata=metadata)
    return str(path)


@pytest.mark.parametrize("metadata, alpha", [({"alpha": "16"}, 16.0), (None, 8.0)])
def test_turbo_lora_merges_with_peft_scaling_and_recorded_alpha(tmp_path, monkeypatch, metadata, alpha):
    from xfuser.model_executor.models.runner_models.minimax_h3 import _merge_lora_into_transformer

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    transformer = _tiny_lora_target()
    base = transformer.transformer_blocks[0].attn.to_q.weight.detach().clone()
    lora_a, lora_b = torch.randn(2, 4), torch.randn(6, 2)
    path = _save_lora(
        tmp_path,
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": lora_a,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": lora_b,
        },
        metadata=metadata,
    )

    _merge_lora_into_transformer(transformer, path, scale=0.5)

    expected = base + (lora_b @ lora_a) * (alpha / 2 * 0.5)
    torch.testing.assert_close(transformer.transformer_blocks[0].attn.to_q.weight.detach(), expected)


@pytest.mark.parametrize(
    "tensors, match",
    [
        ({"transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.randn(2, 4)}, "incomplete"),
        (
            {
                "transformer_blocks.0.attn.to_k.lora_A.default.weight": torch.randn(2, 4),
                "transformer_blocks.0.attn.to_k.lora_B.default.weight": torch.randn(6, 2),
            },
            "unresolved",
        ),
        (
            {
                "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.randn(2, 5),
                "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.randn(6, 2),
            },
            "does not match",
        ),
        ({"transformer_blocks.0.attn.to_q.alpha": torch.tensor(8.0)}, "Unexpected"),
    ],
)
def test_turbo_lora_rejects_adapters_that_do_not_fit(tmp_path, tensors, match):
    from xfuser.model_executor.models.runner_models.minimax_h3 import _merge_lora_into_transformer

    with pytest.raises(ValueError, match=match):
        _merge_lora_into_transformer(_tiny_lora_target(), _save_lora(tmp_path, tensors), scale=1.0)


def test_lora_file_resolves_from_a_file_a_directory_or_a_repository(tmp_path, monkeypatch):
    import huggingface_hub

    from xfuser.model_executor.models.runner_models.minimax_h3 import _resolve_lora_file

    path = _save_lora(tmp_path, {"x.lora_A.default.weight": torch.zeros(1, 1)}, name="adapter.safetensors")
    downloads = []
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename: downloads.append((repo_id, filename)) or f"/cache/{filename}",
    )

    assert _resolve_lora_file(path, None) == path
    assert _resolve_lora_file(str(tmp_path), "adapter.safetensors") == path
    assert _resolve_lora_file("org/repo", "adapter.safetensors") == "/cache/adapter.safetensors"
    assert downloads == [("org/repo", "adapter.safetensors")]
    with pytest.raises(ValueError, match="lora_weight_name is required"):
        _resolve_lora_file("org/repo", None)


@pytest.mark.parametrize(
    "steps, shift, expected",
    [
        # The worked example in the Minimax-H3-Turbo model specs.
        (4, 12.0, [1.0, 0.9730, 0.9231, 0.8000, 0.0]),
        (4, None, [1.0, 0.9730, 0.9231, 0.8000, 0.0]),
        (4, 6.0, [1.0, 0.9474, 0.8571, 0.6667, 0.0]),
    ],
)
def test_turbo_video_schedule_matches_the_published_grid(steps, shift, expected):
    from diffusers import MiniMaxH3Scheduler

    from xfuser.model_executor.models.runner_models.minimax_h3 import _count_steps_as_forwards, _set_video_shift

    scheduler = MiniMaxH3Scheduler(shift=12.0)
    _count_steps_as_forwards(scheduler)
    scheduler.set_shift(1.0)
    _set_video_shift(scheduler, shift)
    scheduler.set_timesteps(steps)

    torch.testing.assert_close(scheduler.sigmas.float(), torch.tensor(expected), atol=1e-4, rtol=0)


TURBO_TEST_WEIGHT = "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"


def _turbo_model(tmp_path, **options):
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3TurboModel

    return xFuserMiniMaxH3TurboModel(
        xFuserArgs(model="MiniMax-H3-Turbo", input_images=[], output_directory=str(tmp_path), **options)
    )


def _turbo_args(steps, flow_shift):
    return {
        "prompt": "a cat",
        "dataset_path": None,
        "negative_prompt": None,
        "height": 768,
        "width": 1344,
        "num_inference_steps": steps,
        "flow_shift": flow_shift,
    }


def test_turbo_defaults_to_the_studio_adapter(tmp_path):
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        TURBO_DEFAULT_WEIGHT_NAME,
        TURBO_LORA_REPO,
        xFuserMiniMaxH3Model,
    )

    model = _turbo_model(tmp_path)

    assert (model.config.lora_path, model.config.lora_weight_name) == (TURBO_LORA_REPO, TURBO_DEFAULT_WEIGHT_NAME)
    assert model.settings.model_name == xFuserMiniMaxH3Model.settings.model_name
    assert model.settings.output_name == "minimax_h3_turbo"
    assert (model.default_input_values.num_inference_steps, model.default_input_values.flow_shift) == (8, 6.0)


@pytest.mark.parametrize(
    "weight_name, steps, shift, refused",
    [
        ("minimax_h3_fl2v_turbo_4step_v0.1.safetensors", 4, 12.0, 8),
        ("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors", 8, 12.0, 6),
        ("minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors", 4, 6.0, 8),
        ("minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors", 8, 6.0, 4),
    ],
)
def test_turbo_defaults_and_step_counts_follow_the_adapter(tmp_path, weight_name, steps, shift, refused):
    model = _turbo_model(tmp_path, lora_path="lightx2v/Minimax-h3-Turbo", lora_weight_name=weight_name)

    assert (model.default_input_values.num_inference_steps, model.default_input_values.flow_shift) == (steps, shift)
    model._validate_args(_turbo_args(steps, shift))
    with pytest.raises(ValueError, match="distilled for"):
        model._validate_args(_turbo_args(refused, shift))


def test_turbo_8step_544p_adapter_also_samples_in_4_steps(tmp_path):
    model = _turbo_model(
        tmp_path,
        lora_path="lightx2v/Minimax-h3-Turbo",
        lora_weight_name="minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors",
    )

    model._validate_args(_turbo_args(4, 12.0))


def test_turbo_unknown_adapter_needs_explicit_steps_and_shift(tmp_path):
    path = _save_lora(tmp_path, {"x.lora_A.default.weight": torch.zeros(1, 1)}, name="my_adapter.safetensors")
    model = _turbo_model(tmp_path, lora_path=path)

    assert model.default_input_values.num_inference_steps is None
    with pytest.raises(ValueError, match="no published Turbo settings"):
        model._validate_args(_turbo_args(None, None))
    model._validate_args(_turbo_args(6, 9.0))


@pytest.mark.parametrize(
    "options, match",
    [
        ({"lora_weight_name": "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"}, "Ref2VA adapter"),
        ({"lora_weight_name": None}, "lora_weight_name is required"),
        ({"lora_weight_name": TURBO_TEST_WEIGHT, "fully_shard_degree": 2}, "without FSDP"),
    ],
)
def test_turbo_refuses_adapters_and_layouts_it_cannot_run(tmp_path, options, match):
    with pytest.raises(ValueError, match=match):
        _turbo_model(tmp_path, lora_path="lightx2v/Minimax-h3-Turbo", **options)


def test_turbo_accepts_fp8_gemms_but_the_base_runners_refuse_lora(tmp_path, monkeypatch):
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserFastH3V2Model, xFuserMiniMaxH3Model

    # The base runners log their default attention backend, which reads RANK/WORLD_SIZE.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = _turbo_model(tmp_path, gemm_quantization="fp8")
    assert model.config.gemm_quantization_spec.enabled
    for runner in (xFuserMiniMaxH3Model, xFuserFastH3V2Model):
        with pytest.raises(ValueError, match="does not support startup LoRA"):
            runner(xFuserArgs(lora_path="adapter", input_images=[], output_directory=str(tmp_path)))


def test_minimax_h3_fp4_quantization_policy():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
        xFuserMiniMaxH3Ref2VAModel,
    )

    expected = ("attn.to_out.0", "ff.net.2", "adaln_proj.linear")
    for cls, component in (
        (xFuserMiniMaxH3Model, "transformer"),
        (xFuserMiniMaxH3Ref2VAModel, "transformer_ref"),
    ):
        keep_high = cls.settings.gemm_targets.keep_high
        assert keep_high.suffixes == expected
        assert f"{component}.transformer_blocks.0" in keep_high.roots
        assert f"{component}.transformer_blocks.49" in keep_high.roots
        assert f"{component}.transformer_blocks.12" not in keep_high.roots


def test_vdn_supported_attn_backends_exclude_unservable_paths():
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
        xFuserVDNMiniMaxH3Model,
    )

    supported = xFuserVDNMiniMaxH3Model.supported_attn_backends
    # VDN only serves the three window kernels, a strict subset of base H3's set.
    assert supported == frozenset(
        {AttentionBackendType.SDPA, AttentionBackendType.AITER, AttentionBackendType.AITER_FP8}
    )
    assert supported < xFuserMiniMaxH3Model.supported_attn_backends
    assert AttentionBackendType.CUDNN not in supported
    assert AttentionBackendType.NVTE_FP8 not in supported
    # Nor does it claim Sol-Attn support, which the model reference advertises from the capability.
    assert not xFuserVDNMiniMaxH3Model.capabilities.supports_sol_attention_backends


def test_vdn_window_backend_derived_from_attention_backend():
    from types import SimpleNamespace

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserVDNMiniMaxH3Model,
    )

    resolve = xFuserVDNMiniMaxH3Model._resolve_window_backend

    def model(attention_backend=None, vdn_window_backend=None):
        return SimpleNamespace(
            config=SimpleNamespace(attention_backend=attention_backend, vdn_window_backend=vdn_window_backend)
        )

    assert resolve(model(attention_backend="SDPA")) == "sdpa"
    assert resolve(model(attention_backend="AITER")) == "aiter_ck"
    assert resolve(model(attention_backend="AITER_FP8")) == "aiter_fp8"
    # an explicit --vdn_window_backend wins over the derived default
    assert resolve(model(attention_backend="SDPA", vdn_window_backend="aiter")) == "aiter"
    # no backend set -> SDPA default
    assert resolve(model()) == "sdpa"


def test_vdn_step_count_runs_the_distilled_9_point_grid(monkeypatch):
    from types import SimpleNamespace

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
        xFuserVDNMiniMaxH3Model,
        _count_steps_as_forwards,
    )

    assert xFuserVDNMiniMaxH3Model.default_input_values.num_inference_steps == 8

    monkeypatch.setattr(xFuserMiniMaxH3Model, "_validate_args", lambda self, input_args: None)
    model = SimpleNamespace()
    xFuserVDNMiniMaxH3Model._validate_args(model, {"num_inference_steps": 8})
    with pytest.raises(ValueError, match="8 transformer forwards"):
        xFuserVDNMiniMaxH3Model._validate_args(model, {"num_inference_steps": 9})

    grid_points = []
    scheduler = SimpleNamespace(
        set_timesteps=lambda n, device=None: grid_points.append(n), set_begin_index=lambda index: None
    )
    _count_steps_as_forwards(scheduler)
    scheduler.set_timesteps(xFuserVDNMiniMaxH3Model.default_input_values.num_inference_steps)
    assert grid_points == [9]


def test_vdn_load_leaves_the_fused_transformer_in_eval_mode(monkeypatch):
    import diffusers

    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserVDNMiniMaxH3Model
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )
    from xfuser.model_executor.models.transformers.vdn_minimax_h3 import transformer as vdn_transformer
    from xfuser.model_executor.models.transformers.vdn_minimax_h3 import window_softmax

    class FakePipe:
        pretrained_component_names = ()

        def __init__(self):
            self.text_encoder = SimpleNamespace(lm_head=object())
            self.scheduler = SimpleNamespace(set_timesteps=lambda n, device=None: None)
            self.audio_scheduler = SimpleNamespace(set_timesteps=lambda n, device=None: None)

        def update_components(self, transformer):
            self.transformer = transformer

        def load_components(self, dtype, **kwargs):
            pass

    # from_pretrained returns modules in eval mode; the tiny base wrapper fuses QKV like the VDN one.
    loaded = xFuserMiniMaxH3Transformer3DWrapper(**_tiny_config()).eval()
    monkeypatch.setattr(diffusers.ModularPipeline, "from_pretrained", lambda *args, **kwargs: FakePipe())
    monkeypatch.setattr(
        vdn_transformer.xFuserMiniMaxH3VDNTransformer3DWrapper,
        "from_pretrained",
        lambda *args, **kwargs: loaded,
    )
    monkeypatch.setattr(window_softmax, "set_window_backend", lambda name: None)
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)
    model = SimpleNamespace(
        settings=SimpleNamespace(model_name="OpenVDN/vdn-minimax-h3"),
        config=SimpleNamespace(task="t2va", text_encoder_tp_degree=2, attention_backend="SDPA"),
        _vdn_transformer_dir=lambda: "/unused",
        _resolve_window_backend=lambda: "sdpa",
        _parallelize_text_encoder=lambda text_encoder: None,
    )

    pipe = xFuserVDNMiniMaxH3Model._load_model(model)

    assert pipe.transformer is loaded
    assert any(name.endswith("to_qkv") for name, _ in loaded.named_modules())
    assert [name for name, module in loaded.named_modules() if module.training] == []


def test_minimax_h3_text_encoder_tp_plan():
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    plan = xFuserMiniMaxH3Model._build_text_encoder_tp_plan(2)

    assert len(plan) == 14
    assert isinstance(plan["layers.0.self_attn.q_proj"], ColwiseParallel)
    assert isinstance(plan["layers.0.self_attn.o_proj"], RowwiseParallel)
    assert isinstance(plan["layers.1.mlp.gate_proj"], ColwiseParallel)
    assert isinstance(plan["layers.1.mlp.down_proj"], RowwiseParallel)


def test_text_encoder_tp_requires_model_capability():
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import (
        DiffusionOutput,
        ModelSettings,
        xFuserModel,
    )

    class UnsupportedTextEncoderTPModel(xFuserModel):
        settings = ModelSettings(model_name="unsupported-text-encoder-tp")

        def _load_model(self):
            raise NotImplementedError

        def _run_pipe(self, input_args: dict) -> DiffusionOutput:
            raise NotImplementedError

    config = xFuserArgs(
        model="unsupported-text-encoder-tp",
        text_encoder_tp_degree=2,
    )

    with pytest.raises(
        ValueError,
        match="does not support text_encoder_tp_degree",
    ):
        UnsupportedTextEncoderTPModel(config)

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    assert xFuserMiniMaxH3Model.capabilities.text_encoder_tp_degree


def test_minimax_h3_parallel_vae_uses_native_tile_split(monkeypatch):
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = xFuserMiniMaxH3Model(
        xFuserArgs(
            model="MiniMax-H3",
            task="t2va",
            use_parallel_vae=True,
        )
    )

    assert model.capabilities.use_parallel_vae

    with pytest.raises(ValueError, match="does not support dedicated VAE-only ranks"):
        xFuserMiniMaxH3Model(
            xFuserArgs(
                model="MiniMax-H3",
                task="t2va",
                use_parallel_vae=True,
                vae_parallel_size=1,
            )
        )


def test_minimax_h3_parallel_vae_single_rank_falls_back(monkeypatch):
    from xfuser.model_executor.models.runner_models import minimax_h3

    class FakeVae:
        use_tiling = True

        def __init__(self):
            self._decode_clip = lambda z: z + 1
            self._encode_clip = lambda x: x - 1

    monkeypatch.setattr(
        minimax_h3,
        "get_vae_parallel_group",
        lambda: SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    vae = FakeVae()
    minimax_h3.install_minimax_h3_vae_tile_parallel(vae)
    actual = vae._decode_clip(torch.zeros(1))

    torch.testing.assert_close(actual, torch.ones(1))
    torch.testing.assert_close(vae._encode_clip(torch.zeros(1)), -torch.ones(1))
    assert vae._xfuser_tile_parallel


class _FakeTileDecoder:
    def __init__(self, calls):
        self.out_channels = 3
        self.patch_size_t = 1
        self.calls = calls

    def __call__(self, tile):
        self.calls.append(tile.detach().clone())
        batch, _, frames, latent_h, latent_w = tile.shape
        value = tile.flatten()[0]
        return torch.full(
            (
                batch,
                self.out_channels,
                frames * self.patch_size_t,
                latent_h * 2,
                latent_w * 2,
            ),
            fill_value=float(value),
            dtype=torch.float32,
        )


class _FakeTileEncoder:
    """Halves each spatial axis and tags every latent with its tile's first pixel."""

    def __init__(self, calls):
        self.calls = calls

    def __call__(self, tile):
        self.calls.append(tile.detach().clone())
        batch, _, frames, height, width = tile.shape
        return torch.full((batch, 8, frames, height // 2, width // 2), float(tile.flatten()[0]))


class _FakeTiledVae:
    use_tiling = True
    spatial_compression_ratio = 2
    tile_sample_min_height = 4
    tile_sample_min_width = 4
    tile_sample_min_overlap_height = 0
    tile_sample_min_overlap_width = 0

    def __init__(self):
        self.decode_calls = []
        self.decoder = _FakeTileDecoder(self.decode_calls)
        self.post_quant_conv = lambda tile: tile
        self._decode_clip = lambda z: z
        self.encode_calls = []
        self.encoder = _FakeTileEncoder(self.encode_calls)
        self.quant_conv = lambda moments: moments
        self._encode_clip = lambda x: x

    def _split_tiles(self, size, min_size, overlap):
        count = size // min_size
        indices = [index * min_size for index in range(count)]
        lengths = [min_size] * count
        overlaps = [0] * count
        return indices, lengths, overlaps

    def _stitch_tiles(self, rows, y_overlaps, x_overlaps):
        return torch.cat([torch.cat(row, dim=-1) for row in rows], dim=-2)


class _FakeVaeGroup:
    def __init__(self, world_size, rank, peer_tiles, output_dtype):
        self.world_size = world_size
        self.rank_in_group = rank
        self._peer_tiles = peer_tiles
        self._output_dtype = output_dtype
        self._broadcast_index = 0
        self.object_broadcasts = 0

    def broadcast_object_list(self, object_list, src=0):
        self.object_broadcasts += 1
        if self.rank_in_group != src:
            object_list[0] = self._output_dtype

    def broadcast(self, tensor, src):
        tile_index = self._broadcast_index
        self._broadcast_index += 1
        if self.rank_in_group == src:
            return tensor
        return self._peer_tiles[tile_index % len(self._peer_tiles)]


def test_minimax_h3_parallel_vae_shards_complete_tiles(monkeypatch):
    from xfuser.model_executor.models.runner_models import minimax_h3

    world_size = 2
    latent = torch.zeros(1, 4, 2, 2, 4)
    for y in range(latent.shape[-2]):
        for x in range(latent.shape[-1]):
            latent[..., y, x] = y * 10 + x

    sequential = _FakeTiledVae()
    expected_inputs = {}
    expected_tiles = {}
    ratio = sequential.spatial_compression_ratio
    y_indices, y_lengths, _ = sequential._split_tiles(
        latent.shape[-2] * ratio,
        sequential.tile_sample_min_height,
        sequential.tile_sample_min_overlap_height,
    )
    x_indices, x_lengths, _ = sequential._split_tiles(
        latent.shape[-1] * ratio,
        sequential.tile_sample_min_width,
        sequential.tile_sample_min_overlap_width,
    )
    tile_index = 0
    for y, tile_height in zip(y_indices, y_lengths):
        for x, tile_width in zip(x_indices, x_lengths):
            tile = latent[
                ...,
                y // ratio : y // ratio + tile_height // ratio,
                x // ratio : x // ratio + tile_width // ratio,
            ]
            expected_inputs[tile_index] = tile.clone()
            expected_tiles[tile_index] = sequential.decoder(sequential.post_quant_conv(tile))
            tile_index += 1
    expected = sequential._stitch_tiles(
        [[expected_tiles[0], expected_tiles[1]]],
        [0],
        [0, 0],
    )

    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    for rank in range(world_size):
        vae = _FakeTiledVae()
        group = _FakeVaeGroup(
            world_size,
            rank,
            expected_tiles,
            expected_tiles[0].dtype,
        )
        monkeypatch.setattr(
            minimax_h3,
            "get_vae_parallel_group",
            lambda group=group: group,
        )
        minimax_h3.install_minimax_h3_vae_tile_parallel(vae)
        actual = vae._decode_clip(latent)
        second = vae._decode_clip(latent)

        owned = [index for index in expected_tiles if index % world_size == rank]
        assert group.object_broadcasts == 0
        assert len(vae.decode_calls) == 2 * len(owned)
        for call, index in zip(vae.decode_calls[: len(owned)], owned):
            torch.testing.assert_close(call, expected_inputs[index])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(second, expected)


def test_minimax_h3_parallel_vae_caches_dtype_broadcast(monkeypatch):
    from xfuser.model_executor.models.runner_models import minimax_h3

    latent = torch.zeros(1, 4, 2, 2, 4)
    sequential = _FakeTiledVae()
    expected_tiles = {}
    ratio = sequential.spatial_compression_ratio
    y_indices, y_lengths, _ = sequential._split_tiles(
        latent.shape[-2] * ratio,
        sequential.tile_sample_min_height,
        sequential.tile_sample_min_overlap_height,
    )
    x_indices, x_lengths, _ = sequential._split_tiles(
        latent.shape[-1] * ratio,
        sequential.tile_sample_min_width,
        sequential.tile_sample_min_overlap_width,
    )
    tile_index = 0
    for y, tile_height in zip(y_indices, y_lengths):
        for x, tile_width in zip(x_indices, x_lengths):
            tile = latent[
                ...,
                y // ratio : y // ratio + tile_height // ratio,
                x // ratio : x // ratio + tile_width // ratio,
            ]
            expected_tiles[tile_index] = sequential.decoder(sequential.post_quant_conv(tile))
            tile_index += 1

    monkeypatch.setattr(minimax_h3, "log", lambda message: None)
    vae = _FakeTiledVae()
    group = _FakeVaeGroup(3, 2, expected_tiles, expected_tiles[0].dtype)
    monkeypatch.setattr(minimax_h3, "get_vae_parallel_group", lambda: group)
    minimax_h3.install_minimax_h3_vae_tile_parallel(vae)

    vae._decode_clip(latent)
    assert group.object_broadcasts == 1
    vae._decode_clip(latent)
    assert group.object_broadcasts == 1


def _encoded_tiles(vae, pixels):
    """The tiles diffusers' own `_encode_clip` would encode, in its row-major order."""
    y_indices, y_lengths, _ = vae._split_tiles(pixels.shape[-2], vae.tile_sample_min_height, 0)
    x_indices, x_lengths, _ = vae._split_tiles(pixels.shape[-1], vae.tile_sample_min_width, 0)
    inputs = [
        pixels[..., y : y + height, x : x + width]
        for y, height in zip(y_indices, y_lengths)
        for x, width in zip(x_indices, x_lengths)
    ]
    rows = len(y_indices)
    return inputs, [vae.quant_conv(vae.encoder(tile)) for tile in inputs], rows


def test_minimax_h3_parallel_vae_encodes_each_tile_once_across_ranks(monkeypatch):
    from xfuser.model_executor.models.runner_models import minimax_h3

    world_size = 2
    pixels = torch.zeros(1, 3, 1, 8, 8)
    for y in range(pixels.shape[-2]):
        for x in range(pixels.shape[-1]):
            pixels[..., y, x] = y * 10 + x
    expected_inputs, expected_tiles, rows = _encoded_tiles(_FakeTiledVae(), pixels)
    per_row = len(expected_tiles) // rows
    expected = _FakeTiledVae()._stitch_tiles(
        [expected_tiles[row * per_row : (row + 1) * per_row] for row in range(rows)], [0], [0]
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    for rank in range(world_size):
        vae = _FakeTiledVae()
        group = _FakeVaeGroup(world_size, rank, dict(enumerate(expected_tiles)), expected_tiles[0].dtype)
        monkeypatch.setattr(minimax_h3, "get_vae_parallel_group", lambda group=group: group)
        minimax_h3.install_minimax_h3_vae_tile_parallel(vae)

        actual = vae._encode_clip(pixels)

        owned = [index for index in range(len(expected_tiles)) if index % world_size == rank]
        assert len(vae.encode_calls) == len(owned)
        for call, index in zip(vae.encode_calls, owned):
            torch.testing.assert_close(call, expected_inputs[index])
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "parallel",
    [
        {"ulysses_degree": 2},
        {"ulysses_degree": 2, "text_encoder_tp_degree": 2},
        {"fully_shard_degree": 2},
    ],
)
def test_minimax_h3_model_offload_is_single_gpu_only(parallel):
    """Other ranks would pin encoder copies they never run; point them at text encoder TP."""
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    config = xFuserArgs(model="MiniMax-H3", task="t2va", enable_model_cpu_offload=True, **parallel)

    with pytest.raises(ValueError, match="--text_encoder_tp_degree instead"):
        xFuserMiniMaxH3Model(config)


@pytest.mark.parametrize("offload_flag", ["enable_sequential_cpu_offload", "enable_group_cpu_offload"])
def test_minimax_h3_points_other_offload_modes_at_model_offload(offload_flag):
    """Group offload trips on the audio VAE mid-run and is refused for FP4; say so before loading."""
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    config = xFuserArgs(model="MiniMax-H3", task="t2va", **{offload_flag: True})

    with pytest.raises(ValueError, match="only through --enable_model_cpu_offload"):
        xFuserMiniMaxH3Model(config)


def test_minimax_h3_accepts_model_cpu_offload():
    """A single-GPU run with model offload passes validation."""
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    xFuserMiniMaxH3Model(xFuserArgs(model="MiniMax-H3", task="t2va", enable_model_cpu_offload=True))


@pytest.mark.parametrize(
    ("model_cls_name", "components", "resident"),
    [
        (
            "xFuserMiniMaxH3Model",
            ("transformer", "text_encoder", "vae", "audio_vae"),
            ("transformer", "vae", "audio_vae"),
        ),
        (
            "xFuserMiniMaxH3Ref2VAModel",
            ("transformer_ref", "text_encoder", "vae", "audio_vae"),
            ("transformer_ref", "vae", "audio_vae"),
        ),
        # A workflow that loaded no audio VAE has none to place.
        ("xFuserMiniMaxH3Model", ("transformer", "text_encoder", "vae"), ("transformer", "vae")),
    ],
)
def test_minimax_h3_model_offload_keeps_all_but_the_text_encoder_on_device(model_cls_name, components, resident):
    from xfuser.model_executor.models.runner_models import minimax_h3

    model = object.__new__(getattr(minimax_h3, model_cls_name))
    model.pipe = SimpleNamespace(**{name: object() for name in components})

    assert model._offload_resident_components() == resident


def test_minimax_h3_model_offload_streams_only_the_text_encoder(monkeypatch):
    from diffusers import hooks

    from xfuser.model_executor.models.runner_models import base_model, minimax_h3

    monkeypatch.setattr(base_model, "get_world_group", lambda: SimpleNamespace(local_rank=2))
    monkeypatch.setattr(minimax_h3, "log", lambda *args, **kwargs: None)
    offloaded = []
    monkeypatch.setattr(
        hooks,
        "apply_group_offloading",
        lambda module, **kwargs: offloaded.append((module, kwargs)),
    )
    model = object.__new__(minimax_h3.xFuserMiniMaxH3Model)
    model.config = SimpleNamespace(enable_model_cpu_offload=True, group_offload_low_cpu_mem=False)
    text_encoder = object()
    model.pipe = SimpleNamespace(transformer=object(), text_encoder=text_encoder, vae=object(), audio_vae=object())

    model._enable_cpu_offload()

    assert [module for module, _ in offloaded] == [text_encoder]
    kwargs = offloaded[0][1]
    assert kwargs["offload_type"] == "leaf_level"
    assert str(kwargs["onload_device"]) == "cuda:2"


def test_minimax_h3_patches_shared_qwen_encoder_helper(monkeypatch):
    from diffusers.modular_pipelines.minimax_h3 import encoders

    from xfuser.model_executor.models.runner_models import minimax_h3

    expected = torch.randn(1, 4, 8)
    calls = []

    def fake_get_prompt_embeds(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(encoders, "get_qwen3vl_prompt_embeds", fake_get_prompt_embeds)
    monkeypatch.setattr(encoders, "_xfuser_broadcast_patched", False, raising=False)
    monkeypatch.setattr(
        minimax_h3,
        "get_world_group",
        lambda: SimpleNamespace(world_size=1),
    )

    minimax_h3._patch_minimax_h3_text_encoder_broadcast()
    actual = encoders.get_qwen3vl_prompt_embeds(
        SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
        object(),
        [1, 2, 3],
    )

    assert actual is expected
    assert len(calls) == 1
    assert encoders._xfuser_broadcast_patched


def _attach_online_loader(model, monkeypatch):
    """Give a bare runner the checkpoint identity its loader would build online."""
    from xfuser.model_executor.models.runner_models.loading.meta_load import (
        ModelLoader,
    )

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    model.loader = object.__new__(ModelLoader)
    model.loader.model = model
    model.loader._replicated_decision = False
    if not hasattr(model.config, "gemm_quantization_spec"):
        from xfuser.config.gemm import GemmQuantizationSpec

        model.config.gemm_quantization_spec = GemmQuantizationSpec()


class _FakeMiniMaxPipe:
    pretrained_component_names = ()

    def __init__(self):
        self.text_encoder = SimpleNamespace(lm_head=object())
        self.loaded_dtype = None
        self.scheduler = SimpleNamespace(set_timesteps=lambda *args, **kwargs: None)
        self.audio_scheduler = SimpleNamespace(set_timesteps=lambda *args, **kwargs: None)

    def update_components(self, **components):
        for name, component in components.items():
            setattr(self, name, component)

    def load_components(self, dtype, **kwargs):
        self.loaded_dtype = dtype


class _FakeTransformer:
    def __init__(self):
        self.qkv_fused = False

    def fuse_qkv_projections(self):
        self.qkv_fused = True


@pytest.mark.parametrize(
    ("task", "expected_workflow"),
    [("t2va", "t2va"), ("i2va", "fl2va"), ("fl2va", "fl2va")],
)
@pytest.mark.parametrize(
    "requested, world_size, quantization",
    [
        (False, 1, "none"),
        (True, 1, "none"),
        (True, 8, "none"),
        (False, 1, "fp8"),
        (True, 1, "fp8"),
        (False, 1, "fp4"),
        (True, 1, "fp4"),
    ],
)
def test_minimax_h3_loads_task_workflow(
    monkeypatch,
    tmp_path,
    task,
    expected_workflow,
    requested,
    world_size,
    quantization,
):
    from diffusers import ModularPipeline

    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    pipe = _FakeMiniMaxPipe()
    transformer = _FakeTransformer()
    workflows = []

    def fake_from_pretrained(model_name, workflow):
        workflows.append((model_name, workflow))
        return pipe

    monkeypatch.setattr(ModularPipeline, "from_pretrained", fake_from_pretrained)
    eager_calls = []
    monkeypatch.setattr(
        xFuserMiniMaxH3Transformer3DWrapper,
        "from_pretrained",
        lambda *args, **kwargs: eager_calls.append(kwargs) or transformer,
    )
    monkeypatch.setattr(
        minimax_h3,
        "_patch_minimax_h3_text_encoder_broadcast",
        lambda: None,
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.loading import meta_load

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = xFuserMiniMaxH3Model(
        xFuserArgs(
            model="MiniMax-H3",
            task=task,
            output_directory=str(tmp_path),
            attention_backend="SDPA",
            memory_efficient_replicated_load=requested,
            gemm_quantization=quantization,
        )
    )
    model._parallelize_text_encoder = lambda text_encoder: None

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(meta_load, "get_world_group", lambda: SimpleNamespace(world_size=world_size))
    replicated_load = requested and world_size > 1
    loader_calls = []
    model.loader.load_transformer = lambda cls, **kwargs: loader_calls.append((cls, kwargs)) or transformer

    actual = model._load_model()

    assert actual is pipe
    assert workflows == [(model.settings.model_name, expected_workflow)]
    assert pipe.transformer is transformer
    assert transformer.qkv_fused is not replicated_load
    from xfuser.core.attention.spec import AttentionBackendType

    init_kwargs = {"enable_fasth3_vsa": False, "attention_backend": AttentionBackendType.SDPA}
    if replicated_load:
        assert eager_calls == []
        assert loader_calls == [(xFuserMiniMaxH3Transformer3DWrapper, {"init_kwargs": init_kwargs})]
    else:
        assert loader_calls == []
        assert len(eager_calls) == 1
        assert all(eager_calls[0][key] == value for key, value in init_kwargs.items())
    assert pipe.loaded_dtype == torch.bfloat16
    assert pipe.text_encoder.lm_head is None


def test_minimax_h3_turbo_merges_the_lora_before_fusing_qkv(monkeypatch):
    from diffusers import ModularPipeline

    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3TurboModel
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    pipe = _FakeMiniMaxPipe()
    transformer = _FakeTransformer()
    merges = []
    monkeypatch.setattr(ModularPipeline, "from_pretrained", lambda model_name, workflow: pipe)
    monkeypatch.setattr(xFuserMiniMaxH3Transformer3DWrapper, "from_pretrained", lambda *args, **kwargs: transformer)
    monkeypatch.setattr(minimax_h3, "_patch_minimax_h3_text_encoder_broadcast", lambda: None)
    monkeypatch.setattr(minimax_h3, "_resolve_lora_file", lambda path, name: f"/cache/{name}")
    monkeypatch.setattr(
        minimax_h3,
        "_merge_lora_into_transformer",
        lambda target, path, scale: merges.append((target, path, scale, target.qkv_fused)),
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    model = object.__new__(xFuserMiniMaxH3TurboModel)
    model.config = SimpleNamespace(
        task="i2va",
        text_encoder_tp_degree=1,
        lora_path="lightx2v/Minimax-h3-Turbo",
        lora_weight_name="adapter.safetensors",
        lora_scale=0.5,
    )
    model._parallelize_text_encoder = lambda text_encoder: None
    _attach_online_loader(model, monkeypatch)

    model._load_model()

    assert merges == [(transformer, "/cache/adapter.safetensors", 0.5, False)]
    assert transformer.qkv_fused


def test_fasth3_loads_published_checkpoint(monkeypatch):
    from diffusers import ModularPipeline

    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        FASTH3_V1_DATAFREE_MODEL_ID,
        xFuserFastH3Model,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    pipe = _FakeMiniMaxPipe()
    transformer = _FakeTransformer()
    pipeline_loads = []
    transformer_loads = []

    def fake_pipeline_from_pretrained(model_name, workflow):
        pipeline_loads.append((model_name, workflow))
        return pipe

    def fake_transformer_from_pretrained(model_name, **kwargs):
        transformer_loads.append((model_name, kwargs))
        return transformer

    monkeypatch.setattr(
        ModularPipeline,
        "from_pretrained",
        fake_pipeline_from_pretrained,
    )
    monkeypatch.setattr(
        xFuserMiniMaxH3Transformer3DWrapper,
        "from_pretrained",
        fake_transformer_from_pretrained,
    )
    monkeypatch.setattr(
        minimax_h3,
        "_patch_minimax_h3_text_encoder_broadcast",
        lambda: None,
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    model = object.__new__(xFuserFastH3Model)
    model.config = SimpleNamespace(task="t2va", text_encoder_tp_degree=1, lora_path=None)
    model._parallelize_text_encoder = lambda text_encoder: None

    _attach_online_loader(model, monkeypatch)

    actual = model._load_model()

    assert actual is pipe
    assert pipeline_loads == [(FASTH3_V1_DATAFREE_MODEL_ID, "t2va")]
    assert transformer_loads == [
        (
            FASTH3_V1_DATAFREE_MODEL_ID,
            {
                "subfolder": "transformer",
                "dtype": torch.bfloat16,
                "local_files_only": False,
                "enable_fasth3_vsa": True,
                "attention_backend": None,
            },
        )
    ]
    assert pipe.transformer is transformer


def test_fasth3_dense_loads_published_checkpoint(monkeypatch):
    from diffusers import ModularPipeline

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        FASTH3_V1_DENSE_DATAFREE_MODEL_ID,
        xFuserFastH3DenseModel,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    pipe = _FakeMiniMaxPipe()
    transformer = _FakeTransformer()
    pipeline_loads = []
    transformer_loads = []

    def fake_pipeline_from_pretrained(model_name, workflow):
        pipeline_loads.append((model_name, workflow))
        return pipe

    def fake_transformer_from_pretrained(model_name, **kwargs):
        transformer_loads.append((model_name, kwargs))
        return transformer

    monkeypatch.setattr(
        ModularPipeline,
        "from_pretrained",
        fake_pipeline_from_pretrained,
    )
    monkeypatch.setattr(
        xFuserMiniMaxH3Transformer3DWrapper,
        "from_pretrained",
        fake_transformer_from_pretrained,
    )
    monkeypatch.setattr(
        minimax_h3,
        "_patch_minimax_h3_text_encoder_broadcast",
        lambda: None,
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    model = object.__new__(xFuserFastH3DenseModel)
    model.config = SimpleNamespace(
        task="t2va",
        text_encoder_tp_degree=1,
        attention_backend="AITER",
        lora_path=None,
    )
    model._parallelize_text_encoder = lambda text_encoder: None

    _attach_online_loader(model, monkeypatch)

    actual = model._load_model()

    assert actual is pipe
    assert pipeline_loads == [(FASTH3_V1_DENSE_DATAFREE_MODEL_ID, "t2va")]
    assert transformer_loads == [
        (
            FASTH3_V1_DENSE_DATAFREE_MODEL_ID,
            {
                "subfolder": "transformer",
                "dtype": torch.bfloat16,
                "local_files_only": False,
                "enable_fasth3_vsa": False,
                "attention_backend": AttentionBackendType.AITER,
            },
        )
    ]
    assert pipe.transformer is transformer


def test_minimax_h3_ref2va_loads_workflow(monkeypatch):
    from diffusers import ModularPipeline

    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Ref2VAModel,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    pipe = _FakeMiniMaxPipe()
    transformer = _FakeTransformer()
    workflows = []

    def fake_from_pretrained(model_name, workflow):
        workflows.append((model_name, workflow))
        return pipe

    monkeypatch.setattr(ModularPipeline, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(
        xFuserMiniMaxH3Transformer3DWrapper,
        "from_pretrained",
        lambda *args, **kwargs: transformer,
    )
    monkeypatch.setattr(
        minimax_h3,
        "_patch_minimax_h3_text_encoder_broadcast",
        lambda: None,
    )
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)

    model = object.__new__(xFuserMiniMaxH3Ref2VAModel)
    model.config = SimpleNamespace(text_encoder_tp_degree=1)
    model._parallelize_text_encoder = lambda text_encoder: None

    _attach_online_loader(model, monkeypatch)

    actual = model._load_model()

    assert actual is pipe
    assert workflows == [(model.settings.model_name, "ref2va")]
    assert pipe.transformer_ref is transformer
    assert transformer.qkv_fused
    assert not hasattr(pipe, "transformer")


def test_minimax_h3_ref2va_runtime_state_uses_ref_transformer():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Ref2VAModel,
    )

    transformer = object()
    model = object.__new__(xFuserMiniMaxH3Ref2VAModel)
    model.pipe = SimpleNamespace(transformer_ref=transformer)

    runtime_pipeline = model._get_runtime_state_pipeline()

    assert runtime_pipeline.transformer is transformer
    assert not hasattr(model.pipe, "transformer")


def test_minimax_h3_compile_preserves_forward_signature(monkeypatch):
    from xfuser.envs import PACKAGES_CHECKER
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    _patch_minimax_runtime_state(monkeypatch)
    monkeypatch.setattr(PACKAGES_CHECKER, "_on_rdna4", lambda: False)
    transformer = xFuserMiniMaxH3Transformer3DWrapper(**_tiny_config()).eval()
    model = object.__new__(xFuserMiniMaxH3Model)
    model.config = SimpleNamespace(fully_shard_degree=1)
    compile_calls = []
    vae = SimpleNamespace(compile_repeated_blocks=lambda **kwargs: compile_calls.append(kwargs))
    model.pipe = SimpleNamespace(transformer=transformer, vae=vae)
    model._enable_compute_comm_overlap = lambda: None
    model._get_compile_mode = lambda: "default"
    model._get_vae_compile_mode = lambda: "default"
    model._run_timed_pipe = lambda input_args: None
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.minimax_h3.log",
        lambda message: None,
    )

    model._compile_model({"num_inference_steps": 50})

    parameters = inspect.signature(model.pipe.transformer.forward).parameters
    assert "token_tags" in parameters
    assert "position_ids" in parameters
    assert compile_calls == [{"mode": "default", "fullgraph": False}]


@pytest.mark.parametrize(
    ("runner", "rdna4", "transformer_mode", "vae_mode"),
    [
        ("xFuserMiniMaxH3Model", False, "reduce-overhead", "reduce-overhead"),
        ("xFuserMiniMaxH3Model", True, "default", "default"),
        ("xFuserFastH3Model", False, "default", "reduce-overhead"),
    ],
)
def test_minimax_h3_picks_the_transformer_and_vae_decoder_modes_separately(
    monkeypatch, runner, rdna4, transformer_mode, vae_mode
):
    """The video VAE decoder reads graph outputs across calls, so its graphs need a step mark per call."""
    from xfuser.envs import PACKAGES_CHECKER
    from xfuser.model_executor.models.runner_models import minimax_h3

    _patch_minimax_runtime_state(monkeypatch)
    monkeypatch.setattr(PACKAGES_CHECKER, "_on_rdna4", lambda: rdna4)
    modes = []
    monkeypatch.setattr(minimax_h3.torch, "compile", lambda fn, **kwargs: modes.append(kwargs["mode"]) or fn)
    monkeypatch.setattr(minimax_h3, "log", lambda message: None)
    model = object.__new__(getattr(minimax_h3, runner))
    model.config = SimpleNamespace(fully_shard_degree=1)
    vae_calls = []
    transformer = torch.nn.Linear(2, 2)
    vae = SimpleNamespace(
        compile_repeated_blocks=lambda **kwargs: vae_calls.append(kwargs), decoder=torch.nn.Identity()
    )
    model.pipe = SimpleNamespace(transformer=transformer, vae=vae)
    model._enable_compute_comm_overlap = lambda: None
    model._get_compile_mode = lambda: "default"
    model._run_timed_pipe = lambda input_args: None

    model._compile_model({"num_inference_steps": 50})

    assert vae_calls == [{"mode": vae_mode, "fullgraph": False}]
    assert getattr(vae.decoder, "_xfuser_marks_cudagraph_steps", False) == (vae_mode == "reduce-overhead")
    assert modes == [transformer_mode]
    # The base runner's capture warmup must see the transformer's graphs.
    assert model._records_cudagraphs() == (transformer_mode == "reduce-overhead")


@pytest.mark.parametrize(
    ("runner", "records"),
    [
        ("xFuserMiniMaxH3Model", True),
        ("xFuserFastH3Model", False),
        ("xFuserMiniMaxH3TurboModel", False),
        ("xFuserVDNMiniMaxH3Model", False),
        ("xFuserMiniMaxH3Ref2VAModel", False),
    ],
)
def test_minimax_h3_reports_transformer_cuda_graphs(monkeypatch, runner, records):
    from xfuser.envs import PACKAGES_CHECKER
    from xfuser.model_executor.models.runner_models import minimax_h3

    _patch_minimax_runtime_state(monkeypatch)
    monkeypatch.setattr(PACKAGES_CHECKER, "_on_rdna4", lambda: False)
    model = object.__new__(getattr(minimax_h3, runner))
    model.config = SimpleNamespace(fully_shard_degree=1)
    model._get_compile_mode = lambda: "default"

    assert model._records_cudagraphs() is records


def test_fasth3_warmup_uses_four_forward_schedule(monkeypatch):
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
    )

    model = object.__new__(xFuserFastH3Model)
    model.config = SimpleNamespace(warmup_calls=2)
    calls = []
    model._run_timed_pipe = lambda input_args: calls.append(input_args)
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.minimax_h3.log",
        lambda message: None,
    )
    input_args = {"num_inference_steps": 50, "prompt": "test"}

    model._run_warmup_calls(input_args)

    assert input_args["num_inference_steps"] == 50
    assert [call["num_inference_steps"] for call in calls] == [4, 4]


def test_minimax_h3_ref2va_uses_typed_image_references(monkeypatch):
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Ref2VAModel,
    )
    from xfuser.model_executor.models.runner_models import minimax_h3

    generator = torch.Generator
    monkeypatch.setattr(
        minimax_h3.torch,
        "Generator",
        lambda device=None: generator(),
    )

    captured = {}

    def fake_pipe(**kwargs):
        captured.update(kwargs)
        return {
            "videos": torch.zeros((1, 1, 3, 1, 1), dtype=torch.float32),
            "audio": torch.zeros(1, 2, 1),
            "sampling_rate": 24_000,
        }

    model = object.__new__(xFuserMiniMaxH3Ref2VAModel)
    model.pipe = fake_pipe
    image = Image.new("RGB", (32, 32))

    model._run_pipe(
        {
            "prompt": "Animate this reference.",
            "input_images": [image],
            "height": 32,
            "width": 32,
            "num_frames": 5,
            "num_inference_steps": 1,
            "seed": 0,
        }
    )

    assert len(captured["references"]) == 1
    assert isinstance(captured["references"][0], MiniMaxH3ImageReference)
    assert captured["references"][0].image is image
    assert captured["output_type"] == "pt"


def test_minimax_h3_decoded_videos_convert_to_uint8_frames_on_device():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    # [B, F, C, H, W] denormalized to [0, 1], as postprocess_video leaves it.
    videos = torch.tensor([0.0, 0.5, 1.0]).view(1, 1, 3, 1, 1).expand(1, 2, 3, 4, 5)

    frames = xFuserMiniMaxH3Model._decoded_videos_to_frames(videos)

    assert isinstance(frames, list) and len(frames) == 1
    frame = frames[0]
    assert frame.shape == (2, 4, 5, 3)
    assert frame.dtype == torch.uint8
    assert frame.is_contiguous()
    assert frame[..., 0].unique().tolist() == [0]
    assert frame[..., 1].unique().tolist() == [128]
    assert frame[..., 2].unique().tolist() == [255]


def test_minimax_h3_decoded_videos_do_not_rescale_uint8():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    videos = torch.full((1, 2, 3, 4, 5), 7, dtype=torch.uint8)

    frames = xFuserMiniMaxH3Model._decoded_videos_to_frames(videos)

    assert frames[0].shape == (2, 4, 5, 3)
    assert frames[0].unique().tolist() == [7]


def test_minimax_h3_supports_hybrid_attention_capability():
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
        xFuserMiniMaxH3Ref2VAModel,
    )

    assert xFuserMiniMaxH3Model.capabilities.use_hybrid_attn_schedule
    assert xFuserMiniMaxH3Ref2VAModel.capabilities.use_hybrid_attn_schedule
    assert xFuserMiniMaxH3Model.default_input_values.num_hybrid_attn_high_precision_steps == 5


def test_minimax_h3_accepts_hybrid_attention_backends():
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    config = xFuserArgs(
        model="MiniMax-H3",
        task="t2va",
        use_hybrid_attn_schedule=True,
        hybrid_attn_high_precision_backend="cudnn",
        hybrid_attn_low_precision_backend="nvte_fp8",
        num_hybrid_attn_high_precision_steps=5,
    )

    xFuserMiniMaxH3Model(config)


def test_minimax_h3_rejects_unsupported_hybrid_backend():
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserMiniMaxH3Model,
    )

    config = xFuserArgs(
        model="MiniMax-H3",
        task="t2va",
        use_hybrid_attn_schedule=True,
        hybrid_attn_high_precision_backend="cudnn",
        hybrid_attn_low_precision_backend="flash_3_fp8",
        num_hybrid_attn_high_precision_steps=5,
    )

    with pytest.raises(ValueError, match="does not support attention backend"):
        xFuserMiniMaxH3Model(config)


def test_minimax_h3_forward_increments_hybrid_step_counter(monkeypatch):
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        transformer_minimax_h3,
        "get_ulysses_parallel_rank",
        lambda: 0,
    )
    calls = _patch_minimax_runtime_state(monkeypatch, track_steps=True)

    wrapper = xFuserMiniMaxH3Transformer3DWrapper(**_tiny_config()).eval()
    inputs = _tiny_inputs(torch.device("cpu"))

    with torch.no_grad():
        wrapper(**inputs)

    assert len(calls) == 1


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="VSA-H3 needs a GPU; not available on NPU")
@pytest.mark.parametrize("vsa_backend", ["FLEX_VSA_H3", "TRITON_VSA_H3"])
def test_fasth3_vsa_transformer_compiles_fullgraph(monkeypatch, vsa_backend):
    """Both VSA-H3 kernels must trace without graph breaks under fullgraph."""
    import torch._dynamo

    from xfuser.core.attention.backends.vsa_h3 import (
        triton_kernel as vsa_h3_triton,
    )

    if vsa_backend == "TRITON_VSA_H3" and not vsa_h3_triton.is_available():
        pytest.skip("Triton is unavailable")

    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.attention.backends.vsa_h3.attention import (
        build_h3_vsa_metadata,
    )
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)

    device = torch.device("cuda")
    # The token refiner falls back to the dense AITER kernel, which has no
    # head_dim=16 variant, so this case needs a wider head than _tiny_config.
    config = dict(
        _tiny_config(),
        attention_head_dim=64,
        hidden_size=128,
        time_embed_hidden_dim=128,
    )
    wrapper = (
        xFuserMiniMaxH3Transformer3DWrapper(
            **config,
            attention_backend=AttentionBackendType[vsa_backend],
            enable_fasth3_vsa=True,
        )
        .eval()
        .to(device=device, dtype=torch.bfloat16)
    )
    assert wrapper.use_vsa_h3
    # _tiny_inputs draws from a CPU generator, so build on CPU and move. The
    # dense fallback kernel is bf16/fp16 only, hence the cast.
    inputs = {name: tensor.to(device) for name, tensor in _tiny_inputs(torch.device("cpu")).items()}
    for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        inputs[name] = inputs[name].to(torch.bfloat16)

    with torch.no_grad():
        eager = wrapper(**inputs)

    # The runner primes the geometry outside the compiled region; do the same.
    wrapper.prepare_vsa_h3_metadata(
        inputs["position_ids"],
        inputs["video_indices"],
        inputs["audio_indices"],
        inputs["text_indices"],
    )
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    misses = build_h3_vsa_metadata.cache_info().misses
    compiled = torch.compile(wrapper.forward, fullgraph=True)
    with torch.no_grad():
        compiled_out = compiled(**inputs)
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        # A second call must not recompile: the attention_kwargs key set is
        # stable and the geometry cache stays warm.
        compiled(**inputs)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs
    # The untraceable geometry recovery must stay out of the graph entirely.
    assert build_h3_vsa_metadata.cache_info().misses == misses

    # A smoke check that the graph computes the model, not an equivalence test:
    # Inductor fuses reductions across the whole transformer in a different
    # order than eager, so a few bf16 elements land a handful of ULP apart. What
    # the sparse branch actually computes is pinned against a dense reference in
    # tests/unit/core/test_vsa_h3_attention.py.
    torch.testing.assert_close(compiled_out.sample, eager.sample, rtol=2e-2, atol=6e-2)
    torch.testing.assert_close(compiled_out.audio_sample, eager.audio_sample, rtol=2e-2, atol=6e-2)


def _vsa_geometry_inputs(text_tokens, audio_tokens, video_shape):
    """Packed T2VA indices and position_ids for one video grid."""
    frames, height, width = video_shape
    prefix = text_tokens + audio_tokens
    sequence_length = prefix + frames * height * width

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float32)
    grid = torch.cartesian_prod(
        torch.arange(frames, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
    )
    position_ids[prefix:] = grid
    return dict(
        position_ids=position_ids,
        text_indices=torch.arange(text_tokens),
        audio_indices=torch.arange(text_tokens, prefix),
        video_indices=torch.arange(prefix, sequence_length),
    )


def _vsa_geometry_transformer(monkeypatch):
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.models.transformers import transformer_minimax_h3
    from xfuser.model_executor.models.transformers.transformer_minimax_h3 import (
        xFuserMiniMaxH3Transformer3DWrapper,
    )

    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_rank", lambda: 0)
    _patch_minimax_runtime_state(monkeypatch)
    return xFuserMiniMaxH3Transformer3DWrapper(
        **_tiny_config(),
        attention_backend=AttentionBackendType.FLEX_VSA_H3,
        enable_fasth3_vsa=True,
    ).eval()


def test_fasth3_vsa_geometry_key_separates_transposed_video_grids(monkeypatch):
    """Two grids with the same token count must not share a cached geometry."""
    from xfuser.core.attention.backends.vsa_h3.attention import (
        build_h3_vsa_metadata,
    )

    wrapper = _vsa_geometry_transformer(monkeypatch)
    # Both grids split into two video tiles of the same two sizes; what differs
    # is which token lands in which, so a sizes-only key cannot tell them apart.
    upright = _vsa_geometry_inputs(4, 8, (2, 5, 4))
    rotated = _vsa_geometry_inputs(4, 8, (2, 4, 5))
    assert upright["position_ids"].shape == rotated["position_ids"].shape, (
        "the two grids must pack the same token count for this to test anything"
    )

    wrapper.prepare_vsa_h3_metadata(**upright)
    first = wrapper._vsa_h3_metadata
    misses = build_h3_vsa_metadata.cache_info().misses

    wrapper.prepare_vsa_h3_metadata(**rotated)
    second = wrapper._vsa_h3_metadata
    assert build_h3_vsa_metadata.cache_info().misses == misses + 1
    assert torch.equal(first.variable_block_sizes, second.variable_block_sizes)
    assert not torch.equal(first.packed_token_tile, second.packed_token_tile)


def test_fasth3_vsa_tracing_rejects_a_stale_geometry(monkeypatch):
    """A geometry left over from another resolution must not be traced against."""
    wrapper = _vsa_geometry_transformer(monkeypatch)
    wrapper.prepare_vsa_h3_metadata(**_vsa_geometry_inputs(4, 8, (2, 3, 4)))
    longer = _vsa_geometry_inputs(4, 8, (2, 3, 8))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def _no_device_reads(*args, **kwargs):
        raise AssertionError("tracing must not read tensor values")

    # Same geometry: tracing is fine, and the guard must stay off device values.
    with monkeypatch.context() as traced:
        traced.setattr(torch.Tensor, "tolist", _no_device_reads)
        traced.setattr(torch, "equal", _no_device_reads)
        wrapper.prepare_vsa_h3_metadata(**_vsa_geometry_inputs(4, 8, (2, 3, 4)))

    with pytest.raises(RuntimeError, match="was not primed"):
        wrapper.prepare_vsa_h3_metadata(**longer)

    wrapper._vsa_h3_metadata = None
    with pytest.raises(RuntimeError, match="was not primed"):
        wrapper.prepare_vsa_h3_metadata(**longer)


class _WrapperTransformer:
    """Stand-in with the real forward's parameter names and order."""

    def __init__(self, use_vsa_h3):
        self.use_vsa_h3 = use_vsa_h3
        self.primed = []

    def prepare_vsa_h3_metadata(self, position_ids, video, audio, text):
        self.primed.append(position_ids)

    def forward(
        self,
        hidden_states,
        timestep,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
    ):
        return hidden_states


def _compiled_timesteps(transformer):
    """Wrap ``transformer`` and record the timestep the compiled forward receives."""
    from xfuser.model_executor.models.runner_models import minimax_h3

    received = []

    def compiled_forward(*args, **kwargs):
        bound = inspect.signature(transformer.forward).bind(*args, **kwargs)
        received.append(bound.arguments["timestep"])

    forward = minimax_h3._wrap_compiled_forward(transformer, transformer.forward, compiled_forward)
    return forward, received


def test_fasth3_compile_wrapper_primes_geometry_and_pads_the_timestep():
    """Both jobs the compiled region cannot do itself, in one wrapper."""
    transformer = _WrapperTransformer(use_vsa_h3=True)
    forward, received = _compiled_timesteps(transformer)

    # Timestep positionally, the rest by keyword: the wrapper binds the
    # signature, so where an argument came from does not matter.
    forward(
        1,
        torch.tensor([0.3, 0.7]),
        position_ids=2,
        video_indices=3,
        audio_indices=4,
        text_indices=5,
    )

    assert transformer.primed == [2]
    assert len(received) == 1
    assert torch.equal(received[0], torch.tensor([0.3, 0.7, 0.7, 0.7]))
    assert inspect.signature(forward) == inspect.signature(transformer.forward)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_compile_wrapper_gives_every_step_the_same_timestep_length(count):
    """A fixed length keeps the compiled graph off an unbacked size the FP8 AdaLN cannot guard on."""
    transformer = _WrapperTransformer(use_vsa_h3=False)
    forward, received = _compiled_timesteps(transformer)
    timestep = torch.linspace(0.1, 0.9, count)

    forward(1, timestep, 2, 3, 4, 5)

    assert transformer.primed == []
    assert received[0].shape == (4,)
    assert torch.equal(received[0][:count], timestep)
    assert (received[0][count:] == timestep[-1]).all()


def test_compile_wrapper_passes_a_longer_timestep_through():
    """Past what padding covers, dynamo's own dynamic-shape handling takes over."""
    transformer = _WrapperTransformer(use_vsa_h3=False)
    forward, received = _compiled_timesteps(transformer)
    timestep = torch.linspace(0.1, 0.9, 5)

    forward(1, timestep, 2, 3, 4, 5)

    assert received == [timestep]


def test_fasth3_compile_wrapper_ignores_a_scalar_timestep():
    """Nothing to pad when the timestep has no length to vary."""
    transformer = _WrapperTransformer(use_vsa_h3=False)
    forward, received = _compiled_timesteps(transformer)
    timestep = torch.tensor(0.7)

    forward(1, timestep, 2, 3, 4, 5)

    assert received == [timestep]


def test_fasth3_accepts_torch_compile(monkeypatch):
    """--use_torch_compile is no longer rejected for the VSA-H3 backends."""
    from xfuser.model_executor.models.runner_models.minimax_h3 import (
        xFuserFastH3Model,
    )

    config = SimpleNamespace(
        attention_backend="TRITON_VSA_H3",
        use_hybrid_attn_schedule=False,
        use_torch_compile=True,
    )
    monkeypatch.setattr(xFuserFastH3Model.__mro__[1], "_validate_config", lambda self, config: None)
    xFuserFastH3Model._validate_config(object.__new__(xFuserFastH3Model), config)


@pytest.mark.parametrize("replicated", [False, True])
def test_minimax_h3_replicated_load_fuses_materialized_weights(monkeypatch, replicated):
    from xfuser.model_executor.models.runner_models import base_model, minimax_h3

    model = object.__new__(minimax_h3.xFuserMiniMaxH3Model)
    model.config = SimpleNamespace(
        memory_efficient_replicated_load=True,
        use_hybrid_attn_schedule=False,
        use_hybrid_gemm_schedule=False,
        use_vae_channels_last_format=False,
    )
    events = []
    transformer = _FakeTransformer()

    def materialize():
        assert not transformer.qkv_fused
        events.append("materialize")

    def fuse():
        assert events == ["materialize"]
        transformer.qkv_fused = True
        events.append("fuse")

    transformer.fuse_qkv_projections = fuse
    model.pipe = SimpleNamespace(transformer=transformer)
    model.loader = SimpleNamespace(materialize_pipeline=materialize, replicated_broadcast_load=lambda: replicated)
    monkeypatch.setattr(base_model, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(
        minimax_h3, "get_runtime_state", lambda: SimpleNamespace(selected_attention_backends=lambda: [])
    )

    model._post_load_and_state_initialization({})

    assert events == (["materialize", "fuse"] if replicated else ["materialize"])
    assert transformer.qkv_fused is replicated


@pytest.mark.parametrize("quantization", ["fp8", "fp4"])
def test_minimax_h3_replicated_load_refuses_quantization_before_fusion(quantization, monkeypatch):
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3Model

    config = xFuserArgs(
        model="MiniMax-H3", task="t2va", memory_efficient_replicated_load=True, gemm_quantization=quantization
    )
    from xfuser.model_executor.models.runner_models.loading import meta_load

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = xFuserMiniMaxH3Model(config)
    monkeypatch.setattr(meta_load, "get_world_group", lambda: SimpleNamespace(world_size=8))
    with pytest.raises(ValueError, match="does not support quantized GEMMs"):
        model._load_model()


def test_minimax_h3_refuses_memory_efficient_fsdp():
    from xfuser.config import xFuserArgs
    from xfuser.model_executor.models.runner_models.minimax_h3 import xFuserMiniMaxH3Model

    config = xFuserArgs(model="MiniMax-H3", task="t2va", memory_efficient_sharding=True, fully_shard_degree=2)
    with pytest.raises(ValueError, match="does not support memory-efficient FSDP"):
        xFuserMiniMaxH3Model(config)


@pytest.mark.parametrize(
    "runner",
    [
        "xFuserFastH3Model",
        "xFuserFastH3DenseModel",
        "xFuserFastH3V2Model",
        "xFuserMiniMaxH3TurboModel",
        "xFuserVDNMiniMaxH3Model",
        "xFuserMiniMaxH3Ref2VAModel",
    ],
)
def test_minimax_h3_variants_refuse_replicated_materialization(runner):
    from xfuser.model_executor.models.runner_models import minimax_h3
    from xfuser.model_executor.models.runner_models.loading.contracts import (
        LoadDeclaration,
        MaterializationMode,
        UnsupportedLoadContract,
        validate_materialization_contract,
    )

    cls = getattr(minimax_h3, runner)
    declaration = LoadDeclaration.for_runner(
        cls.capabilities, fsdp_strategy=cls.settings.fsdp_strategy, load_support=cls.load_support
    )
    with pytest.raises(UnsupportedLoadContract, match="does not support replicated_meta"):
        validate_materialization_contract(
            declaration, MaterializationMode.REPLICATED_META, cls.settings.fsdp_strategy, runner_name=runner
        )


@pytest.mark.parametrize("runner", ["xFuserVDNMiniMaxH3Model", "xFuserMiniMaxH3Ref2VAModel"])
def test_minimax_h3_eager_variant_does_not_fuse_in_post_load(monkeypatch, runner):
    from xfuser.model_executor.models.runner_models import base_model, minimax_h3

    cls = getattr(minimax_h3, runner)
    model = object.__new__(cls)
    model.config = SimpleNamespace(memory_efficient_replicated_load=True)
    # Ref2VA owns transformer_ref; VDN already fused during its eager load.
    transformer = _FakeTransformer()
    transformer.qkv_fused = True
    fusion_calls = []
    transformer.fuse_qkv_projections = lambda: fusion_calls.append("fuse")
    model.pipe = SimpleNamespace(**{cls._transformer_component_name: transformer})
    model.loader = SimpleNamespace(replicated_broadcast_load=lambda: False)
    monkeypatch.setattr(base_model.xFuserModel, "_post_load_and_state_initialization", lambda self, args: None)
    monkeypatch.setattr(
        minimax_h3, "get_runtime_state", lambda: SimpleNamespace(selected_attention_backends=lambda: [])
    )
    model._post_load_and_state_initialization({})
    assert fusion_calls == []
    assert transformer.qkv_fused
