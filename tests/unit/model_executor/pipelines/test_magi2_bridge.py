"""Offline native-runtime boundaries for the MAGI-2 bridge."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from xfuser.model_executor.pipelines import pipeline_magi2 as bridge


def test_run_options_reject_unknown_duplicate_and_unpaired_keys(tmp_path):
    path = tmp_path / "options.json"
    for data in ('{"preview_width": 448}', '{"refiner_width": 896,"refiner_width": 512}', '{"output_width": 100}'):
        path.write_text(data)
        with pytest.raises(ValueError):
            bridge.load_run_options(path)


def test_run_options_preserve_explicit_smoke_stages(tmp_path):
    path = tmp_path / "options.json"
    path.write_text('{"refiner_width":896,"refiner_height":512,"magi2_refiner_num_inference_steps":1}')
    options = bridge.load_run_options(path)
    assert options.model_dump(exclude_none=True) == {
        "refiner_width": 896,
        "refiner_height": 512,
        "magi2_refiner_num_inference_steps": 1,
    }


def test_config_loader_disables_native_cli_and_uses_cp_ep_same_world(monkeypatch):
    calls = []
    config = SimpleNamespace(
        engine_config=SimpleNamespace(dp_size=1, cp_size=8, ep_size=8, cp_strategy="none"),
        arch_config=SimpleNamespace(num_heads_q=24, num_heads_kv=24, head_dim=128, attn_softcap=-1.0),
        evaluation_config=SimpleNamespace(use_magi2_refiner=False),
    )

    raw = {"engine_config": {"cp_size": 8}}

    def settings(**kwargs):
        calls.append(kwargs)
        return config

    def reader(path):
        calls.append(path)
        return raw

    monkeypatch.setattr(
        bridge,
        "import_native",
        lambda _name: SimpleNamespace(
            _read_config_json=reader,
            Magi2Config=settings,
        ),
    )
    result = bridge.load_native_config("native.json", 4)
    assert calls == [bridge.Path("native.json"), {**raw, "_cli_parse_args": False}]
    assert result.engine_config.cp_size == result.engine_config.ep_size == 4
    assert result.engine_config.cp_strategy == "cp_ulysses"


def test_checkpoint_preflight_rejects_partial_downloads_and_synthetic_weights(monkeypatch, tmp_path):
    for name in ("preview", "vae", "text", "audio"):
        (tmp_path / name).mkdir()
    config = SimpleNamespace(
        engine_config=SimpleNamespace(load=str(tmp_path / "preview")),
        evaluation_config=SimpleNamespace(
            vae_model_path=str(tmp_path / "vae"),
            txt_model_path=str(tmp_path / "text"),
            audio_model_path=str(tmp_path / "audio"),
            use_magi2_refiner=False,
            use_turbo_vae=False,
        ),
    )
    shard = tmp_path / "preview" / "model-00001.safetensors"
    monkeypatch.setattr(
        bridge,
        "import_native",
        lambda _name: SimpleNamespace(read_safetensors_weight_map=lambda _root: {"weight": str(shard)}),
    )
    with pytest.raises(FileNotFoundError, match="shard is missing"):
        bridge.preflight_native_checkpoint(config)
    shard.write_bytes(b"present shard; tensor validation remains native-loader owned")
    bridge.preflight_native_checkpoint(config)
    monkeypatch.setenv("SKIP_LOAD_MODEL", "1")
    with pytest.raises(ValueError, match="synthetic"):
        bridge.preflight_native_checkpoint(config)


def test_native_parallel_rejects_mismatched_rank_order(monkeypatch):
    native = SimpleNamespace(
        psm=SimpleNamespace(
            is_initialized=lambda: True,
            get_global_ranks=lambda dim: [0, 1] if dim == "cp" else [1, 0],
        )
    )
    monkeypatch.setattr(bridge, "import_native", lambda _name: native)
    with pytest.raises(ValueError, match="ordered world ranks"):
        bridge.initialize_native_parallel(2, 30)


def test_stale_native_communicator_requires_a_fresh_process(monkeypatch):
    import torch

    native = SimpleNamespace(
        psm=SimpleNamespace(
            is_initialized=lambda: True,
            get_global_ranks=lambda _dim: [0, 1],
            get_parallel_group=lambda _dim: object(),
        )
    )
    monkeypatch.setattr(bridge, "import_native", lambda _name: native)

    def lookup(_group):
        raise KeyError("destroyed process group")

    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lookup)
    with pytest.raises(RuntimeError, match="fresh process"):
        bridge.initialize_native_parallel(2, 30)


@pytest.mark.parametrize("fail_construction", [False, True])
def test_facade_is_constructed_inside_factory_context_and_keeps_native_run(monkeypatch, tmp_path, fail_construction):
    events = []

    @contextmanager
    def factories(**kwargs):
        events.append(("enter", kwargs))
        try:
            yield
        finally:
            events.append(("exit",))

    class NativePipeline:
        def __init__(self, config):
            assert compiler_config.compile_mode == "eager"
            events.append(("construct", config))
            if fail_construction:
                raise RuntimeError("native construction failed")

        def run_offline(self, **kwargs):
            events.append(("run", kwargs))

    compiler_config = SimpleNamespace(compile_mode="compiled")
    modules = {
        "magi_compiler.config": SimpleNamespace(
            get_compile_config=lambda: compiler_config, CompileMode=SimpleNamespace(NONE="eager")
        ),
        "inference.infra.attention_backends": SimpleNamespace(attention_factories=factories),
        "inference.pipeline.pipeline": SimpleNamespace(Magi2Pipeline=NativePipeline),
    }
    monkeypatch.setattr(bridge, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(bridge, "import_native", modules.__getitem__)
    config = object()
    preview, refiner = object(), object()
    if fail_construction:
        with pytest.raises(RuntimeError, match="native construction failed"):
            bridge.Magi2PipelineBridge(config, preview, refiner)
        assert compiler_config.compile_mode == "compiled"
        assert events[-1] == ("exit",)
        return
    pipe = bridge.Magi2PipelineBridge(config, preview, refiner)
    assert compiler_config.compile_mode == "compiled"
    assert [event[0] for event in events] == ["enter", "construct", "exit"]
    assert events[0][1] == {"preview": preview, "refiner": refiner}
    pipe.run_offline(seed=42, save_path_prefix=tmp_path / "actual", prompt="hello", seconds=10.0)
    assert events[-1] == ("run", {"save_path_prefix": str(tmp_path / "actual"), "prompt": "hello", "seconds": 10.0})


@pytest.mark.parametrize("unsupported", ["native-preimport", "compile-request"])
def test_eager_bridge_rejects_unsafe_import_lifecycle_or_requested_compilation(monkeypatch, unsupported):
    if unsupported == "native-preimport":
        monkeypatch.setattr(bridge, "sys", SimpleNamespace(modules={"inference.model.magi2_preview": object()}))
        error, message = RuntimeError, "fresh process"
    else:
        monkeypatch.setenv("MAGI_COMPILE_COMPILE_MODE", "MAGI_COMPILE")
        error, message = ValueError, "eager-only"
    with pytest.raises(error, match=message):
        bridge.Magi2PipelineBridge(None, None, None)


def test_native_artifact_requires_real_file_and_reports_failed_audio_mux(monkeypatch, tmp_path):
    prefix = tmp_path / "result"
    with pytest.raises(FileNotFoundError):
        bridge.Magi2PipelineBridge.read_output(prefix)
    path = prefix.with_suffix(".mp4")
    path.write_bytes(b"native muxed video")
    video = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(bridge, "decode_native_video", lambda _path: video)
    output_path, actual = bridge.Magi2PipelineBridge.read_output(prefix)
    assert output_path == path
    assert actual is video
    assert path.read_bytes() == b"native muxed video"
    (tmp_path / "result_audio.wav").write_bytes(b"unmuxed audio")
    with pytest.raises(RuntimeError, match="audio mux failed"):
        bridge.Magi2PipelineBridge.read_output(prefix)


@pytest.mark.parametrize("local_layers", [[], [0], [0, 1], [0, 1, 2, 3]])
def test_config_rejects_native_dense_refiner_layers_without_changing_native_schema(monkeypatch, local_layers):
    config = SimpleNamespace(
        engine_config=SimpleNamespace(dp_size=1),
        arch_config=SimpleNamespace(num_heads_q=24, num_heads_kv=24, head_dim=128, attn_softcap=-1.0),
        evaluation_config=SimpleNamespace(use_magi2_refiner=True),
        magi2_refiner_arch_config=SimpleNamespace(
            num_heads_q=32,
            num_heads_kv=8,
            num_layers=3,
            local_attn_layers=local_layers,
        ),
    )
    monkeypatch.setattr(
        bridge,
        "import_native",
        lambda _name: SimpleNamespace(
            _read_config_json=lambda _path: {},
            Magi2Config=lambda **_kwargs: config,
        ),
    )
    with pytest.raises(NotImplementedError, match="local FULL-union"):
        bridge.load_native_config("native.json", 4)


def test_config_accepts_all_local_refiner_layers(monkeypatch):
    config = SimpleNamespace(
        engine_config=SimpleNamespace(dp_size=1),
        arch_config=SimpleNamespace(num_heads_q=24, num_heads_kv=24, head_dim=128, attn_softcap=-1.0),
        evaluation_config=SimpleNamespace(use_magi2_refiner=True),
        magi2_refiner_arch_config=SimpleNamespace(
            num_heads_q=32,
            num_heads_kv=8,
            num_layers=3,
            local_attn_layers=[2, 0, 1],
        ),
    )
    monkeypatch.setattr(
        bridge,
        "import_native",
        lambda _name: SimpleNamespace(
            _read_config_json=lambda _path: {},
            Magi2Config=lambda **_kwargs: config,
        ),
    )
    assert bridge.load_native_config("native.json", 4) is config


def test_native_source_root_is_explicit(monkeypatch):
    monkeypatch.delenv("MAGI2_NATIVE_ROOT", raising=False)
    with pytest.raises(ValueError, match="MAGI2_NATIVE_ROOT"):
        bridge.import_native("inference.common.magi2_config")


@pytest.mark.parametrize("foreign", ["package", "module", "already-imported"])
def test_native_source_origin_mismatch_is_rejected(monkeypatch, tmp_path, foreign):
    root = tmp_path / "selected"
    (root / "inference").mkdir(parents=True)
    monkeypatch.setenv("MAGI2_NATIVE_ROOT", str(root))
    selected = root / "inference" / "__init__.py"
    other = tmp_path / "other" / "inference" / "__init__.py"
    monkeypatch.setattr(
        bridge,
        "importlib",
        SimpleNamespace(
            util=SimpleNamespace(
                find_spec=lambda _name: SimpleNamespace(origin=other if foreign == "package" else selected)
            ),
            import_module=lambda _name: SimpleNamespace(__file__=other if foreign == "module" else selected),
        ),
    )
    monkeypatch.setattr(
        bridge,
        "sys",
        SimpleNamespace(
            modules=(
                {"inference.common.magi2_config": SimpleNamespace(__file__=other)}
                if foreign == "already-imported"
                else {}
            )
        ),
    )
    with pytest.raises(RuntimeError, match="origin|fresh process"):
        bridge.import_native("inference.common.magi2_config")


@pytest.mark.parametrize("factory", [None, lambda preview: None])
def test_missing_or_incompatible_factory_api_restores_compiler_default(monkeypatch, factory):
    compiler_config = SimpleNamespace(compile_mode="compiled")
    compiler = SimpleNamespace(get_compile_config=lambda: compiler_config, CompileMode=SimpleNamespace(NONE="eager"))
    monkeypatch.setattr(bridge, "importlib", SimpleNamespace(import_module=lambda _name: compiler))
    monkeypatch.setattr(bridge, "import_native", lambda _name: SimpleNamespace(attention_factories=factory))
    with pytest.raises(RuntimeError, match="minimal native attention_factories"):
        bridge.Magi2PipelineBridge(None, None, None)
    assert compiler_config.compile_mode == "compiled"
