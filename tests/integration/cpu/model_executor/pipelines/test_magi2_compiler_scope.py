"""Real MagiCompile captures eager mode at first import, not at constructor or call time."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("magi_compiler")
pytest.importorskip("inference.infra.attention_backends")


def test_real_compiler_capture_restore_and_preimport_guard():
    # Only the 113B weight-loading facade boundary is substituted. The compiler, its decorators,
    # native factory context, native Preview module import, and tensor forward all execute for real.
    script = textwrap.dedent("""
        import importlib
        from types import SimpleNamespace
        import torch
        from magi_compiler import magi_compile
        from magi_compiler.config import CompileMode, get_compile_config
        from xfuser.model_executor.pipelines import pipeline_magi2 as bridge

        config = get_compile_config()
        original = config.compile_mode
        assert original is CompileMode.MAGI_COMPILE

        @magi_compile(dynamic_arg_dims={'x': 0})
        class Before(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1

        assert Before.__dict__.get('_magi_wrapper_installed', False)
        real_import = importlib.import_module

        def load(name):
            if name != 'inference.pipeline.pipeline':
                return real_import(name)

            @magi_compile(dynamic_arg_dims={'x': 0})
            class ImportedDuringScope(torch.nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x + 1

            class Facade:
                def __init__(self, fail):
                    self.model = ImportedDuringScope()
                    assert not getattr(self.model, '_magi_wrapper_installed_for_forward', False)
                    # A predecorated class remains compiled even when constructed under NONE.
                    assert getattr(Before(), '_magi_wrapper_installed_for_forward', False)
                    if fail:
                        raise RuntimeError('weight-loading boundary failure')

                def run_offline(self, **kwargs):
                    return self.model(torch.ones(2))

            return SimpleNamespace(Magi2Pipeline=Facade)

        bridge.importlib = SimpleNamespace(import_module=load)
        pipe = bridge.Magi2PipelineBridge(False, None, None)
        assert config.compile_mode is original
        assert torch.equal(pipe.native.run_offline(), torch.full((2,), 2.0))
        assert config.compile_mode is original
        try:
            bridge.Magi2PipelineBridge(True, None, None)
        except RuntimeError as error:
            assert 'weight-loading boundary failure' in str(error)
        else:
            raise AssertionError('failed native construction was hidden')
        assert config.compile_mode is original

        native = real_import('inference.model.magi2_preview')
        assert native.TransformerBlock.__dict__.get('_magi_wrapper_installed', False)
        try:
            bridge.Magi2PipelineBridge(False, None, None)
        except RuntimeError as error:
            assert 'fresh process' in str(error)
        else:
            raise AssertionError('preimported compiled native model was accepted')
        assert config.compile_mode is original
        assert not torch.cuda.is_initialized()
    """)
    environment = dict(os.environ)
    environment.pop("MAGI_COMPILE_COMPILE_MODE", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout
