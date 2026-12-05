"""The original native Settings and reader retain extends semantics without xDiT CLI input."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def test_original_native_reader_settings_and_cli_opt_out(tmp_path):
    if not os.environ.get("MAGI2_NATIVE_ROOT"):
        pytest.skip("Requires an explicit trusted MAGI2_NATIVE_ROOT; no native SDK or weights are substituted.")
    pytest.importorskip("pydantic_settings")
    (tmp_path / "base.json").write_text(
        json.dumps(
            {
                "engine_config": {"dp_size": 1, "seed": 42, "distributed_timeout_minutes": 30},
                "arch_config": {"hidden_size": 3072, "num_query_groups": 24, "head_dim": 128},
            }
        )
    )
    derived = tmp_path / "nested" / "derived.json"
    derived.parent.mkdir()
    derived.write_text(
        json.dumps(
            {
                "extends": "../base.json",
                "engine_config": {"seed": 77},
                "evaluation_config": {"use_magi2_refiner": False},
            }
        )
    )
    script = textwrap.dedent("""
        import sys
        from pathlib import Path
        import torch
        from xfuser.model_executor.pipelines import pipeline_magi2 as bridge

        path = Path(sys.argv[1])
        sys.argv = ['xdit', '--engine_config.seed', '999']
        argv = list(sys.argv)
        native = bridge.import_native('inference.common.magi2_config')
        raw = native._read_config_json(path)
        assert raw['engine_config']['seed'] == 77
        assert raw['engine_config']['distributed_timeout_minutes'] == 30
        assert native.Magi2Config(**raw).engine_config.seed == 999
        expected = native.Magi2Config(**raw, _cli_parse_args=False)
        result = bridge.load_native_config(path, 4)
        assert result.engine_config.seed == 77
        assert result.engine_config.distributed_timeout_minutes == 30
        assert result.engine_config.cp_size == result.engine_config.ep_size == 4
        assert result.engine_config.cp_strategy == 'cp_ulysses'
        expected.engine_config.cp_size = expected.engine_config.ep_size = 4
        expected.engine_config.cp_strategy = 'cp_ulysses'
        assert result.model_dump() == expected.model_dump()
        assert sys.argv == argv
        assert not torch.cuda.is_initialized()
    """)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(Path(environment["MAGI2_NATIVE_ROOT"]).resolve()),
            environment.get("PYTHONPATH", ""),
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(derived)],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout
