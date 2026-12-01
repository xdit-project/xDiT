"""Importing the runtime configuration and distributed state must not initialize the GPU runtime.

CPU-only processes, such as CPU tests, import these modules. On a shared node,
a GPU scheduler reports such a process as an unmanaged GPU process. The package
checks that query the device must run when a caller reads them, after the
process selects its device (#1036). Optional packages that initialize the GPU
when they load, such as AITER, yunchang, and the torchao that the diffusers
pipelines load, must load when a caller uses them (#1041). Each case runs in a
fresh interpreter, because the pytest process can already hold a GPU context
and modules.
"""

import json
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a visible GPU"),
]

IMPORT_MODULE = textwrap.dedent(
    """
    import importlib, json, sys

    import torch

    importlib.import_module(sys.argv[1])

    loaded = [name for name in ("aiter", "yunchang") if name in sys.modules]
    print(json.dumps({"initialized": torch.cuda.is_initialized(), "loaded": loaded}))
    """
)


def _import_in_fresh_interpreter(module: str) -> dict:
    result = subprocess.run([sys.executable, "-c", IMPORT_MODULE, module], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize(
    "module",
    [
        "xfuser",
        "xfuser.envs",
        "xfuser.config.config",
        "xfuser.core.distributed",
        "xfuser.core.fast_attention",
        "xfuser.core.attention.sparsity.head_balance",
    ],
)
def test_import_leaves_the_gpu_uninitialized(module):
    # AITER and yunchang initialize the GPU, and AITER can build its JIT module when it loads.
    assert _import_in_fresh_interpreter(module) == {"initialized": False, "loaded": []}


@pytest.mark.parametrize(
    "module",
    [
        "xfuser.model_executor.layers.attention_processor",
        "xfuser.model_executor.models.runner_models.base_model",
        # The transformers load the FlyDSL kernels and the Ulysses attention.
        "xfuser.model_executor.models.transformers.transformer_flux",
        "xfuser.model_executor.models.transformers.transformer_wan",
    ],
)
def test_model_executor_import_does_not_load_aiter_or_yunchang(module):
    # The model executor still initializes the GPU: the diffusers models load
    # torchao through peft and transformers, and torchao queries the device on
    # ROCm at import (#1043). AITER loads when a layer uses it, and yunchang
    # loads when sequence parallelism uses it.
    assert _import_in_fresh_interpreter(module)["loaded"] == []
