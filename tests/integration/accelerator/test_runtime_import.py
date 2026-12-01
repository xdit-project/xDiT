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

    print(json.dumps({"initialized": torch.cuda.is_initialized(), "aiter_loaded": "aiter" in sys.modules}))
    """
)


@pytest.mark.parametrize("module", ["xfuser", "xfuser.envs", "xfuser.config.config", "xfuser.core.distributed"])
def test_import_leaves_the_gpu_uninitialized(module):
    result = subprocess.run([sys.executable, "-c", IMPORT_MODULE, module], capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stderr
    # AITER initializes the GPU and can build its JIT module when it loads.
    assert json.loads(result.stdout.splitlines()[-1]) == {"initialized": False, "aiter_loaded": False}
