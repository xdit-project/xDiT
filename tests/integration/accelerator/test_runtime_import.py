"""Importing the runtime configuration must not initialize the GPU runtime.

CPU-only processes, such as CPU tests, import these modules. On a shared node,
a GPU scheduler reports such a process as an unmanaged GPU process. The package
checks that query the device must run when a caller reads them, after the
process selects its device (#1036). The case runs in a fresh interpreter,
because the pytest process can already hold a GPU context.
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

IMPORT_RUNTIME_CONFIG = textwrap.dedent(
    """
    import json, sys

    import torch

    import xfuser
    import xfuser.envs
    from xfuser.config.config import InputConfig

    print(json.dumps({"initialized": torch.cuda.is_initialized(), "aiter_loaded": "aiter" in sys.modules}))
    """
)


def test_runtime_config_import_leaves_the_gpu_uninitialized():
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_RUNTIME_CONFIG], capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr
    # AITER initializes the GPU and can build its JIT module when it loads.
    assert json.loads(result.stdout.splitlines()[-1]) == {"initialized": False, "aiter_loaded": False}
