# Code of the probe of pytest-subdir-conftest-import.md

Layout under `<P>/x` (`<C>` = `<P>/x/tests/component`): `pytest.ini` and `tests/conftest.py` are copies of the xDiT
files. `<C>/harness/__init__.py` is empty.

```python
# <C>/harness/pythonpath.py: the helper (root first in PYTHONPATH, no empty entry)
import os
def inject_self_to_pythonpath() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = os.environ.get("PYTHONPATH", "")
    if not old:
        os.environ["PYTHONPATH"] = root
        return root
    first = old.split(os.pathsep)[0]
    if os.path.isabs(first) and os.path.normpath(first) == root:
        return root
    os.environ["PYTHONPATH"] = root + os.pathsep + old
    return root

# <C>/conftest.py
from harness.pythonpath import inject_self_to_pythonpath
inject_self_to_pythonpath()
collect_ignore = ["harness", "_prototypes"]

# <C>/harness/conftest.py
import os
from harness.pythonpath import inject_self_to_pythonpath
inject_self_to_pythonpath()
pytest_plugins = ["pytester"]
def pytest_configure(config):
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")

# <C>/harness/harness_tests/conftest.py: the file under test
import harness
print("HT-CONFTEST imported harness from", harness.__file__, "module name", __name__)

# <C>/harness/harness_tests/cpu/test_x.py, and the same file as gpu/test_x.py
def test_a():
    import harness
    assert harness.__file__.endswith("harness/__init__.py")

# <C>/test_c_demo.py
def test_c():
    pass
```

`<C>/harness/pytest.ini`:

```ini
[pytest]
testpaths = harness_tests
addopts = --import-mode=importlib
strict_markers = true
markers =
    gloo: spawns multiple ranks over Gloo on CPU; no accelerator required
```

Commands (all with `/venv/bin/python -m pytest -p no:cacheprovider -q -s`) and results:

```text
harness_tests$ (no paths)                                   HT-CONFTEST ... harness/__init__.py module name harness_tests.conftest; 2 passed
harness_tests$ cpu/test_x.py                                same module name; 1 passed
<C>$ harness/harness_tests/cpu/test_x.py                    same module name; 1 passed
<C>$ test_c_demo.py harness/harness_tests/cpu/test_x.py     ... module name conftest; 2 passed
harness_tests$ -o addopts="" cpu/test_x.py --import-mode=prepend   ... module name conftest; 1 passed
```
