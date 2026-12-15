from harness.pythonpath import inject_self_to_pythonpath

inject_self_to_pythonpath()

import os

pytest_plugins = ["pytester"]


def pytest_configure():
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
