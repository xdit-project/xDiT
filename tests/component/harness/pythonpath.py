import os


def inject_self_to_pythonpath() -> str:
    """Put the non-symlink-resolved package root first in ``PYTHONPATH``.

    Return the root without changing ``sys.path``. An unset or empty variable becomes the root
    alone. An absolute, normalized first entry equal to the root is already correct; every other
    value is prepended with the root. In particular, a relative entry never counts because child
    processes can resolve it from a different working directory.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pythonpath = os.environ.get("PYTHONPATH")
    if not pythonpath:
        os.environ["PYTHONPATH"] = root
        return root

    first = pythonpath.split(os.pathsep, 1)[0]
    if not (os.path.isabs(first) and os.path.normpath(first) == os.path.normpath(root)):
        os.environ["PYTHONPATH"] = os.pathsep.join((root, pythonpath))
    return root
