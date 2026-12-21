#!/usr/bin/env python3
"""Reject test modules the documented pytest selectors would never run.

The collected trees are ``tests/unit``, ``tests/integration/cpu``, and
``tests/integration/accelerator``. ``tests/e2e`` is the only other place a
test module may live, and it stays out of ``pytest.ini`` ``testpaths``.

Also reject test files and directories that break imports. pytest imports
test modules in its default ``prepend`` mode, which puts the directory of each
test module and ``conftest.py`` on ``sys.path``. Each child of such a
directory thus becomes a top-level import name.
"""

from __future__ import annotations

import ast
import configparser
import fnmatch
import re
import sys
import tomllib
from pathlib import Path

COLLECTED = (
    "tests/unit",
    "tests/integration/cpu",
    "tests/integration/accelerator",
)
ALLOWED = COLLECTED + ("tests/e2e",)
IGNORED_MARKS = {"parametrize", "skip", "skipif", "xfail", "usefixtures", "filterwarnings"}
VENDOR_MARKS = {"nvidia", "rocm", "multi_gpu"}
# Calls that import the module that their first argument names.
IMPORTING_CALLS = {"importorskip", "import_module", "find_spec", "__import__"}
NOT_IMPORT_NAMES = {"conftest.py", "__init__.py"}


def find_problems(root: Path) -> list[str]:
    problems = _testpaths_problems(root)
    tests_root = root / "tests"
    if not tests_root.is_dir():
        return problems + ["tests/ is missing"]

    for path in _python_files(tests_root):
        problems.extend(_file_problems(root, path))
    problems.extend(_import_path_problems(root, tests_root))
    return problems


def _python_files(directory: Path) -> list[Path]:
    """Python files in ``directory``, each directory before its children, names sorted."""
    files: list[Path] = []
    subdirectories: list[Path] = []
    for child in sorted(directory.iterdir(), key=lambda path: path.name):
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            subdirectories.append(child)
        elif child.suffix == ".py":
            files.append(child)
    for subdirectory in subdirectories:
        files.extend(_python_files(subdirectory))
    return files


def _testpaths_problems(root: Path) -> list[str]:
    parser = configparser.ConfigParser()
    read = parser.read(root / "pytest.ini")
    if not read or "pytest" not in parser or "testpaths" not in parser["pytest"]:
        return ["pytest.ini must set [pytest] testpaths"]
    found = tuple(part for part in parser["pytest"]["testpaths"].split() if part)
    if tuple(sorted(found)) != tuple(sorted(COLLECTED)):
        expected = ", ".join(COLLECTED)
        actual = ", ".join(found) or "(empty)"
        return [f"pytest.ini testpaths must be {expected}; found {actual}"]
    return []


def _file_problems(root: Path, path: Path) -> list[str]:
    relative = path.relative_to(root).as_posix()
    bucket = _bucket(relative)
    collectable = _is_test_module(path.name)
    try:
        tree = ast.parse(path.read_text(), filename=relative)
    except SyntaxError as exc:
        return [f"{relative} cannot be parsed: {exc.msg}"]

    items = _test_items(tree)
    if not collectable:
        if items and path.name != "conftest.py":
            return [f"{relative} defines tests, but pytest only collects test_*.py and *_test.py"]
        return []
    if bucket is None:
        allowed = ", ".join(ALLOWED)
        return [f"{relative} is outside the test layout ({allowed})"]
    if not items:
        return [f"{relative} is a test module with no tests"]
    if bucket == "tests/e2e":
        return _source_inspection_problems(relative, tree)

    problems = []
    problems.extend(_source_inspection_problems(relative, tree))
    implied_accelerator = bucket == "tests/integration/accelerator"
    for name, marks, needs_gpu, places_on_device in items:
        node = f"{relative}::{name}"
        accelerator = implied_accelerator or "accelerator" in marks
        if "gloo" in marks and bucket != "tests/integration/cpu":
            problems.append(f"{node} is marked gloo outside tests/integration/cpu")
        if marks & VENDOR_MARKS and not accelerator:
            joined = ", ".join(sorted(marks & VENDOR_MARKS))
            problems.append(f"{node} is marked {joined} without accelerator")
        if needs_gpu and not accelerator:
            problems.append(
                f"{node} skips unless a GPU is present but is not marked accelerator, "
                "so the accelerator selectors never run it"
            )
        if places_on_device and bucket == "tests/unit" and not accelerator:
            problems.append(
                f"{node} places a tensor on cuda but is not marked accelerator, so the CPU selector runs it"
            )
        if "nvidia" in marks and "rocm" in marks:
            problems.append(f"{node} is marked both nvidia and rocm, so neither vendor selector runs it")
        elif not _selected(bucket, marks):
            problems.append(f"{node} matches no documented pytest selector")
    return problems


def _bucket(relative: str) -> str | None:
    for root in ALLOWED:
        if relative == root or relative.startswith(root + "/"):
            return root
    return None


def _is_test_module(filename: str) -> bool:
    return fnmatch.fnmatch(filename, "test_*.py") or fnmatch.fnmatch(filename, "*_test.py")


def _selected(bucket: str, marks: set[str]) -> bool:
    accelerator = bucket == "tests/integration/accelerator" or "accelerator" in marks
    if "nvidia" in marks and "rocm" in marks:
        return False
    if not accelerator:
        return bucket in {"tests/unit", "tests/integration/cpu"}
    return True


def _import_path_problems(root: Path, tests_root: Path) -> list[str]:
    """Children of the sys.path directories of pytest that break imports.

    A module with the name of a package hides that package, because pytest puts
    its directory first on sys.path. A directory without ``__init__.py`` is a
    namespace package, which Python uses only when no installed package has the
    name. Thus such a directory hides only a package that can be missing, for
    example an optional dependency (#1049, #1061), and not the standard library
    or a required dependency. Two modules with the same name cannot both load:
    pytest stops with "import file mismatch" for a test module, and a bare
    import gets the first helper.
    """
    entries = sorted(
        {
            _sys_path_entry(path)
            for path in _python_files(tests_root)
            if path.name == "conftest.py" or _is_test_module(path.name)
        }
    )
    children = [(entry, child) for entry in entries for child in _import_children(entry)]
    helpers = {child.stem for _, child in children if child.is_file() and not _is_test_module(child.name)}
    required = set(sys.stdlib_module_names) | _dependency_names(root, optional=False)
    reserved, test_imports = _reserved_names(root, tests_root)
    # A test can import a helper module of its directory by its bare name.
    reserved_for_modules = reserved | (test_imports - helpers)
    reserved_for_directories = (reserved | test_imports) - required

    problems = []
    modules: dict[str, list[str]] = {}
    for entry, child in children:
        relative = child.relative_to(root).as_posix()
        name = child.name if child.is_dir() else child.stem
        reserved_names = reserved_for_directories if child.is_dir() else reserved_for_modules
        if name in reserved_names:
            problems.append(
                f"{relative} hides the {name} package, because pytest puts "
                f"{entry.relative_to(root).as_posix()} on sys.path; rename it"
            )
        if child.is_file():
            modules.setdefault(name, []).append(relative)
    for name, paths in sorted(modules.items()):
        if len(paths) > 1:
            problems.append(
                f"{', '.join(paths)} have the module name {name}, and pytest imports only one of them; "
                "give each a unique file name"
            )
    return problems


def _sys_path_entry(path: Path) -> Path:
    """The directory that pytest's prepend import mode puts on sys.path for ``path``."""
    directory = path.parent
    while (directory / "__init__.py").is_file():
        directory = directory.parent
    return directory


def _import_children(directory: Path) -> list[Path]:
    """The children of a sys.path directory that ``import <name>`` can find."""
    children = []
    for child in sorted(directory.iterdir(), key=lambda path: path.name):
        if child.name == "__pycache__" or child.name.startswith("."):
            continue
        if child.is_dir() or (child.suffix == ".py" and child.name not in NOT_IMPORT_NAMES):
            children.append(child)
    return children


def _reserved_names(root: Path, tests_root: Path) -> tuple[set[str], set[str]]:
    """Top-level names that a test file or directory must not take, and the names that tests import.

    The names are the standard library, the dependencies in pyproject.toml,
    xfuser and tests, and the modules that xfuser imports. A dependency that
    pyproject.toml does not declare, such as AITER, is in the last group.
    """
    reserved = set(sys.stdlib_module_names) | {"xfuser", "tests"} | _dependency_names(root, optional=True)
    xfuser_root = root / "xfuser"
    if xfuser_root.is_dir():
        for path in _python_files(xfuser_root):
            reserved |= _imported_names(path)
    test_imports: set[str] = set()
    for path in _python_files(tests_root):
        test_imports |= _imported_names(path)
    return reserved, test_imports


def _dependency_names(root: Path, *, optional: bool) -> set[str]:
    """Import names of the pyproject.toml dependencies, from their normalized distribution names.

    With ``optional``, also the dependencies of the extras, except xfuser itself.
    """
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text()).get("project", {})
    except FileNotFoundError:
        return set()
    requirements = list(project.get("dependencies", []))
    if optional:
        for extra in project.get("optional-dependencies", {}).values():
            requirements.extend(extra)
    own_name = re.sub(r"[-.]+", "_", project.get("name", "")).lower()
    names = set()
    for requirement in requirements:
        match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
        if match:
            names.add(re.sub(r"[-.]+", "_", match.group()).lower())
    return names - {own_name}


def _imported_names(path: Path) -> set[str]:
    """Top-level names of the absolute imports in ``path``, including importorskip and import_module."""
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except SyntaxError:
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _name(node.func) in IMPORTING_CALLS and node.args:
            target = node.args[0]
            if isinstance(target, ast.Constant) and isinstance(target.value, str) and target.value[:1].isalpha():
                names.add(target.value.split(".")[0])
    return names


def _test_items(tree: ast.AST) -> list[tuple[str, set[str], bool, bool]]:
    module_marks, module_needs_gpu = _scope_marks(tree.body)
    items = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test"):
            marks, needs_gpu = _decorator_marks(node.decorator_list)
            items.append((node.name, module_marks | marks, module_needs_gpu or needs_gpu, _places_on_device(node)))
        elif isinstance(node, ast.ClassDef) and _is_test_class(node):
            class_marks, class_needs_gpu = _scope_marks(node.body)
            class_decorator_marks, class_decorator_gpu = _decorator_marks(node.decorator_list)
            inherited = module_marks | class_marks | class_decorator_marks
            inherited_gpu = module_needs_gpu or class_needs_gpu or class_decorator_gpu
            for child in node.body:
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) and child.name.startswith("test"):
                    marks, needs_gpu = _decorator_marks(child.decorator_list)
                    items.append(
                        (
                            f"{node.name}.{child.name}",
                            inherited | marks,
                            inherited_gpu or needs_gpu,
                            _places_on_device(child),
                        )
                    )
    return items


def _source_inspection_problems(relative: str, tree: ast.AST) -> list[str]:
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if not isinstance(owner, ast.Name):
            continue
        if owner.id == "ast" and node.func.attr == "parse":
            found.add("ast.parse")
        elif owner.id == "inspect" and node.func.attr == "getsource":
            found.add("inspect.getsource")
    return [f"{relative} inspects source with {name}" for name in sorted(found)]


def _places_on_device(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
            continue
        if child.func.attr == "cuda" and not _is_torch_cuda_namespace(child.func.value):
            return True
        if child.func.attr == "to" and _cuda_device_argument(child):
            return True
        # Every torch constructor accepting a device= keyword places or creates
        # state there. Avoid a factory allowlist, which silently misses APIs such
        # as rand_like, eye, and linspace.
        if _is_torch(child.func.value) and _cuda_device_keyword(child):
            return True
    return False


def _is_torch(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "torch"


def _is_torch_cuda_namespace(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "cuda" and _is_torch(node.value)


def _cuda_device_keyword(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg != "device" or not isinstance(keyword.value, ast.Constant):
            continue
        if isinstance(keyword.value.value, str) and keyword.value.value.startswith("cuda"):
            return True
    return False


def _cuda_device_argument(call: ast.Call) -> bool:
    if _cuda_device_keyword(call):
        return True
    if not call.args or not isinstance(call.args[0], ast.Constant):
        return False
    value = call.args[0].value
    return isinstance(value, str) and value.startswith("cuda")


def _is_test_class(node: ast.ClassDef) -> bool:
    if node.name.startswith("Test"):
        return True
    return any(_name(base).endswith("TestCase") for base in node.bases)


def _scope_marks(body: list[ast.stmt]) -> tuple[set[str], bool]:
    marks: set[str] = set()
    needs_gpu = False
    for node in body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets):
            continue
        marks, needs_gpu = _mark_expr(node.value)
    return marks, needs_gpu


def _decorator_marks(decorators: list[ast.expr]) -> tuple[set[str], bool]:
    marks: set[str] = set()
    needs_gpu = False
    for decorator in decorators:
        found, gpu = _mark_expr(decorator)
        marks |= found
        needs_gpu = needs_gpu or gpu
    return marks, needs_gpu


def _mark_expr(node: ast.AST) -> tuple[set[str], bool]:
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        marks: set[str] = set()
        needs_gpu = False
        for element in node.elts:
            found, gpu = _mark_expr(element)
            marks |= found
            needs_gpu = needs_gpu or gpu
        return marks, needs_gpu
    return _one_mark(node)


def _one_mark(node: ast.AST) -> tuple[set[str], bool]:
    needs_gpu = _skips_without_cuda(node)
    call = node
    if isinstance(node, ast.Call):
        call = node.func
    if isinstance(call, ast.Attribute) and call.attr not in IGNORED_MARKS:
        parent = call.value
        if isinstance(parent, ast.Attribute) and parent.attr == "mark":
            return {call.attr}, needs_gpu
    return set(), needs_gpu


def _skips_without_cuda(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not node.args:
        return False
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "skipif":
        return False
    skipped = node.args[0]
    if not isinstance(skipped, ast.UnaryOp) or not isinstance(skipped.op, ast.Not):
        return False
    available = skipped.operand
    if not isinstance(available, ast.Call):
        return False
    target = available.func
    if not isinstance(target, ast.Attribute) or target.attr != "is_available":
        return False
    cuda = target.value
    return isinstance(cuda, ast.Attribute) and cuda.attr == "cuda"


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path(__file__).resolve().parents[2]
    problems = find_problems(root)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
