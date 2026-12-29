# Configure and collect tests

## pytest-sibling-package-import.md

pytest in its default import mode cannot import a package from a directory next to the test directory, and collects each `test_*.py` module of that package as tests.

1. Such tests need a `conftest.py` in the common parent directory, a `pythonpath` setting, or an installed package.
2. Modules of a non-test package avoid names that match `python_files`.

## pytest-conftest-scope.md

pytest loads the conftest files of all parent directories up to the ini file directory unless options or a local ini file stop it; `collect_ignore` never hides explicit paths.

1. A test directory whose module a parent conftest's package import would shadow runs with `--confcutdir=.` or a local `pytest.ini`.
2. `collect_ignore` keeps a directory out of directory runs only; explicit paths into it still collect.

## pytest-addopts-ini-overrides.md

pytest 9.0.3 ignores ini overrides such as `--strict-markers`, `--strict` and `-o` in the `addopts` of an ini file; the ini key `strict_markers = true` or the command line enable them.

1. An ini file enables strict markers with `strict_markers = true`, not with `addopts`.
2. The xDiT `pytest.ini` does not make unregistered markers an error; a marker typo only warns.

## pytest-subsumed-arguments.md

pytest drops a command-line path that lies inside another directory argument of the same command, so an explicit path into a `collect_ignore` directory is lost silently.

1. Ignored tests run only without a parent directory argument in the same command, or with `--keep-duplicates`.

## pytest-package-local-session.md

A `pytest.ini` and a `conftest.py` in a package directory give each run with paths only in that package a session of its own, without the conftest files of the parent directories.

1. The conftest of the package imports the package itself. A conftest in a test subdirectory cannot when the ini file is in that subdirectory; with the ini file in the package directory, it can ([pytest-subdir-conftest-import.md](../pytest-subdir-conftest-import.md)).
2. The session restates the markers, the strictness and the environment variables of the parent files.
3. importlib mode in that ini file lets equal test basenames in sibling directories run together.
4. A `config.inipath` check in `pytest_configure` can reject runs that mix package tests with others.
5. A lazy module `__getattr__` of the package raises `AttributeError` for unknown names, because pytest reads them.

## pytest-subdir-conftest-import.md

When a package directory holds the ini file and a `conftest.py`, a `conftest.py` in a test subdirectory of that package can import the package, in importlib and prepend mode.

1. The rationale "a test-subdirectory conftest cannot import the package" holds only with the ini file in that subdirectory.

## pytest-capture-hides-flush.md

Under `capfd` or `capfdbinary`, `sys.stdout` of the test process is unbuffered, so a test passes although the tested code does not flush stdout.

1. A test of a flush or of live output runs the code in a child interpreter with a pipe.
2. A captured order of lines does not prove the order that a user sees through a pipe.
