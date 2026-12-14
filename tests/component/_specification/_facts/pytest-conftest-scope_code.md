# Code of the experiment of [pytest-conftest-scope.md](pytest-conftest-scope.md)

Layout: a copy of [pytest.ini](../../../../pytest.ini), [tests/conftest.py](../../../conftest.py) and the prototype
directory [_prototypes/pytest_integration/](../../_prototypes/pytest_integration/) under `/tmp/e015probe/xDiT`, with a
stand-in package and conftest:

```bash
C=/tmp/e015probe/xDiT/tests/component
# harness/__init__.py: empty; harness/pythonpath.py: a helper that prepends tests/component to PYTHONPATH;
# harness/testing/fake_runner.py: class FakeRunner; harness/harness_tests/test_probe_env.py: four tests;
# test_c_dummy.py: imports harness.
cat $C/conftest.py
#   import harness.pythonpath
#   harness.pythonpath.inject_self_to_pythonpath()
#   collect_ignore = ["harness", "_prototypes"]
cd $C
python -m pytest -p no:cacheprovider --collect-only -q      # only tests/component/test_c_dummy.py::test_dummy
python -m pytest -p no:cacheprovider -q harness/harness_tests  # 4 passed (explicit path into an ignored dir)
cd _prototypes/pytest_integration
python -m pytest -p no:cacheprovider -q test_group_a.py                    # 2 errors: AttributeError: module 'harness'
python -m pytest -p no:cacheprovider -q --noconftest test_group_a.py       # 2 passed
python -m pytest -p no:cacheprovider -q --confcutdir=. test_group_a.py     # 2 passed
python -m pytest -p no:cacheprovider -q --rootdir=. test_group_a.py        # 2 errors
python -m pytest -p no:cacheprovider -q -p no:$C/conftest.py test_group_a.py  # UsageError (conftest not a plugin)
python -m pytest -p no:cacheprovider -q                                    # 28 passed, 10 errors (whole prototype)
python -m pytest -p no:cacheprovider -q --noconftest                       # 38 passed
PYTHONPATH=$C python -m pytest -p no:cacheprovider -q --confcutdir=.       # 38 passed
printf '[pytest]\n' > pytest.ini
python -m pytest -p no:cacheprovider -q test_group_a.py                    # 2 passed
cd /tmp/e015probe/xDiT && python -m pytest -p no:cacheprovider -q \
    tests/component/_prototypes/pytest_integration/test_group_a.py          # 2 passed
cd $C && python -m pytest -p no:cacheprovider -q _prototypes/pytest_integration/test_group_a.py  # 2 passed
python -m pytest -p no:cacheprovider --collect-only -q                     # still only test_c_dummy.py
```

All runs except the one with `PYTHONPATH=$C` ran with `PYTHONPATH` unset (`env -u PYTHONPATH`).
