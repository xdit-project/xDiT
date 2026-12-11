# Code of the experiment of [pytest-sibling-package-import.md](pytest-sibling-package-import.md)

```bash
R=/tmp/planprobe; C=$R/xDiT/tests/component
mkdir -p $C/harness $C/harness_tests
cp /app/xDiT/pytest.ini $R/xDiT/; cp /app/xDiT/tests/conftest.py $R/xDiT/tests/
: > $C/harness/__init__.py; echo 'X = 1' > $C/harness/names.py
printf 'def test_c():\n    pass\n' > $C/harness/test_definition.py
printf 'from harness.names import X\ndef test_x():\n    assert X == 1\n' > $C/harness_tests/test_names.py
cd $R
python -m pytest -q -p no:cacheprovider xDiT/tests/component/harness_tests/test_names.py
#   ERROR xDiT/tests/component/harness_tests/test_names.py; 1 error during collection
: > $C/conftest.py
python -m pytest -q -p no:cacheprovider xDiT/tests/component/harness_tests/test_names.py
#   1 passed
python -m pytest -q -p no:cacheprovider --collect-only xDiT/tests/component
#   tests/component/harness/test_definition.py::test_c
#   tests/component/harness_tests/test_names.py::test_x
```
