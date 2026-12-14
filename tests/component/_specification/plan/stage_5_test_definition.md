# Stage 5: test definition

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 62-64; each step is in its own file `step_NN.md`. Step 62 is the specification gate of the pytest
contract: its shared entities serve this stage and Stage 7
([stage_7_pytest_integration.md](stage_7_pytest_integration.md)). Steps 63 and 64 build the collection-time code of
[test_definition.md](../test_definition.md): the value types, the checks of the parameters of the configuration call,
the configuration decorator with the TD70 registry, and the lazy exports of `harness/__init__.py`. At the end of the
stage, pytest collects a configuration class and makes one case for each component path, without an import of torch
or xfuser. The runtime code of the fixtures and of the test function comes in Stage 7.
