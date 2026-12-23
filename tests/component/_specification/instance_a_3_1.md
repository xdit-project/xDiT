# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 3. phase=initialization

See [instance_a_3.md](instance_a_3.md)

### 3.1 Process setup

1. The rank calls `process_setup()` ([instance_a_2_4.md](instance_a_2_4.md): 2.4). Before this call, the rank program has imported no module that
   imports torch or xfuser ([instance_a_2_3.md](instance_a_2_3.md): 2.3.3).
2. Then the rank enters `torch.inference_mode()` ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.4) and calls `setup_logging(spec: str | None) -> None` of `xdit_runner.py`. `spec` is the value of `XDITTEST_RUNNER_FACTORY` that `instance_rank.py` read, or `None` if the variable is not set ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6.2). When `spec` is `None`,
   the function calls `setup_logging()` of the xDiT runner, as `main()` does
   ([runner.py:197](../../../xfuser/runner.py#L197-L197)). For each other value, also `""`, it calls
   `logging.basicConfig(level=logging.INFO)` directly so that fake-runner tests do not unconditionally import
   `xfuser.runner` (which mutates `os.environ` at [runner.py:18-22](../../../xfuser/runner.py#L18-L22) if `RANK` is
   absent or empty).
3. Then it gets the factory of the runner with `load_factory(spec)` of `xdit_runner.py`, with the same `spec` (instance_a_2_2.md: 2.2.6.2).
