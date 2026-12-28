"""The adapter of the xDiT runner: the calls of `main()` of `xfuser.runner`, as separate steps.

The rank program and benchmarks build and load a model through these functions (requirements_HL.md: HL100), so the
module uses no rank log and no pytest (instance_a_2_3.md: 2.3.4). It does not read `XDITTEST_RUNNER_FACTORY`: the rank
program reads the variable and gives its value to `setup_logging()` and `load_factory()` (instance_a_2_2.md: 2.2.6.2).

Only the default runner needs `xfuser.runner`, so only `setup_logging(None)`, `load_factory(None)` and `build_runner()`
without a factory import it. The import changes `os.environ` if `RANK` is absent or empty (instance_a_3_1.md: 3.1.2).
"""

from argparse import Namespace
from collections.abc import Callable, Sequence
import importlib
import logging
from typing import Any


RunnerFactory = Callable[[dict[str, Any]], Any]
"""Makes a runner from the `dict` of the parsed flags. instance_a_2_2.md: 2.2.6.1 gives the contract of the runner."""


def setup_logging(spec: str | None) -> None:
    """Set up logging for the runner that `load_factory(spec)` names.

    `None` selects the setup of the xDiT runner. Each other value, also `""`, selects a setup that does not import
    `xfuser.runner`.
    """
    if spec is None:
        import xfuser.runner

        xfuser.runner.setup_logging()
    else:
        logging.basicConfig(level=logging.INFO)


def load_factory(spec: str | None) -> RunnerFactory:
    """Return the factory that `spec` names as `<module>:<qualified name>`, or `xFuserModelRunner` for `None`.

    Raises `ValueError` if `spec` does not have this form (also for `""`) or if its module name is relative, and
    `TypeError` if the target is not callable. An exception of the import or of the attribute lookup is not changed.
    """
    if spec is None:
        from xfuser.runner import xFuserModelRunner

        return xFuserModelRunner

    module_name, *qualified_names = spec.split(":")
    if len(qualified_names) != 1:
        raise ValueError(f"the runner factory {spec!r} must have exactly one ':', as <module>:<qualified name>")
    qualified_name = qualified_names[0]
    if not module_name or module_name.startswith("."):
        raise ValueError(f"the runner factory {spec!r} must have an absolute, non-empty module name")
    if not qualified_name:
        raise ValueError(f"the runner factory {spec!r} must have a non-empty qualified name")

    target = importlib.import_module(module_name)
    for name in qualified_name.split("."):
        target = getattr(target, name)
    if not callable(target):
        raise TypeError(f"the runner factory {spec!r} must be callable, not {type(target).__name__}")
    return target


def parse_flags(flags: Sequence[str]) -> Namespace:
    """Parse the runner flags with the parser of the xDiT runner.

    An error of the flags, and `--help`, leave as the `SystemExit` of argparse.
    """
    # Not from xfuser.runner, which gets both names from this module: see the module docstring.
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    parser = FlexibleArgumentParser(description="xFuser Arguments")
    return xFuserArgs.add_runner_args(parser).parse_args(flags)


def build_runner(namespace: Namespace, factory: RunnerFactory | None = None) -> Any:
    """Build the runner with `factory`, or with `xFuserModelRunner` for `None`, and print its arguments.

    The weights are not loaded: `load_model()` loads them.
    """
    if factory is None:
        factory = load_factory(None)
    args = vars(namespace)
    runner = factory(args)
    runner.print_args(args)
    return runner


def load_model(runner: Any, namespace: Namespace) -> dict[str, Any]:
    """Load the model of `runner`, and return the input arguments for `runner.run()`.

    `namespace` is the one that `build_runner()` got.
    """
    input_args = runner.preprocess_args(vars(namespace))
    runner.initialize(input_args)
    return input_args
