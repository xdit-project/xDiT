"""Lowering of a v2 config to the runner arguments.

The v2 values are written as runner flags and parsed by the runner's own parser, so a
v2 option gets the same type conversion, defaults and checks as the flag.
"""

import argparse
from typing import Dict, List, Optional

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.config.v2.schema import DeploymentConfig

LOWERED_SECTIONS = ("parallel", "runtime", "run")


class _RunnerParser(FlexibleArgumentParser):
    """The runner parser; it raises ``ValueError`` for an invalid value instead of exiting."""

    def error(self, message: str):
        raise ValueError(f"The config gives an invalid runner flag value: {message}")


def runner_parser() -> FlexibleArgumentParser:
    return xFuserArgs.add_runner_args(_RunnerParser(description="xFuser Arguments"))


def _actions_by_dest(parser: argparse.ArgumentParser) -> Dict[str, argparse.Action]:
    return {action.dest: action for action in parser._actions if action.option_strings}


def to_argv(config: DeploymentConfig, parser: Optional[argparse.ArgumentParser] = None) -> List[str]:
    """The runner flags that express ``config``."""
    parser = parser or runner_parser()
    actions = _actions_by_dest(parser)
    argv = ["--model", config.model]
    for section_name in LOWERED_SECTIONS:
        section = getattr(config, section_name)
        for name in type(section).model_fields:
            value = getattr(section, name)
            if value is None:
                continue
            action = actions.get(name)
            if action is None:
                raise ValueError(f"{section_name}.{name} has no runner flag --{name}")
            flag = action.option_strings[0]
            if isinstance(action, argparse._StoreTrueAction):
                if value:
                    argv.append(flag)
            elif isinstance(action, argparse._StoreFalseAction):
                if not value:
                    argv.append(flag)
            elif isinstance(action, argparse.BooleanOptionalAction):
                negative = next(option for option in action.option_strings if option.startswith("--no-"))
                argv.append(flag if value else negative)
            elif isinstance(value, bool):
                argv.append(f"{flag}={'true' if value else 'false'}")
            else:
                # One token, so a value that starts with "-" is not read as a flag.
                argv.append(f"{flag}={value}")
    return argv


def to_runner_args(config: DeploymentConfig) -> dict:
    """The runner argument dictionary for ``config``, as ``xfuser.runner`` builds it from flags."""
    parser = runner_parser()
    return vars(parser.parse_args(to_argv(config, parser)))
