"""Version 2 deployment config: a YAML file per deployment instead of runner flags."""

from xfuser.config.v2.schema import (
    DeploymentConfig,
    ParallelSection,
    RunSection,
    RuntimeSection,
    ServeSection,
    load_config,
    parse_override,
)

__all__ = [
    "DeploymentConfig",
    "ParallelSection",
    "RunSection",
    "RuntimeSection",
    "ServeSection",
    "load_config",
    "parse_override",
]
