"""Code that duplicates CI benchmark behavior and is subject to CI refactoring."""

from collections.abc import Mapping
import json
from os import PathLike
from typing import Any

import yaml


# Shared with CI and subject to the CI refactoring: Experiment fields in
# /app/.ci/run.py:84-93; ci_refactoring.md section 2.1.
EXPERIMENT_FIELDS = frozenset(
    ("name", "tags", "runner", "model", "args", "entrypoint", "num_gpus", "revision")
)


def read_entries(path: str | PathLike[str]) -> list[Any]:
    """Read one CI YAML file's top-level list.

    Shared with CI and subject to the CI refactoring: /app/.ci/run.py:617-623
    and ci_refactoring.md section 2.2.
    """
    with open(path) as file:
        entries = yaml.safe_load(file)

    if not isinstance(entries, list):
        raise TypeError("the top level of a CI benchmark YAML file must be a list")
    return entries


def select_entries_by_name(entries: list[Any], entry: str) -> list[Mapping[Any, Any]]:
    """Return every mapping whose name matches ``entry``.

    Shared with CI and subject to the CI refactoring: /app/.ci/run.py:201-208
    and ci_refactoring.md section 2.3.
    """
    return [
        item
        for item in entries
        if isinstance(item, Mapping) and item.get("name") == entry
    ]


def build_flags(model: str, args: Mapping[str, Any]) -> list[str]:
    """Build the model and benchmark argument flags as CI does.

    This pure function is shared with CI and subject to the CI refactoring:
    /app/.ci/run.py:581-606 and ci_refactoring.md section 2.4.3.
    """
    flags = ["--model", model]

    for key, value in args.items():
        flag = f"--{key}"

        if isinstance(value, bool):
            if value:
                flags.append(flag)
            continue
        if isinstance(value, list):
            if value:
                flags.extend([flag, *(str(item) for item in value)])
            continue
        if isinstance(value, dict):
            if value:
                flags.extend((flag, json.dumps(value)))
            continue

        flags.extend((flag, str(value)))

    return flags


def build_xdit_args(
    num_gpus: int | None,
    model: str,
    args: Mapping[str, Any],
) -> list[str]:
    """Build xDiT arguments with CI's process count before the other flags.

    This pure function is shared with CI and subject to the CI refactoring:
    /app/.ci/run.py:543-545 and ci_refactoring.md section 2.5.1.
    """
    if num_gpus is None:
        return build_flags(model, args)
    return [f"--nproc_per_node={num_gpus}", *build_flags(model, args)]
