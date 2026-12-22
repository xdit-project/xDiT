"""`RankInput`: the interface between the launcher and the rank (instance_a_2_2.md: 2.2).

The rank imports this module before `process_setup()`, so it imports no torch and no xfuser. It also imports no pytest
(instance_a_2_3.md: 2.3).
"""

from dataclasses import dataclass, fields
import os

from harness.json_codec import decode_json, encode_json

_STR_LIST_FIELDS = ("flags", "expected_flags", "expected_fields", "cases")


# Keyword-only, because a positional call that swaps two of the lists of str would pass each check.
@dataclass(kw_only=True)
class RankInput:
    """The input of one rank, which travels as one JSON object in one command-line argument.

    instance_a_2_2.md: 2.2.3 defines the fields. `reference` is `None` in A and a `dict` in B; the construction and
    `to_json()` raise `ValueError` otherwise. Only `from_json()` checks the other fields, because the rank reads
    them from a text that another process made (instance_a_2_2.md: 2.2.4).
    """

    instance: str
    config_dir: str
    flags: list[str]
    expected_flags: list[str]
    expected_fields: list[str]
    cases: list[str]
    reference: dict[str, object] | None = None

    def __post_init__(self) -> None:
        self._check_reference()

    def to_json(self) -> str:
        """Return the strict JSON text, with the keys in the order of the fields and without `"reference"` in A.

        Each `$` stays as it is: the code that builds the torchrun command escapes it (instance_a_2_2.md: 2.2.2). Also
        raises the exceptions of `encode_json()`.
        """
        # A field can change after the construction.
        self._check_reference()
        data = {field.name: getattr(self, field.name) for field in fields(self)}
        if self.instance == "A":
            del data["reference"]
        return encode_json(data)

    @classmethod
    def from_json(cls, text: str) -> "RankInput":
        """Return the rank input of `text`.

        Raises `ValueError`, also for a value of a wrong type, if `text` is not strict JSON or if a check of
        instance_a_2_2.md: 2.2.4 fails. The message names the field or the key and the rule.
        """
        data = decode_json(text)
        if not isinstance(data, dict):
            raise ValueError(f"the rank input must be a JSON object, not {type(data).__name__}")

        # The instance comes first, because it decides whether the key "reference" is permitted.
        if "instance" not in data:
            raise ValueError("the rank input has no key 'instance'")
        instance = data["instance"]
        if instance not in ("A", "B"):
            raise ValueError(f"`instance` must be 'A' or 'B', not {instance!r}")
        permitted = {field.name for field in fields(cls)}
        if instance == "A":
            permitted.remove("reference")
        if missing := sorted(permitted - data.keys()):
            raise ValueError(f"the rank input of {instance} has no key {', '.join(map(repr, missing))}")
        if unknown := sorted(data.keys() - permitted):
            raise ValueError(f"the rank input of {instance} must not have the key {', '.join(map(repr, unknown))}")

        config_dir = data["config_dir"]
        if not isinstance(config_dir, str) or not os.path.isabs(config_dir):
            raise ValueError(f"`config_dir` must be a non-empty absolute path, not {config_dir!r}")
        for name in _STR_LIST_FIELDS:
            value = data[name]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"`{name}` must be a list of str, not {value!r}")
        cases = data["cases"]
        if not cases:
            raise ValueError("`cases` must not be empty")
        if "" in cases:
            raise ValueError(f"`cases` must have no empty string: {cases!r}")
        if len(set(cases)) != len(cases):
            raise ValueError(f"`cases` must have no duplicates: {cases!r}")
        # The construction checks that `reference` is a dict in B.
        return cls(**data)

    def _check_reference(self) -> None:
        if self.instance == "A" and self.reference is not None:
            raise ValueError(f"`reference` must be None in A, not {type(self.reference).__name__}")
        if self.instance == "B" and not isinstance(self.reference, dict):
            raise ValueError(f"`reference` must be a dict in B, not {type(self.reference).__name__}")
