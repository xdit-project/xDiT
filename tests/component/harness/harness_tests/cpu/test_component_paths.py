from dataclasses import FrozenInstanceError
import os
import re
import sys

import pytest

from harness.component_paths import ComponentPath, PathElement, parse_component_path
from harness.testing.import_probe import probe_imports


COMPONENT_PATHS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "component_paths.py"))


@pytest.mark.parametrize(
    ("text", "elements", "element_texts"),
    [
        ("pipe", (PathElement("pipe", (), None),), ("pipe",)),
        (
            "pipe.transformer.blocks[0]",
            (
                PathElement("pipe", (), None),
                PathElement("transformer", (), None),
                PathElement("blocks", ("0",), None),
            ),
            ("pipe", "transformer", "blocks[0]"),
        ),
        (
            "pipe.blocks[0][-1][2-1][q]",
            (
                PathElement("pipe", (), None),
                PathElement("blocks", ("0", "-1", "2-1", "q"), None),
            ),
            ("pipe", "blocks[0][-1][2-1][q]"),
        ),
        ("é", (PathElement("é", (), None),), ("é",)),
        (
            "pipe.transformer_2",
            (PathElement("pipe", (), None), PathElement("transformer_2", (), None)),
            ("pipe", "transformer_2"),
        ),
        ("_legacy_pipe", (PathElement("_legacy_pipe", (), None),), ("_legacy_pipe",)),
        (
            "pipe.blocks[a_b][e\u0301]",
            (
                PathElement("pipe", (), None),
                PathElement("blocks", ("a_b", "e\u0301"), None),
            ),
            ("pipe", "blocks[a_b][e\u0301]"),
        ),
        (
            "pipe.transformer:03",
            (PathElement("pipe", (), None), PathElement("transformer", (), 3)),
            ("pipe", "transformer"),
        ),
        (
            "pipe.vae:0.decode",
            (
                PathElement("pipe", (), None),
                PathElement("vae", (), 0),
                PathElement("decode", (), None),
            ),
            ("pipe", "vae", "decode"),
        ),
        (
            "pipe.transformer:3.blocks[0]:3",
            (
                PathElement("pipe", (), None),
                PathElement("transformer", (), 3),
                PathElement("blocks", ("0",), 3),
            ),
            ("pipe", "transformer", "blocks[0]"),
        ),
        (
            "pipe.blocks[ﬁ]",
            (
                PathElement("pipe", (), None),
                PathElement("blocks", ("ﬁ",), None),
            ),
            ("pipe", "blocks[ﬁ]"),
        ),
    ],
)
def test_parse_valid_paths_preserves_written_text(text, elements, element_texts):
    parsed = parse_component_path(text)

    assert parsed == ComponentPath(text, elements)
    assert parsed.text == text
    assert tuple(element.text for element in parsed.elements) == element_texts


def test_path_types_are_frozen():
    element = PathElement("pipe", (), None)
    path = ComponentPath("pipe", (element,))

    with pytest.raises(FrozenInstanceError):
        element.name = "other"
    with pytest.raises(FrozenInstanceError):
        path.text = "other"


def test_call_number_has_no_decimal_conversion_limit():
    # The smallest limit that Python accepts makes the test independent of PYTHONINTMAXSTRDIGITS.
    limit = sys.int_info.str_digits_check_threshold
    number_text = "3" * (limit + 1)
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        parsed = parse_component_path(f"pipe:{number_text}.decode")
    finally:
        sys.set_int_max_str_digits(old_limit)

    assert parsed.elements[0].call_number == (10 ** len(number_text) - 1) // 3


def check_diagnostic(message, text, requirements, position, normalized):
    """Check the parts of ``message`` that component_paths_2.md: 2.3.2, defines, and not its other text."""
    # No quote can come before the path, so the match cannot be a second path in the reason.
    match = re.match(rf"(CP[0-9]+): [^'\"]*[^'\"\s][^'\"]* {re.escape(repr(text))} at position ([0-9]+): (.*\S.*)", message, re.DOTALL)
    assert match is not None
    requirement, number, reason = match.groups()
    assert requirement in requirements
    assert number == str(position)
    assert normalized is None or repr(normalized) in reason


# Where a path breaks two rules, component_paths_2.md: 2.3, does not say which rule the message names, so
# such a case accepts each of their requirement IDs.
@pytest.mark.parametrize(
    ("text", "requirements", "position", "extra"),
    [
        ("", ("CP30",), 0, None),
        (".pipe", ("CP30",), 0, None),
        ("pipe.", ("CP30",), 4, None),
        ("pipe..vae", ("CP30",), 5, None),
        ("pipe.[0]", ("CP30",), 5, None),
        ("[0]", ("CP30",), 0, None),
        ("pipe. vae", ("CP30",), 5, None),
        ("pipe: 3", ("CP30", "CP60"), 5, None),
        ("pipe.bad-name", ("CP30",), 8, None),
        ("pipe.2vae", ("CP30",), 5, None),
        ("pipe.2a-b", ("CP30",), 5, None),
        ("pipe.a2-b", ("CP30",), 7, None),
        ("pipe.ﬁlter", ("CP30",), 5, "filter"),
        ("pipe.x²", ("CP30",), 5, "x2"),
        ("pipe[]", ("CP30",), 5, None),
        ("pipe[0", ("CP30",), 4, None),
        ("pipe[0.vae]", ("CP30",), 6, None),
        ("pipe[bad!]", ("CP30",), 8, None),
        ("pipe.blocks[²]", ("CP30",), 12, None),
        ("pipe]x", ("CP30",), 4, None),
        ("pipe[0]xy", ("CP30",), 7, None),
        ("pipe:", ("CP50", "CP60"), 5, None),
        ("pipe:.vae", ("CP50", "CP60"), 5, None),
        ("pipe:3[0]", ("CP60",), 6, None),
        ("pipe:3:4", ("CP60",), 6, None),
        ("pipe:٣", ("CP60",), 5, None),
        ("pipe:-1", ("CP60",), 5, None),
        ("pipe:0", ("CP60",), 5, None),
        ("pipe:00", ("CP60",), 5, None),
        ("pipe.vae:0.decode:0", ("CP60",), 18, None),
    ],
)
def test_parse_errors_report_requirement_path_and_position(text, requirements, position, extra):
    with pytest.raises(ValueError) as exc_info:
        parse_component_path(text)

    check_diagnostic(str(exc_info.value), text, requirements, position, extra)


@pytest.mark.parametrize(
    "message",
    [
        "CP30: error at position 8: reason",
        "CP30: path 'pipe.bad-names' at position 8: reason",
        "CP60: path 'pipe.bad-name' at position 8: see CP30",
        "CP300: path 'pipe.bad-name' at position 8: reason",
        "CP30: path 'pipe.bad-name' at position 8: ",
        "CP30: path'pipe.bad-name' at position 8: reason",
        "CP30: 'pipe.bad-name' at position 8: reason",
        "CP30:   'pipe.bad-name' at position 8: reason",
        "CP30: path 'wrong' at position 7: not 'pipe.bad-name' at position 8: reason",
        *(f"CP30: path 'pipe.bad-name' at position {number}: reason" for number in ("7", "08", "-8", ".8", "8.4", "8e1", "8x")),
    ],
)
def test_check_diagnostic_rejects_a_wrong_or_missing_value(message):
    with pytest.raises(AssertionError):
        check_diagnostic(message, "pipe.bad-name", ("CP30",), 8, None)


def test_check_diagnostic_accepts_another_reason():
    check_diagnostic("CP30: wrong path 'pipe.bad-name' at position 8: see CP140", "pipe.bad-name", ("CP30",), 8, None)


def test_import_component_paths_is_isolated_in_fresh_interpreter():
    probe = probe_imports("harness.component_paths")

    assert probe.files["harness.component_paths"] == COMPONENT_PATHS_PATH
    assert probe.loaded("torch", "xfuser", "pytest") == []
