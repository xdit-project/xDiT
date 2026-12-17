from dataclasses import FrozenInstanceError
import json
import os
import subprocess
import sys

import pytest

from harness.component_paths import ComponentPath, PathElement, parse_component_path


COMPONENT_PATHS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..", "component_paths.py")
)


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
    number_text = "3" * 5_000

    parsed = parse_component_path(f"pipe:{number_text}.decode")

    assert parsed.elements[0].call_number == (10**5_000 - 1) // 3


@pytest.mark.parametrize(
    ("text", "requirement", "position", "extra"),
    [
        ("", "CP30", 0, None),
        (".pipe", "CP30", 0, None),
        ("pipe.", "CP30", 4, None),
        ("pipe..vae", "CP30", 5, None),
        ("pipe.[0]", "CP30", 5, None),
        ("[0]", "CP30", 0, None),
        ("pipe. vae", "CP30", 5, None),
        ("pipe: 3", "CP30", 5, None),
        ("pipe.bad-name", "CP30", 5, None),
        ("pipe.ﬁlter", "CP30", 5, "filter"),
        ("pipe.x²", "CP30", 5, "x2"),
        ("pipe[]", "CP30", 5, None),
        ("pipe[0", "CP30", 4, None),
        ("pipe[0.vae]", "CP30", 6, None),
        ("pipe[bad!]", "CP30", 8, None),
        ("pipe]x", "CP30", 4, None),
        ("pipe[0]xy", "CP30", 7, None),
        ("pipe:", "CP50", 5, None),
        ("pipe:.vae", "CP50", 5, None),
        ("pipe:3[0]", "CP60", 6, None),
        ("pipe:3:4", "CP60", 6, None),
        ("pipe:٣", "CP60", 5, None),
        ("pipe:-1", "CP60", 5, None),
        ("pipe:0", "CP60", 5, None),
        ("pipe:00", "CP60", 5, None),
        ("pipe.vae:0.decode:0", "CP60", 18, None),
    ],
)
def test_parse_errors_report_requirement_path_and_position(
    text, requirement, position, extra
):
    with pytest.raises(ValueError) as exc_info:
        parse_component_path(text)

    message = str(exc_info.value)
    assert requirement in message
    assert repr(text) in message
    assert f"position {position}" in message
    if extra is not None:
        assert repr(extra) in message


def test_import_component_paths_is_isolated_in_fresh_interpreter(tmp_path):
    code = """
import json
import sys
import harness.component_paths

print(json.dumps({
    "file": harness.component_paths.__file__,
    "torch": any(name == "torch" or name.startswith("torch.") for name in sys.modules),
    "xfuser": any(name == "xfuser" or name.startswith("xfuser.") for name in sys.modules),
    "pytest": any(name == "pytest" or name.startswith("pytest.") for name in sys.modules),
}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=os.environ.copy(),
        check=True,
        capture_output=True,
        text=True,
    )

    state = json.loads(completed.stdout)
    assert os.path.abspath(state["file"]) == COMPONENT_PATHS_PATH
    assert state == {
        "file": state["file"],
        "torch": False,
        "xfuser": False,
        "pytest": False,
    }
