"""Component path syntax for checks during collection."""

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class PathElement:
    """One component path name, its indexes, and its optional call number."""

    name: str
    indexes: tuple[str, ...]
    call_number: int | None

    @property
    def text(self) -> str:
        """Return the name and indexes without the call number."""
        indexes = "".join(f"[{index}]" for index in self.indexes)
        return f"{self.name}{indexes}"


@dataclass(frozen=True)
class ComponentPath:
    """A component path in its written form and as parsed elements."""

    text: str
    elements: tuple[PathElement, ...]


def _invalid(
    requirement: str,
    path: str,
    position: int,
    reason: str,
) -> None:
    raise ValueError(
        f"{requirement}: invalid component path {path!r} at position {position}: {reason}"
    )


def _validate_name(path: str, name: str, position: int) -> None:
    if not unicodedata.is_normalized("NFKC", name):
        normalized = unicodedata.normalize("NFKC", name)
        _invalid(
            "CP30",
            path,
            position,
            f"name {name!r} is not in NFKC form; NFKC form is {normalized!r}",
        )
    if not name.isidentifier():
        _invalid("CP30", path, position, f"name {name!r} is not an identifier")


def _validate_index(path: str, index: str, position: int) -> None:
    if not index:
        _invalid("CP30", path, position, "bracket text is empty")
    for offset, character in enumerate(index):
        if character != "-" and not ("_" + character).isidentifier():
            _invalid(
                "CP30",
                path,
                position + offset,
                f"character {character!r} is not valid bracket text",
            )


def _parse_element(
    path: str,
    position: int,
) -> tuple[PathElement, int, int | None]:
    name_start = position
    while position < len(path) and path[position] not in ".[]:":
        position += 1
    name = path[name_start:position]
    if not name:
        _invalid("CP30", path, name_start, "element name is empty")
    _validate_name(path, name, name_start)

    indexes = []
    while position < len(path) and path[position] == "[":
        bracket_start = position
        position += 1
        index_start = position
        while position < len(path) and path[position] != "]":
            position += 1
        if position == len(path):
            _invalid("CP30", path, bracket_start, "bracket is not closed")
        index = path[index_start:position]
        _validate_index(path, index, index_start)
        indexes.append(index)
        position += 1

    call_number = None
    call_number_position = None
    if position < len(path) and path[position] == ":":
        call_number_position = position + 1
        dot = path.find(".", call_number_position)
        call_end = len(path) if dot == -1 else dot
        number_text = path[call_number_position:call_end]
        if not number_text:
            _invalid("CP50", path, call_number_position, "call number is empty")
        for offset, character in enumerate(number_text):
            if character not in "0123456789":
                _invalid(
                    "CP60",
                    path,
                    call_number_position + offset,
                    f"character {character!r} is not an ASCII digit",
                )
        # Short chunks avoid Python's configurable limit on decimal-string conversion.
        call_number = 0
        for chunk_start in range(0, len(number_text), 9):
            chunk = number_text[chunk_start : chunk_start + 9]
            call_number = call_number * 10 ** len(chunk) + int(chunk)
        position = call_end

    return PathElement(name, tuple(indexes), call_number), position, call_number_position


def parse_component_path(text: str) -> ComponentPath:
    """Parse and validate a component path without changing its written form."""
    if not text:
        _invalid("CP30", text, 0, "path is empty")
    for position, character in enumerate(text):
        if character.isspace():
            _invalid("CP30", text, position, "whitespace is not permitted")
    if text[0] == ".":
        _invalid("CP30", text, 0, "path has a leading dot")

    elements = []
    call_number_positions = []
    position = 0
    while position < len(text):
        element, position, call_number_position = _parse_element(text, position)
        elements.append(element)
        call_number_positions.append(call_number_position)
        if position == len(text):
            break
        if text[position] != ".":
            _invalid("CP30", text, position, f"unexpected character {text[position]!r}")
        if position == len(text) - 1:
            _invalid("CP30", text, position, "path has a trailing dot")
        position += 1
        if text[position] == ".":
            _invalid("CP30", text, position, "path has an empty element")

    if elements[-1].call_number == 0:
        zero_position = call_number_positions[-1]
        if zero_position is None:
            raise AssertionError("a call number must have a position")
        _invalid("CP60", text, zero_position, "call number 0 is not valid on the last element")

    return ComponentPath(text, tuple(elements))
