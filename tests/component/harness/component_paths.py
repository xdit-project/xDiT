"""Component path syntax and its checks during collection (component_paths.md, section 2).

The configuration decorator uses this module during collection, and benchmark scripts can reuse it (HL100). It
therefore imports no torch, no xfuser and no pytest, and it reads and writes no files (component_paths.md,
section 1.4).
"""

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class PathElement:
    """One element of a component path: a name with all its indexes, and an optional call number (CP30, CP50).

    ``indexes`` holds the texts in brackets as written. ``call_number`` has no upper limit. With the default
    limit of Python on the conversion of an ``int`` to decimal digits, ``str()`` and ``repr()`` of a call number
    with more than 4300 digits, and thus ``repr()`` of its element, raise ``ValueError``.
    """

    name: str
    indexes: tuple[str, ...]
    call_number: int | None

    @property
    def text(self) -> str:
        """The name and the indexes as written, without the call number, for example ``blocks[0]``."""
        indexes = "".join(f"[{index}]" for index in self.indexes)
        return f"{self.name}{indexes}"


@dataclass(frozen=True)
class ComponentPath:
    """A component path: ``text`` exactly as the user wrote it, which is the case identifier (CP20), and its
    parsed ``elements``."""

    text: str
    elements: tuple[PathElement, ...]


def _path_error(requirement: str, path: str, position: int, reason: str) -> ValueError:
    """Make the error of component_paths.md, section 2.3.2. The caller raises it."""
    return ValueError(f"{requirement}: invalid component path {path!r} at position {position}: {reason}")


def _continues_identifier(character: str) -> bool:
    """Whether ``character`` can follow the first character of a Python identifier (CP30).

    The Python grammar defines an identifier as ``xid_start xid_continue*``, and ``_`` is an ``xid_start``
    character. So ``"_" + character`` is an identifier exactly when ``character`` is an ``xid_continue``
    character. Digits are such characters, although they cannot start an identifier.
    """
    return ("_" + character).isidentifier()


def _validate_name(path: str, name: str, position: int) -> None:
    # The NFKC rule comes first: a name such as "x²" breaks both rules, and only this order puts the NFKC form
    # into the message, as component_paths.md, section 2.3.2, requires.
    if not unicodedata.is_normalized("NFKC", name):
        normalized = unicodedata.normalize("NFKC", name)
        raise _path_error("CP30", path, position, f"name {name!r} is not in NFKC form; NFKC form is {normalized!r}")
    if not name.isidentifier():
        # isidentifier() decides, as CP30 says. The scan only finds the first wrong character: by the grammar in
        # _continues_identifier(), the first character must be an identifier alone and each other character must
        # continue one, so the default 0 is never used.
        offset = next(
            (
                index
                for index, character in enumerate(name)
                if not (character.isidentifier() if index == 0 else _continues_identifier(character))
            ),
            0,
        )
        where = "start" if offset == 0 else "continue"
        raise _path_error(
            "CP30",
            path,
            position + offset,
            f"name {name!r} is not an identifier: {name[offset]!r} cannot {where} an identifier",
        )


def _validate_index(path: str, index: str, position: int) -> None:
    if not index:
        raise _path_error("CP30", path, position, "text in brackets is empty")
    for offset, character in enumerate(index):
        if character != "-" and not _continues_identifier(character):
            raise _path_error(
                "CP30",
                path,
                position + offset,
                f"character {character!r} is not valid in a text in brackets",
            )


def _parse_element(path: str, position: int) -> tuple[PathElement, int]:
    """Parse and check the element of ``path`` that starts at ``position``.

    Return the element and the position after it: the end of ``path``, or a character that the caller checks.
    """
    name_start = position
    while position < len(path) and path[position] not in ".[]:":
        position += 1
    name = path[name_start:position]
    if not name:
        raise _path_error("CP30", path, name_start, "element name is empty")
    _validate_name(path, name, name_start)

    indexes = []
    while position < len(path) and path[position] == "[":
        bracket_start = position
        position += 1
        index_start = position
        while position < len(path) and path[position] != "]":
            position += 1
        if position == len(path):
            raise _path_error("CP30", path, bracket_start, "bracket is not closed")
        index = path[index_start:position]
        _validate_index(path, index, index_start)
        indexes.append(index)
        position += 1

    call_number = None
    if position < len(path) and path[position] == ":":
        number_start = position + 1
        dot = path.find(".", number_start)
        call_end = len(path) if dot == -1 else dot
        number_text = path[number_start:call_end]
        if not number_text:
            raise _path_error("CP50", path, number_start, "call number is empty")
        for offset, character in enumerate(number_text):
            if character not in "0123456789":
                raise _path_error(
                    "CP60",
                    path,
                    number_start + offset,
                    f"character {character!r} is not an ASCII digit",
                )
        # int() refuses decimal strings longer than sys.get_int_max_str_digits(), a limit that is 0 (no limit) or
        # at least 640. Chunks of 9 digits stay below every limit, so a call number of any length converts
        # (component_paths.md, section 2.1.3, sets no upper limit).
        call_number = 0
        for chunk_start in range(0, len(number_text), 9):
            chunk = number_text[chunk_start : chunk_start + 9]
            call_number = call_number * 10 ** len(chunk) + int(chunk)
        # A call number runs to the next "." or to the end of the path, so only the call number of the last
        # element reaches the end (component_paths.md, section 2.3.1.3).
        if call_number == 0 and call_end == len(path):
            raise _path_error("CP60", path, number_start, "call number 0 is not valid on the last element")
        position = call_end

    return PathElement(name, tuple(indexes), call_number), position


def parse_component_path(text: str) -> ComponentPath:
    """Parse ``text`` and check it with the rules of component_paths.md, section 2.1 (CP30, CP50, CP60).

    The result keeps ``text`` unchanged as its ``text`` (CP20). The call number 0 is valid on each element except
    the last one (CP60).

    Raises ``ValueError`` at the first error that the checks find: whitespace anywhere in the path first, then the
    other rules from left to right. The message starts with the requirement ID of the broken rule and
    gives the path and the position that component_paths.md, section 2.3.2, defines: the first wrong character,
    or the start of the part for a rule on a whole part. For a name that is not in NFKC form, the message also
    gives the NFKC form.
    """
    if not text:
        raise _path_error("CP30", text, 0, "path is empty")
    # The rules of the parts also reject whitespace, but this check runs before them: a path with whitespace always
    # gets this clearer message, also when an earlier character breaks another rule. Leaving whitespace to the part
    # rules would also give names with NFKC-unstable spaces (for example U+00A0) the NFKC message.
    for position, character in enumerate(text):
        if character.isspace():
            raise _path_error("CP30", text, position, "whitespace is not permitted")
    if text[0] == ".":
        raise _path_error("CP30", text, 0, "path has a leading dot")

    elements = []
    position = 0
    while True:
        element, position = _parse_element(text, position)
        elements.append(element)
        if position == len(text):
            return ComponentPath(text, tuple(elements))
        if text[position] != ".":
            raise _path_error("CP30", text, position, f"unexpected character {text[position]!r}")
        if position == len(text) - 1:
            raise _path_error("CP30", text, position, "path has a trailing dot")
        position += 1
        if text[position] == ".":
            raise _path_error("CP30", text, position, "path has an empty element")
