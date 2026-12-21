"""Check the facts directory without importing or running any experiment code."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_page(path: Path) -> str:
    """Check the local navigation links in a controlled index or topic page."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("# "):
        raise ValueError(f"{path}: missing page title")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if "://" in target:
            continue
        if not (path.parent / target.partition("#")[0]).exists():
            raise ValueError(f"{path}: broken link to {target}")
    return text


def check_names(label: str, actual: list[str], expected: set[str]) -> None:
    """Require a one-to-one correspondence, including across topic boundaries."""
    seen = set()
    for name in actual:
        if name in seen:
            raise ValueError(f"{label}: duplicate {name}")
        seen.add(name)
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ValueError(f"{label}: missing {missing}, unexpected {extra}")


def topic_entries(path: Path) -> list[str]:
    """Read the filename, summary and numbered implications of each finding."""
    sections = read_page(path).split("\n## ")[1:]
    names = []
    for section in sections:
        parts = section.strip().split("\n\n")
        name = parts[0]
        if len(parts) != 3 or not parts[1].strip() or "\n" in parts[1]:
            raise ValueError(f"{path}: expected a summary and numbered list for {name}")
        for i, line in enumerate(parts[2].splitlines(), 1):
            number, _, implication = line.partition(". ")
            if number != str(i) or not implication.strip():
                raise ValueError(f"{path}: invalid implication {i} for {name}")
        names.append(name)
    if not names:
        raise ValueError(f"{path}: no fact sections")
    return names


def check_index() -> None:
    """Match each description to one cue and a section on the linked topic page."""
    files = {p.name for p in ROOT.glob("*.md") if p.is_file()}
    appendices = {name for name in files if name.endswith("_code.md")}
    facts = files - appendices - {"index.md", "_rules.md"}
    for name in appendices:
        if name.removesuffix("_code.md") + ".md" not in facts:
            raise ValueError(f"{name}: no corresponding fact file")
    for name in sorted(facts):
        text = (ROOT / name).read_text(encoding="utf-8")
        links = set(re.findall(r"\]\(([^/()\s]+_code\.md)\)", text))
        if missing := links - appendices:
            raise ValueError(f"{name}: missing appendices {sorted(missing)}")
        own = name.removesuffix(".md") + "_code.md"
        if own in appendices and own not in links:
            raise ValueError(f"{name}: missing link to {own}")

    groups = read_page(ROOT / "index.md").split("\n## ")
    if len(groups) == 1 or "\n- " in groups[0]:
        raise ValueError("index.md: expected cues under topic headings")
    pages = []
    entries = []
    for group in groups[1:]:
        title, *lines = group.strip().splitlines()
        match = re.fullmatch(r"\[([\w-]+)\]\(topics/\1\.md\) — \S.*", title)
        if not match:
            raise ValueError(f"index.md: invalid topic heading {title!r}")
        page = ROOT / "topics" / (match[1] + ".md")
        pages.append(page.name)
        cues = []
        for line in lines:
            if not line.strip():
                continue
            cue = re.fullmatch(r"- (\S+\.md) — \S.*", line)
            if not cue:
                raise ValueError(f"index.md: invalid cue {line!r}")
            cues.append(cue[1])
        check_names(page.name, topic_entries(page), set(cues))
        entries.extend(cues)

    check_names("index.md topics", pages, {p.name for p in (ROOT / "topics").glob("*.md")})
    check_names("index.md facts", entries, facts)
    print(f"OK: {len(facts)} facts, {len(pages)} topics, {len(appendices)} appendices")


if __name__ == "__main__":
    try:
        check_index()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
