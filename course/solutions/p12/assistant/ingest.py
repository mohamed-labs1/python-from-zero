"""Split the course's lessons into passages that can be searched and quoted."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Passage:
    source: str  # the lesson it came from, such as "m31-l2"
    heading: str  # the heading it sits under
    text: str


def _blocks(body: str) -> list[str]:
    """Paragraphs separated by blank lines, keeping each fenced code block in one piece."""
    blocks, current, in_code = [], [], False
    for line in body.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _pack(parts: list[str], max_chars: int, joiner: str) -> list[str]:
    """Join parts into as few strings as possible, each at most max_chars long."""
    out, current = [], ""
    for part in parts:
        candidate = part if not current else current + joiner + part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = part
    if current:
        out.append(current)
    return out


def _split_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    lines = []
    for line in block.split("\n"):
        if len(line) <= max_chars:
            lines.append(line)
        else:  # a very long line: break it between words
            words = [w[:max_chars] for w in line.split(" ")]
            lines.extend(_pack(words, max_chars, " "))
    return _pack(lines, max_chars, "\n")


def split_markdown(text: str, source: str, max_chars: int = 1200) -> list[Passage]:
    sections: list[tuple[str, list[str]]] = []
    heading, lines, in_code = "", [], False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            sections.append((heading, lines))
            heading, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    sections.append((heading, lines))

    passages = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        pieces = [p for block in _blocks(body) for p in _split_block(block, max_chars)]
        for chunk in _pack(pieces, max_chars, "\n\n"):
            passages.append(Passage(source, heading or source, chunk))
    return passages


def default_lessons_dir() -> Path:
    if os.environ.get("LESSONS_DIR"):
        return Path(os.environ["LESSONS_DIR"])
    for parent in Path(__file__).resolve().parents:
        if (parent / "course" / "lessons").is_dir():
            return parent / "course" / "lessons"
    return Path("lessons")


def load_course(folder: str | Path | None = None) -> list[Passage]:
    folder = Path(folder) if folder else default_lessons_dir()
    passages = []
    for path in sorted(folder.glob("*.md")):
        passages.extend(split_markdown(path.read_text(encoding="utf-8"), path.stem))
    return passages
