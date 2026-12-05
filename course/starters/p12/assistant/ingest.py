"""Split the course's lessons into passages that can be searched and quoted."""

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    source: str  # the lesson it came from, such as "m31-l2"
    heading: str  # the heading it sits under
    text: str


def split_markdown(text: str, source: str, max_chars: int = 1200) -> list[Passage]:
    raise NotImplementedError("write split_markdown")


def default_lessons_dir() -> Path:
    if os.environ.get("LESSONS_DIR"):
        return Path(os.environ["LESSONS_DIR"])
    for parent in Path(__file__).resolve().parents:
        if (parent / "course" / "lessons").is_dir():
            return parent / "course" / "lessons"
    return Path("lessons")


def load_course(folder: str | Path | None = None) -> list[Passage]:
    raise NotImplementedError("write load_course")
