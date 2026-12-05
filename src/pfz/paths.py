"""Where things live in the course repository."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path


def _looks_like_root(p: Path) -> bool:
    return (p / "course" / "starters").is_dir() and (p / "pyproject.toml").is_file()


@cache
def root() -> Path:
    """The repository root: the folder that holds pyproject.toml and course/."""
    env = os.environ.get("PFZ_ROOT")
    if env and _looks_like_root(Path(env)):
        return Path(env).resolve()
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if _looks_like_root(p):
            return p
    # Installed in editable mode from src/pfz, so the root is two levels up.
    p = Path(__file__).resolve().parents[2]
    if _looks_like_root(p):
        return p
    raise SystemExit(
        "pfz: can't find the course folder. Open a terminal in your python-from-zero folder "
        "(the one with pyproject.toml in it) and try again."
    )


def course() -> Path:
    return root() / "course"


def results_file() -> Path:
    return root() / "pfz-results.json"


def data_dir() -> Path:
    return root() / "data"


def downloads() -> Path:
    return data_dir() / "downloads"
