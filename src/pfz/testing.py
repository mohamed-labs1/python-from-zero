"""Helpers the course's tests use to import your code.

Tests call load("m29.e1_settings"), which imports exercises/m29/e1_settings.py. pfz can
point the same tests at the reference solutions or the starters instead (PFZ_TARGET), which
is how the course checks that every solution passes and every starter still has work to do.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from pfz import paths

_BASES = {"work": "exercises", "solutions": "course.solutions", "starters": "course.starters"}
_PROJECT_DIRS = {"work": "projects", "solutions": "course/solutions", "starters": "course/starters"}


def target() -> str:
    t = os.environ.get("PFZ_TARGET", "work")
    if t not in _BASES:
        raise RuntimeError(f"PFZ_TARGET must be one of {sorted(_BASES)}, not {t!r}")
    return t


def _not_started(item_id: str) -> None:
    pytest.skip(f"Not started yet. Run:  uv run pfz start {item_id}", allow_module_level=True)


def load(modpath: str) -> ModuleType:
    """Import an exercise file, e.g. load("m29.e1_settings")."""
    base = _BASES[target()]
    name = f"{base}.{modpath}"
    module_part, file_part = modpath.split(".", 1)
    item_id = f"{module_part}-{file_part.split('_', 1)[0]}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        # Only "your file doesn't exist yet" counts as not started. Any other missing
        # module is a real error in your code, so pytest should show it.
        prefixes = {name.rsplit(".", i)[0] for i in range(name.count(".") + 1)}
        if e.name in prefixes:
            _not_started(item_id)
        raise


def project_dir(project: str) -> Path:
    """The folder of a project, e.g. project_dir("p10") is projects/p10."""
    return paths.root() / _PROJECT_DIRS[target()] / project


def load_project(project: str, module: str) -> ModuleType:
    """Import a module from a project folder, e.g. load_project("p10", "shortener.app")."""
    folder = project_dir(project)
    if not folder.is_dir():
        _not_started(project)
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return importlib.import_module(module)
