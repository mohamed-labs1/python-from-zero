"""Reference solution for m29-e1: Settings from a TOML file."""

import tomllib
from pathlib import Path

DEFAULTS = {"name": "app", "port": 8000, "debug": False, "data_dir": "data"}


def load_settings(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "rb") as f:
        found = tomllib.load(f)

    unknown = sorted(set(found) - set(DEFAULTS))
    if unknown:
        raise ValueError("unknown settings: " + ", ".join(unknown))

    settings = {**DEFAULTS, **found}  # a new dict: DEFAULTS is never changed

    port = settings["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be a whole number from 1 to 65535, not {port!r}")
    if not isinstance(settings["debug"], bool):
        raise ValueError(f"debug must be true or false, not {settings['debug']!r}")

    data_dir = Path(settings["data_dir"])
    if not data_dir.is_absolute():
        data_dir = path.parent / data_dir
    settings["data_dir"] = data_dir
    return settings
