"""Your progress file, pfz-results.json, which the course website imports."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pfz import paths

FORMAT = "pfz-results"


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tests_sha(files: tuple[Path, ...] | list[Path]) -> str:
    """A short fingerprint of an item's test files, so the website can tell if they were edited."""
    h = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.name):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def load() -> dict[str, Any]:
    f = paths.results_file()
    if f.exists():
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("format") == FORMAT:
                return data
        except (ValueError, OSError):
            pass
    return {"format": FORMAT, "version": 1, "course": "python-from-zero", "part": 4, "items": {}}


def save(data: dict[str, Any]) -> None:
    data["updated"] = now()
    data["env"] = environment()
    paths.results_file().write_text(
        json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version(), "os": platform.system()}
    try:
        import torch  # noqa: PLC0415  (imported here because it is slow and optional)

        env["torch"] = torch.__version__.split("+")[0]
        env["cuda"] = bool(torch.cuda.is_available())
        if env["cuda"]:
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # torch missing or broken: the report still works
        pass
    return env


def compact(data: dict[str, Any]) -> str:
    """One line of JSON to paste into the course website."""
    slim = {
        "format": FORMAT,
        "version": 1,
        "part": 4,
        "updated": data.get("updated", now()),
        "env": data.get("env", {}),
        "items": {
            k: {
                "status": v["status"],
                "passed": v["passed"],
                "total": v["total"],
                "when": v["when"],
                "sha": v.get("sha", ""),
                "first_passed": v.get("first_passed", ""),
            }
            for k, v in sorted(data.get("items", {}).items())
        },
    }
    return json.dumps(slim, separators=(",", ":"), ensure_ascii=True)
