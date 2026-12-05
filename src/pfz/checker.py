"""Runs the course's checks (pytest) on your code and explains the results in plain English."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pfz import paths
from pfz.catalog import Item


@dataclass
class Check:
    name: str
    ok: bool
    skipped: bool = False
    message: str = ""


@dataclass
class Outcome:
    item: Item
    status: str  # passed, failed, error, timeout or not-started
    checks: list[Check] = field(default_factory=list)
    error: str = ""
    output: str = ""
    seconds: float = 0.0

    @property
    def passed(self) -> int:
        return sum(c.ok for c in self.checks)

    @property
    def total(self) -> int:
        return sum(not c.skipped for c in self.checks)


def pretty(nodeid: str) -> str:
    """test_port_must_be_a_number[abc] becomes 'port must be a number (abc)'."""
    name = nodeid.split("::")[-1]
    m = re.fullmatch(r"(?:test_)?(\w+?)(?:\[(.*)\])?", name)
    if not m:
        return name
    words = m.group(1).replace("_", " ")
    return f"{words} ({m.group(2)})" if m.group(2) else words


def _useful_error(text: str) -> str:
    """Keep the lines of a collection error that help: where it happened and what it was."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    keep = [
        ln
        for ln in lines
        if ln.lstrip().startswith(("E ", "File ", "exercises", "projects"))
        or re.search(r"(Error|Exception)\b", ln)
    ]
    keep = keep or lines
    out = []
    for ln in keep[-12:]:
        ln = ln.strip()
        out.append(ln[2:].strip() if ln.startswith("E ") else ln)
    return "\n".join(out)


def _run_here(item: Item, target: str, record: Path, args: list[str]) -> str:
    """Run pytest inside this process, so a debugger attached to pfz stops at your breakpoints."""
    import pytest  # noqa: PLC0415

    os.environ.update(PFZ_RUN_RECORD=str(record), PFZ_TARGET=target)
    os.chdir(paths.root())
    pytest.main(args)
    return ""


def run(item: Item, target: str = "work", verbose: bool = False, here: bool = False) -> Outcome:
    """Run one item's tests in a fresh Python process and collect what happened."""
    if target == "work" and not item.started():
        return Outcome(item, "not-started")
    if not item.tests:
        return Outcome(
            item, "error", error=f"No tests found for {item.id}. Is your course folder complete?"
        )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / "record.json"
        args = [
            *(str(t) for t in item.tests),
            "-p",
            "no:cacheprovider",
            "--no-header",
            "--tb=short",
            "-v" if verbose else "-q",
        ]
        if here:
            output = _run_here(item, target, record, args)
        else:
            env = dict(
                os.environ,
                PFZ_RUN_RECORD=str(record),
                PFZ_TARGET=target,
                PYTHONIOENCODING="utf-8",
                PFZ_ROOT=str(paths.root()),
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", *args],
                    cwd=paths.root(),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=item.timeout,
                )
            except subprocess.TimeoutExpired:
                return Outcome(
                    item,
                    "timeout",
                    seconds=time.perf_counter() - start,
                    error=(
                        f"The checks were still running after {item.timeout} seconds, so pfz stopped them. "
                        "Look for a loop that never ends, or code that waits for input()."
                    ),
                )
            output = (proc.stdout or "") + (proc.stderr or "")
        data: dict[str, Any] | None = None
        if record.exists():
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
            except ValueError:
                data = None
    seconds = time.perf_counter() - start
    if data is None:
        return Outcome(
            item,
            "error",
            output=output,
            seconds=seconds,
            error="pytest did not run. Its output:\n" + output[-2000:],
        )
    if data["collect_errors"]:
        return Outcome(
            item,
            "error",
            output=output,
            seconds=seconds,
            error=_useful_error(data["collect_errors"][0]["message"]),
        )
    checks = [
        Check(
            pretty(t["nodeid"]), t["outcome"] == "passed", t["outcome"] == "skipped", t["message"]
        )
        for t in data["tests"]
    ]
    if not checks:
        return Outcome(item, "error", output=output, seconds=seconds, error="No checks ran.")
    if all(c.skipped for c in checks):
        reason = checks[0].message or "skipped"
        status = "not-started" if "Not started" in reason else "error"
        return Outcome(item, status, checks, error=reason, output=output, seconds=seconds)
    status = "passed" if all(c.ok or c.skipped for c in checks) else "failed"
    return Outcome(item, status, checks, output=output, seconds=seconds)


def show(o: Outcome, verbose: bool = False, quiet: bool = False) -> None:
    """Print an outcome the way a patient teaching assistant would."""
    it = o.item
    print(f"\n{it.id}  {it.title}")
    if o.status == "not-started":
        print(f"  Not started yet. Run:  uv run pfz start {it.id}")
        return
    if o.status in ("error", "timeout"):
        print("  Your code could not be checked:")
        for line in o.error.splitlines():
            print(f"    {line}")
        if verbose and o.output:
            print(o.output)
        return
    if not quiet or o.status != "passed":
        shown_failures = 0
        for c in o.checks:
            if c.skipped:
                print(f"  [SKIP] {c.name}: {c.message}")
            elif c.ok:
                if not quiet:
                    print(f"  [PASS] {c.name}")
            else:
                print(f"  [FAIL] {c.name}")
                # Show the details of the first few failures; the rest would be noise.
                if shown_failures < 3 or verbose:
                    for line in c.message.splitlines()[:6]:
                        print(f"         {line}")
                shown_failures += 1
    if o.status == "passed":
        print(f"  All {o.total} checks pass. ({o.seconds:.1f} s)")
    else:
        print(
            f"  {o.passed} of {o.total} checks pass. Fix the first failure, then run the checks again."
        )
    if verbose and o.output:
        print("\n--- pytest's own output ---")
        print(o.output)


def last_changed() -> Item | None:
    """The exercise or project whose files you changed most recently."""
    from pfz.catalog import items  # noqa: PLC0415

    best: tuple[float, Item] | None = None
    for it in items():
        if not it.work.exists():
            continue
        files = [it.work] if it.work.is_file() else [p for p in it.work.rglob("*") if p.is_file()]
        files = [f for f in files if "__pycache__" not in f.parts]
        if files:
            newest = max(f.stat().st_mtime for f in files)
            if best is None or newest > best[0]:
                best = (newest, it)
    return best[1] if best else None
