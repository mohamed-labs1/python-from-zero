"""A small pytest plugin. When pfz runs pytest, this records each check's outcome to a file.

pytest loads it for every run (see addopts in pyproject.toml), but it only records
when pfz sets the PFZ_RUN_RECORD environment variable, so running pytest yourself,
or from VS Code's Testing panel, never changes your progress file.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pytest


def _short(text: str, lines: int = 6) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text or "").strip()
    out = text.splitlines()[:lines]
    return "\n".join(line[:300] for line in out)


def _message(report: pytest.TestReport | pytest.CollectReport) -> str:
    longrepr = report.longrepr
    if longrepr is None:
        return ""
    if isinstance(longrepr, tuple):  # a skip: (file, line, reason)
        return str(longrepr[2]).removeprefix("Skipped: ")
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None and getattr(crash, "message", ""):
        return _short(crash.message)
    return _short(str(longrepr), 12)


class Recorder:
    def __init__(self, path: str) -> None:
        self.path = path
        self.tests: dict[str, dict[str, Any]] = {}
        self.collect_errors: list[dict[str, str]] = []

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.collect_errors.append(
                {"nodeid": report.nodeid, "message": _short(report.longreprtext, 25)}
            )
        elif report.skipped:  # a whole file skipped, e.g. an exercise you haven't started
            self.tests[report.nodeid] = {
                "nodeid": report.nodeid,
                "outcome": "skipped",
                "message": _message(report),
                "seconds": 0,
            }

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        rec = self.tests.setdefault(
            report.nodeid,
            {"nodeid": report.nodeid, "outcome": "passed", "message": "", "seconds": 0},
        )
        rec["seconds"] = round(rec["seconds"] + report.duration, 3)
        if report.outcome == "passed" and report.when != "call":
            return  # setup and teardown passing tells us nothing new
        if rec["outcome"] != "failed":  # keep the first failure's message
            rec["outcome"] = report.outcome
            rec["message"] = _message(report) if report.outcome != "passed" else ""

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        data = {
            "tests": list(self.tests.values()),
            "collect_errors": self.collect_errors,
            "exitstatus": int(exitstatus),
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f)


def pytest_configure(config: pytest.Config) -> None:
    path = os.environ.get("PFZ_RUN_RECORD")
    if path:
        config.pluginmanager.register(Recorder(path), "pfz-recorder")
