"""pfz: the command-line companion for Python from Zero, Part 4.

uv run pfz doctor            check your computer is ready
uv run pfz next              what to do next
uv run pfz start m29-e1      copy an exercise's starter file into exercises/ and open it
uv run pfz check m29-e1      run its checks and save your progress
uv run pfz status            your progress in every module
uv run pfz report --copy     copy your results for the course website
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from pfz import __version__, catalog, checker, paths, results


def _ascii_safe() -> None:
    # Old Windows consoles can't print every character; never crash because of it.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(paths.root()))
    except ValueError:
        return str(p)


def _pick(text: str | None) -> list[catalog.Item]:
    if not text:
        it = checker.last_changed()
        if it is None:
            raise SystemExit("Nothing started yet. Begin with:  uv run pfz next")
        print(f"(checking {it.id}, the work you changed most recently)")
        return [it]
    found = catalog.find(text)
    if not found:
        known = ", ".join(i.id for i in catalog.items())
        raise SystemExit(f"pfz: I don't know {text!r}. Try one of: {known}")
    return found


def _open_in_editor(path: Path) -> None:
    code = shutil.which("code")
    if code and sys.stdout.isatty() and not os.environ.get("CI"):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run([code, str(path)], timeout=20, check=False)


# ---------- commands ----------


def cmd_doctor(args: argparse.Namespace) -> int:
    from pfz import doctor  # noqa: PLC0415

    return doctor.main()


def cmd_start(args: argparse.Namespace) -> int:
    for it in _pick(args.item):
        if it.work.exists():
            print(f"{it.id} is already started: {_rel(it.work)}")
            print(f"  (to start over: uv run pfz reset {it.id})")
        elif it.kind == "exercise":
            it.work.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(it.starter, it.work)
            print(f"Started {it.id}: {it.title}")
            print(f"  Your file:   {_rel(it.work)}")
            print(f"  Check it:    uv run pfz check {it.id}")
        else:
            shutil.copytree(it.starter, it.work, ignore=shutil.ignore_patterns("__pycache__"))
            print(f"Started project {it.id[1:]}: {it.title}")
            print(f"  Your folder: {_rel(it.work)}  (read its README.md first)")
            print(f"  Check it:    uv run pfz check {it.id}")
        if not args.no_open:
            _open_in_editor(it.work / "README.md" if it.kind == "project" else it.work)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    chosen = _pick(args.item)
    many = len(chosen) > 1
    data = results.load()
    outcomes = []
    for it in chosen:
        if many and not it.started():
            continue
        o = checker.run(it, verbose=args.verbose, here=args.here and not many)
        outcomes.append(o)
        checker.show(o, verbose=args.verbose, quiet=many and not args.verbose)
        previous = data["items"].get(it.id, {})
        before = previous.get("status")
        if o.status != "not-started":
            # Once an item has passed it stays done on the website, even if you break it later.
            first_passed = previous.get("first_passed") or (
                results.now() if o.status == "passed" else ""
            )
            data["items"][it.id] = {
                "status": o.status,
                "passed": o.passed,
                "total": o.total,
                "when": results.now(),
                "sha": results.tests_sha(it.tests),
                "first_passed": first_passed,
                "checks": [{"name": c.name, "ok": c.ok} for c in o.checks if not c.skipped],
            }
            if o.status == "passed" and before != "passed" and not many:
                print(
                    "\n  Well done! Progress saved. To record it on the course website:"
                    "  uv run pfz report --copy"
                )
    results.save(data)
    if many:
        _summary(outcomes, chosen)
    if args.ci:
        _github_summary(outcomes)
    failed = [o for o in outcomes if o.status not in ("passed", "not-started")]
    return 1 if failed and (args.ci or not many) else 0


def _summary(outcomes: list[checker.Outcome], chosen: list[catalog.Item]) -> None:
    done = sum(o.status == "passed" for o in outcomes)
    not_started = len(chosen) - len(outcomes)
    print(f"\n{done} passed, {len(outcomes) - done} not passing yet, {not_started} not started.")


def _github_summary(outcomes: list[checker.Outcome]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    rows = ["| Item | Title | Checks | Status |", "|---|---|---|---|"]
    for o in outcomes:
        mark = {"passed": "passed", "failed": "failing"}.get(o.status, o.status)
        rows.append(f"| {o.item.id} | {o.item.title} | {o.passed}/{o.total} | {mark} |")
    with open(path, "a", encoding="utf-8") as f:
        f.write("## Python from Zero: your checks\n\n" + "\n".join(rows) + "\n")


def cmd_status(args: argparse.Namespace) -> int:
    data = results.load()["items"]
    total = done = 0
    for mod, title in catalog.MODULES.items():
        print(f"\nModule {mod[1:]}: {title}")
        for it in catalog.items():
            if it.module != mod:
                continue
            total += 1
            rec = data.get(it.id)
            if rec and rec["status"] == "passed":
                mark, note = "[done]", f"{rec['passed']}/{rec['total']} checks"
                done += 1
            elif rec:
                mark, note = "[ .. ]", f"{rec['passed']}/{rec['total']} checks pass"
            elif it.started():
                mark, note = "[ .. ]", "started, not checked yet"
            else:
                mark, note = "[    ]", ""
            name = f"Project {it.n}: {it.title}" if it.kind == "project" else f"{it.id}  {it.title}"
            print(f"  {mark} {name}" + (f"  ({note})" if note else ""))
    print(f"\n{done} of {total} exercises and projects done.")
    return 0


def cmd_next(args: argparse.Namespace) -> int:
    data = results.load()["items"]
    for it in catalog.items():
        if data.get(it.id, {}).get("status") != "passed":
            where = (
                f"Module {it.module[1:]}"
                if it.kind == "exercise"
                else f"Project {it.n} (after Module {it.module[1:]})"
            )
            print(f"Next: {it.id}  {it.title}  ({where})")
            if it.kind == "exercise":
                print(f"  1. Read the lessons for Module {it.module[1:]} on the course website.")
            else:
                print(f"  1. Read the brief: course/starters/{it.id}/README.md")
            if it.started():
                print(f"  2. Keep working on {_rel(it.work)}")
            else:
                print(f"  2. uv run pfz start {it.id}")
            print(f"  3. uv run pfz check {it.id}")
            return 0
    print("Everything is done. Congratulations! Take the Part 4 exam on the course website.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data = results.load()
    if not data["items"]:
        print("No results yet. Check an exercise first, e.g.  uv run pfz check m29-e1")
        return 1
    text = results.compact(data)
    if args.copy and _copy(text):
        print("Your results are on the clipboard.")
    else:
        print(text)
        print()
    print("On the course website, open Part 4 > Import results, then paste (Ctrl+V).")
    print(f"Or choose the file: {paths.results_file()}")
    return 0


def _copy(text: str) -> bool:
    candidates = [["clip"], ["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"]]
    for cmd in candidates:
        exe = shutil.which(cmd[0])
        if exe:
            try:
                subprocess.run([exe, *cmd[1:]], input=text, text=True, check=True, timeout=10)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def cmd_solution(args: argparse.Namespace) -> int:
    for it in _pick(args.item):
        rec = results.load()["items"].get(it.id)
        if rec is None and not args.force:
            print(
                f"You haven't checked {it.id} yet. Have a real go first: struggling is how it sticks."
            )
            print(f"If you're truly stuck, run:  uv run pfz solution {it.id} --force")
            return 1
        if it.kind == "exercise":
            print(f"# Reference solution for {it.id}: {it.title}\n# ({_rel(it.solution)})\n")
            print(it.solution.read_text(encoding="utf-8"))
        else:
            print(f"Reference solution for project {it.n}: {_rel(it.solution)}")
            for f in sorted(it.solution.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    print(f"  {_rel(f)}")
        print(
            "Read it, close it, then rewrite your version from memory. That's what makes it stick."
        )
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    for it in _pick(args.item):
        if not it.work.exists():
            print(f"{it.id} isn't started, so there's nothing to reset.")
            continue
        if not args.yes:
            answer = input(f"Reset {it.id}? Your current work is kept as a backup. Type yes: ")
            if answer.strip().lower() != "yes":
                print("Nothing changed.")
                continue
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = it.work.with_name(f"{it.work.stem}.backup-{stamp}{it.work.suffix}")
        it.work.rename(backup)
        if it.kind == "exercise":
            shutil.copyfile(it.starter, it.work)
        else:
            shutil.copytree(it.starter, it.work, ignore=shutil.ignore_patterns("__pycache__"))
        print(f"Reset {it.id}. Your old work is in {_rel(backup)}")
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    from pfz import data  # noqa: PLC0415

    what = args.what
    if what in ("fashion", "all"):
        print("Fashion-MNIST (about 30 MB):")
        data.download_fashion()
        images, labels = data.load_fashion_mnist("train")
        print(f"  ready: {len(images):,} training images in {_rel(data.fashion_dir())}")
    if what in ("corpus", "all"):
        print("Text corpus from your Python's standard library:")
        data.build_corpus(max_mb=args.mb)
    if what == "status":
        X, _ = data.load_digits()
        print(f"digits:        bundled ({len(X)} images)")
        ok = all((data.fashion_dir() / n).exists() for n in data._FASHION)
        print(
            f"fashion-mnist: {'downloaded' if ok else 'not downloaded (uv run pfz data fashion)'}"
        )
        c = data.corpus_file()
        print(
            f"corpus:        {f'{c.stat().st_size / 1e6:.1f} MB' if c.exists() else 'not built (uv run pfz data corpus)'}"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """For course maintainers: every solution must pass, and every starter must not."""
    chosen = _pick(args.item or "all")
    problems = 0
    for it in chosen:
        sol = checker.run(it, target="solutions")
        start = checker.run(it, target="starters")
        good = sol.status == "passed" and start.status == "failed"
        problems += not good
        print(
            f"{'ok  ' if good else 'BAD '} {it.id:7} solution {sol.status} {sol.passed}/{sol.total}"
            f" ({sol.seconds:.1f} s), starter {start.status} {start.passed}/{start.total}"
        )
        if not good and args.verbose:
            checker.show(sol, verbose=True)
            checker.show(start)
    print(f"\n{len(chosen) - problems} of {len(chosen)} items verified.")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pfz", description="Python from Zero, Part 4: your companion tool."
    )
    p.add_argument("--version", action="version", version=f"pfz {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser("doctor", help="check that your computer is ready")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("next", help="show what to do next")
    s.set_defaults(func=cmd_next)

    s = sub.add_parser("status", aliases=["list"], help="show your progress in every module")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser(
        "start", help="copy the starter for an exercise or project into your workspace"
    )
    s.add_argument("item", help="e.g. m29-e1 or p10")
    s.add_argument("--no-open", action="store_true", help="don't open the file in VS Code")
    s.set_defaults(func=cmd_start)

    s = sub.add_parser("check", help="run the checks for an exercise, a project, a module or all")
    s.add_argument(
        "item",
        nargs="?",
        help="e.g. m29-e1, p10, m29, all, or a file path (default: what you changed last)",
    )
    s.add_argument("-v", "--verbose", action="store_true", help="show every detail from pytest")
    s.add_argument(
        "--ci", action="store_true", help="for GitHub Actions: fail if anything started fails"
    )
    s.add_argument(
        "--here",
        action="store_true",
        help="run inside this process, so the VS Code debugger stops at your breakpoints",
    )
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("report", help="print your results for the course website")
    s.add_argument("--copy", action="store_true", help="copy them to the clipboard instead")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("solution", help="show the reference solution (after you've tried)")
    s.add_argument("item")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_solution)

    s = sub.add_parser("reset", help="start an exercise or project again (keeps a backup)")
    s.add_argument("item")
    s.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    s.set_defaults(func=cmd_reset)

    s = sub.add_parser("data", help="download or build the datasets")
    s.add_argument(
        "what", choices=["fashion", "corpus", "all", "status"], nargs="?", default="status"
    )
    s.add_argument("--mb", type=float, default=8.0, help="corpus size in megabytes (default 8)")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("verify", help="check the reference solutions (for course maintainers)")
    s.add_argument("item", nargs="?")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    _ascii_safe()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
