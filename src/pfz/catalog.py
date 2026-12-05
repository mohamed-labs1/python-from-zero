"""The list of exercises and projects, read from the course/ folder."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from pfz import paths

MODULES: dict[str, str] = {
    "m29": "Your developer workstation",
    "m30": "Performance and concurrency",
    "m31": "HTTP and web APIs",
    "m32": "Databases and SQL",
    "m33": "Shipping software",
    "m34": "PyTorch fundamentals",
    "m35": "Convolutional networks and computer vision",
    "m36": "Transformers: build and train a GPT",
    "m37": "Working with large language models",
}

# Each project comes after the module named here.
PROJECT_AFTER = {"p10": "m33", "p11": "m35", "p12": "m37"}

# Checks that train neural networks get more time before pfz gives up on them.
SLOW = {"m34-e2": 600, "m35-e2": 600, "p11": 1200, "m36-e1": 300, "m36-e2": 300}


@dataclass(frozen=True)
class Item:
    id: str  # "m29-e1" or "p10"
    kind: str  # "exercise" or "project"
    module: str  # "m29", or the module a project follows
    n: int  # exercise number within its module, or the project number
    title: str
    starter: Path  # a file for exercises, a folder for projects
    work: Path  # where your copy lives
    solution: Path
    tests: tuple[Path, ...] = field(default=())

    @property
    def timeout(self) -> int:
        return SLOW.get(self.id, 180)

    def started(self) -> bool:
        return self.work.exists()

    def label(self) -> str:
        return f"{self.id}  {self.title}"


def _docstring_title(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    except SyntaxError:
        doc = ""
    first = doc.strip().splitlines()[0] if doc.strip() else path.stem
    return first.split(":", 1)[1].strip() if ":" in first else first


def _readme_title(folder: Path) -> str:
    readme = folder / "README.md"
    if readme.exists():
        for line in readme.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                return title.split(":", 1)[1].strip() if ":" in title else title
    return folder.name


@cache
def items() -> tuple[Item, ...]:
    root = paths.root()
    starters, solutions, tests = (
        root / "course" / "starters",
        root / "course" / "solutions",
        root / "course" / "tests",
    )
    found: list[Item] = []
    for mod in sorted(p for p in starters.iterdir() if re.fullmatch(r"m\d+", p.name)):
        for f in sorted(mod.glob("e*_*.py")):
            m = re.fullmatch(r"e(\d+)_\w+\.py", f.name)
            if not m:
                continue
            n = int(m.group(1))
            found.append(
                Item(
                    id=f"{mod.name}-e{n}",
                    kind="exercise",
                    module=mod.name,
                    n=n,
                    title=_docstring_title(f),
                    starter=f,
                    work=root / "exercises" / mod.name / f.name,
                    solution=solutions / mod.name / f.name,
                    tests=tuple(sorted((tests / mod.name).glob(f"test_e{n}_*.py"))),
                )
            )
    for proj in sorted(p for p in starters.iterdir() if re.fullmatch(r"p\d+", p.name)):
        found.append(
            Item(
                id=proj.name,
                kind="project",
                module=PROJECT_AFTER.get(proj.name, ""),
                n=int(proj.name[1:]),
                title=_readme_title(proj),
                starter=proj,
                work=root / "projects" / proj.name,
                solution=solutions / proj.name,
                tests=tuple(sorted((tests / proj.name).glob("test_*.py"))),
            )
        )
    order = list(MODULES)

    def key(it: Item) -> tuple[int, int, int]:
        pos = order.index(it.module) if it.module in order else len(order)
        return (pos, 1 if it.kind == "project" else 0, it.n)

    return tuple(sorted(found, key=key))


def normalise(text: str) -> str:
    """Accept m29-e1, M29-E1, m29e1, 29.1, p10, P10, project-10 and project10."""
    t = text.strip().lower().replace("_", "-")
    if m := re.fullmatch(r"m?(\d+)(?:-?e|[-.])(\d+)", t):
        return f"m{int(m.group(1))}-e{int(m.group(2))}"
    if m := re.fullmatch(r"(?:p|project-?)(\d+)", t):
        return f"p{int(m.group(1))}"
    if m := re.fullmatch(r"m?(\d+)", t):
        return f"m{int(m.group(1))}"
    return t


def find(text: str) -> list[Item]:
    """Items for an id, a module (m29), 'all', or a path inside exercises/ or projects/."""
    everything = items()
    if text.strip().lower() == "all":
        return list(everything)
    p = Path(text)
    if p.suffix == ".py" or p.exists():
        full = p.resolve()
        for it in everything:
            if full == it.work.resolve() or it.work.resolve() in full.parents:
                return [it]
            if full == it.starter.resolve() or full in [t.resolve() for t in it.tests]:
                return [it]
    key = normalise(text)
    exact = [it for it in everything if it.id == key]
    if exact:
        return exact
    return [it for it in everything if it.kind == "exercise" and it.module == key]


def by_id(item_id: str) -> Item | None:
    return next((it for it in items() if it.id == item_id), None)


def item_for_test(path: Path) -> Item | None:
    full = path.resolve()
    return next((it for it in items() if full in [t.resolve() for t in it.tests]), None)
