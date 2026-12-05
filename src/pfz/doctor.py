"""pfz doctor: checks that your computer is ready for Part 4, and says how to fix what isn't."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pfz import paths

OK, WARN, FAIL, INFO = "[ OK ]", "[WARN]", "[FAIL]", "[ -- ]"
MIN_DRIVER = 580  # CUDA 13 needs an NVIDIA driver from the 580 series or newer


def _run(cmd: list[str], timeout: float = 15) -> tuple[int, str]:
    exe = shutil.which(cmd[0])
    if exe is None:
        return 127, ""
    try:
        p = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def line(self, mark: str, what: str, detail: str = "", fix: str = "") -> None:
        print(f"{mark} {what}" + (f": {detail}" if detail else ""))
        for f in fix.splitlines():
            print(f"       {f}")
        if mark == FAIL:
            self.failures += 1

    def section(self, title: str) -> None:
        print(f"\n{title}")


def check_python(r: Report) -> None:
    v = sys.version_info
    ver = platform.python_version()
    if (v.major, v.minor) >= (3, 12):
        r.line(OK, "Python", f"{ver} ({platform.system()} {platform.machine()})")
    else:
        r.line(FAIL, "Python", f"{ver} is too old", "Part 4 needs Python 3.12. Run:  uv sync")
    venv = paths.root() / ".venv"
    if venv.exists() and Path(sys.prefix).resolve() == venv.resolve():
        r.line(OK, "Project environment", ".venv is active")
    else:
        r.line(
            WARN,
            "Project environment",
            f"this Python is {sys.prefix}",
            "Run commands through uv so they use the project's packages:\n  uv run pfz doctor",
        )
    code, out = _run(["uv", "--version"])
    if code == 0:
        r.line(OK, "uv", out.split()[1] if len(out.split()) > 1 else out)
    else:
        r.line(
            FAIL,
            "uv",
            "not found",
            'Install it (PowerShell):\n  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"',
        )


def check_git(r: Report) -> None:
    code, out = _run(["git", "--version"])
    if code != 0:
        r.line(
            FAIL, "Git", "not found", "Install it (PowerShell):\n  winget install --id Git.Git -e"
        )
        return
    r.line(OK, "Git", out.removeprefix("git version "))
    _, name = _run(["git", "config", "user.name"])
    _, email = _run(["git", "config", "user.email"])
    if name and email:
        r.line(OK, "Git identity", f"commits will be signed {name}")
    else:
        r.line(
            WARN,
            "Git identity",
            "not set",
            'git config --global user.name "Your Name"\n'
            'git config --global user.email "you@users.noreply.github.com"',
        )
    code, remote = _run(["git", "-C", str(paths.root()), "remote", "get-url", "origin"])
    if code == 0:
        r.line(OK, "GitHub remote", remote)
    else:
        r.line(INFO, "GitHub remote", "none yet (Module 29, Lesson 2 shows how to add one)")
    if shutil.which("code"):
        r.line(OK, "VS Code", "the code command is available")
    else:
        r.line(
            WARN,
            "VS Code",
            "the code command was not found",
            "Install VS Code (winget install Microsoft.VisualStudioCode), then open a new terminal.",
        )


def _driver_major(version: str) -> int:
    m = re.match(r"(\d+)", version)
    return int(m.group(1)) if m else 0


def check_gpu(r: Report) -> None:
    code, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    has_nvidia = code == 0 and out
    if has_nvidia:
        name, driver, mem = [s.strip() for s in out.splitlines()[0].split(",")]
        if _driver_major(driver) >= MIN_DRIVER:
            r.line(OK, "NVIDIA driver", f"{driver} for {name} ({int(float(mem)) // 1024} GB)")
        else:
            r.line(
                FAIL,
                "NVIDIA driver",
                f"{driver} is older than {MIN_DRIVER}",
                "Update it with the NVIDIA app (or nvidia.com/drivers), then restart.",
            )
    else:
        r.line(
            INFO, "NVIDIA GPU", "none found (fine: everything also runs on the CPU, just slower)"
        )
    try:
        import torch  # noqa: PLC0415  (slow to import, so only when needed)
    except Exception as e:  # missing, or a broken install
        r.line(FAIL, "PyTorch", f"cannot import it ({type(e).__name__})", "Run:  uv sync")
        return
    build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU-only build"
    r.line(OK, "PyTorch", f"{torch.__version__} ({build})")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        bf16 = "yes" if torch.cuda.is_bf16_supported() else "no"
        r.line(
            OK,
            "GPU for PyTorch",
            f"{props.name}, {props.total_memory / 2**30:.1f} GB, bfloat16: {bf16}",
        )
        _speed_test(r)
    elif has_nvidia and not torch.version.cuda:
        r.line(
            FAIL,
            "GPU for PyTorch",
            "you have an NVIDIA GPU but a CPU-only PyTorch",
            "uv sync should install the CUDA build on Windows. Run:\n  uv sync --reinstall-package torch",
        )
    elif has_nvidia:
        r.line(
            FAIL,
            "GPU for PyTorch",
            "PyTorch can't use your GPU",
            f"Update your NVIDIA driver to {MIN_DRIVER} or newer, restart, and run pfz doctor again.",
        )
    elif torch.backends.mps.is_available():
        r.line(OK, "GPU for PyTorch", 'Apple GPU ("mps")')
    else:
        r.line(INFO, "GPU for PyTorch", "none: training will use the CPU")


def _speed_test(r: Report) -> None:
    """Time one big matrix multiply on the CPU and on the GPU."""
    import torch as t  # noqa: PLC0415

    n = 2048
    a = t.randn(n, n)
    start = time.perf_counter()
    a @ a
    cpu = time.perf_counter() - start
    g = a.to("cuda")
    g @ g  # the first call pays for start-up costs, so don't time it
    t.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        g @ g
    t.cuda.synchronize()
    gpu = (time.perf_counter() - start) / 10
    tflops = 2 * n**3 / gpu / 1e12
    r.line(
        OK,
        "GPU speed test",
        f"{n}x{n} matrix multiply: CPU {cpu * 1000:.0f} ms, "
        f"GPU {gpu * 1000:.1f} ms ({cpu / gpu:.0f}x faster, {tflops:.1f} TFLOP/s)",
    )


def check_tools(r: Report) -> None:
    code, out = _run(["docker", "version", "--format", "{{.Server.Version}}"], timeout=20)
    if code == 0 and out and re.match(r"\d", out):
        r.line(OK, "Docker", f"engine {out.splitlines()[0]}")
    elif shutil.which("docker"):
        r.line(
            INFO,
            "Docker",
            "installed but not running (start Docker Desktop when Module 33 needs it)",
        )
    else:
        r.line(INFO, "Docker", "not installed yet (Module 33 shows how)")
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    r.line(
        INFO if not key else OK,
        "Claude API key",
        "set" if key else "not set (only needed for the optional live parts of Module 37)",
    )


def check_files(r: Report) -> None:
    from pfz import data  # noqa: PLC0415

    root = paths.root()
    free = shutil.disk_usage(root).free / 1e9
    r.line(
        OK if free > 10 else WARN,
        "Free disk space",
        f"{free:.0f} GB",
        "" if free > 10 else "Part 4 needs about 10 GB for PyTorch, datasets and models.",
    )
    r.line(OK if data.DIGITS_FILE.exists() else FAIL, "Digits dataset", "bundled with the course")
    fashion = all((data.fashion_dir() / n).exists() for n in data._FASHION)
    r.line(
        OK if fashion else INFO,
        "Fashion-MNIST",
        "downloaded"
        if fashion
        else "not downloaded yet (uv run pfz data fashion, needed from Module 35)",
    )
    corpus = data.corpus_file().exists()
    r.line(
        OK if corpus else INFO,
        "Text corpus",
        "built" if corpus else "not built yet (uv run pfz data corpus, needed in Module 36)",
    )


def main() -> int:
    r = Report()
    print(f"pfz doctor: checking {paths.root()}")
    r.section("Python and uv")
    check_python(r)
    r.section("Git and your editor")
    check_git(r)
    r.section("GPU and PyTorch")
    check_gpu(r)
    r.section("Other tools")
    check_tools(r)
    r.section("Files")
    check_files(r)
    print()
    if r.failures:
        print(
            f"{r.failures} problem(s) to fix. Fix the first one, then run  uv run pfz doctor  again."
        )
        return 1
    print("Everything you need is ready.")
    return 0
