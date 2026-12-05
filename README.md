# Python from Zero, Part 4: AI engineering

This repository is the hands-on half of Part 4 of the **Python from Zero** course. The lessons,
quizzes, flashcards and certificate stay on the course website. Here, on your own computer, you
install professional tools, build and ship real services, and train neural networks on your
graphics card.

| Module | Topic | You build |
|---|---|---|
| 29 | Your developer workstation: terminal, uv, Git, VS Code | a validated config loader, a command-line tool |
| 30 | Performance and concurrency | prime counting on every core, polite async downloads |
| 31 | HTTP and web APIs | a resilient API client, a notes API with FastAPI |
| 32 | Databases and SQL | library queries in SQL, a recipe database with SQLAlchemy |
| 33 | Shipping software: config, logging, Docker, CI | typed settings, request logging middleware |
| | **Project 10** | a link-shortener service with a database, tests, Docker and CI |
| 34 | PyTorch fundamentals | autograd by hand and by machine, the digits network on a GPU |
| 35 | Convolutional networks and computer vision | convolution from scratch, a small CNN |
| | **Project 11** | a Fashion-MNIST classifier trained on your GPU, with a model card |
| 36 | Transformers: build and train a GPT | causal self-attention, a tokenizer and sampler |
| 37 | Working with large language models | BM25 search, a tool-use loop for Claude |
| | **Project 12 (capstone)** | an AI teaching assistant service that answers from the course |

## Quick start on Windows 11

Open **Terminal** and install the tools (close and reopen the terminal afterwards):

```powershell
winget install --id Git.Git -e
winget install --id Microsoft.VisualStudioCode -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Make sure your NVIDIA driver is version 580 or newer (update it with the NVIDIA app), then get
the course and install everything:

```powershell
cd $HOME
mkdir code
cd code
git clone https://github.com/mohamed-labs1/python-from-zero
cd python-from-zero
uv sync
uv run pfz doctor
```

`uv sync` downloads Python 3.12 and about 3 GB of packages the first time, most of it PyTorch with
NVIDIA's CUDA libraries, so give it a few minutes. `pfz doctor` then checks everything and tells
you how to fix anything that's missing. Open the folder in VS Code with `code .` and install the
extensions it recommends.

On macOS or Linux, install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh` and follow
the same steps.

## How it works

```powershell
uv run pfz next              # what to do next
uv run pfz start m29-e1      # copy an exercise's starter into exercises/ and open it
uv run pfz check m29-e1      # run its checks and save your progress
uv run pfz status            # your progress in every module
uv run pfz report --copy     # copy your results, then paste them into the website's Import results
uv run pfz solution m29-e1   # a reference solution, after you've had a real try
uv run pfz data fashion      # download a dataset (also: corpus)
```

| Folder | What's in it |
|---|---|
| `course/lessons/` | the lessons, which the website also shows |
| `course/starters/` | starting files for every exercise and project |
| `course/tests/` | the checks that `pfz check` runs, written with pytest |
| `course/solutions/` | reference solutions |
| `exercises/`, `projects/` | **your** work: course updates never touch these folders |
| `src/pfz/` | the `pfz` tool itself, which is ordinary Python worth reading |
| `data/` | datasets, downloaded or built on your machine |

## Your graphics card

On Windows, `uv sync` installs PyTorch's CUDA 13.2 build, which runs on NVIDIA GPUs with driver 580
or newer, including your RTX 4060. On Linux (GitHub Actions, Codespaces) it installs the small
CPU-only build. Everything in the course also runs on a CPU, only more slowly.

## Troubleshooting

- **`uv sync` can't find a torch version for Windows.** PyTorch occasionally stops publishing builds
  for older CUDA versions. In `pyproject.toml`, change `cu132` in the `pytorch-cu132` index URL to
  the CUDA version shown on pytorch.org (for example `cu134`), then run `uv sync` again.
- **`pfz doctor` says PyTorch can't use your GPU.** Update the NVIDIA driver, restart, and run
  `uv sync --reinstall-package torch`.
- **"running scripts is disabled on this system".** That's PowerShell's execution policy. Use
  `uv run ...` (no activation needed), or allow local scripts with
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **Errors about file names being too long.** Windows limits path length unless long paths are on.
  Clone into a short folder such as `C:\code`, or turn on long paths (search for "Enable Win32 long
  paths" in Windows settings, or ask an administrator).
- **Getting course updates.** Updates arrive as a branch or pull request in this repository. Merge
  it on GitHub, then run `git pull` and `uv sync`.

## Working in the cloud instead

This repository includes a dev container, so **GitHub Codespaces** can run it in your browser:
on GitHub, choose **Code > Codespaces > Create codespace on main**. It installs uv and the packages
for you, but has no GPU, so use your own PC for Modules 34 to 37.

## Licence and credits

The course code is under the MIT License (see `LICENSE`). The datasets and their licences are
listed in `data/README.md`.
