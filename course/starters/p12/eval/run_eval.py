"""Measure retrieval: does the right lesson appear among the top 4 passages for each question?

uv run python eval/run_eval.py          # from projects/p12
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from assistant.ingest import load_course  # noqa: E402
from assistant.search import Index  # noqa: E402


def recall_at(index: Index, rows: list[dict], k: int) -> tuple[float, list[dict]]:
    misses = []
    for row in rows:
        found = [p.source for p, _ in index.search(row["question"], k=k)]
        if row["lesson"] not in found:
            misses.append({**row, "found": found})
    return 1 - len(misses) / len(rows), misses


def main() -> None:
    rows = [
        json.loads(line)
        for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    index = Index(load_course())
    for k in (1, 4):
        score, misses = recall_at(index, rows, k)
        print(f"recall@{k}: {score:.2f}  ({len(rows) - len(misses)} of {len(rows)})")
    for miss in misses:
        print(f"  missed: {miss['question']!r} wanted {miss['lesson']}, got {miss['found']}")


if __name__ == "__main__":
    main()
