"""Reference solution for m29-e2: A command-line word counter."""

import argparse
import re
import sys
from collections import Counter


def positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wordcount", description="Count the words in text files.")
    parser.add_argument("files", nargs="+", help="the files to read")
    parser.add_argument("--top", type=positive_int, default=10, help="how many words to show")
    parser.add_argument("--min-length", type=int, default=1, help="ignore shorter words")
    parser.add_argument("--ignore-case", action="store_true", help="count The and the together")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    counts: Counter[str] = Counter()
    for name in args.files:
        try:
            with open(name, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            print(f"wordcount: cannot read {name}", file=sys.stderr)
            return 2
        words = re.findall(r"[\w']+", text.lower() if args.ignore_case else text)
        counts.update(w for w in words if len(w) >= args.min_length)

    print(f"total: {counts.total()} words")
    for word, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: args.top]:
        print(f"{word}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
