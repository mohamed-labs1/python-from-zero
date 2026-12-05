"""Exercise m29-e2: A command-line word counter

Real tools take their input from the command line. Build `wordcount`, which you run like this:

```text
uv run python exercises/m29/e2_wordcount.py notes.txt essay.txt --top 3 --ignore-case
```

Write `main(argv=None)`, which takes the list of command-line words (or reads `sys.argv`
when it's `None`, which is what argparse does for you) and returns an exit code.

1. Use `argparse`. Arguments: one or more `files`; `--top N` (default 10), the number of
   words to show; `--min-length L` (default 1), which ignores shorter words; and
   `--ignore-case`, a flag that lowercases every word before counting.
2. `--top` must be at least 1. Give it a custom `type` function that raises
   `argparse.ArgumentTypeError` otherwise; argparse then prints the error and exits with code 2.
3. A word is a run of letters, digits, underscores or apostrophes: `re.findall(r"[\\w']+", text)`.
4. Read each file as UTF-8 (`encoding="utf-8"`: Windows uses a different default). If a file
   can't be read, because it's missing or isn't UTF-8 text, print
   `wordcount: cannot read NAME` to standard error, print nothing else, and return 2.
5. Otherwise print the total, then the top words with their counts, most frequent first, and
   return 0. Sort ties by the word itself in Python's normal string order, where capital
   letters come before lowercase ones (`"The" < "cat"`):

```text
total: 12 words
the: 3
cat: 2
a: 1
```

The total counts only the words that pass `--min-length`. Finish the file with
`if __name__ == "__main__": raise SystemExit(main())` so it works as a program.

Check your work:  uv run pfz check m29-e2
"""

import argparse
import re
import sys
from collections import Counter


def main(argv: list[str] | None = None) -> int:
    raise NotImplementedError("write main")
