"""Exercise m37-e1: BM25 search

Before a language model can answer from your documents, something has to find the right
passages. BM25 is the classic way to rank documents for a query, used by search engines for
decades and still a strong baseline in retrieval-augmented generation (RAG). It scores a
document by the query words it contains, with three ideas built in:

- **Rare words matter more** (IDF): a query word found in few documents is a strong clue.
- **Repeats help, but less and less** (saturation): the 10th "python" adds little.
- **Long documents are penalised a little** (length normalization), or they'd win just by being long.

1. `tokenize(text)` lowercases the text, finds the runs of letters and digits with
   `re.findall(r"[a-z0-9]+", ...)`, and drops the words in `STOPWORDS`.
2. `BM25(docs, k1=1.5, b=0.75)` prepares an index of a list of strings. Work out each
   document's word counts and length (its number of tokens), the average length `avgdl`, and
   for every word its *document frequency* `df`: how many documents contain it.
3. `score(query, i)` adds up, over the **distinct** words of the query that appear in document i:

```text
idf(w) * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avgdl))

where idf(w) = ln(1 + (N - df(w) + 0.5) / (df(w) + 0.5))
```

   with `f` the number of times w appears in document i and N the number of documents. (This
   version of IDF is never negative, unlike some textbook ones.) Words the document doesn't
   contain add nothing.
4. `search(query, k=3)` returns up to `k` `(index, score)` pairs for documents with a score above
   0, best first, ties broken by the smaller index.

Check your work:  uv run pfz check m37-e1
"""

import math
import re
from collections import Counter

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> list[str]:
    raise NotImplementedError("write tokenize")


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        raise NotImplementedError("build the index")

    def score(self, query: str, i: int) -> float:
        raise NotImplementedError("write score")

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        raise NotImplementedError("write search")
