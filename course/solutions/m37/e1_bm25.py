"""Reference solution for m37-e1: BM25 search."""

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
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avgdl = sum(self.lengths) / len(docs) if docs else 0.0
        df = Counter(word for c in self.counts for word in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def score(self, query: str, i: int) -> float:
        counts, length = self.counts[i], self.lengths[i]
        total = 0.0
        for word in set(tokenize(query)):
            f = counts.get(word, 0)
            if f:
                norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
                total += self.idf[word] * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(len(self.counts))]
        hits = [(i, s) for i, s in scored if s > 0]
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:k]
