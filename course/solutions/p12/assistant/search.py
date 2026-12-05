"""BM25 search over passages (your m37-e1, put to work)."""

import math
import re
from collections import Counter

from assistant.ingest import Passage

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


class Index:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(f"{p.heading}\n{p.text}")) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avgdl = sum(self.lengths) / len(passages) if passages else 0.0
        df = Counter(word for c in self.counts for word in c)
        n = len(passages)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def _score(self, words: set[str], i: int) -> float:
        counts, length, total = self.counts[i], self.lengths[i], 0.0
        for word in words:
            f = counts.get(word, 0)
            if f:
                norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
                total += self.idf[word] * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, question: str, k: int = 4) -> list[tuple[Passage, float]]:
        words = set(tokenize(question))
        scored = [(i, self._score(words, i)) for i in range(len(self.passages))]
        hits = sorted(((i, s) for i, s in scored if s > 0), key=lambda h: (-h[1], h[0]))[:k]
        return [(self.passages[i], s) for i, s in hits]
