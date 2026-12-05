import math

import pytest

from pfz.testing import load

ex = load("m37.e1_bm25")

DOCS = [
    "Python is a programming language. Python is popular for AI.",
    "The GPU trains neural networks quickly.",
    "SQL databases store rows in tables; SQL queries join tables.",
    "Neural networks learn from data. Training a neural network needs a GPU or a lot of patience, "
    "and plenty of data, and careful evaluation, and a validation set.",
    "Docker packages a Python service into a container.",
]


def expected_score(query, i, k1=1.5, b=0.75):
    """An independent reference implementation of the formula in the task."""
    tokens = [ex.tokenize(d) for d in DOCS]
    n, avgdl = len(DOCS), sum(map(len, tokens)) / len(DOCS)
    total = 0.0
    for word in set(ex.tokenize(query)):
        f = tokens[i].count(word)
        if f:
            df = sum(word in t for t in tokens)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            total += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(tokens[i]) / avgdl))
    return total


def test_tokenize_lowercases_and_drops_punctuation_and_stopwords():
    assert ex.tokenize("What is the GPU? A GPU-heavy job, in 2026!") == [
        "gpu",
        "gpu",
        "heavy",
        "job",
        "2026",
    ]


@pytest.mark.parametrize(
    "query", ["python", "neural networks", "GPU", "sql tables", "python service container"]
)
def test_scores_follow_the_formula(query):
    index = ex.BM25(DOCS)
    for i in range(len(DOCS)):
        assert index.score(query, i) == pytest.approx(expected_score(query, i))


def test_k1_and_b_are_used():
    index = ex.BM25(DOCS, k1=1.2, b=0.3)
    assert index.score("neural data", 3) == pytest.approx(
        expected_score("neural data", 3, k1=1.2, b=0.3)
    )


def test_repeated_query_words_count_once():
    index = ex.BM25(DOCS)
    assert index.score("python python python", 0) == pytest.approx(index.score("python", 0))


def test_search_ranks_the_best_document_first():
    hits = ex.BM25(DOCS).search("python")
    assert [i for i, _ in hits] == [0, 4]
    assert hits[0][1] > hits[1][1] > 0


def test_rare_words_matter_more():
    # "docker" is in one document, "gpu" in two, and documents 1 and 4 are about the same length
    index = ex.BM25(DOCS)
    assert index.score("docker", 4) > index.score("gpu", 1)
    assert index.search("docker gpu")[0][0] == 4


def test_search_respects_k_and_only_returns_matches():
    index = ex.BM25(DOCS)
    assert len(index.search("python gpu sql docker", k=2)) == 2
    assert all(score > 0 for _, score in index.search("networks", k=5))
    assert len(index.search("networks", k=5)) == 2


def test_no_matches_gives_an_empty_list():
    index = ex.BM25(DOCS)
    assert index.search("kubernetes") == []
    assert index.search("") == []
    assert index.search("the and of") == []


def test_ties_go_to_the_smaller_index():
    index = ex.BM25(["cat dog", "dog cat", "fish"])
    hits = index.search("cat")
    assert [i for i, _ in hits] == [0, 1] and hits[0][1] == pytest.approx(hits[1][1])


def test_longer_documents_are_penalised_when_b_is_positive():
    docs = ["gpu", "gpu " + "filler " * 30]
    assert ex.BM25(docs, b=0.75).score("gpu", 0) > ex.BM25(docs, b=0.75).score("gpu", 1)
    assert ex.BM25(docs, b=0.0).score("gpu", 0) == pytest.approx(
        ex.BM25(docs, b=0.0).score("gpu", 1)
    )
