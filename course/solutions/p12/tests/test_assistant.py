"""Tests for the assistant. Run them from projects/p12 with:  uv run pytest"""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from assistant.answer import NOT_FOUND, REFUSED, ClaudeBackend, OfflineBackend, build_prompt
from assistant.app import create_app
from assistant.ingest import Passage, split_markdown
from assistant.search import Index
from fastapi.testclient import TestClient

LESSON = """# Title

Intro text.

## First section

Alpha beta gamma.

```python
# a comment, not a heading
x = 1
```

## Empty section

## Second section

Delta epsilon.
"""


@pytest.fixture
def lessons(tmp_path: Path) -> Path:
    (tmp_path / "m99-l1.md").write_text(LESSON, encoding="utf-8")
    (tmp_path / "m99-l2.md").write_text(
        "# SQL\n\nUse placeholders to prevent SQL injection.\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def client(lessons, tmp_path):
    app = create_app(lessons, f"sqlite:///{(tmp_path / 'test.db').as_posix()}", OfflineBackend())
    with TestClient(app) as c:
        yield c


def test_sections_split_at_headings_but_not_at_code_comments():
    passages = split_markdown(LESSON, "m99-l1")
    assert [p.heading for p in passages] == ["Title", "First section", "Second section"]
    assert "# a comment" in passages[1].text


def test_long_sections_are_split_under_the_limit():
    text = "## Long\n\n" + "\n\n".join("word " * 50 for _ in range(10))
    passages = split_markdown(text, "x", max_chars=300)
    assert len(passages) > 1 and all(len(p.text) <= 300 for p in passages)


def test_search_finds_the_right_passage():
    index = Index([Passage("a", "Cats", "cats purr"), Passage("b", "Dogs", "dogs bark loudly")])
    assert [p.source for p, _ in index.search("why do dogs bark")] == ["b"]
    assert index.search("unrelated words") == []


def test_the_prompt_tags_every_source():
    prompt = build_prompt("Why?", [(Passage("m1", "H", "Because."), 1.0)])
    assert (
        '<source id="1" lesson="m1" heading="H">' in prompt
        and "<question>Why?</question>" in prompt
    )


def test_offline_answers_cite_the_first_source():
    answer = OfflineBackend().answer(
        "placeholders", [(Passage("m", "h", "Use placeholders. Always."), 2.0)]
    )
    assert answer.endswith("[1]") and "placeholders" in answer


def test_claude_backend_with_a_fake_client():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return NS(stop_reason="end_turn", content=[NS(type="text", text="Use placeholders [1].")])

    fake = NS(messages=NS(create=create), beta=NS(messages=NS(create=create)))
    hits = [(Passage("m", "h", "Use placeholders."), 2.0)]
    assert ClaudeBackend(fake).answer("How?", hits) == "Use placeholders [1]."
    assert calls[0]["model"] == "claude-opus-5-5"
    assert ClaudeBackend(fake).answer("How?", []) == NOT_FOUND and len(calls) == 1


def test_claude_backend_handles_refusals():
    def create(**kwargs):
        return NS(stop_reason="refusal", content=[])

    fake = NS(messages=NS(create=create), beta=NS(messages=NS(create=create)))
    assert ClaudeBackend(fake).answer("?", [(Passage("m", "h", "t"), 1.0)]) == REFUSED


def test_ask_returns_an_answer_with_sources(client):
    r = client.post("/ask", json={"question": "How do I prevent SQL injection?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"][0]["source"] == "m99-l2" and body["backend"] == "offline"


def test_unknown_topics_are_not_found(client):
    assert client.post("/ask", json={"question": "zxqv blorp"}).json()["answer"] == NOT_FOUND


def test_feedback_and_stats(client):
    first = client.post("/ask", json={"question": "SQL injection"}).json()["id"]
    assert client.post("/feedback", json={"id": first, "helpful": True}).status_code == 204
    assert client.post("/feedback", json={"id": 999, "helpful": True}).status_code == 404
    assert client.get("/stats").json() == {"questions": 1, "helpful": 1, "not_helpful": 0}


def test_questions_are_validated(client):
    assert client.post("/ask", json={"question": "?"}).status_code == 422
