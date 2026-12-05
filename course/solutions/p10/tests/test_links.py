"""Tests for the link shortener. Run them from projects/p10 with:  uv run pytest"""

import pytest
from fastapi.testclient import TestClient
from shortener.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with TestClient(app, follow_redirects=False) as c:
        yield c


def shorten(client, url="https://example.com/a/long/path", **extra):
    r = client.post("/links", json={"url": url, **extra})
    assert r.status_code == 201, r.text
    return r.json()


def test_the_docs_page_loads(client):
    assert client.get("/docs").status_code == 200


def test_shorten_gives_a_seven_character_code(client):
    link = shorten(client)
    assert len(link["code"]) == 7 and link["code"].isalnum()
    assert link["short_url"] == "http://testserver/" + link["code"]


def test_visiting_redirects_and_counts(client):
    code = shorten(client)["code"]
    for _ in range(2):
        r = client.get(f"/{code}")
        assert r.status_code == 307
        assert r.headers["location"] == "https://example.com/a/long/path"
    assert client.get(f"/links/{code}/stats").json()["clicks"] == 2


def test_unknown_codes_are_404(client):
    assert client.get("/nope123").status_code == 404
    assert client.get("/links/nope123/stats").status_code == 404


def test_custom_codes_and_clashes(client):
    assert shorten(client, code="my-talk")["code"] == "my-talk"
    assert (
        client.post("/links", json={"url": "https://a.example", "code": "my-talk"}).status_code
        == 409
    )
    assert (
        client.post("/links", json={"url": "https://a.example", "code": "health"}).status_code
        == 409
    )


@pytest.mark.parametrize(
    "url", ["ftp://example.com", "example.com", "https://", "https://exa mple.com"]
)
def test_bad_urls_are_rejected(client, url):
    assert client.post("/links", json={"url": url}).status_code == 422


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}
