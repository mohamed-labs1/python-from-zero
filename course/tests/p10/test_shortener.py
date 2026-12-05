import ast
import re
import subprocess
import sys
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from pfz.testing import load_project, project_dir

appmod = load_project("p10", "shortener.app")
HERE = project_dir("p10")
URL = "https://example.com/a/long/path?with=query"


def database(tmp_path, name="links.db"):
    return f"sqlite:///{(tmp_path / name).as_posix()}"


@pytest.fixture
def client(tmp_path):
    with TestClient(appmod.create_app(database(tmp_path)), follow_redirects=False) as c:
        yield c


def shorten(client, url=URL, **extra):
    r = client.post("/links", json={"url": url, **extra})
    assert r.status_code == 201, f"POST /links answered {r.status_code}: {r.text}"
    return r.json()


def test_shorten_returns_201_with_a_code_and_short_url(client):
    link = shorten(client)
    assert re.fullmatch(r"[A-Za-z0-9]{7}", link["code"]), link
    assert link["url"] == URL, "store the URL exactly as given"
    assert link["short_url"] == "http://testserver/" + link["code"]


def test_codes_are_unique(client):
    codes = {shorten(client, f"https://example.com/{i}")["code"] for i in range(150)}
    assert len(codes) == 150


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/file",
        "example.com",
        "https://",
        "javascript:alert(1)",
        "https://exa mple.com",
        "https://example.com/" + "a" * 2040,
    ],
)
def test_bad_urls_are_rejected_with_422(client, url):
    assert client.post("/links", json={"url": url}).status_code == 422


def test_a_custom_code(client):
    assert shorten(client, code="my-talk_2026")["code"] == "my-talk_2026"


@pytest.mark.parametrize("code", ["abc", "has space", "x" * 33, "emoji-☃"])
def test_bad_custom_codes_are_rejected_with_422(client, code):
    assert client.post("/links", json={"url": URL, "code": code}).status_code == 422


def test_a_taken_code_is_409(client):
    shorten(client, code="taken")
    r = client.post("/links", json={"url": "https://other.example", "code": "taken"})
    assert r.status_code == 409 and r.json() == {"detail": "Code already taken"}


@pytest.mark.parametrize("code", ["health", "links", "docs"])
def test_codes_that_clash_with_routes_are_409(client, code):
    assert client.post("/links", json={"url": URL, "code": code}).status_code == 409


def test_visiting_a_code_redirects_with_307(client):
    code = shorten(client)["code"]
    r = client.get(f"/{code}")
    assert r.status_code == 307
    assert r.headers["location"] == URL


def test_an_unknown_code_is_404(client):
    r = client.get("/Unknown1")
    assert r.status_code == 404 and r.json() == {"detail": "Link not found"}


def test_clicks_are_counted(client):
    code = shorten(client)["code"]
    other = shorten(client, "https://example.org")["code"]
    for _ in range(3):
        client.get(f"/{code}")
    client.get(f"/{other}")
    stats = client.get(f"/links/{code}/stats").json()
    assert stats["clicks"] == 3 and stats["code"] == code and stats["url"] == URL
    assert client.get(f"/links/{other}/stats").json()["clicks"] == 1


def test_stats_have_an_iso_8601_creation_time(client):
    code = shorten(client)["code"]
    created = client.get(f"/links/{code}/stats").json()["created_at"]
    datetime.fromisoformat(created)


def test_stats_for_an_unknown_code_is_404(client):
    assert client.get("/links/Unknown1/stats").status_code == 404


def test_health_checks_the_database(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "database": "ok"}


def test_links_survive_a_restart(tmp_path):
    with TestClient(appmod.create_app(database(tmp_path))) as first:
        code = shorten(first)["code"]
    with TestClient(appmod.create_app(database(tmp_path)), follow_redirects=False) as second:
        assert second.get(f"/{code}").headers["location"] == URL


def test_database_url_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", database(tmp_path, "from-env.db"))
    with TestClient(appmod.create_app()) as c:
        shorten(c)
    assert (tmp_path / "from-env.db").exists()


def _dockerfile() -> str:
    f = HERE / "Dockerfile"
    assert f.exists(), "write a Dockerfile"
    return "\n".join(
        line
        for line in f.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def test_the_dockerfile_uses_python_3_12_or_newer():
    assert re.search(r"^FROM\s+python:3\.1[2-9]", _dockerfile(), re.M | re.I), (
        "start FROM a python:3.12 image"
    )


def test_the_dockerfile_runs_as_a_user_that_is_not_root():
    users = re.findall(r"^USER\s+(\S+)", _dockerfile(), re.M | re.I)
    assert users and users[-1] not in ("root", "0"), "switch to a user that isn't root with USER"


def test_the_dockerfile_starts_uvicorn_on_port_8000():
    text = _dockerfile()
    assert "uvicorn" in text and "0.0.0.0" in text and "8000" in text


def test_compose_runs_the_app_with_postgres():
    f = HERE / "compose.yaml"
    assert f.exists(), "write compose.yaml"
    text = "\n".join(
        line
        for line in f.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#")
    )
    assert re.search(r"image:\s*postgres", text), "use the official postgres image for the database"
    assert "DATABASE_URL" in text and "8000" in text


def test_the_readme_explains_how_to_run_it():
    text = (HERE / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^## Running it", text, re.M), "add a '## Running it' section to README.md"


def _count_tests() -> int:
    n = 0
    for f in (HERE / "tests").glob("test_*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        n += sum(
            isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
            for node in ast.walk(tree)
        )
    return n


def test_you_wrote_at_least_five_tests_of_your_own():
    assert _count_tests() >= 6, "the example test plus at least five of your own"


def test_your_own_tests_pass():
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=HERE,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, "your tests in projects/p10/tests fail:\n" + p.stdout[-1500:]
